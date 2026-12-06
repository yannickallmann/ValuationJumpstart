# AI notice: Created with the assistance of Claude Code (Anthropic).
# Reviewed and adapted by the project team.
"""
validate.py - STEP 6 of the data pipeline: quality checks on the new data.

Before new data replaces the live database (data/current), update.py calls
validate_staging(). It checks the files in data/staging and returns a report:

    errors    - serious problems. If there is at least one error, the new data
                is NOT used and data/current stays as it was.
    warnings  - things that look a bit odd but do not block the update.

This protects the app: a failed or half-finished download from Yahoo can
never destroy a good database.

HOW TO READ THIS FILE
    Start at the bottom: validate_staging() is the main function. It calls
    the checks above it in this order (each check adds its findings to the
    report):
    1. check_files()               every file is there and has its columns
    2. check_success_rate()        enough companies were downloaded
    3. check_completeness()        market cap, revenue, sector are filled
    4. check_plausibility()        no infinite numbers, sane median EV/EBITDA
    5. check_macro_and_fx()        interest rate is recent, all FX rates exist
    6. check_financials_history()  the long history (SEC + Yahoo)
    7. check_multiples_history()   the historic multiples
    8. check_price_history()       most companies have monthly prices
    9. check_betas()               our own beta
   10. check_against_current()     not much smaller than the current database
    Most limits (e.g. "at least 85% downloaded") are settings in config.py;
    the few limits that only this file uses are at its top (below the
    imports), and the list of extra bond yields to expect comes from macro.py.
"""

import json
from datetime import datetime

import numpy as np
import pandas as pd

import config
from data_pipeline import macro as macro_step

# Limits that only this file uses (all other limits are in config.py):
# Share of companies that must have a monthly price history. Without it a
# company has no historic multiples (ML training rows) and no own beta.
# Yahoo can silently skip tickers when it throttles us (Nov 2026: 441 US
# companies), so this is an error, not a warning.
MIN_SHARE_WITH_PRICE_HISTORY = 0.9
# A region where fewer companies than this have our own beta gets a loud
# warning (usually its market index could not be downloaded, see
# download.download_index_history).
MIN_REGION_SHARE_WITH_BETA = 0.2

# Every file that must exist in the new database and its required columns.
REQUIRED_COLUMNS = {
    "universe.csv": ["ticker", "name", "region", "source_index"],
    "companies.csv": [
        "ticker", "name", "region", "sector", "industry", "trading_currency", "financial_currency",
        "fx_to_usd", "price", "high_52w", "low_52w", "market_cap", "total_debt", "cash",
        "enterprise_value", "revenue_ttm", "ebitda_ttm", "ev_ebitda", "usable_for_multiples",
        "ev_revenue", "usable_for_ev_revenue",
    ],
    "financials.csv": ["ticker", "fiscal_year_end", "currency", "revenue", "ebitda", "free_cash_flow"],
    "financials_history.csv": [
        "ticker", "fiscal_year", "fiscal_year_end", "currency", "revenue", "ebitda", "free_cash_flow", "source",
    ],
    "prices_monthly.csv": ["ticker", "date", "close", "adj_close", "currency"],
    "splits.csv": ["ticker", "date", "split_ratio"],
    "multiples_history.csv": [
        "ticker", "fiscal_year", "fiscal_year_end", "source", "region", "sector", "currency",
        "market_cap", "enterprise_value", "ebitda", "revenue", "ev_ebitda", "ev_revenue",
        "shares_check_ok", "currency_mismatch", "usable_for_multiples", "usable_for_ev_revenue",
    ],
    "sector_multiples.csv": [
        "group_type", "sector", "region", "count", "ev_ebitda_median", "ev_revenue_count", "ev_revenue_median",
    ],
    "index_prices_monthly.csv": ["region", "index_ticker", "date", "close", "adj_close"],
    "sector_betas.csv": ["group_type", "sector", "region", "beta_count", "median_beta_unlevered"],
    "macro.csv": ["date", "series", "value", "description"],
    "fx_rates.csv": ["currency", "usd_per_unit", "date"],
}


def check_files(staging_dir, report):
    """All files exist and have the required columns. Returns the loaded tables."""
    tables = {}
    for file_name, columns in REQUIRED_COLUMNS.items():
        path = staging_dir / file_name
        if not path.exists():
            report["errors"].append(f"Missing file {file_name}")
            continue
        try:
            table = pd.read_csv(path)
        except Exception as error:
            # An empty table without columns cannot be read.
            report["errors"].append(f"Cannot read {file_name}: {error}")
            continue
        missing_columns = []
        for column in columns:
            if column not in table.columns:
                missing_columns.append(column)
        if missing_columns:
            report["errors"].append(f"{file_name} is missing columns {missing_columns}")
        tables[file_name] = table
    return tables


def check_success_rate(companies, universe, universe_size, report):
    """Enough of the universe was downloaded, in total and per region."""
    success_rate = len(companies) / max(universe_size, 1)
    report["stats"]["success_rate"] = round(success_rate, 3)
    if success_rate < config.MIN_SUCCESS_RATE:
        report["errors"].append(
            f"Only {len(companies)} of {universe_size} companies downloaded "
            f"({success_rate:.0%}, minimum {config.MIN_SUCCESS_RATE:.0%})"
        )

    for region, region_universe in universe.groupby("region"):
        downloaded = (companies["region"] == region).sum()
        region_rate = downloaded / max(len(region_universe), 1)
        report["stats"][f"success_rate_{region}"] = round(region_rate, 3)
        if region_rate < config.MIN_REGION_SUCCESS_RATE:
            report["errors"].append(
                f"Region {region}: only {downloaded} of {len(region_universe)} companies ({region_rate:.0%})"
            )


def check_completeness(companies, report):
    """Important fields are filled for most companies."""
    checks = [
        ("market_cap", config.MIN_SHARE_WITH_MARKET_CAP),
        ("revenue_ttm", config.MIN_SHARE_WITH_REVENUE),
        ("sector", config.MIN_SHARE_WITH_SECTOR),
    ]
    for column, minimum_share in checks:
        share = companies[column].notna().mean()  # share of rows with a value
        report["stats"][f"share_with_{column}"] = round(float(share), 3)
        if share < minimum_share:
            report["errors"].append(f"Only {share:.0%} of companies have {column} (minimum {minimum_share:.0%})")


def check_plausibility(tables, report):
    """No infinite numbers, market caps positive, typical multiple in a sane range."""
    for file_name, table in tables.items():
        numeric = table.select_dtypes(include="number")
        if np.isinf(numeric.to_numpy(dtype=float)).any():
            report["errors"].append(f"{file_name} contains infinite values")

    companies = tables["companies.csv"]
    # A few wrong values from Yahoo are normal; only many of them mean that
    # something is broken (e.g. a currency conversion bug).
    not_positive = (companies["market_cap"] <= 0).sum()
    if not_positive > config.MAX_SHARE_BAD_MARKET_CAP * len(companies):
        report["errors"].append(f"{not_positive} companies have market_cap <= 0")
    elif not_positive > 0:
        report["warnings"].append(f"{not_positive} companies have market_cap <= 0")

    usable = companies[companies["usable_for_multiples"] == True]
    report["stats"]["usable_for_multiples"] = int(len(usable))
    if usable.empty:
        report["errors"].append("No company is usable for multiples")
        return
    median = float(usable["ev_ebitda"].median())
    report["stats"]["median_ev_ebitda"] = round(median, 2)
    if not (config.MEDIAN_EV_EBITDA_MIN <= median <= config.MEDIAN_EV_EBITDA_MAX):
        message = (
            f"Median EV/EBITDA is {median:.1f}, expected between "
            f"{config.MEDIAN_EV_EBITDA_MIN} and {config.MEDIAN_EV_EBITDA_MAX}"
        )
        # In a small test run the median can be off by chance -> only a warning.
        if len(usable) >= config.MIN_COMPANIES_FOR_MEDIAN_CHECK:
            report["errors"].append(message)
        else:
            report["warnings"].append(message + " (few companies, so only a warning)")


def check_macro_and_fx(tables, report):
    """Risk-free rate is recent and plausible; FX rates exist for all currencies."""
    macro = tables["macro.csv"]
    us_rates = macro[macro["series"] == "DGS10"].sort_values("date")
    if us_rates.empty:
        report["errors"].append("No US 10-year yield (DGS10) in macro.csv")
    else:
        latest = us_rates.iloc[-1]
        age_days = (datetime.now() - pd.to_datetime(latest["date"])).days
        report["stats"]["us_10y_yield"] = float(latest["value"])
        report["stats"]["us_10y_date"] = str(latest["date"])
        if age_days > config.MACRO_MAX_AGE_DAYS:
            report["errors"].append(f"Latest US 10-year yield is {age_days} days old")
        if not (config.RISK_FREE_RATE_MIN <= latest["value"] <= config.RISK_FREE_RATE_MAX):
            report["errors"].append(f"US 10-year yield {latest['value']}% is not plausible")
    for series_id in list(config.FRED_SERIES) + list(macro_step.MORE_BOND_YIELDS):
        if series_id not in set(macro["series"]):
            report["warnings"].append(f"Macro series {series_id} is missing")

    companies = tables["companies.csv"]
    known_currencies = set(tables["fx_rates.csv"]["currency"])
    needed_currencies = set(companies["trading_currency"].dropna()) | set(companies["financial_currency"].dropna())
    missing = sorted(needed_currencies - known_currencies)
    if missing:
        report["errors"].append(f"FX rates missing for {missing}")


def check_financials_history(tables, report):
    """The long history for ML training (SEC + Yahoo) is complete and covers the US well.

    Errors (a bug in our code): duplicate company-years, unknown source, or a
    company of financials.csv that is missing (data would be lost).
    Only warnings: too few US companies with SEC data or too few years. The
    SEC step is optional, so it must never block an update.
    """
    history = tables["financials_history.csv"]
    report["stats"]["history_rows"] = len(history)
    if history.duplicated(subset=["ticker", "fiscal_year"]).any():
        report["errors"].append("financials_history.csv has duplicate ticker + fiscal_year rows")
    unknown_sources = sorted(set(history["source"].dropna()) - {"SEC", "Yahoo"})
    if unknown_sources or history["source"].isna().any():
        report["errors"].append(f"financials_history.csv has unknown sources {unknown_sources}")
    lost = set(tables["financials.csv"]["ticker"]) - set(history["ticker"])
    if lost:
        report["errors"].append(f"{len(lost)} companies of financials.csv are missing in financials_history.csv")

    # How well does the SEC data cover the US companies?
    companies = tables["companies.csv"]
    us_tickers = set(companies.loc[companies["region"] == "US", "ticker"])
    if not us_tickers:
        return
    sec_rows = history[(history["source"] == "SEC") & history["ticker"].isin(us_tickers)]
    share_with_sec = sec_rows["ticker"].nunique() / len(us_tickers)
    years_per_company = sec_rows.dropna(subset=["revenue"]).groupby("ticker").size()
    median_years = float(years_per_company.median()) if len(years_per_company) else 0.0
    report["stats"]["share_us_with_sec"] = round(share_with_sec, 3)
    report["stats"]["median_sec_years_with_revenue"] = median_years

    # In a small test run the numbers can be off by chance -> only report them.
    if len(us_tickers) < config.MIN_US_COMPANIES_FOR_SEC_CHECK:
        return
    if share_with_sec < config.MIN_SHARE_US_WITH_SEC:
        report["warnings"].append(
            f"Only {share_with_sec:.0%} of US companies have SEC history "
            f"(expected at least {config.MIN_SHARE_US_WITH_SEC:.0%}); Yahoo rows are used for the others"
        )
    if median_years < config.MIN_MEDIAN_SEC_YEARS:
        report["warnings"].append(
            f"US companies with SEC history have only {median_years:.0f} years with revenue in the median "
            f"(expected at least {config.MIN_MEDIAN_SEC_YEARS})"
        )


def check_multiples_history(tables, report):
    """The historic multiples (multiples_history.csv) look sane.

    Error (a bug in our code): a ticker + fiscal_year appears twice.
    Only warnings (the table is extra training data, it must not block the
    update): no stock splits at all, few usable rows, a strange median
    EV/EBITDA in some fiscal year, or the EV of the latest fiscal year far
    away from today's EV for many companies (sign of a share count or unit
    problem).
    """
    history = tables["multiples_history.csv"]
    splits = tables["splits.csv"]
    report["stats"]["splits"] = len(splits)
    report["stats"]["multiples_history_rows"] = len(history)
    if splits.empty:
        report["warnings"].append("splits.csv is empty: old share counts are not adjusted for stock splits")
    if history.duplicated(subset=["ticker", "fiscal_year"]).any():
        report["errors"].append("multiples_history.csv has duplicate ticker + fiscal_year rows")
    if history.empty:
        report["warnings"].append("multiples_history.csv is empty")
        return

    # Share of rows with an EV that are usable for EV/EBITDA.
    with_ev = history[history["enterprise_value"].notna()]
    usable = history[history["usable_for_multiples"] == True]
    share_usable = len(usable) / max(len(with_ev), 1)
    report["stats"]["multiples_history_usable_ev_ebitda"] = int(len(usable))
    report["stats"]["multiples_history_usable_ev_revenue"] = int((history["usable_for_ev_revenue"] == True).sum())
    report["stats"]["multiples_history_share_usable"] = round(share_usable, 3)
    if len(with_ev) >= config.MIN_COMPANIES_FOR_MEDIAN_CHECK and share_usable < config.MIN_SHARE_HISTORY_ROWS_USABLE:
        report["warnings"].append(
            f"multiples_history.csv: only {share_usable:.0%} of the rows with an EV are usable for EV/EBITDA "
            f"(expected at least {config.MIN_SHARE_HISTORY_ROWS_USABLE:.0%})"
        )

    # Median EV/EBITDA per fiscal year (only years with enough rows).
    strange_years = []
    for fiscal_year, group in usable.groupby("fiscal_year"):
        if len(group) < config.MIN_COMPANIES_FOR_MEDIAN_CHECK:
            continue
        median = float(group["ev_ebitda"].median())
        if not (config.MEDIAN_EV_EBITDA_MIN <= median <= config.MEDIAN_EV_EBITDA_MAX):
            strange_years.append(f"{fiscal_year}: {median:.1f}")
    if strange_years:
        report["warnings"].append(
            f"multiples_history.csv: median EV/EBITDA outside {config.MEDIAN_EV_EBITDA_MIN}-"
            f"{config.MEDIAN_EV_EBITDA_MAX} in fiscal years {strange_years}"
        )

    # EV of the latest fiscal year vs. today's EV (companies.csv).
    companies = tables["companies.csv"][["ticker", "enterprise_value"]]
    latest = with_ev.sort_values("fiscal_year").drop_duplicates(subset=["ticker"], keep="last")
    both = latest.merge(companies, on="ticker", suffixes=("_history", "_today"))
    both = both[both["enterprise_value_today"] > 0]
    if len(both) < config.MIN_COMPANIES_FOR_MEDIAN_CHECK:
        return
    ratio = both["enterprise_value_history"] / both["enterprise_value_today"]
    share_close = float(((ratio - 1).abs() <= config.HISTORY_EV_MAX_DIFFERENCE).mean())
    report["stats"]["multiples_history_share_ev_close_to_today"] = round(share_close, 3)
    if share_close < config.MIN_SHARE_HISTORY_EV_CLOSE_TO_TODAY:
        report["warnings"].append(
            f"multiples_history.csv: the latest-year EV is within {config.HISTORY_EV_MAX_DIFFERENCE:.0%} of "
            f"today's EV for only {share_close:.0%} of the companies "
            f"(expected at least {config.MIN_SHARE_HISTORY_EV_CLOSE_TO_TODAY:.0%})"
        )


def check_price_history(tables, report):
    """Most companies of every region have monthly prices (prices_monthly.csv)."""
    companies = tables["companies.csv"]
    with_prices = set(tables["prices_monthly.csv"]["ticker"])
    for region, group in companies.groupby("region"):
        share = float(group["ticker"].isin(with_prices).mean())
        report["stats"][f"share_with_price_history_{region}"] = round(share, 3)
        if len(group) >= config.MIN_COMPANIES_FOR_MEDIAN_CHECK and share < MIN_SHARE_WITH_PRICE_HISTORY:
            report["errors"].append(
                f"Only {share:.0%} of {region} companies have a monthly price history "
                f"(expected at least {MIN_SHARE_WITH_PRICE_HISTORY:.0%}); Yahoo probably throttled the download"
            )


def check_betas(tables, report):
    """Our own beta (beta.py) exists for most companies and the indices have history.

    Only warnings: a missing index or bad prices must not block an update.
    """
    companies = tables["companies.csv"]
    index_prices = tables["index_prices_monthly.csv"]
    share = float(companies["beta_regression"].notna().mean())
    report["stats"]["share_with_beta_regression"] = round(share, 3)
    report["stats"]["index_regions"] = sorted(index_prices["region"].dropna().unique().tolist())

    for region, index_ticker in config.MARKET_INDEX_BY_REGION.items():
        months = int((index_prices["region"] == region).sum())
        # We need at least BETA_MIN_MONTHS returns = BETA_MIN_MONTHS + 1 prices.
        if months <= config.BETA_MIN_MONTHS:
            report["warnings"].append(
                f"Market index {index_ticker} ({region}) has only {months} months of prices; "
                f"beta_regression is empty for {region} companies"
            )
    # A region with (almost) no betas: say it loudly. Its companies then have
    # no own beta and the region is missing in the sector betas.
    for region, group in companies.groupby("region"):
        region_share = float(group["beta_regression"].notna().mean())
        report["stats"][f"share_with_beta_regression_{region}"] = round(region_share, 3)
        if len(group) >= config.MIN_COMPANIES_FOR_MEDIAN_CHECK and region_share < MIN_REGION_SHARE_WITH_BETA:
            report["warnings"].append(
                f"BETA MISSING: only {region_share:.0%} of the {len(group)} {region} companies have "
                f"beta_regression (market index missing? see download_index_history in the log)"
            )
    # In a small test run the share can be off by chance -> only report it.
    if len(companies) >= config.MIN_COMPANIES_FOR_MEDIAN_CHECK and share < config.MIN_SHARE_WITH_BETA:
        report["warnings"].append(
            f"Only {share:.0%} of companies have beta_regression (expected at least {config.MIN_SHARE_WITH_BETA:.0%})"
        )


def check_against_current(companies, current_dir, report):
    """The new database must not be much smaller than the current one."""
    current_file = current_dir / "companies.csv"
    if not current_file.exists():
        report["warnings"].append("No current database to compare with (first run)")
        return
    old_count = len(pd.read_csv(current_file, usecols=["ticker"]))
    new_count = len(companies)
    report["stats"]["previous_company_count"] = old_count
    if new_count < config.MIN_COUNT_VS_PREVIOUS * old_count:
        report["errors"].append(
            f"New data has {new_count} companies, the current database has {old_count}. "
            f"Refusing to replace it with a much smaller database (partial download or small test run?)"
        )


def validate_staging(staging_dir, current_dir, universe_size):
    """Run all checks on the files in staging_dir.

    universe_size: how many tickers we tried to download in this run.
    Returns a dictionary with "errors", "warnings" and "stats".
    """
    report = {"errors": [], "warnings": [], "stats": {}}
    tables = check_files(staging_dir, report)
    if report["errors"]:
        return report  # without all files the other checks make no sense

    companies = tables["companies.csv"]
    report["stats"]["companies"] = len(companies)
    if companies.empty:
        report["errors"].append("companies.csv is empty")
        return report
    if companies["ticker"].duplicated().any():
        report["errors"].append("Tickers in companies.csv are not unique")

    check_success_rate(companies, tables["universe.csv"], universe_size, report)
    check_completeness(companies, report)
    check_plausibility(tables, report)
    check_macro_and_fx(tables, report)
    check_financials_history(tables, report)
    check_multiples_history(tables, report)
    check_price_history(tables, report)
    check_betas(tables, report)
    check_against_current(companies, current_dir, report)
    return report


if __name__ == "__main__":
    # Check the current staging folder by hand: python -m data_pipeline.validate
    universe_file = config.STAGING_DIR / "universe.csv"
    size = 0
    if universe_file.exists():
        size = len(pd.read_csv(universe_file))
    print(json.dumps(validate_staging(config.STAGING_DIR, config.CURRENT_DIR, size), indent=2, default=str))
