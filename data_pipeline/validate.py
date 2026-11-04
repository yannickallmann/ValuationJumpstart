"""
validate.py - STEP 5 of the data pipeline: quality checks on the new data.

Before new data replaces the live database (data/current), update.py calls
validate_staging(). It checks the files in data/staging and returns a report:

    errors    - serious problems. If there is at least one error, the new data
                is NOT used and data/current stays as it was.
    warnings  - things that look a bit odd but do not block the update.

This protects the app: a failed or half-finished download from Yahoo can
never destroy a good database.
"""

import json
from datetime import datetime

import numpy as np
import pandas as pd

import config

# Every file that must exist in the new database and its required columns.
REQUIRED_COLUMNS = {
    "universe.csv": ["ticker", "name", "region", "source_index"],
    "companies.csv": [
        "ticker", "name", "region", "sector", "industry", "trading_currency", "financial_currency",
        "fx_to_usd", "price", "high_52w", "low_52w", "market_cap", "total_debt", "cash",
        "enterprise_value", "revenue_ttm", "ebitda_ttm", "ev_ebitda", "usable_for_multiples",
    ],
    "financials.csv": ["ticker", "fiscal_year_end", "currency", "revenue", "ebitda", "free_cash_flow"],
    "prices_monthly.csv": ["ticker", "date", "close", "adj_close", "currency"],
    "sector_multiples.csv": ["group_type", "sector", "region", "count", "ev_ebitda_median"],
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
        missing_columns = [column for column in columns if column not in table.columns]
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
        share = companies[column].notna().mean() if len(companies) else 0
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
    not_positive = (companies["market_cap"] <= 0).sum()
    if not_positive > 0:
        report["errors"].append(f"{not_positive} companies have market_cap <= 0")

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
    for series_id in config.FRED_SERIES:
        if series_id not in set(macro["series"]):
            report["warnings"].append(f"Macro series {series_id} is missing")

    companies = tables["companies.csv"]
    known_currencies = set(tables["fx_rates.csv"]["currency"])
    needed_currencies = set(companies["trading_currency"].dropna()) | set(companies["financial_currency"].dropna())
    missing = sorted(needed_currencies - known_currencies)
    if missing:
        report["errors"].append(f"FX rates missing for {missing}")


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
    check_against_current(companies, current_dir, report)
    return report


if __name__ == "__main__":
    # Check the current staging folder by hand: python -m data_pipeline.validate
    universe_file = config.STAGING_DIR / "universe.csv"
    size = len(pd.read_csv(universe_file)) if universe_file.exists() else 0
    print(json.dumps(validate_staging(config.STAGING_DIR, config.CURRENT_DIR, size), indent=2, default=str))
