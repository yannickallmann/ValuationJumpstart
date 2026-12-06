# AI notice: Created with the assistance of Claude Code (Anthropic).
# Reviewed and adapted by the project team.
"""
load_data.py - read the live database (data/current/*.csv).

This is the only file the Streamlit app and the ML training script need to
import to get data. Example:

    from data_pipeline.load_data import load_companies
    companies = load_companies()
    nestle = companies[companies["ticker"] == "NESN.SW"]

All money values in companies.csv are in the company's reporting currency
(column financial_currency); columns ending in _usd are in US dollars.

HOW TO READ THIS FILE
    There is no story here, only one small function per file of the database:
    1. read_current_file()   reads one CSV file (all other functions use it)
    2. load_companies(), load_financials(), load_financials_history(),
       load_multiples_history(), load_splits(), load_prices(), load_macro(),
       load_fx(), load_sector_multiples(), load_universe()
                             one table each, as a pandas DataFrame
    3. load_metadata()       information about the last update (a dictionary)
    4. latest_risk_free_rate()  the newest 10-year yield as a decimal number
    5. mark_dual_listings()  one company listed on two exchanges (e.g. Amrize in
                             Zurich and New York) counts only once; used by
                             load_companies() and by process.py
"""

import json

import pandas as pd

import config


def read_current_file(file_name):
    """Read one CSV file from data/current, with a clear error if it is missing."""
    path = config.CURRENT_DIR / file_name
    if not path.exists():
        raise FileNotFoundError(
            f"{path} does not exist. There is no data yet: run "
            f"'python -m data_pipeline.update' (or press 'Update data' in the app)."
        )
    return pd.read_csv(path)


def load_companies():
    """One row per listing: prices, market cap, EV, revenue, EBITDA, ratios, flags.

    A company with two listings (a second share class or a second exchange) has
    two rows; only one of them has is_primary_listing = True (see
    mark_dual_listings below and mark_primary_listings in process.py).
    """
    companies = read_current_file("companies.csv")
    # Files made before mark_dual_listings existed do not have these marks yet.
    return mark_dual_listings(companies)


def load_financials():
    """Historic annual statements from Yahoo: one row per company and fiscal year (4-5 years)."""
    return read_current_file("financials.csv")


def load_financials_history():
    """Long annual history for ML training: one row per company and fiscal year.

    US companies: 10-15+ years from SEC EDGAR (source = "SEC", in USD).
    Other companies, and US companies the SEC could not cover: the Yahoo rows
    of financials.csv (source = "Yahoo", in the reporting currency, column
    currency). Example: growth of Apple's revenue over the years

        history = load_financials_history()
        apple = history[history["ticker"] == "AAPL"].sort_values("fiscal_year")
        apple["revenue_growth"] = apple["revenue"].pct_change()
    """
    return read_current_file("financials_history.csv")


def load_multiples_history():
    """Historic multiples: one row per company and fiscal year (training data).

    Market cap, enterprise value, EV/EBITDA and EV/Revenue at the end of each
    fiscal year of financials_history.csv. Use only the rows with
    usable_for_multiples (EV/EBITDA) or usable_for_ev_revenue (EV/Revenue).
    Example: Apple's EV/EBITDA over the years

        multiples = load_multiples_history()
        apple = multiples[multiples["ticker"] == "AAPL"][["fiscal_year", "ev_ebitda"]]
    """
    return read_current_file("multiples_history.csv")


def load_splits():
    """Stock splits: ticker, date (first day of the month), split_ratio (4.0 = 4-for-1)."""
    return read_current_file("splits.csv")


def load_prices():
    """Monthly share prices (trading currency, UK pence converted to GBP)."""
    prices = read_current_file("prices_monthly.csv")
    prices["date"] = pd.to_datetime(prices["date"])
    return prices


def load_macro():
    """Interest rates from FRED: columns date, series, value (in %), description."""
    macro = read_current_file("macro.csv")
    macro["date"] = pd.to_datetime(macro["date"])
    return macro


def load_fx():
    """FX rates: how many US dollars one unit of each currency is worth."""
    return read_current_file("fx_rates.csv")


def load_sector_multiples():
    """Median / 25% / 75% EV/EBITDA and EV/Revenue per sector, sector x region and industry."""
    return read_current_file("sector_multiples.csv")


def load_universe():
    """The list of tickers that this database was built from."""
    return read_current_file("universe.csv")


def load_metadata():
    """Information about the last update (time, counts, failed tickers, warnings)."""
    path = config.CURRENT_DIR / "metadata.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} does not exist. Run 'python -m data_pipeline.update' first.")
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def latest_risk_free_rate(series_id="DGS10"):
    """Most recent value of a FRED series as a decimal (4.2% -> 0.042)."""
    macro = load_macro()
    series = macro[macro["series"] == series_id].sort_values("date")
    if series.empty:
        raise ValueError(f"Series {series_id} not found in macro.csv")
    return series["value"].iloc[-1] / 100


# ---------------------------------------------------------------------------
# One company listed on two exchanges
# ---------------------------------------------------------------------------

# Shorter descriptions are left alone: two short texts could be the same by chance.
MIN_DESCRIPTION_LENGTH = 200


def is_in_an_index(source_index):
    """True if a listing is in at least one stock index (S&P, STOXX 600, SPI), not only
    in one of the screeners. source_index is e.g. "STOXX 600; Yahoo screener"."""
    for part in str(source_index).split(";"):
        part = part.strip()
        if part and part != "nan" and "screener" not in part.lower():
            return True
    return False


def mark_dual_listings(companies):
    """Mark the second listing of a company that is listed on two exchanges.

    Some companies are in our list twice under slightly different names, e.g.
    Amrize (AMRZ.SW "Amrize AG" in Zurich, AMRZ "Amrize Ltd" in New York) or
    Cosmo (COPN.SW in Zurich, COPN.VI in Vienna). mark_primary_listings() in
    process.py only catches the SAME name. So we also treat rows with the same
    business description, word for word, as one company, and keep one of them
    as the primary listing:
      1. a listing that is in a stock index before one that only comes from a
         screener (the screeners bring in the listings on other exchanges; for
         Amrize and Cosmo this keeps the home exchange, Zurich)
      2. then the larger market cap in US dollars
    The other rows get is_primary_listing = False and are not used for
    multiples, exactly like a second share class. Nothing is deleted: the rows
    stay in the table, but the app shows only the primary listing and the
    models and peer medians count the company once.
    """
    if "is_primary_listing" not in companies.columns or "business_summary" not in companies.columns:
        return companies
    companies = companies.copy()

    # 1. The candidates: primary listings with a long enough description.
    description = companies["business_summary"].fillna("").astype(str).str.strip()
    is_primary = companies["is_primary_listing"] == True
    long_enough = description.str.len() >= MIN_DESCRIPTION_LENGTH
    candidates = companies[is_primary & long_enough]

    # 2. Groups of rows with the same description; all but the best one are marked.
    for _, group in candidates.groupby(description[candidates.index]):
        if len(group) < 2:
            continue
        ranking = pd.DataFrame({
            "in_an_index": group["source_index"].map(is_in_an_index),
            "market_cap_usd": group["market_cap_usd"].fillna(0),
        }).sort_values(["in_an_index", "market_cap_usd"], ascending=False)
        secondary = ranking.index[1:]
        companies.loc[secondary, "is_primary_listing"] = False
        for column in ["usable_for_multiples", "usable_for_ev_revenue"]:
            if column in companies.columns:
                companies.loc[secondary, column] = False
    return companies
