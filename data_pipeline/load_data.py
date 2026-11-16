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
    """One row per company: prices, market cap, EV, revenue, EBITDA, ratios, flags."""
    return read_current_file("companies.csv")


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
