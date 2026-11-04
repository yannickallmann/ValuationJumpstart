"""
load_data.py - read the live database (data/current/*.csv).

This is the only file the Streamlit app and the ML training script need to
import to get data. Example:

    from data_pipeline.load_data import load_companies
    companies = load_companies()
    nestle = companies[companies["ticker"] == "NESN.SW"]

All money values in companies.csv are in the company's reporting currency
(column financial_currency); columns ending in _usd are in US dollars.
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
    """Historic annual statements: one row per company and fiscal year."""
    return read_current_file("financials.csv")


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
    """Median / 25% / 75% EV/EBITDA per sector, sector x region and industry."""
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
