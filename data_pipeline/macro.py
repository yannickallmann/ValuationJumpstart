# AI notice: Created with the assistance of Claude Code (Anthropic).
# Reviewed and adapted by the project team.
"""
macro.py - STEP 4 of the data pipeline: interest rates and currency rates.

1. Interest rates from FRED (the free database of the Federal Reserve Bank of
   St. Louis). We download 10-year government bond yields. In a DCF valuation
   this yield is used as the "risk-free rate" (what an investor earns without
   taking company risk).

2. FX (foreign exchange) rates from Yahoo Finance. Our companies report in
   many currencies (USD, EUR, CHF, GBP, SEK, ...). To compare them we need to
   know how many US dollars one unit of each currency is worth.

Both functions return tables; update.py saves them into the staging folder.

HOW TO READ THIS FILE
    update.py calls two functions:
    1. download_macro()  every interest rate series: download_fred_series();
                         if FRED fails, the old values from the current
                         database are reused (load_previous_series())
    2. download_fx()     one Yahoo request for all currencies we need
    main_currency() is a small helper (GBp -> GBP) that process.py also uses.
"""

import io
import logging
import time
from datetime import date

import pandas as pd
import requests
import yfinance as yf

import config

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Interest rates (FRED)
# ---------------------------------------------------------------------------

# 10-year yields of the other European currencies (the screener added many
# Swedish, Danish, Norwegian and Polish companies). Downloaded together with
# config.FRED_SERIES. Without them, a Polish company would be discounted with
# the German rate (about 3% instead of about 6%).
MORE_BOND_YIELDS = {
    "IRLTLT01SEM156N": "Sweden 10-year government bond yield (monthly, %)",
    "IRLTLT01DKM156N": "Denmark 10-year government bond yield (monthly, %)",
    "IRLTLT01NOM156N": "Norway 10-year government bond yield (monthly, %)",
    "IRLTLT01PLM156N": "Poland 10-year government bond yield (monthly, %)",
}


def download_fred_series(series_id):
    """Download one FRED series as a table with columns date, series, value.

    FRED sometimes hangs, so we use a timeout and try several times.
    """
    url = config.FRED_CSV_URL.format(series=series_id)
    last_error = None
    for attempt in range(config.FRED_RETRIES):
        try:
            response = requests.get(url, headers=config.FRED_HEADERS, timeout=config.FRED_TIMEOUT_SECONDS)
            response.raise_for_status()
            # Missing values are written as "." in FRED files.
            table = pd.read_csv(io.StringIO(response.text), na_values=["."])
            table.columns = ["date", "value"]
            table["series"] = series_id
            table = table.dropna(subset=["value"])
            table = table[table["date"] >= config.MACRO_START_DATE]
            return table[["date", "series", "value"]]
        except Exception as error:
            last_error = error
            logger.warning("FRED %s: attempt %d failed (%s)", series_id, attempt + 1, error)
            time.sleep(5)
    raise RuntimeError(f"FRED series {series_id} could not be downloaded: {last_error}")


def load_previous_series(series_id):
    """Rows of one series from the current database (used if FRED fails)."""
    previous_file = config.CURRENT_DIR / "macro.csv"
    if not previous_file.exists():
        return None
    previous = pd.read_csv(previous_file)
    rows = previous[previous["series"] == series_id]
    if rows.empty:
        return None
    return rows[["date", "series", "value"]]


def download_macro():
    """Download all FRED series from config.FRED_SERIES and MORE_BOND_YIELDS.

    Returns (macro table, list of warning texts). If a series fails we reuse
    the old values from data/current so that one hanging website does not
    stop the whole update. Validation later checks that the data is recent.
    """
    tables = []
    warnings = []
    all_series = {**config.FRED_SERIES, **MORE_BOND_YIELDS}
    for series_id, description in all_series.items():
        try:
            table = download_fred_series(series_id)
        except Exception as error:
            table = load_previous_series(series_id)
            if table is None:
                warnings.append(f"FRED {series_id} failed and no old data available: {error}")
                continue
            warnings.append(f"FRED {series_id} failed, reusing values from the current database")
        table = table.copy()
        table["description"] = description
        tables.append(table)

    if not tables:
        return pd.DataFrame(columns=["date", "series", "value", "description"]), warnings
    macro = pd.concat(tables, ignore_index=True)
    return macro, warnings


# ---------------------------------------------------------------------------
# FX rates (Yahoo Finance)
# ---------------------------------------------------------------------------

def main_currency(currency):
    """Return the main currency of a small unit (GBp -> GBP), else the currency itself."""
    if currency in config.MINOR_CURRENCY_UNITS:
        return config.MINOR_CURRENCY_UNITS[currency][0]
    return currency


def download_fx(currencies):
    """Download "US dollars per 1 unit" for a list of currency codes.

    Yahoo has FX tickers like "EURUSD=X" (= how many USD for 1 EUR).
    Small units are derived from the main currency (1 GBp = GBP / 100).
    Returns a table with columns currency, usd_per_unit, date.
    """
    # Step 1: tidy the list (each currency once, no empty values) and find the
    # main currencies we have to ask Yahoo for (USD needs no rate).
    clean_set = set()
    for currency in currencies:
        if isinstance(currency, str) and currency:
            clean_set.add(currency)
    clean_currencies = sorted(clean_set)
    main_set = set()
    for currency in clean_currencies:
        if main_currency(currency) != "USD":
            main_set.add(main_currency(currency))
    main_currencies = sorted(main_set)
    rates = {"USD": 1.0}
    rate_dates = {"USD": date.today().isoformat()}

    # Step 2: download the last days of all FX rates in one request (3 tries).
    # threads=False: Yahoo asked in parallel sometimes leaves out single
    # tickers without an error, so we also try again if any rate is missing.
    if main_currencies:
        fx_tickers = []
        for currency in main_currencies:
            fx_tickers.append(f"{currency}USD=X")
        closes = pd.DataFrame()
        for attempt in range(3):
            try:
                closes = yf.download(fx_tickers, period="5d", progress=False, auto_adjust=False,
                                     threads=False)["Close"]
                if isinstance(closes, pd.Series):  # only one currency
                    closes = closes.to_frame(fx_tickers[0])
                all_there = all(t in closes.columns and closes[t].notna().any() for t in fx_tickers)
                if all_there:
                    break
            except Exception as error:
                logger.warning("FX download attempt %d failed: %s", attempt + 1, error)
            time.sleep(10)

        for currency, fx_ticker in zip(main_currencies, fx_tickers):
            if fx_ticker not in closes.columns:
                continue
            series = closes[fx_ticker].dropna()
            if series.empty:
                continue
            rates[currency] = float(series.iloc[-1])  # the most recent day
            rate_dates[currency] = pd.Timestamp(series.index[-1]).strftime("%Y-%m-%d")

    # Step 3: add the small units (e.g. GBp) if their main currency is known.
    for currency in clean_currencies:
        if currency in config.MINOR_CURRENCY_UNITS:
            main, units = config.MINOR_CURRENCY_UNITS[currency]
            if main in rates:
                rates[currency] = rates[main] / units
                rate_dates[currency] = rate_dates[main]

    rows = []
    for currency in sorted(rates):
        rows.append({"currency": currency, "usd_per_unit": rates[currency], "date": rate_dates[currency]})
    return pd.DataFrame(rows)
