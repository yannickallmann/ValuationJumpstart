# AI notice: Created with the assistance of Claude Code (Anthropic).
# Reviewed and adapted by the project team.
"""
download.py - STEP 2 of the data pipeline: download raw data from Yahoo Finance.

For every ticker of the universe we download:
    - "info": a dictionary with current data (price, market cap, sector,
      business description, debt, cash, EBITDA, ...)
    - the three annual financial statements (4-5 years):
      income statement, balance sheet, cash flow statement
and save it unchanged as data/raw_cache/<ticker>.json.

Why a cache? Yahoo Finance limits how many requests we may send ("rate
limit"). If we are blocked in the middle of the ~3,500 companies, the next run
skips all tickers that are already in the cache (younger than
config.CACHE_MAX_AGE_DAYS) and continues where it stopped.

We also download the monthly share price history of all tickers (20 years)
in a few big "batch" requests (download_price_history), together with the
stock splits of each ticker (needed to make old share counts comparable with
today's prices, see history_multiples.py), and the monthly history of the
market indices (S&P 500, SPI, STOXX Europe 600) that we need for our own beta
calculation (download_index_history).

Nothing is cleaned or computed here; that happens in process.py.

HOW TO READ THIS FILE
    update.py calls three functions, in this order:
    1. download_all()            every ticker: skip it if the cache file is fresh
                                 (is_cache_fresh()), else download it with
                                 fetch_ticker_with_retry() -> fetch_ticker()
                                 and save it with save_cache()
    2. download_price_history()  monthly prices and splits of all tickers, 100
                                 tickers per request: download_price_chunk()
                                 -> batch_to_long_table()
    3. download_index_history()  monthly prices of the three market indices
                                 (old_index_prices() from data/current if
                                 Yahoo gives none for an index)
    process.py later reads the cache files with load_cached_ticker().
    make_json_safe() and statement_to_dict() only convert Yahoo's answer into
    something that can be saved as a JSON file.
"""

import json
import logging
import math
import random
import time
from datetime import datetime

import numpy as np
import pandas as pd
import yfinance as yf
from yfinance.exceptions import YFRateLimitError

import config

logger = logging.getLogger(__name__)

# Raw price history (before cleaning) is saved here.
RAW_PRICES_FILE = config.RAW_CACHE_DIR / "prices_monthly_raw.csv"

# Raw monthly prices of the market indices are saved here.
RAW_INDEX_PRICES_FILE = config.RAW_CACHE_DIR / "index_prices_monthly_raw.csv"

# Raw stock splits (found in the same batch download as the prices).
RAW_SPLITS_FILE = config.RAW_CACHE_DIR / "splits_raw.csv"


def print_progress(message, fraction):
    """Default progress function: print to the console.

    The Streamlit app can pass its own function to show a progress bar.
    fraction is a number between 0 and 1.
    """
    print(f"[{fraction * 100:5.1f}%] {message}")


# ---------------------------------------------------------------------------
# Cache files
# ---------------------------------------------------------------------------

def cache_file_path(ticker):
    """Path of the cache file of one ticker."""
    return config.RAW_CACHE_DIR / f"{ticker}.json"


def is_cache_fresh(ticker):
    """True if the ticker has a cache file younger than CACHE_MAX_AGE_DAYS."""
    path = cache_file_path(ticker)
    if not path.exists():
        return False
    age_in_days = (time.time() - path.stat().st_mtime) / (24 * 3600)
    return age_in_days < config.CACHE_MAX_AGE_DAYS


def load_cached_ticker(ticker):
    """Read the cache file of one ticker (None if there is none)."""
    path = cache_file_path(ticker)
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def make_json_safe(value):
    """Convert a value so that json.dump can write it.

    NaN and infinity become None (JSON has no NaN), numpy numbers become
    normal Python numbers, dates become text.
    """
    if isinstance(value, dict):
        safe_dict = {}
        for key, item in value.items():
            safe_dict[str(key)] = make_json_safe(item)
        return safe_dict
    if isinstance(value, (list, tuple)):
        safe_list = []
        for item in value:
            safe_list.append(make_json_safe(item))
        return safe_list
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (float, np.floating)):
        if math.isnan(value) or math.isinf(value):
            return None
        return float(value)
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()
    if value is None or isinstance(value, (str, int, bool)):
        return value
    return str(value)


def statement_to_dict(statement):
    """Turn a yfinance statement table into a dictionary.

    yfinance gives a table with one row per item (e.g. "Total Revenue") and one
    column per fiscal year end date. We store it as
        {"2025-09-30": {"Total Revenue": 416161000000.0, ...}, ...}
    """
    result = {}
    if statement is None or statement.empty:
        return result
    for column in statement.columns:
        date_text = pd.Timestamp(column).strftime("%Y-%m-%d")
        values = {}
        for label, value in statement[column].items():
            values[str(label)] = value
        result[date_text] = make_json_safe(values)
    return result


def save_cache(ticker, data):
    """Write the raw data of one ticker to its cache file."""
    config.RAW_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    with open(cache_file_path(ticker), "w", encoding="utf-8") as file:
        json.dump(make_json_safe(data), file)


# ---------------------------------------------------------------------------
# Downloading one ticker
# ---------------------------------------------------------------------------

def has_useful_info(info):
    """A ticker counts as successful if Yahoo gave us a price or a market cap."""
    if not info:
        return False
    price = info.get("currentPrice") or info.get("regularMarketPrice") or info.get("previousClose")
    return price is not None or info.get("marketCap") is not None


def fetch_ticker(ticker):
    """Download info + the three annual statements of one ticker (one try)."""
    yahoo_ticker = yf.Ticker(ticker)
    info = yahoo_ticker.info
    if not has_useful_info(info):
        return None
    return {
        "ticker": ticker,
        "fetched_at": datetime.now().isoformat(timespec="seconds"),
        "info": info,
        "income_stmt": statement_to_dict(yahoo_ticker.income_stmt),
        "balance_sheet": statement_to_dict(yahoo_ticker.balance_sheet),
        "cashflow": statement_to_dict(yahoo_ticker.cashflow),
    }


def is_rate_limit_error(error):
    """True if an error means Yahoo is blocking us because of too many requests."""
    if isinstance(error, YFRateLimitError):
        return True
    text = str(error)
    return "429" in text or "Too Many Requests" in text or "Rate limited" in text


def fetch_ticker_with_retry(ticker):
    """Download one ticker, waiting and retrying if Yahoo blocks us.

    Returns (data, status). data is the data dictionary or None.
    status is "ok", "no_data" (e.g. delisted ticker), "error" or
    "rate_limited" (Yahoo still blocks us after all waiting times).
    """
    rate_limit_tries = 0
    empty_tries = 0
    while True:
        try:
            data = fetch_ticker(ticker)
            if data is not None:
                return data, "ok"
            # Empty answer: most likely a delisted ticker -> retry only shortly.
            if empty_tries >= config.EMPTY_RESULT_RETRIES:
                return None, "no_data"
            empty_tries += 1
            time.sleep(config.EMPTY_RESULT_RETRY_SECONDS)
        except Exception as error:
            if not is_rate_limit_error(error):
                logger.warning("%s: error %s", ticker, error)
                return None, "error"
            if rate_limit_tries >= len(config.RATE_LIMIT_BACKOFF_SECONDS):
                logger.warning("%s: still rate limited after %d retries", ticker, rate_limit_tries)
                return None, "rate_limited"
            wait = config.RATE_LIMIT_BACKOFF_SECONDS[rate_limit_tries]
            logger.warning("%s: rate limited by Yahoo, waiting %d s", ticker, wait)
            time.sleep(wait)
            rate_limit_tries += 1


# ---------------------------------------------------------------------------
# Downloading all tickers
# ---------------------------------------------------------------------------

def download_all(tickers, force_refresh=False, progress=None):
    """Download all tickers into the cache.

    Returns a dictionary with:
        downloaded      tickers downloaded now
        from_cache      tickers skipped because the cache was fresh
        failed          tickers where Yahoo gave no data
        not_attempted   tickers we did not try because we stopped early
        stopped_early   True if we stopped because Yahoo blocks us
    """
    if progress is None:
        progress = print_progress
    result = {"downloaded": [], "from_cache": [], "failed": [], "not_attempted": [], "stopped_early": False}
    consecutive_failures = 0
    downloads_since_pause = 0
    total = len(tickers)

    for position, ticker in enumerate(tickers):
        fraction = position / max(total, 1)

        if not force_refresh and is_cache_fresh(ticker):
            result["from_cache"].append(ticker)
            continue

        # Take a longer break now and then, so that Yahoo does not block us.
        if downloads_since_pause >= config.LONG_PAUSE_EVERY_N_TICKERS:
            progress(f"Pausing {config.LONG_PAUSE_SECONDS} s to avoid the Yahoo rate limit", fraction)
            time.sleep(config.LONG_PAUSE_SECONDS)
            downloads_since_pause = 0

        progress(f"Downloading {ticker} ({position + 1}/{total})", fraction)
        data, status = fetch_ticker_with_retry(ticker)
        downloads_since_pause += 1

        if data is None:
            result["failed"].append(ticker)
            consecutive_failures += 1
            logger.warning("%s: no data (%s)", ticker, status)
        else:
            save_cache(ticker, data)
            result["downloaded"].append(ticker)
            consecutive_failures = 0

        # Stop if Yahoo still blocks us after all waiting times, or if many
        # tickers in a row failed (Yahoo sometimes blocks without an error).
        if status == "rate_limited" or consecutive_failures >= config.MAX_CONSECUTIVE_FAILURES:
            result["stopped_early"] = True
            result["not_attempted"] = list(tickers[position + 1:])
            logger.error("Yahoo is blocking us (rate limited) - run again later, progress is saved")
            break

        time.sleep(random.uniform(config.DELAY_BETWEEN_TICKERS_MIN, config.DELAY_BETWEEN_TICKERS_MAX))

    progress(
        f"Download done: {len(result['downloaded'])} new, {len(result['from_cache'])} from cache, "
        f"{len(result['failed'])} failed",
        1.0,
    )
    return result


# ---------------------------------------------------------------------------
# Monthly price history (batch download)
# ---------------------------------------------------------------------------

PRICE_COLUMNS = ["ticker", "date", "close", "adj_close", "split_ratio"]

# Second and third try for tickers that got no monthly prices (see
# download_price_history): how often, how long to pause first, chunk size.
PRICE_RETRY_ROUNDS = 2
PRICE_RETRY_PAUSE_SECONDS = 60
PRICE_RETRY_CHUNK_SIZE = 20


def batch_to_long_table(batch, chunk):
    """Turn the wide yf.download result into a long table.

    Columns: ticker, date, close, adj_close, split_ratio.
    split_ratio is the stock split of that month (e.g. 4.0 for a 4-for-1
    split, 0.1 for a 1-for-10 "reverse split") and 0 in months without split.
    """
    rows = []
    for ticker in chunk:
        if isinstance(batch.columns, pd.MultiIndex):
            if ticker not in batch.columns.get_level_values(0):
                continue
            ticker_data = batch[ticker]
        else:
            ticker_data = batch  # only happens if the chunk has one ticker
        if "Close" not in ticker_data.columns:
            continue
        adj_close = np.nan
        if "Adj Close" in ticker_data.columns:
            adj_close = ticker_data["Adj Close"].values
        split_ratio = 0.0
        if "Stock Splits" in ticker_data.columns:
            split_ratio = ticker_data["Stock Splits"].fillna(0).values
        table = pd.DataFrame({
            "ticker": ticker,
            "date": pd.to_datetime(ticker_data.index).strftime("%Y-%m-%d"),
            "close": ticker_data["Close"].values,
            "adj_close": adj_close,
            "split_ratio": split_ratio,
        })
        # Keep months with a price, and months with a split (even without a price).
        rows.append(table[table["close"].notna() | (table["split_ratio"] > 0)])
    if not rows:
        return pd.DataFrame(columns=PRICE_COLUMNS)
    return pd.concat(rows, ignore_index=True)


def download_price_chunk(chunk, threads=True, wait_and_retry=True):
    """Download the monthly prices of up to ~100 tickers in one request (with retries).

    threads=True asks Yahoo for the tickers in parallel (fast). threads=False
    asks one after the other (slower, but more reliable, used for the retry).
    wait_and_retry=False asks only once: an empty answer is then normal (a
    delisted ticker), not a sign of the rate limit, so waiting would only cost time.

    actions=True also gives the columns "Dividends" and "Stock Splits".
    auto_adjust=False: "Close" is the real closing price, only adjusted for
    stock splits (checked on AAPL, NVDA, GOOGL in Nov 2026: Apple's close in
    April 2014 is 21 USD, not 600 USD), "Adj Close" is adjusted for splits AND
    dividends.
    """
    waits = [0] + config.RATE_LIMIT_BACKOFF_SECONDS if wait_and_retry else [0]
    for attempt, wait in enumerate(waits):
        if wait > 0:
            logger.warning("Price download: waiting %d s before retry %d", wait, attempt)
            time.sleep(wait)
        try:
            batch = yf.download(
                chunk,
                period=config.PRICE_HISTORY_PERIOD,
                interval=config.PRICE_HISTORY_INTERVAL,
                auto_adjust=False,
                group_by="ticker",
                progress=False,
                threads=threads,
                actions=True,
            )
            long_table = batch_to_long_table(batch, chunk)
            if not long_table.empty:
                return long_table
        except Exception as error:
            logger.warning("Price download error: %s", error)
    return pd.DataFrame(columns=PRICE_COLUMNS)


def download_price_history(tickers, progress=None):
    """Download monthly prices and stock splits of all tickers (raw cache).

    Prices are in the trading currency exactly as Yahoo gives them
    (UK prices in pence); process.py converts pence to pounds.
    Returns (prices, splits):
        prices  ticker, date, close, adj_close (one row per month)
        splits  ticker, date, split_ratio (one row per split; date = first
                day of the month of the split, because the data is monthly)
    """
    if progress is None:
        progress = print_progress
    chunk_size = config.PRICE_DOWNLOAD_CHUNK_SIZE
    all_tables = []
    for start in range(0, len(tickers), chunk_size):
        chunk = list(tickers[start:start + chunk_size])
        progress(f"Downloading monthly prices for tickers {start + 1}-{start + len(chunk)}", start / max(len(tickers), 1))
        all_tables.append(download_price_chunk(chunk))
        time.sleep(random.uniform(config.DELAY_BETWEEN_TICKERS_MIN, config.DELAY_BETWEEN_TICKERS_MAX))

    # The parallel request does not raise an error when Yahoo refuses some
    # tickers: it answers "possibly delisted" (in Nov 2026 about 15% of every
    # chunk, e.g. TSLA and UPS). So we ask again for every ticker without
    # prices, after a pause, one ticker after the other (threads=False), which
    # worked for all of them in a test. Really delisted tickers stay empty.
    for retry in range(1, PRICE_RETRY_ROUNDS + 1):
        with_prices = set()
        for table in all_tables:
            with_prices.update(table.loc[table["close"].notna(), "ticker"])
        missing = [ticker for ticker in tickers if ticker not in with_prices]
        if not missing:
            break
        logger.warning("Monthly prices missing for %d tickers, retry %d after %d s",
                       len(missing), retry, PRICE_RETRY_PAUSE_SECONDS)
        time.sleep(PRICE_RETRY_PAUSE_SECONDS)
        for start in range(0, len(missing), PRICE_RETRY_CHUNK_SIZE):
            all_tables.append(download_price_chunk(missing[start:start + PRICE_RETRY_CHUNK_SIZE], threads=False,
                                                   wait_and_retry=False))
            time.sleep(random.uniform(config.DELAY_BETWEEN_TICKERS_MIN, config.DELAY_BETWEEN_TICKERS_MAX))

    if all_tables:
        long_table = pd.concat(all_tables, ignore_index=True)
    else:
        long_table = pd.DataFrame(columns=PRICE_COLUMNS)
    # Split the long table into the prices and the (few) stock splits.
    splits = long_table.loc[long_table["split_ratio"] > 0, ["ticker", "date", "split_ratio"]].reset_index(drop=True)
    prices = long_table.dropna(subset=["close"])[["ticker", "date", "close", "adj_close"]].reset_index(drop=True)

    config.RAW_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    prices.to_csv(RAW_PRICES_FILE, index=False)
    splits.to_csv(RAW_SPLITS_FILE, index=False)
    progress(
        f"Monthly prices downloaded for {prices['ticker'].nunique()} tickers "
        f"({len(splits)} stock splits found)",
        1.0,
    )
    return prices, splits


def old_index_prices(region, index_ticker):
    """The monthly prices of one index from the current database (empty table if none).

    Used by download_index_history() when Yahoo gives no prices for an index,
    like the SEC fallback in update.py: older index prices are much better than
    no beta at all for every company of the region.
    """
    old_file = config.CURRENT_DIR / "index_prices_monthly.csv"
    if not old_file.exists():
        return pd.DataFrame()
    try:
        old = pd.read_csv(old_file)
    except Exception as error:
        logger.warning("Could not read the old index prices %s: %s", old_file, error)
        return pd.DataFrame()
    keep = (old["region"] == region) & (old["index_ticker"] == index_ticker) & old["close"].notna()
    return old[keep]


def download_index_history(progress=None):
    """Download the monthly history of the market indices (one request).

    The indices are listed in config.MARKET_INDEX_BY_REGION (one per region).
    Returns a table with the columns region, index_ticker, date, close,
    adj_close. If Yahoo gives nothing for an index (on 23 Nov 2026 this
    happened to the S&P 500), we reuse that index's prices from
    data/current/index_prices_monthly.csv, with a warning in the log. Only if
    there are no old prices either, the index is missing: the beta column of
    its region is then empty, but the update does not fail
    (validate.check_betas warns loudly).
    """
    if progress is None:
        progress = print_progress
    columns = ["region", "index_ticker", "date", "close", "adj_close"]
    index_tickers = list(config.MARKET_INDEX_BY_REGION.values())
    progress("Downloading monthly prices of the market indices", 0.0)
    long_table = download_price_chunk(index_tickers, threads=False)   # only 3 tickers: no parallel request needed

    tables = []
    for region, index_ticker in config.MARKET_INDEX_BY_REGION.items():
        table = long_table[(long_table["ticker"] == index_ticker) & long_table["close"].notna()]
        table = table.rename(columns={"ticker": "index_ticker"})
        if not table.empty:
            table.insert(0, "region", region)
            tables.append(table)
            continue
        # No new prices (e.g. Yahoo blocked the request): take the old ones.
        old_table = old_index_prices(region, index_ticker)
        if old_table.empty:
            logger.warning("No price history for the %s index %s and no old prices to reuse: "
                           "beta_regression will be empty for all %s companies", region, index_ticker, region)
            continue
        logger.warning("No new price history for the %s index %s: reusing %d old months "
                       "(up to %s) from data/current/index_prices_monthly.csv",
                       region, index_ticker, len(old_table), old_table["date"].max())
        tables.append(old_table)
    if tables:
        index_prices = pd.concat(tables, ignore_index=True)[columns]
    else:
        index_prices = pd.DataFrame(columns=columns)

    config.RAW_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    index_prices.to_csv(RAW_INDEX_PRICES_FILE, index=False)
    progress(f"Index prices downloaded for {index_prices['region'].nunique()} regions", 1.0)
    return index_prices
