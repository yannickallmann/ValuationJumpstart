# AI notice: Created with the assistance of Claude Code (Anthropic).
# Reviewed and adapted by the project team.
"""
analysts.py - what the analysts of the banks expect: price targets and revenue estimates.

A real valuation is always checked against the "street": what do the analysts
who follow the company think? Yahoo Finance shows a summary (the consensus):

1. PRICE TARGETS: the share price the analysts expect in 12 months (lowest,
   median, mean and highest target) and how many analysts there are. They are
   already in our download cache (data/raw_cache/<ticker>.json, the "info" part
   that download.py saved), so they need no new download.
2. REVENUE ESTIMATES: the revenue growth the analysts expect for the current
   fiscal year and the next one. These are NOT in the cache, so we download
   them (one Yahoo request per company, about 20-30 minutes for all). If the
   request of a company fails or is empty (e.g. Yahoo blocks us), we keep its
   old estimates from the last file, with their own estimates_date.

Both are saved in data/analyst_consensus.csv, one row per company:
    ticker
    target_low, target_median, target_mean, target_high   in the currency of the share price
    target_price_today       the share price on the same day (Yahoo "currentPrice")
    target_analysts          number of analysts with a price target
    recommendation           e.g. "buy", "hold" (the average recommendation)
    revenue_growth_this_year, revenue_growth_next_year     e.g. 0.05 = 5%
    revenue_analysts_this_year, revenue_analysts_next_year
    targets_date             when the price targets were downloaded
    estimates_date           when the revenue estimates were downloaded

The app turns the price targets into an enterprise value (like the 52-week
range: market cap x target / price today + debt - cash + minorities) for the
football field, and compares the revenue estimates with our ML forecast in the
Growth tab.

Run it (in the project folder):

    python -m data_pipeline.analysts                  # price targets + revenue estimates
    python -m data_pipeline.analysts --targets-only   # only the price targets (seconds)

Yahoo's analyst data is not an official data feed: it can be missing for small
companies and may change without notice. Everything here is therefore optional:
without the file the app simply shows no analyst data.
"""

import argparse
import math
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import yfinance as yf

from data_pipeline import download, load_data

ANALYST_FILE = Path(__file__).resolve().parent.parent / "data" / "analyst_consensus.csv"
PAUSE_SECONDS = 0.3             # a short pause between two Yahoo requests (rate limit)
SAVE_EVERY = 100                # save the table every 100 companies (so a crash loses little)
# While the download runs, the table is saved here; the app keeps using the old
# complete file until the new one is finished.
PARTIAL_FILE = ANALYST_FILE.with_name("analyst_consensus_partial.csv")


def to_number(value):
    """A number, or NaN if the value is missing or not a number."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return math.nan
    return number


def price_targets_from_cache(ticker):
    """The price targets of one ticker from the download cache (a dict, empty if none)."""
    cached = download.load_cached_ticker(ticker)
    if cached is None:
        return {}
    info = cached.get("info") or {}
    if not to_number(info.get("targetMedianPrice")) > 0:
        return {}
    return {
        "target_low": to_number(info.get("targetLowPrice")),
        "target_median": to_number(info.get("targetMedianPrice")),
        "target_mean": to_number(info.get("targetMeanPrice")),
        "target_high": to_number(info.get("targetHighPrice")),
        "target_price_today": to_number(info.get("currentPrice")),
        "target_analysts": to_number(info.get("numberOfAnalystOpinions")),
        "recommendation": info.get("recommendationKey"),
        "targets_date": str(cached.get("fetched_at", ""))[:10],
    }


def download_revenue_estimates(ticker):
    """The analysts' revenue growth for this and next fiscal year (a dict, empty if none)."""
    try:
        table = yf.Ticker(ticker).revenue_estimate
    except Exception:
        return {}
    if table is None or table.empty or "0y" not in table.index or "growth" not in table.columns:
        return {}
    result = {"estimates_date": datetime.now().strftime("%Y-%m-%d")}
    for row, label in [("0y", "this_year"), ("+1y", "next_year")]:
        if row in table.index:
            result[f"revenue_growth_{label}"] = to_number(table.loc[row, "growth"])
            result[f"revenue_analysts_{label}"] = to_number(table.loc[row, "numberOfAnalysts"])
    return result


def build_analyst_table(with_estimates=True, progress=print):
    """The table of all companies (see the top of the file). Saves it as it goes."""
    tickers = list(load_data.load_companies()["ticker"])
    old_estimates = {}
    if ANALYST_FILE.exists():
        # Keep the old revenue estimates: used when only the targets are updated,
        # and for every company whose new download fails.
        old = pd.read_csv(ANALYST_FILE)
        estimate_columns = [c for c in old.columns if c.startswith("revenue_") or c == "estimates_date"]
        for _, row in old.iterrows():
            old_estimates[row["ticker"]] = {column: row[column] for column in estimate_columns}

    rows = []
    kept_old = 0     # companies whose old revenue estimates we keep (download failed or empty)
    for number, ticker in enumerate(tickers, start=1):
        row = {"ticker": ticker}
        row.update(price_targets_from_cache(ticker))
        old_row = old_estimates.get(ticker, {})
        if with_estimates:
            estimates = download_revenue_estimates(ticker)
            time.sleep(PAUSE_SECONDS)
            # If Yahoo blocks us or gives nothing, keep the old estimates of
            # this company (with their own estimates_date, so the app shows
            # how old they are) instead of losing them.
            if not estimates and pd.notna(old_row.get("estimates_date")):
                estimates = old_row
                kept_old += 1
            row.update(estimates)
        else:
            row.update(old_row)
        rows.append(row)
        if with_estimates and number % SAVE_EVERY == 0:
            pd.DataFrame(rows).to_csv(PARTIAL_FILE, index=False)
            progress(f"{number} of {len(tickers)} companies done")
    if with_estimates:
        progress(f"Revenue estimates: new download failed or empty for {kept_old} companies "
                 f"that had estimates before, their old estimates were kept")
    table = pd.DataFrame(rows)
    table.to_csv(ANALYST_FILE, index=False)
    if PARTIAL_FILE.exists():
        PARTIAL_FILE.unlink()
    return table


# The table, read once (and again when the file was changed by an update).
_loaded = {"table": None, "modified": None}


def analyst_data(ticker):
    """The row of one company as a dict (empty dict if there is no analyst data)."""
    if not ANALYST_FILE.exists():
        return {}
    modified = ANALYST_FILE.stat().st_mtime
    if _loaded["table"] is None or _loaded["modified"] != modified:
        _loaded["table"] = pd.read_csv(ANALYST_FILE).set_index("ticker")
        _loaded["modified"] = modified
    table = _loaded["table"]
    if ticker not in table.index:
        return {}
    return table.loc[ticker].to_dict()


def main():
    parser = argparse.ArgumentParser(description="Analyst price targets and revenue estimates")
    parser.add_argument("--targets-only", action="store_true", help="only the price targets (no download)")
    args = parser.parse_args()
    table = build_analyst_table(with_estimates=not args.targets_only)
    with_targets = table["target_median"].notna().sum() if "target_median" in table else 0
    with_estimates = 0
    if "revenue_growth_this_year" in table:
        with_estimates = table["revenue_growth_this_year"].notna().sum()
    print(f"Saved {ANALYST_FILE}: {len(table)} companies, {with_targets} with price targets, "
          f"{with_estimates} with revenue estimates.")


if __name__ == "__main__":
    main()
