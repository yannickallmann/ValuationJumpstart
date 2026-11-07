"""
update.py - runs the whole data pipeline (the "orchestrator").

run_update() does all steps in order:
    1. build the company universe            (tickers.py)
    2. download raw data into the cache      (download.py)
    3. download the long annual history of US companies from SEC EDGAR
                                             (sec_edgar.py)
    4. download interest rates and FX rates  (macro.py)
    5. build the tables in data/staging      (process.py)
    6. check the new tables                  (validate.py)
    7. ONLY if there are no errors: back up data/current to data/backups and
       replace it with the new data. If there are errors, data/current is
       not touched and data/staging is kept so you can look at the problem.

Step 3 (SEC) is "nice to have": if it fails, the update still continues.
For US companies whose SEC download failed we reuse their SEC rows from the
current database (data/current/financials_history.csv), and if there are
none, their Yahoo rows are used. Both cases are reported as warnings.

The Streamlit app calls run_update() from its "Update data" button.
From the command line (in the project folder):

    python -m data_pipeline.update                       # full update (~1.5 hours)
    python -m data_pipeline.update --limit 30            # small test sample
    python -m data_pipeline.update --regions US,Switzerland
    python -m data_pipeline.update --tickers AAPL,NESN.SW,ULVR.L
    python -m data_pipeline.update --force-refresh       # ignore the cache
"""

import argparse
import json
import logging
import shutil
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime

import pandas as pd
import yfinance as yf

import config
from data_pipeline import download, macro, process, sec_edgar, tickers, validate

logger = logging.getLogger("data_pipeline")


@dataclass
class UpdateResult:
    """What run_update() returns to the app."""
    success: bool
    message: str
    report: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Logging and progress
# ---------------------------------------------------------------------------

def start_logging(timestamp):
    """Log to the console and to data/logs/update_<timestamp>.log."""
    config.LOGS_DIR.mkdir(parents=True, exist_ok=True)
    log_file = config.LOGS_DIR / f"update_{timestamp}.log"
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setFormatter(formatter)
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)

    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)
    root_logger.addHandler(file_handler)
    root_logger.addHandler(console_handler)
    return [file_handler, console_handler], log_file


def stop_logging(handlers):
    """Remove our log handlers again (important if the app runs several updates)."""
    root_logger = logging.getLogger()
    for handler in handlers:
        root_logger.removeHandler(handler)
        handler.close()


def make_step_progress(progress, start, end):
    """Map the progress of one step (0..1) to a part of the total bar (start..end)."""
    def step_progress(message, fraction):
        progress(message, start + (end - start) * fraction)
    return step_progress


def logging_progress(message, fraction):
    """Default progress function: write progress messages to the log."""
    logger.info("[%5.1f%%] %s", fraction * 100, message)


# ---------------------------------------------------------------------------
# Step 1 helper: choose which tickers to update
# ---------------------------------------------------------------------------

def sample_across_regions(universe, limit):
    """Pick about limit tickers, spread equally over the regions (for tests)."""
    regions = sorted(universe["region"].unique())
    per_region = max(limit // len(regions), 1)
    samples = []
    for region in regions:
        region_rows = universe[universe["region"] == region]
        count = min(per_region, len(region_rows))
        samples.append(region_rows.sample(n=count, random_state=config.SAMPLE_RANDOM_SEED))
    return pd.concat(samples, ignore_index=True)


def add_explicit_tickers(selection, universe, explicit_tickers):
    """Add tickers given with --tickers (also ones that are not in the universe)."""
    rows = [selection]
    for ticker in explicit_tickers:
        if ticker in set(selection["ticker"]):
            continue
        match = universe[universe["ticker"] == ticker]
        if match.empty:
            match = pd.DataFrame([{
                "ticker": ticker, "name": None, "region": tickers.guess_region_from_ticker(ticker),
                "country": None, "source_index": "manual", "index_sector": None,
            }])
        rows.append(match)
    return pd.concat(rows, ignore_index=True)


def select_tickers(universe, limit=None, regions=None, explicit_tickers=None):
    """Apply the --regions, --limit and --tickers options to the universe."""
    selection = universe
    if regions:
        selection = selection[selection["region"].isin(regions)]
    if explicit_tickers and not limit:
        # Only the given tickers.
        return add_explicit_tickers(selection.iloc[0:0], universe, explicit_tickers)
    if limit:
        selection = sample_across_regions(selection, limit)
    if explicit_tickers:
        selection = add_explicit_tickers(selection, universe, explicit_tickers)
    return selection.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Step 3 helpers: SEC EDGAR history (must never stop the update)
# ---------------------------------------------------------------------------

def load_previous_sec_rows(wanted_tickers):
    """SEC rows of these tickers from the current database (empty table if none)."""
    path = config.CURRENT_DIR / "financials_history.csv"
    if not path.exists():
        return pd.DataFrame(columns=process.FINANCIALS_HISTORY_COLUMNS)
    previous = pd.read_csv(path)
    keep = (previous["source"] == "SEC") & previous["ticker"].isin(wanted_tickers)
    return previous.loc[keep, process.FINANCIALS_HISTORY_COLUMNS]


def download_sec_history(universe, force_refresh, progress):
    """Step 3: long annual history of the US companies from SEC EDGAR.

    Returns (sec_table, warnings, stats). Never raises an error: if the SEC
    cannot be reached, we fall back to the previous SEC rows in data/current
    (and, if there are none, process.py simply uses the Yahoo rows).
    """
    us_tickers = list(universe.loc[universe["region"] == "US", "ticker"])
    warnings = []
    if not us_tickers:
        return pd.DataFrame(columns=process.FINANCIALS_HISTORY_COLUMNS), warnings, {}

    try:
        sec_table, sec_result = sec_edgar.download_sec_financials(us_tickers, force_refresh, progress)
    except Exception as error:
        logger.exception("SEC EDGAR step failed")
        warnings.append(f"SEC EDGAR download failed ({error})")
        sec_table = pd.DataFrame(columns=process.FINANCIALS_HISTORY_COLUMNS)
        sec_result = {"failed": us_tickers}
    if sec_result.get("old_cache"):
        warnings.append(f"SEC: download failed for {len(sec_result['old_cache'])} companies, older cached SEC data used")

    # Companies whose SEC download failed: reuse their rows from the current database.
    failed = sec_result.get("failed", [])
    if failed:
        try:
            previous = load_previous_sec_rows(failed)
        except Exception as error:
            logger.warning("Could not read the previous SEC rows: %s", error)
            previous = pd.DataFrame(columns=process.FINANCIALS_HISTORY_COLUMNS)
        reused = previous["ticker"].nunique()
        warnings.append(
            f"SEC: no new data for {len(failed)} US companies; previous SEC rows reused for {reused}, "
            f"Yahoo rows used for the other {len(failed) - reused}"
        )
        if not previous.empty:
            sec_table = pd.concat([sec_table, previous], ignore_index=True)

    stats = {
        "sec_downloaded": len(sec_result.get("downloaded", [])),
        "sec_from_cache": len(sec_result.get("from_cache", [])),
        "sec_failed": len(failed),
        "sec_without_cik": len(sec_result.get("no_cik", [])),
        "sec_without_data": len(sec_result.get("no_data", [])),
    }
    return sec_table, warnings, stats


# ---------------------------------------------------------------------------
# Step 7 helpers: replace the live database
# ---------------------------------------------------------------------------

def remove_old_backups():
    """Keep only the newest config.BACKUPS_TO_KEEP backup folders."""
    if not config.BACKUPS_DIR.exists():
        return
    backups = sorted(path for path in config.BACKUPS_DIR.iterdir() if path.is_dir())
    while len(backups) > config.BACKUPS_TO_KEEP:
        oldest = backups.pop(0)
        shutil.rmtree(oldest)
        logger.info("Deleted old backup %s", oldest.name)


def publish_staging():
    """Move data/current to data/backups/<time> and data/staging to data/current."""
    backup_dir = None
    if config.CURRENT_DIR.exists():
        config.BACKUPS_DIR.mkdir(parents=True, exist_ok=True)
        backup_name = datetime.now().strftime("%Y-%m-%d_%H%M")
        backup_dir = config.BACKUPS_DIR / backup_name
        number = 2
        while backup_dir.exists():  # two updates in the same minute
            backup_dir = config.BACKUPS_DIR / f"{backup_name}_{number}"
            number += 1
        shutil.move(str(config.CURRENT_DIR), str(backup_dir))
        logger.info("Old database moved to %s", backup_dir)
    try:
        shutil.move(str(config.STAGING_DIR), str(config.CURRENT_DIR))
    except Exception:
        # Something went wrong: put the old database back.
        if backup_dir is not None and not config.CURRENT_DIR.exists():
            shutil.move(str(backup_dir), str(config.CURRENT_DIR))
        raise
    remove_old_backups()


def write_metadata(folder, universe, companies, download_result, report, start_time):
    """Write metadata.json: when and how this database was created."""
    failed = sorted(set(universe["ticker"]) - set(companies["ticker"]))
    metadata = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "duration_minutes": round((time.time() - start_time) / 60, 1),
        "yfinance_version": yf.__version__,
        "universe_size": len(universe),
        "companies": len(companies),
        "companies_per_region": companies["region"].value_counts().to_dict(),
        "downloaded_now": len(download_result["downloaded"]),
        "taken_from_cache": len(download_result["from_cache"]),
        "failed_tickers": failed,
        "warnings": report["warnings"],
        "stats": report["stats"],
    }
    with open(folder / "metadata.json", "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2, default=str)


# ---------------------------------------------------------------------------
# The main function
# ---------------------------------------------------------------------------

def run_update(limit=None, regions=None, force_refresh=False, progress=None, tickers_to_update=None):
    """Run the whole pipeline. Returns an UpdateResult(success, message, report).

    limit:             only a test sample of about this many tickers
    regions:           list like ["US", "Switzerland"]; None = all regions
    force_refresh:     download again even if the cache is fresh
    progress:          function progress(message, fraction) for a progress bar
    tickers_to_update: list of explicit Yahoo tickers (e.g. ["AAPL", "NESN.SW"])
    """
    start_time = time.time()
    timestamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    handlers, log_file = start_logging(timestamp)
    if progress is None:
        progress = logging_progress
    try:
        return run_steps(limit, regions, force_refresh, progress, tickers_to_update, start_time)
    except Exception as error:
        logger.exception("Update crashed")
        return UpdateResult(False, f"Update crashed: {error}. The current data was not changed. See {log_file}")
    finally:
        stop_logging(handlers)


def run_steps(limit, regions, force_refresh, progress, tickers_to_update, start_time):
    """The seven steps of run_update (separate function to keep run_update short)."""
    # Step 1: universe
    progress("Step 1/7: building the company list", 0.0)
    full_universe, snapshot_used = tickers.build_universe()
    universe = select_tickers(full_universe, limit, regions, tickers_to_update)
    logger.info("Universe: %d tickers selected (snapshot used for: %s)", len(universe), snapshot_used or "none")

    # Step 2: download company data and prices
    download_result = download.download_all(
        list(universe["ticker"]), force_refresh, make_step_progress(progress, 0.02, 0.70)
    )
    if download_result["stopped_early"]:
        message = (
            "Yahoo Finance is rate limiting us - run again later, progress is saved. "
            f"({len(download_result['not_attempted'])} tickers not yet downloaded.) The current data was not changed."
        )
        return UpdateResult(False, message, {"errors": [message], "warnings": [], "stats": {}})
    # Monthly prices (20 years) and stock splits of all tickers.
    raw_prices, raw_splits = download.download_price_history(
        list(universe["ticker"]), make_step_progress(progress, 0.70, 0.78)
    )
    # Monthly history of the market indices (needed for our own beta calculation).
    raw_index_prices = download.download_index_history(make_step_progress(progress, 0.78, 0.78))

    # Step 3: long annual history of US companies from SEC EDGAR
    progress("Step 3/7: downloading the long annual history of US companies from SEC EDGAR", 0.78)
    sec_table, sec_warnings, sec_stats = download_sec_history(
        universe, force_refresh, make_step_progress(progress, 0.78, 0.85)
    )

    # Step 4: macro and FX
    progress("Step 4/7: downloading interest rates and FX rates", 0.85)
    macro_table, macro_warnings = macro.download_macro()
    currencies = collect_currencies(universe)
    fx_table = macro.download_fx(currencies)

    # Step 5: process into a fresh staging folder
    progress("Step 5/7: processing the data", 0.9)
    if config.STAGING_DIR.exists():
        shutil.rmtree(config.STAGING_DIR)
    tables = process.build_tables(universe, raw_prices, fx_table, sec_table, raw_index_prices, raw_splits)
    tables["universe"] = universe
    tables["macro"] = macro_table
    tables["fx_rates"] = fx_table
    process.save_tables(tables, config.STAGING_DIR)

    # Step 6: validate
    progress("Step 6/7: checking the data quality", 0.95)
    report = validate.validate_staging(config.STAGING_DIR, config.CURRENT_DIR, len(universe))
    report["warnings"].extend(macro_warnings)
    report["warnings"].extend(sec_warnings)
    report["stats"].update(sec_stats)
    for warning in report["warnings"]:
        logger.warning("Check: %s", warning)
    if report["errors"]:
        for error in report["errors"]:
            logger.error("Check failed: %s", error)
        message = (
            "The new data did not pass the quality checks, so the current data was NOT changed. "
            "Problems: " + " | ".join(report["errors"])
        )
        return UpdateResult(False, message, report)

    # Step 7: publish
    progress("Step 7/7: replacing the database", 0.98)
    write_metadata(config.STAGING_DIR, universe, tables["companies"], download_result, report, start_time)
    publish_staging()
    message = (
        f"Update successful: {len(tables['companies'])} companies "
        f"({len(download_result['downloaded'])} downloaded, {len(download_result['from_cache'])} from cache), "
        f"{len(report['warnings'])} warnings."
    )
    progress(message, 1.0)
    return UpdateResult(True, message, report)


def collect_currencies(universe):
    """All trading and reporting currencies of the cached companies."""
    currencies = set()
    for ticker in universe["ticker"]:
        raw = download.load_cached_ticker(ticker)
        if raw is None:
            continue
        info = raw.get("info") or {}
        currencies.add(info.get("currency"))
        currencies.add(info.get("financialCurrency"))
    currencies.discard(None)
    return currencies


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

def parse_list(text):
    """'US,Europe' -> ['US', 'Europe'] (None stays None)."""
    if not text:
        return None
    return [item.strip() for item in text.split(",") if item.strip()]


def main():
    parser = argparse.ArgumentParser(description="Update the company database from Yahoo Finance, SEC EDGAR and FRED.")
    parser.add_argument("--limit", type=int, default=None, help="only a test sample of about N tickers")
    parser.add_argument("--regions", default=None, help="comma separated: US,Europe,Switzerland")
    parser.add_argument("--tickers", default=None, help="comma separated Yahoo tickers, e.g. AAPL,NESN.SW")
    parser.add_argument("--force-refresh", action="store_true", help="download again even if cached")
    args = parser.parse_args()

    result = run_update(
        limit=args.limit,
        regions=parse_list(args.regions),
        force_refresh=args.force_refresh,
        tickers_to_update=parse_list(args.tickers),
    )
    print()
    print("SUCCESS" if result.success else "FAILED")
    print(result.message)
    sys.exit(0 if result.success else 1)


if __name__ == "__main__":
    main()
