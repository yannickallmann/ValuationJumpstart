# AI notice: Created with the assistance of Claude Code (Anthropic).
# Reviewed and adapted by the project team.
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
    8. extras outside the database: economic growth (gdp.py, data/gdp_growth.csv)
       and the analyst consensus (analysts.py, data/analyst_consensus.csv).
       If they fail, the update is still a success (a warning in the log).

Step 3 (SEC) is "nice to have": if it fails, the update still continues.
For US companies whose SEC download failed we reuse their SEC rows from the
current database (data/current/financials_history.csv), and if there are
none, their Yahoo rows are used. Both cases are reported as warnings.

The Streamlit app calls run_update() from its "Update data" button.
From the command line (in the project folder):

    python -m data_pipeline.update                       # partial update: about 1 h (up to 1.5 h)
    python -m data_pipeline.update --limit 30            # small test sample
    python -m data_pipeline.update --regions US,Switzerland
    python -m data_pipeline.update --tickers AAPL,NESN.SW,ULVR.L
    python -m data_pipeline.update --force-refresh       # full update, ignores the cache: 4 to 6 h

HOW TO READ THIS FILE
    The story is in run_steps(): read that function first, it is the eight
    steps above from top to bottom. The other functions are:
    - main()                 reads the command line options, calls run_update()
    - run_update()           starts the log file, calls run_steps() and makes
                             sure that a crash never damages the database
    - select_tickers()       step 1: apply --regions, --limit and --tickers
      (with add_explicit_tickers())
    - drop_foreign_listings() step 2: after the download, remove foreign
                             companies and repeats from the Yahoo screeners
    - download_sec_history() step 3: the SEC download with all its fallbacks
    - collect_currencies()   step 4: which FX rates do we need?
    - write_metadata()       step 7: metadata.json
    - publish_staging()      step 7: backup + replace data/current
    - start_logging(), logging_progress(), step_progress(), parse_list()
                             small helpers for the log, the progress bar and
                             the command line
"""

import argparse
import collections
import json
import logging
import shutil
import sys
import time
from datetime import datetime

import pandas as pd
import yfinance as yf

import config
from data_pipeline import analysts, download, gdp, macro, process, sec_edgar, tickers, validate

logger = logging.getLogger("data_pipeline")

# What run_update() returns to the app: three values with names.
#   result.success  True or False
#   result.message  one sentence for the user
#   result.report   the validation report: {"errors": [...], "warnings": [...], "stats": {...}}
UpdateResult = collections.namedtuple("UpdateResult", ["success", "message", "report"])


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


def logging_progress(message, fraction):
    """Default progress function: write progress messages to the log."""
    logger.info("[%5.1f%%] %s", fraction * 100, message)


# The progress bar of the whole update goes from 0 to 1. The long download
# steps (download.py, sec_edgar.py) only know their OWN progress from 0 to 1.
# So before such a step, run_steps() notes here which part of the whole bar
# belongs to the step (e.g. 0.02 to 0.70), and gives step_progress() to it.
progress_range = {"report": logging_progress, "start": 0.0, "end": 1.0}


def step_progress(message, fraction):
    """Turn the progress of one step (0..1) into a position on the whole bar."""
    start = progress_range["start"]
    end = progress_range["end"]
    progress_range["report"](message, start + (end - start) * fraction)


# ---------------------------------------------------------------------------
# Step 1 helpers: choose which tickers to update
# ---------------------------------------------------------------------------

def add_explicit_tickers(selection, universe, explicit_tickers):
    """Add tickers given with --tickers (also ones that are not in the universe)."""
    rows = [selection]
    for ticker in explicit_tickers:
        if ticker in set(selection["ticker"]):
            continue
        match = universe[universe["ticker"] == ticker]
        if match.empty:
            # Not in our indices: make a row with the little we know.
            match = pd.DataFrame([{
                "ticker": ticker, "name": None, "region": tickers.guess_region_from_ticker(ticker),
                "country": None, "source_index": "manual", "index_sector": None,
            }])
        rows.append(match)
    return pd.concat(rows, ignore_index=True)


def drop_foreign_listings(universe):
    """Remove screener shares we do not want (needs the downloaded company data).

    The Yahoo screener lists everything traded on an exchange, also foreign
    companies (e.g. Apple on the German Xetra, TSMC in New York). A share that
    comes ONLY from a screener is removed if
      1. Yahoo's home country of the company does not fit its region
         (Europe: a European country, US: the United States), or
      2. the same company is already in our list through an index, e.g.
         Fresenius on the Vienna exchange while FRE.DE is in the STOXX 600.
    Shares that are also in an index (e.g. "STOXX 600; Yahoo screener") always stay.
    """
    allowed_home_countries = {
        tickers.SCREENER_NAME: tickers.EUROPEAN_HOME_COUNTRIES,
        tickers.US_SCREENER_NAME: tickers.US_HOME_COUNTRIES,
    }

    # Yahoo's company names and home countries of all downloaded shares.
    yahoo_names = []
    for ticker in universe["ticker"]:
        raw = download.load_cached_ticker(ticker)
        info = {}
        if raw is not None and raw.get("info"):
            info = raw["info"]
        # Some shares have no long name (e.g. Amrize in New York): then the short name.
        yahoo_names.append((info.get("longName") or info.get("shortName"), info.get("country")))
    index_names = set()
    for (name, _), source in zip(yahoo_names, universe["source_index"]):
        if source not in allowed_home_countries and name:
            index_names.add(name)

    keep = []
    for (name, home_country), source in zip(yahoo_names, universe["source_index"]):
        if source not in allowed_home_countries or (name is None and home_country is None):
            keep.append(True)  # index member, or download failed (counted as failed later)
        else:
            keep.append(home_country in allowed_home_countries[source] and name not in index_names)
    result = universe[keep].reset_index(drop=True)
    logger.info("%d foreign shares from the screeners removed", len(universe) - len(result))
    return result


def select_tickers(universe, limit=None, regions=None, explicit_tickers=None):
    """Apply the --regions, --limit and --tickers options to the universe."""
    selection = universe

    # --regions: only companies of these regions.
    if regions:
        selection = selection[selection["region"].isin(regions)]

    # --tickers without --limit: only the given tickers
    # (selection.iloc[0:0] is the table without any row).
    if explicit_tickers and not limit:
        return add_explicit_tickers(selection.iloc[0:0], universe, explicit_tickers)

    # --limit: a test sample of about limit tickers, spread equally over the
    # regions. The fixed random seed picks the same sample every time, so a
    # second test run finds its tickers in the cache.
    if limit:
        region_names = sorted(selection["region"].unique())
        per_region = max(limit // len(region_names), 1)
        samples = []
        for region in region_names:
            region_rows = selection[selection["region"] == region]
            count = min(per_region, len(region_rows))
            samples.append(region_rows.sample(n=count, random_state=config.SAMPLE_RANDOM_SEED))
        selection = pd.concat(samples, ignore_index=True)

    # --tickers together with --limit: the sample plus the given tickers.
    if explicit_tickers:
        selection = add_explicit_tickers(selection, universe, explicit_tickers)
    return selection.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Step 3 helper: SEC EDGAR history (must never stop the update)
# ---------------------------------------------------------------------------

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

    # Download (or take from the SEC cache). If the whole step crashes, we
    # continue as if every download had failed.
    try:
        sec_table, sec_result = sec_edgar.download_sec_financials(us_tickers, force_refresh, progress)
    except Exception as error:
        logger.exception("SEC EDGAR step failed")
        warnings.append(f"SEC EDGAR download failed ({error})")
        sec_table = pd.DataFrame(columns=process.FINANCIALS_HISTORY_COLUMNS)
        sec_result = {
            "downloaded": [], "from_cache": [], "old_cache": [], "no_cik": [], "no_data": [],
            "failed": us_tickers,
        }
    if sec_result["old_cache"]:
        warnings.append(f"SEC: download failed for {len(sec_result['old_cache'])} companies, older cached SEC data used")

    # Companies whose SEC download failed: reuse their rows from the current database.
    failed = sec_result["failed"]
    if failed:
        previous = pd.DataFrame(columns=process.FINANCIALS_HISTORY_COLUMNS)
        try:
            previous_file = config.CURRENT_DIR / "financials_history.csv"
            if previous_file.exists():
                old_history = pd.read_csv(previous_file)
                keep = (old_history["source"] == "SEC") & old_history["ticker"].isin(failed)
                previous = old_history.loc[keep, process.FINANCIALS_HISTORY_COLUMNS]
        except Exception as error:
            logger.warning("Could not read the previous SEC rows: %s", error)
        reused = previous["ticker"].nunique()
        warnings.append(
            f"SEC: no new data for {len(failed)} US companies; previous SEC rows reused for {reused}, "
            f"Yahoo rows used for the other {len(failed) - reused}"
        )
        if not previous.empty:
            sec_table = pd.concat([sec_table, previous], ignore_index=True)

    stats = {
        "sec_downloaded": len(sec_result["downloaded"]),
        "sec_from_cache": len(sec_result["from_cache"]),
        "sec_failed": len(failed),
        "sec_without_cik": len(sec_result["no_cik"]),
        "sec_without_data": len(sec_result["no_data"]),
    }
    return sec_table, warnings, stats


# ---------------------------------------------------------------------------
# Step 4 helper: which currencies do we need FX rates for?
# ---------------------------------------------------------------------------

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
# Step 7 helpers: replace the live database
# ---------------------------------------------------------------------------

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


def publish_staging():
    """Move data/current to data/backups/<time> and data/staging to data/current."""
    # 1. Move the old database into the backup folder.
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

    # 2. The checked new data becomes the live database.
    try:
        shutil.move(str(config.STAGING_DIR), str(config.CURRENT_DIR))
    except Exception:
        # Something went wrong: put the old database back.
        if backup_dir is not None and not config.CURRENT_DIR.exists():
            shutil.move(str(backup_dir), str(config.CURRENT_DIR))
        raise

    # 3. Keep only the newest config.BACKUPS_TO_KEEP backup folders. Their
    #    names start with the date, so sorted by name = sorted by age.
    if config.BACKUPS_DIR.exists():
        backups = []
        for path in config.BACKUPS_DIR.iterdir():
            if path.is_dir():
                backups.append(path)
        backups = sorted(backups)
        while len(backups) > config.BACKUPS_TO_KEEP:
            oldest = backups.pop(0)
            # The new data is already live here, so a failed cleanup (e.g. a
            # file that is open in Excel) must not count as a failed update.
            try:
                shutil.rmtree(oldest)
                logger.info("Deleted old backup %s", oldest.name)
            except Exception as error:
                logger.warning("Could not delete the old backup %s (delete it by hand): %s", oldest, error)


# ---------------------------------------------------------------------------
# The main functions
# ---------------------------------------------------------------------------

def run_steps(limit, regions, force_refresh, progress, tickers_to_update, start_time):
    """The eight steps of the update. Returns an UpdateResult."""
    progress_range["report"] = progress  # see step_progress() above

    # ----- Step 1: universe -------------------------------------------------
    progress("Step 1/8: building the company list", 0.0)
    full_universe, snapshot_used = tickers.build_universe()
    universe = select_tickers(full_universe, limit, regions, tickers_to_update)
    logger.info("Universe: %d tickers selected (snapshot used for: %s)", len(universe), snapshot_used or "none")

    # ----- Step 2: download company data and prices from Yahoo ---------------
    progress("Step 2/8: downloading company data and prices from Yahoo Finance", 0.02)
    progress_range["start"] = 0.02
    progress_range["end"] = 0.70
    download_result = download.download_all(list(universe["ticker"]), force_refresh, step_progress)
    if download_result["stopped_early"]:
        message = (
            "Yahoo Finance is rate limiting us - run again later, progress is saved. "
            f"({len(download_result['not_attempted'])} tickers not yet downloaded.) The current data was not changed."
        )
        return UpdateResult(False, message, {"errors": [message], "warnings": [], "stats": {}})
    # Foreign companies from the Yahoo screener are not part of our universe.
    universe = drop_foreign_listings(universe)
    # Monthly prices (20 years) and stock splits of all tickers.
    progress_range["start"] = 0.70
    progress_range["end"] = 0.78
    raw_prices, raw_splits = download.download_price_history(list(universe["ticker"]), step_progress)
    # Monthly history of the market indices (needed for our own beta calculation).
    progress_range["start"] = 0.78
    progress_range["end"] = 0.78
    raw_index_prices = download.download_index_history(step_progress)

    # ----- Step 3: long annual history of US companies from SEC EDGAR --------
    progress("Step 3/8: downloading the long annual history of US companies from SEC EDGAR", 0.78)
    progress_range["start"] = 0.78
    progress_range["end"] = 0.85
    sec_table, sec_warnings, sec_stats = download_sec_history(universe, force_refresh, step_progress)

    # ----- Step 4: interest rates and FX rates -------------------------------
    progress("Step 4/8: downloading interest rates and FX rates", 0.85)
    macro_table, macro_warnings = macro.download_macro()
    currencies = collect_currencies(universe)
    fx_table = macro.download_fx(currencies)

    # ----- Step 5: build the tables in a fresh staging folder ----------------
    progress("Step 5/8: processing the data", 0.9)
    if config.STAGING_DIR.exists():
        shutil.rmtree(config.STAGING_DIR)
    tables = process.build_tables(universe, raw_prices, fx_table, sec_table, raw_index_prices, raw_splits)
    tables["universe"] = universe
    tables["macro"] = macro_table
    tables["fx_rates"] = fx_table
    process.save_tables(tables, config.STAGING_DIR)

    # ----- Step 6: check the new tables --------------------------------------
    progress("Step 6/8: checking the data quality", 0.95)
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

    # ----- Step 7: the new data becomes the live database --------------------
    progress("Step 7/8: replacing the database", 0.98)
    write_metadata(config.STAGING_DIR, universe, tables["companies"], download_result, report, start_time)
    publish_staging()

    # ----- Step 8: extras outside the checked database (optional) -----------
    progress("Step 8/8: economic growth (IMF) and analyst consensus (about 20-30 minutes)", 0.99)
    try:
        gdp.update_gdp_file()
    except Exception as error:
        logger.warning("Economic growth (IMF) not updated: %s", error)
    try:
        analysts.build_analyst_table(progress=logger.info)
    except Exception as error:
        logger.warning("Analyst consensus not updated: %s", error)

    message = (
        f"Update successful: {len(tables['companies'])} companies "
        f"({len(download_result['downloaded'])} downloaded, {len(download_result['from_cache'])} from cache), "
        f"{len(report['warnings'])} warnings."
    )
    progress(message, 1.0)
    return UpdateResult(True, message, report)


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
        # Whatever goes wrong: data/current is only replaced in the very last
        # step, so a crash before that leaves the database as it was.
        logger.exception("Update crashed")
        return UpdateResult(False, f"Update crashed: {error}. The current data was not changed. See {log_file}", {})
    finally:
        # Remove our log handlers again (important if the app runs several updates).
        root_logger = logging.getLogger()
        for handler in handlers:
            root_logger.removeHandler(handler)
            handler.close()


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

def parse_list(text):
    """'US,Europe' -> ['US', 'Europe'] (None stays None)."""
    if not text:
        return None
    items = []
    for item in text.split(","):
        if item.strip():
            items.append(item.strip())
    return items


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
    if result.success:
        print("SUCCESS")
    else:
        print("FAILED")
    print(result.message)
    if result.success:
        sys.exit(0)
    sys.exit(1)


if __name__ == "__main__":
    main()
