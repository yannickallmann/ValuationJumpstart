"""
config.py - all settings of the project in one place.

Every other file imports its settings from here, so if you want to change a
folder, a waiting time or a quality threshold, you only have to change it here.
The data pipeline (folder data_pipeline/) uses most of these settings.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Folders
# ---------------------------------------------------------------------------

# Root folder of the project (the folder this file is in).
PROJECT_ROOT = Path(__file__).resolve().parent

# Main data folder.
DATA_DIR = PROJECT_ROOT / "data"

# The live "database": the CSV files the app and the ML script read.
CURRENT_DIR = DATA_DIR / "current"

# New data is first written here and checked before it replaces CURRENT_DIR.
STAGING_DIR = DATA_DIR / "staging"

# One JSON file per company with the raw Yahoo Finance answer (so an
# interrupted download can continue where it stopped).
RAW_CACHE_DIR = DATA_DIR / "raw_cache"

# Old versions of CURRENT_DIR are moved here before they are replaced.
BACKUPS_DIR = DATA_DIR / "backups"

# Log files of each update run.
LOGS_DIR = DATA_DIR / "logs"

# Folder with the committed fallback list of tickers.
TICKERS_DIR = DATA_DIR / "tickers"

# Fallback ticker list, used if Wikipedia cannot be reached.
UNIVERSE_SNAPSHOT_FILE = TICKERS_DIR / "universe_snapshot.csv"

# How many old database versions we keep in BACKUPS_DIR.
BACKUPS_TO_KEEP = 3

# ---------------------------------------------------------------------------
# Step 1: company universe (ticker lists from Wikipedia)
# ---------------------------------------------------------------------------

# Wikipedia blocks the default Python user agent, so we pretend to be a browser.
HTTP_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
    )
}

# Seconds to wait for a web page before giving up.
HTTP_TIMEOUT_SECONDS = 30

# Wikipedia pages with the index member lists.
# "required_columns" is used to find the right table on the page (table
# positions on Wikipedia can change, column names change less often).
# "min_rows" is a sanity check: if we get fewer rows, we use the snapshot.
TICKER_SOURCES = {
    "S&P 500": {
        "url": "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",
        "required_columns": ["Symbol", "Security", "GICS Sector"],
        "min_rows": 450,
    },
    "S&P 400": {
        "url": "https://en.wikipedia.org/wiki/List_of_S%26P_400_companies",
        "required_columns": ["Symbol", "Security", "GICS Sector"],
        "min_rows": 350,
    },
    "S&P 600": {
        "url": "https://en.wikipedia.org/wiki/List_of_S%26P_600_companies",
        "required_columns": ["Symbol", "Security", "GICS Sector"],
        "min_rows": 550,
    },
    "STOXX 600": {
        "url": "https://en.wikipedia.org/wiki/STOXX_Europe_600",
        "required_columns": ["Company", "Ticker", "Country", "Supersector"],
        "min_rows": 550,
    },
    "SPI": {
        "url": "https://en.wikipedia.org/wiki/Swiss_Performance_Index",
        "required_columns": ["Symbol", "Company", "SMI Family"],
        "min_rows": 180,
    },
}

# Yahoo Finance needs a suffix that tells which stock exchange is meant.
# For STOXX 600 companies we choose the suffix by the company's country.
COUNTRY_TO_YAHOO_SUFFIX = {
    "United Kingdom": ".L",
    "France": ".PA",
    "Germany": ".DE",
    "Switzerland": ".SW",
    "Sweden": ".ST",
    "Italy": ".MI",
    "Netherlands": ".AS",
    "Spain": ".MC",
    "Denmark": ".CO",
    "Norway": ".OL",
    "Poland": ".WA",
    "Finland": ".HE",
    "Belgium": ".BR",
    "Greece": ".AT",
    "Austria": ".VI",
    "Ireland": ".IR",
    "Portugal": ".LS",
}

# Tickers where the automatic rule above gives the wrong Yahoo ticker.
# Example: ArcelorMittal is a "French" company in STOXX but trades in Amsterdam.
MANUAL_TICKER_FIXES = {
    "MT.PA": "MT.AS",
}

# Tickers we know do not work on Yahoo Finance (delisted / renamed).
# They are removed from the universe so we do not waste time on them.
# (PEDU.SW was on this list once, but works again on Yahoo as of Nov 2026.)
KNOWN_DEAD_TICKERS = ["WKB.SW"]

# Random seed used when picking a test sample with --limit, so that the same
# sample is picked every time (needed to test the cache).
SAMPLE_RANDOM_SEED = 42

# ---------------------------------------------------------------------------
# Step 2: download from Yahoo Finance
# ---------------------------------------------------------------------------

# A cached company file younger than this is not downloaded again.
CACHE_MAX_AGE_DAYS = 7

# Random pause between two tickers (seconds). Yahoo blocks us if we are too fast.
DELAY_BETWEEN_TICKERS_MIN = 0.5
DELAY_BETWEEN_TICKERS_MAX = 1.0

# After every N downloaded tickers we take a longer break.
LONG_PAUSE_EVERY_N_TICKERS = 100
LONG_PAUSE_SECONDS = 45

# Waiting times (seconds) when Yahoo says "too many requests" (rate limit).
# Each retry waits longer ("exponential backoff").
RATE_LIMIT_BACKOFF_SECONDS = [30, 60, 120, 300]

# If a ticker returns no data (but no rate limit error), we try again this
# many times after a short pause. Most of the time such a ticker is simply
# delisted, so waiting minutes would be wasted time.
EMPTY_RESULT_RETRIES = 1
EMPTY_RESULT_RETRY_SECONDS = 5

# If this many tickers in a row fail, Yahoo is probably blocking us.
# We then stop cleanly; the progress is saved in the cache.
MAX_CONSECUTIVE_FAILURES = 15

# Monthly price history: how far back and how many tickers per request.
PRICE_HISTORY_PERIOD = "10y"
PRICE_HISTORY_INTERVAL = "1mo"
PRICE_DOWNLOAD_CHUNK_SIZE = 100

# ---------------------------------------------------------------------------
# Step 3: macro data (interest rates from FRED) and FX rates
# ---------------------------------------------------------------------------

# FRED (Federal Reserve Bank of St. Louis) offers free CSV downloads without key.
FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}"

# How often we try FRED (it sometimes hangs) and how long we wait each time.
FRED_RETRIES = 3
FRED_TIMEOUT_SECONDS = 30

# Headers for FRED. Careful: FRED blocks requests with a browser-like
# User-Agent (the connection is reset), but accepts the default one of the
# Python "requests" library. So we send no special headers.
FRED_HEADERS = {}

# Interest rate series we download. All values are in percent (4.2 = 4.2%).
# The 10-year government bond yield is used as the "risk-free rate" in a DCF.
FRED_SERIES = {
    "DGS10": "US 10-year Treasury yield (daily, %)",
    "IRLTLT01CHM156N": "Switzerland 10-year government bond yield (monthly, %)",
    "IRLTLT01DEM156N": "Germany 10-year government bond yield (monthly, %), proxy for EUR",
    "IRLTLT01GBM156N": "United Kingdom 10-year government bond yield (monthly, %)",
    "IRLTLT01FRM156N": "France 10-year government bond yield (monthly, %)",
}

# Only keep macro observations from this date on (keeps the CSV small).
MACRO_START_DATE = "2010-01-01"

# Some currencies are quoted in "small units" on Yahoo (e.g. UK prices in pence).
# Format: small unit -> (main currency, how many small units in one main unit).
MINOR_CURRENCY_UNITS = {
    "GBp": ("GBP", 100),
    "GBX": ("GBP", 100),
    "ZAc": ("ZAR", 100),
    "ILA": ("ILS", 100),
}

# ---------------------------------------------------------------------------
# Step 4: processing
# ---------------------------------------------------------------------------

# An EV/EBITDA multiple above this is treated as not meaningful (e.g. EBITDA
# is almost zero) and the company is not used to compute industry multiples.
EV_EBITDA_MAX = 100

# Minimum number of usable companies for a sector x region multiple.
MIN_COMPANIES_PER_GROUP = 5

# Number of most recent fiscal years used for average ratios (capex %, tax rate ...).
YEARS_FOR_AVERAGE_RATIOS = 3

# Tax rates outside this range are not realistic and are clipped.
TAX_RATE_MIN = 0.0
TAX_RATE_MAX = 0.5

# ---------------------------------------------------------------------------
# Step 5: validation (quality checks before the new data goes live)
# ---------------------------------------------------------------------------

# Share of tickers in the universe that must have been downloaded successfully.
MIN_SUCCESS_RATE = 0.85

# Same check, but separately for each region (US / Europe / Switzerland).
MIN_REGION_SUCCESS_RATE = 0.75

# Minimum share of companies where these important fields are filled.
MIN_SHARE_WITH_MARKET_CAP = 0.95
MIN_SHARE_WITH_REVENUE = 0.90
MIN_SHARE_WITH_SECTOR = 0.90

# The median EV/EBITDA of all usable companies must be in this band.
MEDIAN_EV_EBITDA_MIN = 5
MEDIAN_EV_EBITDA_MAX = 40

# The median check is only an error if we have at least this many usable
# companies (in a small test run the median can be off by chance).
MIN_COMPANIES_FOR_MEDIAN_CHECK = 20

# The newest US 10-year yield must be at most this old and in this range (%).
MACRO_MAX_AGE_DAYS = 30
RISK_FREE_RATE_MIN = -2
RISK_FREE_RATE_MAX = 20

# A new database must have at least this share of the companies of the old one.
# This catches half-finished downloads (and stops a small test run from
# replacing a full database).
MIN_COUNT_VS_PREVIOUS = 0.90
