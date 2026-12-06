# AI notice: Created with the assistance of Claude Code (Anthropic).
# Reviewed and adapted by the project team.
"""
config.py - all settings of the project in one place.

Every other file imports its settings from here, so if you want to change a
folder, a waiting time or a quality threshold, you only have to change it here.
The data pipeline (folder data_pipeline/) uses most of these settings.

HOW TO READ THIS FILE
    There is no code here, only names with a value (NAME = value). The
    settings are grouped in the order of the pipeline steps:
        Folders                              where the data is stored
        Step 1: company universe             tickers.py
        Step 2: download from Yahoo Finance  download.py
        Step 3: SEC EDGAR                    sec_edgar.py
        Step 4: macro data and FX rates      macro.py
        Step 5: processing                   process.py, beta.py, history_multiples.py
        Step 6: validation                   validate.py
    The comment above each setting says what it does and why it has this value.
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
# 20 years, so that every SEC year (from 2009) has a share price for the
# historic multiples (multiples_history.csv). Beta still uses only the last
# BETA_MONTHS months. Checked Nov 2026: AAPL, NVDA, GOOGL, NESN.SW have 240 months.
PRICE_HISTORY_PERIOD = "20y"
PRICE_HISTORY_INTERVAL = "1mo"
PRICE_DOWNLOAD_CHUNK_SIZE = 100

# Market indices for our own beta calculation (see data_pipeline/beta.py).
# Beta measures how strongly a share moves together with "the market", so for
# every region of companies.csv we need one index that stands for its market.
# Checked with yfinance 1.8.0 (Nov 2026): all three have at least 120 months of history.
#   US           ^GSPC  S&P 500
#   Switzerland  ^SSHI  SPI (Swiss Performance Index, all Swiss shares). If it
#                       ever has no history, use ^SSMI (SMI, the 20 largest).
#   Europe       ^STOXX STOXX Europe 600. Fallback: ^STOXX50E (Euro Stoxx 50).
# Note: these are PRICE indices (dividends are not included).
MARKET_INDEX_BY_REGION = {
    "US": "^GSPC",
    "Switzerland": "^SSHI",
    "Europe": "^STOXX",
}

# ---------------------------------------------------------------------------
# Step 3: long annual history of US companies from SEC EDGAR
# ---------------------------------------------------------------------------

# Reduced copies of the SEC "companyfacts" files, one JSON per company
# (same idea as RAW_CACHE_DIR: an interrupted download continues where it stopped).
SEC_CACHE_DIR = DATA_DIR / "sec_cache"

# The SEC requires every program to say who it is and how to contact them.
# Requests without a contact are blocked.
SEC_USER_AGENT = "Automatic Business Valuation HSG student project allmann.yannick@gmail.com"

# List of all US tickers with their SEC ID number (CIK).
SEC_TICKER_LIST_URL = "https://www.sec.gov/files/company_tickers.json"

# Tickers where the SEC list gives the wrong CIK for our purpose. When a company
# puts a new holding company on top of itself, the ticker moves to the new
# CIK, but the long history stays with the old CIK (checked Nov 2026).
SEC_CIK_OVERRIDES = {
    "XOM": 34088,      # ExxonMobil Holdings Corp (new 2026) -> Exxon Mobil Corp
    "NAVI": 1593538,   # Navient Holdings, Inc. (new 2026) -> Navient LLC
}

# All XBRL numbers of one company; {cik:010d} = CIK with 10 digits (leading zeros).
SEC_COMPANY_FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"

# The SEC allows at most 10 requests per second ("fair access"). We wait this
# long before every request, so we stay well below (about 4-6 per second).
SEC_DELAY_SECONDS = 0.15

# Seconds to wait for an answer before giving up on a request.
SEC_TIMEOUT_SECONDS = 30

# Waiting times (seconds) before the retries when the SEC says "too many
# requests" (429), is overloaded (503) or the connection fails.
SEC_RETRY_BACKOFF_SECONDS = [5, 20, 60]

# If this many companies in a row fail, the SEC is down or blocks us: we stop
# the SEC step (the update continues with the previous SEC data).
SEC_MAX_CONSECUTIVE_FAILURES = 5

# A cached SEC file younger than this is not downloaded again. Annual numbers
# change only once a year (new 10-K report), so we can wait longer than for Yahoo.
SEC_CACHE_MAX_AGE_DAYS = 30

# Only numbers from annual reports are used: 10-K (US companies), 20-F / 40-F
# (foreign companies listed in the US) and their corrections ("/A" = amendment).
SEC_ANNUAL_FORMS = ["10-K", "10-K/A", "20-F", "20-F/A", "40-F", "40-F/A"]

# A period counts as a fiscal year if it is this many days long
# (52/53-week fiscal years have 364 or 371 days).
SEC_MIN_DAYS_PER_YEAR = 350
SEC_MAX_DAYS_PER_YEAR = 380

# In financials_history.csv a US company gets the SEC rows only if the SEC has
# at least this many years with revenue (Yahoo has 4-5); otherwise its Yahoo rows.
SEC_MIN_YEARS_WITH_REVENUE = 4

# ---------------------------------------------------------------------------
# Step 4: macro data (interest rates from FRED) and FX rates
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
# Step 5: processing
# ---------------------------------------------------------------------------

# An EV/EBITDA multiple above this is treated as not meaningful (e.g. EBITDA
# is almost zero) and the company is not used to compute industry multiples.
EV_EBITDA_MAX = 100

# Same idea for EV/Revenue: above this the multiple is not meaningful (e.g. a
# company with almost no revenue yet). EV/Revenue also works for companies
# with negative EBITDA (loss-making companies).
EV_REVENUE_MAX = 30

# Minimum number of usable companies for a sector x region multiple.
MIN_COMPANIES_PER_GROUP = 5

# multiples_history.csv (see data_pipeline/history_multiples.py):
# The share price of a fiscal year is the last monthly close in the month of
# the fiscal year end; if that month is missing, at most this many months earlier.
HISTORY_PRICE_MAX_MONTHS_BACK = 2
# Sanity check of the share counts: the split-adjusted share count of the
# latest fiscal year may differ from today's share count (companies.csv) by at
# most this share (0.25 = 25%), otherwise shares_check_ok = False for all rows
# of the company.
HISTORY_SHARES_MAX_DIFFERENCE = 0.25
# Fallback for stock splits that Yahoo does not know: a jump of the share count
# from one fiscal year to the NEXT one by one of these typical split ratios
# (or 1 / ratio for a reverse split), within SPLIT_GUESS_TOLERANCE (3%), is
# treated as a split.
SPLIT_GUESS_RATIOS = [2, 3, 4, 5, 6, 7, 8, 10, 15, 20, 25, 30, 50, 100]
SPLIT_GUESS_TOLERANCE = 0.03
# Some SEC share counts are reported in thousands or millions by mistake
# (e.g. 93,623 instead of 93,623,000). A jump by a factor this close to 1,000
# or 1,000,000 (between half and double) is such a unit error and is corrected.
UNIT_ERROR_FACTORS = [1000, 1000000]

# Number of most recent fiscal years used for average ratios (capex %, tax rate ...).
YEARS_FOR_AVERAGE_RATIOS = 3

# Tax rates outside this range are not realistic and are clipped.
TAX_RATE_MIN = 0.0
TAX_RATE_MAX = 0.5

# Tax rate used to unlever betas if a company has no tax_rate of its own.
DEFAULT_TAX_RATE = 0.25

# Beta (regression on monthly returns): use the last 60 months (5 years) and
# require at least 36 months where both the share and the index have a return.
BETA_MONTHS = 60
BETA_MIN_MONTHS = 36

# Betas outside this range are not realistic (usually bad data or a very
# short / illiquid history) and are set to NaN.
BETA_MIN = -1.0
BETA_MAX = 4.0

# Blume adjustment: adjusted beta = BLUME_WEIGHT * raw beta + (1 - BLUME_WEIGHT) * 1
BLUME_WEIGHT = 0.67

# ---------------------------------------------------------------------------
# Step 6: validation (quality checks before the new data goes live)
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

# More than this share of companies with a market cap <= 0 is an error
# (a few single wrong values from Yahoo only give a warning).
MAX_SHARE_BAD_MARKET_CAP = 0.01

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

# financials_history.csv: share of US companies that should have SEC rows, and
# the median number of SEC years per such company. Below these values we only
# WARN (the SEC step must never block an update). With fewer than
# MIN_US_COMPANIES_FOR_SEC_CHECK US companies (small --limit test run) the
# numbers are only reported, because they can be off by chance.
MIN_SHARE_US_WITH_SEC = 0.70
MIN_MEDIAN_SEC_YEARS = 8
MIN_US_COMPANIES_FOR_SEC_CHECK = 20

# multiples_history.csv (only warnings, the table is extra training data):
# - share of rows with an enterprise value that are usable for EV/EBITDA
MIN_SHARE_HISTORY_ROWS_USABLE = 0.60
# - the median EV/EBITDA of every fiscal year with at least
#   MIN_COMPANIES_FOR_MEDIAN_CHECK usable rows must be between
#   MEDIAN_EV_EBITDA_MIN and MEDIAN_EV_EBITDA_MAX (see above)
# - the EV of the latest fiscal year should be within +-30% of today's EV in
#   companies.csv for at least this share of the companies. The share price
#   moved since the fiscal year end, so not all companies can be within 30%;
#   a much lower share means a unit or share count problem.
HISTORY_EV_MAX_DIFFERENCE = 0.30
MIN_SHARE_HISTORY_EV_CLOSE_TO_TODAY = 0.60

# Share of companies that should have our own beta (beta_regression). Below
# this we only WARN (a missing index must not block the update). Only checked
# with at least MIN_COMPANIES_FOR_MEDIAN_CHECK companies.
MIN_SHARE_WITH_BETA = 0.80
