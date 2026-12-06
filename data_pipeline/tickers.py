# AI notice: Created with the assistance of Claude Code (Anthropic).
# Reviewed and adapted by the project team.
"""
tickers.py - STEP 1 of the data pipeline: build the company "universe".

The universe is the list of all companies we want data for. We take the
members of five stock indices from Wikipedia:
    US:          S&P 500 (large), S&P 400 (mid) and S&P 600 (small companies)
    Europe:      STOXX Europe 600 (large companies)
    Switzerland: SPI (Swiss Performance Index)
plus two lists from Yahoo's stock screener:
    "Yahoo screener":    European mid and small caps (all shares above 500
                         million euros on the main exchanges of Europe), so
                         that Europe is covered like the US,
    "Yahoo screener US": large US companies above 5 billion dollars that are
                         in no S&P index (recent IPOs like SpaceX, companies
                         without profits, partnerships).

For each company we build the "Yahoo ticker", i.e. the symbol Yahoo Finance
uses (e.g. "NESN.SW" for Nestle on the Swiss exchange).

If Wikipedia cannot be reached (or a table looks wrong), we use the rows of
that index from the committed fallback file data/tickers/universe_snapshot.csv.

HOW TO READ THIS FILE
    Start at build_universe() near the bottom. It does these steps:
    1. get_index_rows()      for each of the five indices: download the
                             Wikipedia page, find the member table and turn it
                             into our columns with parse_sp_table(),
                             parse_stoxx_table() (uses make_stoxx_ticker()) or
                             parse_spi_table(). If anything fails:
                             snapshot_rows_for_index() (the fallback file)
       get_screener_rows()   the European mid and small caps from Yahoo
                             (uses screener_rows_for_exchange()), also with
                             the snapshot as fallback
       get_us_screener_rows()  the large US companies outside the S&P indices
    2. remove_duplicates()   one row per ticker (some Swiss companies are in
                             two indices)
    guess_region_from_ticker() is a small helper for update.py.

Run this file directly to refresh the snapshot file:
    python -m data_pipeline.tickers
"""

import io
import logging

import pandas as pd
import requests
import yfinance as yf

import config

logger = logging.getLogger(__name__)

# Columns of the universe table.
UNIVERSE_COLUMNS = ["ticker", "name", "region", "country", "source_index", "index_sector"]


# ---------------------------------------------------------------------------
# One function per index: turn the Wikipedia table into universe rows
# ---------------------------------------------------------------------------

def parse_sp_table(table, index_name):
    """S&P 400/500/600: Yahoo uses '-' instead of '.' (BRK.B -> BRK-B)."""
    rows = pd.DataFrame()
    rows["ticker"] = table["Symbol"].astype(str).str.strip().str.replace(".", "-", regex=False)
    rows["name"] = table["Security"]
    rows["region"] = "US"
    rows["country"] = "United States"
    rows["source_index"] = index_name
    rows["index_sector"] = table["GICS Sector"]
    return rows


def make_stoxx_ticker(local_ticker, country):
    """Build the Yahoo ticker for a STOXX 600 company, e.g. 'SAP' + Germany -> 'SAP.DE'."""
    suffix = config.COUNTRY_TO_YAHOO_SUFFIX.get(country)
    if suffix is None:
        return None
    ticker = str(local_ticker).strip().replace(" ", "-")
    if suffix == ".L":
        # UK special cases: "BP." -> "BP" and "BT.A" -> "BT-A"
        ticker = ticker.rstrip(".").replace(".", "-")
    ticker = ticker + suffix
    return config.MANUAL_TICKER_FIXES.get(ticker, ticker)


def parse_stoxx_table(table, index_name):
    """STOXX Europe 600: the exchange suffix depends on the company's country."""
    rows = pd.DataFrame()
    tickers = []
    for local_ticker, country in zip(table["Ticker"], table["Country"]):
        tickers.append(make_stoxx_ticker(local_ticker, country))
    rows["ticker"] = tickers
    rows["name"] = table["Company"]
    rows["country"] = table["Country"]
    # Swiss companies in the STOXX 600 belong to our region "Switzerland".
    regions = []
    for country in table["Country"]:
        if country == "Switzerland":
            regions.append("Switzerland")
        else:
            regions.append("Europe")
    rows["region"] = regions
    rows["source_index"] = index_name
    rows["index_sector"] = table["Supersector"]
    # Countries without a known suffix get ticker None -> drop them.
    missing = rows["ticker"].isna().sum()
    if missing > 0:
        logger.warning("%s: %d companies from unknown countries skipped", index_name, missing)
    return rows.dropna(subset=["ticker"])


def parse_spi_table(table, index_name):
    """SPI: all companies trade on the Swiss exchange (SIX) -> suffix '.SW'."""
    rows = pd.DataFrame()
    rows["ticker"] = table["Symbol"].astype(str).str.strip() + ".SW"
    rows["name"] = table["Company"]
    rows["region"] = "Switzerland"
    rows["country"] = "Switzerland"
    rows["source_index"] = index_name
    rows["index_sector"] = None  # the SPI table has no sector column
    return rows


# ---------------------------------------------------------------------------
# Yahoo screener: European mid and small caps
# ---------------------------------------------------------------------------

# The STOXX 600 has only the large European companies, while the US side also
# has mid and small caps (S&P 400 and 600). There is no Wikipedia list of
# European mid and small caps, so we ask Yahoo's stock screener (part of
# yfinance) for all shares on the main exchange of each country above a
# minimum market value.
SCREENER_NAME = "Yahoo screener"
SCREENER_MIN_MARKET_CAP_EUR = 500e6
SCREENER_MIN_ROWS = 500          # far fewer rows = something went wrong -> snapshot

# Yahoo exchange code -> (country of the exchange, local currency units per euro).
# The euro rates are rough on purpose: they only set the size limit.
# London is in PENCE (GBp): Yahoo's size filter counts British shares in pence.
# Xetra (GER) and Vienna (VIE) are last because they also trade many foreign
# companies: if a company is on its home exchange too, we keep that listing.
# Switzerland is missing on purpose: the SPI already has its small companies.
SCREENER_EXCHANGES = {
    "LSE": ("United Kingdom", 86.0),
    "PAR": ("France", 1.0),
    "AMS": ("Netherlands", 1.0),
    "BRU": ("Belgium", 1.0),
    "MIL": ("Italy", 1.0),
    "MCE": ("Spain", 1.0),
    "LIS": ("Portugal", 1.0),
    "ISE": ("Ireland", 1.0),
    "ATH": ("Greece", 1.0),
    "HEL": ("Finland", 1.0),
    "STO": ("Sweden", 11.0),
    "CPH": ("Denmark", 7.46),
    "OSL": ("Norway", 11.7),
    "WSE": ("Poland", 4.25),
    "GER": ("Germany", 1.0),
    "VIE": ("Austria", 1.0),
}

# A share is kept only if the company reports in a European currency. This
# removes most foreign companies (Apple on Xetra reports in US dollars).
# In London and Oslo many local companies report in dollars (mining, shipping,
# oil), so there dollars are allowed too.
EUROPEAN_CURRENCIES = ["EUR", "GBP", "SEK", "DKK", "NOK", "PLN"]
DOLLAR_EXCHANGES = ["LSE", "OSL"]

# Home countries we accept after the download (see drop_foreign_listings() in
# update.py): the countries of the exchanges plus typical legal homes of
# European companies.
EUROPEAN_HOME_COUNTRIES = [country for country, _ in SCREENER_EXCHANGES.values()] + [
    "Luxembourg", "Jersey", "Guernsey", "Isle of Man", "Cyprus", "Malta",
]


def screener_rows_for_exchange(exchange, country, local_per_eur):
    """All shares of one exchange above the size limit, as universe rows.

    Yahoo gives at most 250 results per request, so we ask page by page.
    """
    query = yf.EquityQuery("and", [
        yf.EquityQuery("eq", ["exchange", exchange]),
        yf.EquityQuery("gt", ["intradaymarketcap", SCREENER_MIN_MARKET_CAP_EUR * local_per_eur]),
    ])
    rows = []
    offset = 0
    while True:
        result = yf.screen(query, size=250, offset=offset, sortField="intradaymarketcap", sortAsc=False)
        quotes = result.get("quotes", [])
        for quote in quotes:
            symbol = quote["symbol"]
            # London lines starting with "0" are foreign shares (e.g. 0JPN.L = KBR from the US).
            if exchange == "LSE" and symbol.startswith("0"):
                continue
            currency = quote.get("financialCurrency")
            dollars_allowed = exchange in DOLLAR_EXCHANGES and currency == "USD"
            if currency not in EUROPEAN_CURRENCIES and not dollars_allowed:
                continue
            rows.append({
                "ticker": symbol,
                "name": quote.get("longName") or quote.get("shortName"),
                "region": "Europe",
                "country": country,
                "source_index": SCREENER_NAME,
                "index_sector": None,  # Yahoo gives the sector later with the company data
            })
        offset = offset + len(quotes)
        if len(quotes) < 250 or offset >= result.get("total", 0):
            break
    return rows


def get_screener_rows(snapshot):
    """European mid and small caps from the Yahoo screener; if that fails use the snapshot.

    One row per company name: a second share class (e.g. Volvo A and B) or a
    second listing on another exchange is dropped. The first one is kept, i.e.
    the larger share class and the home exchange (see the order above).
    Foreign companies that are left are removed after the download, when we
    know each company's home country (drop_foreign_listings() in update.py).
    Returns (rows, True) if the screener worked and (snapshot rows, False) if not.
    """
    try:
        rows = []
        for exchange, (country, local_per_eur) in SCREENER_EXCHANGES.items():
            rows.extend(screener_rows_for_exchange(exchange, country, local_per_eur))
        rows = pd.DataFrame(rows, columns=UNIVERSE_COLUMNS)
        rows = rows.dropna(subset=["name"]).drop_duplicates(subset=["name"], keep="first")
        if len(rows) < SCREENER_MIN_ROWS:
            raise ValueError(f"only {len(rows)} rows, expected at least {SCREENER_MIN_ROWS}")
        logger.info("%s: %d shares from Yahoo", SCREENER_NAME, len(rows))
        return rows, True
    except Exception as error:
        rows = snapshot_rows_for_index(snapshot, SCREENER_NAME)
        logger.warning("%s: failed (%s) -> using %d rows from snapshot", SCREENER_NAME, error, len(rows))
        return rows, False


# ---------------------------------------------------------------------------
# Yahoo screener: large US companies that are in no S&P index
# ---------------------------------------------------------------------------

# The S&P indices leave out some large US companies: recent IPOs (e.g. SpaceX,
# listed in June 2026), companies without profits (e.g. Cloudflare),
# partnerships and companies with few freely traded shares. We add every US
# share above US_SCREENER_MIN_MARKET_CAP_USD from the screener. The S&P
# members among them are merged with their index row (remove_duplicates).
US_SCREENER_NAME = "Yahoo screener US"
US_SCREENER_MIN_MARKET_CAP_USD = 5e9
US_SCREENER_MIN_ROWS = 500       # far fewer rows = something went wrong -> snapshot

# Yahoo exchange codes: NYSE, Nasdaq (three market tiers), NYSE American.
US_SCREENER_EXCHANGES = ["NYQ", "NMS", "NGM", "NCM", "ASE"]

# Home country we accept after the download (drop_foreign_listings() in
# update.py): foreign companies listed in New York (e.g. TSMC) are removed.
US_HOME_COUNTRIES = ["United States"]


def get_us_screener_rows(snapshot):
    """Large US shares from the Yahoo screener; if that fails use the snapshot.

    Left out right away: companies that do not report in US dollars (most
    foreign companies), and tickers with "-" (second share classes and
    preferred shares, e.g. BRK-A next to BRK-B). One row per company name.
    Returns (rows, True) if the screener worked and (snapshot rows, False) if not.
    """
    try:
        rows = []
        for exchange in US_SCREENER_EXCHANGES:
            query = yf.EquityQuery("and", [
                yf.EquityQuery("eq", ["exchange", exchange]),
                yf.EquityQuery("gt", ["intradaymarketcap", US_SCREENER_MIN_MARKET_CAP_USD]),
            ])
            offset = 0
            while True:
                result = yf.screen(query, size=250, offset=offset, sortField="intradaymarketcap", sortAsc=False)
                quotes = result.get("quotes", [])
                for quote in quotes:
                    symbol = quote["symbol"]
                    if "-" in symbol or quote.get("financialCurrency") != "USD":
                        continue
                    rows.append({
                        "ticker": symbol,
                        "name": quote.get("longName") or quote.get("shortName"),
                        "region": "US",
                        "country": "United States",
                        "source_index": US_SCREENER_NAME,
                        "index_sector": None,
                    })
                offset = offset + len(quotes)
                if len(quotes) < 250 or offset >= result.get("total", 0):
                    break
        rows = pd.DataFrame(rows, columns=UNIVERSE_COLUMNS)
        rows = rows.dropna(subset=["name"]).drop_duplicates(subset=["name"], keep="first")
        if len(rows) < US_SCREENER_MIN_ROWS:
            raise ValueError(f"only {len(rows)} rows, expected at least {US_SCREENER_MIN_ROWS}")
        logger.info("%s: %d shares from Yahoo", US_SCREENER_NAME, len(rows))
        return rows, True
    except Exception as error:
        rows = snapshot_rows_for_index(snapshot, US_SCREENER_NAME)
        logger.warning("%s: failed (%s) -> using %d rows from snapshot", US_SCREENER_NAME, error, len(rows))
        return rows, False


# ---------------------------------------------------------------------------
# Snapshot fallback
# ---------------------------------------------------------------------------

def snapshot_rows_for_index(snapshot, index_name):
    """Rows of the snapshot that belong to one index.

    After merging duplicates, source_index can be e.g. "STOXX 600; SPI",
    so we check if the index name is one of the listed names.
    """
    rows = []
    for _, row in snapshot.iterrows():
        sources = [source.strip() for source in str(row["source_index"]).split(";")]
        if index_name in sources:
            rows.append(row)
    result = pd.DataFrame(rows, columns=snapshot.columns)
    result["source_index"] = index_name
    return result


def get_index_rows(index_name, source, snapshot):
    """Download one index from Wikipedia; if that fails use the snapshot rows.

    Returns (rows, True) if Wikipedia worked and (snapshot rows, False) if not.
    """
    try:
        # Step 1: download the page and read all HTML tables on it.
        response = requests.get(source["url"], headers=config.HTTP_HEADERS, timeout=config.HTTP_TIMEOUT_SECONDS)
        response.raise_for_status()
        tables = pd.read_html(io.StringIO(response.text))

        # Step 2: find the first table that has all the required column
        # names. We search by column names instead of using a fixed table
        # number, because the order of tables on a Wikipedia page can change.
        table = None
        for candidate in tables:
            column_names = [str(column) for column in candidate.columns]
            has_all_columns = True
            for required in source["required_columns"]:
                if required not in column_names:
                    has_all_columns = False
            if has_all_columns:
                table = candidate
                break
        if table is None:
            raise ValueError(f"No table with columns {source['required_columns']} found")

        # Step 3: turn the table into our universe columns.
        if index_name.startswith("S&P"):
            rows = parse_sp_table(table, index_name)
        elif index_name == "STOXX 600":
            rows = parse_stoxx_table(table, index_name)
        elif index_name == "SPI":
            rows = parse_spi_table(table, index_name)
        else:
            raise ValueError(f"Unknown index {index_name}")

        # Step 4: sanity check. Far too few rows = the page has changed.
        if len(rows) < source["min_rows"]:
            raise ValueError(f"only {len(rows)} rows, expected at least {source['min_rows']}")
        logger.info("%s: %d companies from Wikipedia", index_name, len(rows))
        return rows, True
    except Exception as error:
        rows = snapshot_rows_for_index(snapshot, index_name)
        logger.warning("%s: Wikipedia failed (%s) -> using %d rows from snapshot", index_name, error, len(rows))
        return rows, False


# ---------------------------------------------------------------------------
# Combine everything
# ---------------------------------------------------------------------------

def remove_duplicates(universe):
    """Keep one row per Yahoo ticker and list all indices it belongs to.

    About 60 Swiss companies are both in the STOXX 600 and in the SPI.
    """
    merged_rows = []
    for ticker, group in universe.groupby("ticker", sort=False):
        first = group.iloc[0].copy()
        sources = []
        for source in group["source_index"]:
            for name in str(source).split(";"):
                name = name.strip()
                if name and name not in sources:
                    sources.append(name)
        first["source_index"] = "; ".join(sources)
        # Prefer "Switzerland" if any of the rows says so.
        if (group["region"] == "Switzerland").any():
            first["region"] = "Switzerland"
        # Use a sector if any source has one (the SPI table has none).
        sectors = group["index_sector"].dropna()
        if len(sectors) > 0:
            first["index_sector"] = sectors.iloc[0]
        else:
            first["index_sector"] = None
        merged_rows.append(first)
    return pd.DataFrame(merged_rows).reset_index(drop=True)


def build_universe():
    """Build the full universe table (one row per Yahoo ticker).

    Returns (universe DataFrame, list of index names that used the snapshot).
    """
    # The committed fallback ticker list (empty table if it does not exist).
    if config.UNIVERSE_SNAPSHOT_FILE.exists():
        snapshot = pd.read_csv(config.UNIVERSE_SNAPSHOT_FILE)
    else:
        snapshot = pd.DataFrame(columns=UNIVERSE_COLUMNS)

    # Step 1: the rows of every index (from Wikipedia or from the snapshot).
    all_rows = []
    used_snapshot_for = []
    for index_name, source in config.TICKER_SOURCES.items():
        rows, from_wikipedia = get_index_rows(index_name, source, snapshot)
        if not from_wikipedia:
            used_snapshot_for.append(index_name)
        all_rows.append(rows)
    # European mid and small caps from the Yahoo screener (see above).
    rows, from_screener = get_screener_rows(snapshot)
    if not from_screener:
        used_snapshot_for.append(SCREENER_NAME)
    all_rows.append(rows)
    # Large US companies that are in no S&P index (see above).
    rows, from_screener = get_us_screener_rows(snapshot)
    if not from_screener:
        used_snapshot_for.append(US_SCREENER_NAME)
    all_rows.append(rows)

    # Step 2: put all indices together, one row per ticker.
    universe = pd.concat(all_rows, ignore_index=True)
    universe = universe[UNIVERSE_COLUMNS]
    universe = universe[~universe["ticker"].isin(config.KNOWN_DEAD_TICKERS)]
    universe = remove_duplicates(universe)
    universe = universe.sort_values(["region", "ticker"]).reset_index(drop=True)
    return universe, used_snapshot_for


def guess_region_from_ticker(ticker):
    """Guess the region of a ticker that is not in the universe (for --tickers)."""
    if ticker.endswith(".SW"):
        return "Switzerland"
    if "." in ticker:
        return "Europe"
    return "US"


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    universe_table, snapshot_used = build_universe()
    if snapshot_used:
        print(f"WARNING: snapshot was used for {snapshot_used}; snapshot file NOT overwritten.")
    else:
        config.TICKERS_DIR.mkdir(parents=True, exist_ok=True)
        universe_table.to_csv(config.UNIVERSE_SNAPSHOT_FILE, index=False)
        print(f"Saved {len(universe_table)} tickers to {config.UNIVERSE_SNAPSHOT_FILE}")
    print("\nCompanies per region:")
    print(universe_table["region"].value_counts().to_string())
    print("\nCompanies per source index combination:")
    print(universe_table["source_index"].value_counts().to_string())
