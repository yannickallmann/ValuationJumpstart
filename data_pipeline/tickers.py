"""
tickers.py - STEP 1 of the data pipeline: build the company "universe".

The universe is the list of all companies we want data for. We take the
members of five stock indices from Wikipedia:
    US:          S&P 500 (large), S&P 400 (mid) and S&P 600 (small companies)
    Europe:      STOXX Europe 600
    Switzerland: SPI (Swiss Performance Index)

For each company we build the "Yahoo ticker", i.e. the symbol Yahoo Finance
uses (e.g. "NESN.SW" for Nestle on the Swiss exchange).

If Wikipedia cannot be reached (or a table looks wrong), we use the rows of
that index from the committed fallback file data/tickers/universe_snapshot.csv.

Run this file directly to refresh the snapshot file:
    python -m data_pipeline.tickers
"""

import io
import logging

import pandas as pd
import requests

import config

logger = logging.getLogger(__name__)

# Columns of the universe table.
UNIVERSE_COLUMNS = ["ticker", "name", "region", "country", "source_index", "index_sector"]


# ---------------------------------------------------------------------------
# Reading Wikipedia
# ---------------------------------------------------------------------------

def read_wikipedia_tables(url):
    """Download a Wikipedia page and return all HTML tables on it as DataFrames."""
    response = requests.get(url, headers=config.HTTP_HEADERS, timeout=config.HTTP_TIMEOUT_SECONDS)
    response.raise_for_status()
    return pd.read_html(io.StringIO(response.text))


def find_table(tables, required_columns):
    """Return the first table that has all the required column names.

    We search by column names instead of using a fixed table number, because
    the order of tables on a Wikipedia page can change.
    """
    for table in tables:
        column_names = [str(column) for column in table.columns]
        if all(required in column_names for required in required_columns):
            return table
    raise ValueError(f"No table with columns {required_columns} found")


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
    rows["region"] = ["Switzerland" if country == "Switzerland" else "Europe" for country in table["Country"]]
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


def parse_source_table(index_name, table):
    """Call the right parse function for an index."""
    if index_name.startswith("S&P"):
        return parse_sp_table(table, index_name)
    if index_name == "STOXX 600":
        return parse_stoxx_table(table, index_name)
    if index_name == "SPI":
        return parse_spi_table(table, index_name)
    raise ValueError(f"Unknown index {index_name}")


# ---------------------------------------------------------------------------
# Snapshot fallback
# ---------------------------------------------------------------------------

def load_snapshot():
    """Read the committed fallback ticker list (empty table if it does not exist)."""
    if not config.UNIVERSE_SNAPSHOT_FILE.exists():
        return pd.DataFrame(columns=UNIVERSE_COLUMNS)
    return pd.read_csv(config.UNIVERSE_SNAPSHOT_FILE)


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
    """Download one index from Wikipedia; if that fails use the snapshot rows."""
    try:
        tables = read_wikipedia_tables(source["url"])
        table = find_table(tables, source["required_columns"])
        rows = parse_source_table(index_name, table)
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
        first["index_sector"] = sectors.iloc[0] if len(sectors) > 0 else None
        merged_rows.append(first)
    return pd.DataFrame(merged_rows).reset_index(drop=True)


def build_universe():
    """Build the full universe table (one row per Yahoo ticker).

    Returns (universe DataFrame, list of index names that used the snapshot).
    """
    snapshot = load_snapshot()
    all_rows = []
    used_snapshot_for = []
    for index_name, source in config.TICKER_SOURCES.items():
        rows, from_wikipedia = get_index_rows(index_name, source, snapshot)
        if not from_wikipedia:
            used_snapshot_for.append(index_name)
        all_rows.append(rows)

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


def save_snapshot(universe):
    """Write the universe to the committed fallback file."""
    config.TICKERS_DIR.mkdir(parents=True, exist_ok=True)
    universe.to_csv(config.UNIVERSE_SNAPSHOT_FILE, index=False)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    universe_table, snapshot_used = build_universe()
    if snapshot_used:
        print(f"WARNING: snapshot was used for {snapshot_used}; snapshot file NOT overwritten.")
    else:
        save_snapshot(universe_table)
        print(f"Saved {len(universe_table)} tickers to {config.UNIVERSE_SNAPSHOT_FILE}")
    print("\nCompanies per region:")
    print(universe_table["region"].value_counts().to_string())
    print("\nCompanies per source index combination:")
    print(universe_table["source_index"].value_counts().to_string())
