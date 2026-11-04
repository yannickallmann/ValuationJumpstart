"""
peer_groups.py - which companies are the "peers" (comparable companies) of a company.

A PEER GROUP is a set of similar listed companies. In a "comparable companies"
(comps) valuation we look at how the market values the peers, e.g. their median
EV/EBITDA multiple, and apply it to the company we want to value.

Our rule (the SAME rule is used by the app and by the ML training):
    1. same Yahoo INDUSTRY (e.g. "Packaged Foods"), if there are at least
       MIN_PEERS usable peers in it,
    2. otherwise the same SECTOR (e.g. "Consumer Defensive"),
    3. otherwise all usable companies (only happens with a tiny database).
Optionally a region filter (e.g. only Swiss peers) is applied first; if the
region-filtered group is too small, we fall back to all regions.

"Usable" depends on what we look at:
    multiple  rows with usable_for_multiples (no banks/insurers, EBITDA > 0,
              plausible EV/EBITDA) -> value column ev_ebitda
    beta      rows with an unlevered beta from at least 36 months of prices,
              no banks/insurers -> value column beta_unlevered
In both cases only the PRIMARY listing of a company (is_primary_listing) is
used: a company with two share classes (GOOG / GOOGL) must not be its own peer.

LEAVE-ONE-OUT (LOO): to test the ML model fairly, the peer median of a listed
company must NOT include the company itself (otherwise its own multiple is
part of the "prediction" and the test is too easy). loo_peer_table() computes
such a peer median for every company. For a new or private company there is
nothing to exclude.

Example:
    from data_pipeline.load_data import load_companies
    from ml import peer_groups as pg
    universe = pg.peer_universe(load_companies(), "multiple")
    peers, level = pg.select_peers(universe, "Consumer Defensive", "Packaged Foods",
                                   exclude_ticker="NESN.SW")
    peers["ev_ebitda"].median()
"""

import numpy as np
import pandas as pd

import config

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

# Minimum number of usable peers for a peer group. Fewer peers -> the median
# is too random, so we use the broader group (industry -> sector -> all).
MIN_PEERS = 8

# The value we compare for each kind of peer analysis.
VALUE_COLUMN = {
    "multiple": "ev_ebitda",
    "beta": "beta_unlevered",
}

# Columns shown in the peer list (Comps tab of the app), if they exist.
PEER_LIST_COLUMNS = [
    "ticker", "name", "region", "country", "sector", "industry",
    "ev_ebitda", "beta_unlevered", "beta_adjusted", "debt_to_equity_market",
    "ebitda_margin", "revenue_growth_1y", "revenue_usd", "market_cap_usd",
]


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def true_flag(series):
    """A True/False column of the CSV as booleans (it can be read as bool or as text)."""
    return series.astype(str).str.strip().str.lower() == "true"


def is_missing_text(value):
    """True if a category text (sector, industry, region) is missing."""
    return value is None or (isinstance(value, float) and np.isnan(value)) or str(value).strip() == ""


def as_region_list(region_filter):
    """None -> None, "Switzerland" -> ["Switzerland"], ["US", "Europe"] stays a list."""
    if region_filter is None or (isinstance(region_filter, (list, tuple, set)) and len(region_filter) == 0):
        return None
    if isinstance(region_filter, str):
        return [region_filter]
    return list(region_filter)


# ---------------------------------------------------------------------------
# Which companies can be peers
# ---------------------------------------------------------------------------

def peer_universe(companies, kind):
    """All companies that can be used as peers for kind = "multiple" or "beta".

    multiple: usable_for_multiples is True (this already excludes banks and
              insurers, negative EBITDA and EV/EBITDA above config.EV_EBITDA_MAX).
    beta:     beta_unlevered is there, beta_months >= config.BETA_MIN_MONTHS,
              no banks/insurers (beta_unlevered is empty for them anyway).
    """
    if kind == "multiple":
        keep = true_flag(companies["usable_for_multiples"]) & (companies["ev_ebitda"] > 0)
    elif kind == "beta":
        if "beta_unlevered" not in companies.columns:
            return companies.iloc[0:0].copy()          # database without beta columns
        keep = (companies["beta_unlevered"].notna()
                & (companies["beta_months"] >= config.BETA_MIN_MONTHS)
                & ~true_flag(companies["is_bank_or_insurance"]))
    else:
        raise ValueError(f"kind must be 'multiple' or 'beta', not {kind!r}")
    # Some companies are listed with two share classes (GOOG / GOOGL, RO.SW / ROP.SW).
    # Only the primary listing is used, otherwise a company would be its own peer
    # under another ticker.
    if "is_primary_listing" in companies.columns:
        keep = keep & true_flag(companies["is_primary_listing"])
    keep = keep & companies["sector"].notna()
    return companies[keep].reset_index(drop=True)


# ---------------------------------------------------------------------------
# The peer rule
# ---------------------------------------------------------------------------

def select_peers(universe, sector, industry=None, region_filter=None, exclude_ticker=None,
                 exclude_name=None, min_peers=MIN_PEERS):
    """Choose the peers of one company. Returns (peers table, level text).

    universe:       output of peer_universe()
    sector, industry: of the company we value (industry may be missing)
    region_filter:  None (all regions), a region ("Switzerland") or a list of regions
    exclude_ticker: the company itself, so that it is not its own peer (leave-one-out)
    exclude_name:   the company's name: also removes its other share class (GOOG
                    when we value GOOGL)

    The levels are tried in this order, the first with >= min_peers peers wins:
        industry + region filter, sector + region filter   (only with a region filter)
        industry, sector                                    (all regions)
        all usable companies
    The level text says which one was used, e.g. "industry" or "sector (Switzerland)".
    """
    candidates = universe
    if exclude_ticker is not None:
        candidates = candidates[candidates["ticker"] != exclude_ticker]
    if not is_missing_text(exclude_name):
        candidates = candidates[candidates["name"] != exclude_name]

    regions = as_region_list(region_filter)
    levels = []
    if regions is not None:
        in_region = candidates["region"].isin(regions)
        region_text = ", ".join(regions)
        if not is_missing_text(industry):
            levels.append((f"industry ({region_text})", in_region & (candidates["industry"] == industry)))
        levels.append((f"sector ({region_text})", in_region & (candidates["sector"] == sector)))
    if not is_missing_text(industry):
        levels.append(("industry", candidates["industry"] == industry))
    levels.append(("sector", candidates["sector"] == sector))

    for level, mask in levels:
        if mask.sum() >= min_peers:
            return candidates[mask], level
    return candidates, "all companies"


def peer_list(peers, kind):
    """The peers as a list of dicts (for the Comps tab), sorted by the compared value."""
    columns = [column for column in PEER_LIST_COLUMNS if column in peers.columns]
    table = peers[columns].sort_values(VALUE_COLUMN[kind], ascending=False)
    table = table.replace({np.nan: None})
    return table.to_dict("records")


def describe_level(level, sector, industry):
    """Readable name of the peer group, e.g. 'industry Packaged Foods' or 'sector Technology'."""
    if level.startswith("industry"):
        return f"{level.replace('industry', 'industry ' + str(industry), 1)}"
    if level.startswith("sector"):
        return f"{level.replace('sector', 'sector ' + str(sector), 1)}"
    return level


# ---------------------------------------------------------------------------
# Leave-one-out peer medians for every company (for the training)
# ---------------------------------------------------------------------------

def loo_peer_table(universe, kind, region_filter=None):
    """Peer median of every company in the universe, WITHOUT the company itself.

    Returns a table with one row per company (same order as universe):
        ticker, peer_median, peer_level, peer_count, peer_tickers (list),
        sector_median (LOO median of the whole sector, a baseline),
    """
    value = VALUE_COLUMN[kind]
    rows = []
    for _, company in universe.iterrows():
        peers, level = select_peers(universe, company["sector"], company.get("industry"),
                                    region_filter=region_filter, exclude_ticker=company["ticker"],
                                    exclude_name=company.get("name"))
        same_sector = universe[(universe["sector"] == company["sector"])
                               & (universe["ticker"] != company["ticker"])
                               & (universe["name"] != company.get("name"))]
        rows.append({
            "ticker": company["ticker"],
            "peer_median": float(peers[value].median()) if len(peers) else np.nan,
            "peer_level": level.split(" (")[0],
            "peer_count": int(len(peers)),
            "peer_tickers": list(peers["ticker"]),
            "sector_median": float(same_sector[value].median()) if len(same_sector) else np.nan,
        })
    return pd.DataFrame(rows)
