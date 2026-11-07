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

"Usable" depends on what we look at (kind):
    ev_ebitda   EV/EBITDA > 0 and plausible (EBITDA > 0), no banks/insurers
                ("multiple" is an old name for the same)
    ev_revenue  EV/Revenue > 0 and plausible (revenue > 0), no banks/insurers.
                Loss-making companies are included: that is why EV/Revenue is
                useful for companies with negative EBITDA.
    beta        rows with an unlevered beta from at least 36 months of prices,
                no banks/insurers -> value column beta_unlevered
The same rule (usable_mask) is used for the yearly multiples of the training
panel (panel.py) and for today's multiples in the app.

The industry rule is one of two peer methods. The other one, "similarity",
takes the most similar companies by business description and financials
(similarity_peers.py).
In both cases only the PRIMARY listing of a company (is_primary_listing) is
used: a company with two share classes (GOOG / GOOGL) must not be its own peer.

LEAVE-ONE-OUT (LOO): to test the ML model fairly, the peer median of a listed
company must NOT include the company itself (otherwise its own multiple is
part of the "prediction" and the test is too easy). panel.py computes such a
peer median for every company and fiscal year. For a new or private company
there is nothing to exclude.

Example:
    from data_pipeline.load_data import load_companies
    from ml import peer_groups as pg
    universe = pg.peer_universe(load_companies(), "ev_ebitda")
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
    "ev_ebitda": "ev_ebitda",
    "ev_revenue": "ev_revenue",
    "beta": "beta_unlevered",
}

# The two multiples. "positive" = the column that must be > 0 (EV/EBITDA needs
# a positive EBITDA; EV/Revenue only a positive revenue), "max" = largest
# plausible value (larger values are almost always data errors or companies
# with almost no EBITDA / revenue).
MULTIPLES = {
    "ev_ebitda": {"value": "ev_ebitda", "positive": "ebitda", "max": config.EV_EBITDA_MAX,
                  "name": "EV/EBITDA"},
    "ev_revenue": {"value": "ev_revenue", "positive": "revenue", "max": getattr(config, "EV_REVENUE_MAX", 50.0),
                   "name": "EV/Revenue"},
}

# Possible column names of the flags of the data pipeline (the first one that
# exists is used; if none exists the flag is not checked).
USABLE_COLUMNS = {
    "ev_ebitda": ["usable_for_ev_ebitda", "usable_for_multiples"],
    "ev_revenue": ["usable_for_ev_revenue"],
}
PLAUSIBLE_COLUMNS = {
    "ev_ebitda": ["ev_ebitda_plausible"],
    "ev_revenue": ["ev_revenue_plausible"],
}

# Columns shown in the peer list (Comps tab of the app), if they exist.
PEER_LIST_COLUMNS = [
    "ticker", "name", "region", "country", "sector", "industry", "similarity", "text_similarity",
    "ev_ebitda", "ev_revenue", "beta_unlevered", "beta_adjusted", "debt_to_equity_market",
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


def first_column(table, names):
    """The first of the column names that exists in the table (None if none)."""
    for name in names:
        if name in table.columns:
            return name
    return None


def flag(table, names, default):
    """A True/False flag column (the first existing name), or `default` for all rows."""
    column = first_column(table, names)
    if column is None:
        return pd.Series(default, index=table.index)
    return true_flag(table[column])


def multiple_kind(kind):
    """'multiple' is the old name of 'ev_ebitda'."""
    return "ev_ebitda" if kind == "multiple" else kind


# ---------------------------------------------------------------------------
# Which companies can be peers
# ---------------------------------------------------------------------------

def usable_mask(table, kind, drop_flagged=True):
    """Which rows have a usable multiple (kind = "ev_ebitda" or "ev_revenue"). Numpy True/False array.

    - the usable / plausible flags of the data pipeline (if the columns exist),
    - multiple > 0 and <= the maximum, the needed value (EBITDA / revenue) > 0,
    - primary listing only (no second share class), no banks / insurers, sector known,
    - drop_flagged=True: also leave out rows with a currency mismatch or a failed
      share count check (columns currency_mismatch / shares_check_ok of the
      yearly multiples; companies.csv does not have them).
    """
    info = MULTIPLES[multiple_kind(kind)]
    value = pd.to_numeric(table[info["value"]], errors="coerce")
    keep = (value > 0) & (value <= info["max"])
    if info["positive"] in table.columns:
        keep &= pd.to_numeric(table[info["positive"]], errors="coerce") > 0
    keep &= flag(table, USABLE_COLUMNS[multiple_kind(kind)], True)
    keep &= flag(table, PLAUSIBLE_COLUMNS[multiple_kind(kind)], True)
    keep &= flag(table, ["is_primary_listing"], True)
    keep &= ~flag(table, ["is_bank_or_insurance"], False)
    keep &= table["sector"].notna()
    if drop_flagged:
        keep &= ~flag(table, ["currency_mismatch"], False)
        keep &= flag(table, ["shares_check_ok"], True)
    return keep.to_numpy()


def snapshot_usable(companies, kind):
    """Which companies have a usable multiple TODAY (numpy True/False array).

    companies: companies.csv (revenue_ttm / ebitda_ttm are used if there are
    no revenue / ebitda columns) or the output of fiscal_year_multiples().
    """
    table = companies.copy()
    if "revenue" not in table.columns:
        table["revenue"] = table.get("revenue_ttm")
    if "ebitda" not in table.columns:
        table["ebitda"] = table.get("ebitda_ttm")
    return usable_mask(table, kind, drop_flagged=False)


def fiscal_year_multiples(companies, multiples_history, fx_rates):
    """companies.csv with today's multiples on the basis of the LAST FISCAL YEAR:

        ev_ebitda  = enterprise value today / EBITDA of the newest fiscal year
        ev_revenue = enterprise value today / revenue of the newest fiscal year

    Why: the ML features (margin, net debt / EBITDA, growth, ...) are computed
    from the fiscal-year statements, and the model was trained on multiples
    "EV at year end / EBITDA of that year". Yahoo's ev_ebitda in companies.csv
    uses the EBITDA of the last twelve months (TTM), which often differs a lot
    from the fiscal-year EBITDA (for half of the companies by more than about
    15%). With the TTM multiples the ML adjustment did NOT help (see
    docs/ml_learning_log.md), with fiscal-year multiples it does. A private
    company also types in the EBITDA of its last fiscal year.
    The TTM values are kept as ev_ebitda_ttm / ev_revenue_ttm.
    """
    table = companies.copy()
    table["ev_ebitda_ttm"] = table["ev_ebitda"]
    table["ev_revenue_ttm"] = table.get("ev_revenue")
    history = multiples_history[pd.to_numeric(multiples_history["revenue"], errors="coerce") > 0]
    newest = history.sort_values("fiscal_year").groupby("ticker").tail(1).set_index("ticker")
    newest = newest.reindex(table["ticker"])
    # History values are in the currency of the statements; convert them into
    # the reporting currency of companies.csv (the currency of enterprise_value).
    usd_per_unit = dict(zip(fx_rates["currency"], fx_rates["usd_per_unit"]))
    usd_per_unit["USD"] = 1.0
    to_usd = newest["currency"].map(usd_per_unit).to_numpy(dtype=float)
    factor = to_usd / pd.to_numeric(table["fx_to_usd"], errors="coerce").to_numpy(dtype=float)
    table["revenue"] = pd.to_numeric(newest["revenue"], errors="coerce").to_numpy() * factor
    table["ebitda"] = pd.to_numeric(newest["ebitda"], errors="coerce").to_numpy() * factor
    table["multiples_fiscal_year"] = newest["fiscal_year"].to_numpy()
    ev = pd.to_numeric(table["enterprise_value"], errors="coerce")
    table["ev_ebitda"] = np.where(table["ebitda"] > 0, ev / table["ebitda"], np.nan)
    table["ev_revenue"] = np.where(table["revenue"] > 0, ev / table["revenue"], np.nan)
    # The usable / plausible flags of companies.csv were computed with TTM values:
    # drop them, usable_mask then checks the new values itself.
    return table.drop(columns=[c for c in ["usable_for_multiples", "usable_for_ev_revenue", "ev_ebitda_plausible",
                                           "ev_revenue_plausible", "has_positive_ebitda"] if c in table.columns])


def peer_universe(companies, kind):
    """All companies of companies.csv that can be used as peers for kind =
    "ev_ebitda" (or "multiple"), "ev_revenue" or "beta".

    ev_ebitda / ev_revenue: usable_mask (no banks/insurers, positive EBITDA /
              revenue, plausible multiple).
    beta:     beta_unlevered is there, beta_months >= config.BETA_MIN_MONTHS,
              no banks/insurers (beta_unlevered is empty for them anyway).
    """
    if kind in ("multiple", "ev_ebitda", "ev_revenue"):
        keep = pd.Series(snapshot_usable(companies, kind), index=companies.index)
    elif kind == "beta":
        if "beta_unlevered" not in companies.columns:
            return companies.iloc[0:0].copy()          # database without beta columns
        keep = (companies["beta_unlevered"].notna()
                & (companies["beta_months"] >= config.BETA_MIN_MONTHS)
                & ~true_flag(companies["is_bank_or_insurance"]))
    else:
        raise ValueError(f"kind must be 'ev_ebitda', 'ev_revenue' or 'beta', not {kind!r}")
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


def peer_list(peers, kind, sort_by=None):
    """The peers as a list of dicts (for the Comps tab), sorted by the compared value
    (or by the column sort_by, e.g. "similarity")."""
    columns = [column for column in PEER_LIST_COLUMNS if column in peers.columns]
    table = peers[columns].sort_values(sort_by or VALUE_COLUMN[kind], ascending=False)
    table = table.replace({np.nan: None})
    return table.to_dict("records")


def describe_level(level, sector, industry):
    """Readable name of the peer group, e.g. 'industry Packaged Foods' or 'sector Technology'."""
    if level.startswith("industry"):
        return f"{level.replace('industry', 'industry ' + str(industry), 1)}"
    if level.startswith("sector"):
        return f"{level.replace('sector', 'sector ' + str(sector), 1)}"
    return level
