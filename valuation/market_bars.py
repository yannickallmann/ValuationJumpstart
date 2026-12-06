# AI notice: Created with the assistance of Claude Code (Anthropic).
# Reviewed and adapted by the project team.
"""
market_bars.py - the three "market" bars of the football field.

These bars do not forecast anything. They ask: what do the stock market and
comparable companies say the business is worth TODAY?

1. 52-WEEK RANGE: the lowest and highest share price of the last year, turned
   into an Enterprise Value (EV). EV = value of the whole business, for the
   shareholders AND the lenders:
       EV = market cap + debt - cash + minority interest
   The market cap at the 52-week low (high) is today's market cap x low (high)
   / today's price. (Scaling the market cap is safer than price x shares: for
   companies with several share classes the number of shares in the database
   counts only one class.) Minority interest is added because the EBITDA of the
   group includes the share of subsidiaries that belongs to other owners.
   Only possible for listed companies.

2. INDUSTRY MULTIPLE ("trading comparables"): how many times its EBITDA the
   market pays for similar companies. We take the EV/EBITDA multiple of the
   peers (same industry if there are at least 8 usable peers, else same sector)
   and apply the median and the 25% / 75% quartiles to the company's EBITDA:
       EV = peer EV/EBITDA x EBITDA of the company
   All multiples are "EV today / EBITDA of the LAST FISCAL YEAR", so we
   multiply them with the company's last fiscal-year EBITDA (not the last
   twelve months), otherwise we would mix two different bases.

3. ADJUSTED MULTIPLE (ML): the peer median, adjusted by a machine-learning
   model for how the company differs from its peers (growth, margin, size,
   ...). See ml/predict_peer.py and docs/ml_peer_adjustment.md.

EV/EBITDA OR EV/REVENUE? Both multiple bars use EV/EBITDA, the classic
multiple. If the EBITDA is not positive or unusually low (e.g. one-off
write-downs), "multiple x EBITDA" means nothing, so they use EV/Revenue
instead (choose_multiple). That way loss-making companies still get a bar.

OWN PEERS: if the user chose their own peers in the Multiples tab, the app
passes them as assumptions["peer_tickers"] (a tuple of tickers). Both multiple
bars then use these peers instead of the industry / similar companies.

HOW TO READ THIS FILE
    0. choose_multiple(inputs)                  EV/EBITDA or EV/Revenue
    1. week52_bar(inputs)                       bar 1
    2. industry_peer_multiples(inputs, ...)     the peers and their median / quartiles
       industry_multiple_bar(inputs, ...)       bar 2 (uses the function above)
    3. ml_multiple_bar(inputs, ...)             bar 3
    4. analyst_targets_bar(inputs)              analyst price targets (see below)
    warning_bar() is a small helper used by all modules.

4. ANALYST PRICE TARGETS: the share price the bank analysts who follow the
   company expect in 12 months (lowest, median and highest target, from Yahoo
   Finance, data_pipeline/analysts.py), turned into an EV exactly like the
   52-week range. It is a cross-check, not our valuation: a target is a price
   in one year, not a fair value today.
Every bar is a dict {"name", "low", "mid", "high", "explanation", "details",
"warning"}; all values are Enterprise Values in the company's reporting currency.
"""

import numpy as np

import config
from data_pipeline import analysts
from ml import peer_groups as pg
from ml import predict_peer
from ml import relative_features as rf

# The industry bar goes from the 25% to the 75% quartile of the peer multiples:
# the middle half of the peers. Min / max would be driven by outliers.
QUARTILE_LOW = 0.25
QUARTILE_HIGH = 0.75

# Optional region filter for the peers, e.g. "Switzerland" (None = all regions).
REGION_FILTER = None

# Readable names of the two multiples.
MULTIPLE_NAMES = {"ev_ebitda": "EV/EBITDA", "ev_revenue": "EV/Revenue"}


def warning_bar(name, text):
    """A bar that could not be computed: no values, only a warning text."""
    return {"name": name, "low": None, "mid": None, "high": None, "explanation": text,
            "details": {}, "warning": text}


# ---------------------------------------------------------------------------
# 0. Which multiple?
# ---------------------------------------------------------------------------

def choose_multiple(inputs):
    """("ev_ebitda" or "ev_revenue", reason text or None).

    EV/EBITDA, unless it is not meaningful for this company:
      - the EBITDA of the last fiscal year is not positive, or
      - (listed) the EBITDA of the last twelve months is not positive, or
      - (listed) the company's own EV / EBITDA is above config.EV_EBITDA_MAX
        (100x): the EBITDA is unusually low, e.g. because of write-downs.
    """
    ebitda = inputs["ebitda"]
    if not ebitda > 0:
        return "ev_revenue", "EBITDA of the last fiscal year is not positive, so EV/Revenue is used."
    if inputs.get("is_listed"):
        ebitda_ttm = inputs.get("ebitda_ttm")
        if ebitda_ttm is not None and ebitda_ttm <= 0:
            return "ev_revenue", "EBITDA of the last twelve months is not positive, so EV/Revenue is used."
        own_multiple = inputs["enterprise_value"] / ebitda
        if own_multiple > config.EV_EBITDA_MAX:
            return "ev_revenue", (f"The company's own EV/EBITDA is {own_multiple:.0f}x (EBITDA unusually low, "
                                  f"e.g. write-downs), so EV/Revenue is used.")
    return "ev_ebitda", None


def base_value(inputs, metric):
    """The company's number the multiple is applied to: last fiscal-year EBITDA or revenue."""
    if metric == "ev_ebitda":
        return inputs["ebitda"]
    return inputs["revenue_history"][-1]


# ---------------------------------------------------------------------------
# 1. 52-week range
# ---------------------------------------------------------------------------

def week52_bar(inputs):
    """EV at the lowest, today's and the highest share price of the last 52 weeks."""
    name = "52-week trading range"
    if not inputs.get("is_listed"):
        return warning_bar(name, "Only for listed companies (a private company has no share price).")
    price, market_cap = inputs["price"], inputs["market_cap"]
    if not price > 0 or not market_cap > 0 or not inputs["low_52w"] > 0 or not inputs["high_52w"] > 0:
        return warning_bar(name, "Share price range or market cap is missing.")

    # From equity value (market cap) to enterprise value: add what belongs to
    # the other providers of capital. Cash is subtracted because a buyer of
    # the whole company would get the cash, too.
    debt_cash_minorities = inputs["total_debt"] - inputs["cash"] + inputs["minority_interest"]
    low = market_cap * inputs["low_52w"] / price + debt_cash_minorities
    high = market_cap * inputs["high_52w"] / price + debt_cash_minorities
    today = market_cap + debt_cash_minorities

    details = {
        "low_52w": inputs["low_52w"],
        "high_52w": inputs["high_52w"],
        "price": price,
        "market_cap": market_cap,
        "total_debt": inputs["total_debt"],
        "cash": inputs["cash"],
        "minority_interest": inputs["minority_interest"],
        "enterprise_value_today": today,
    }
    explanation = (f"Share price between {inputs['low_52w']:,.2f} and {inputs['high_52w']:,.2f} in the "
                   f"last 52 weeks (today {price:,.2f}), plus debt - cash + minority interest.")
    return {"name": name, "low": low, "mid": today, "high": high, "explanation": explanation,
            "details": details, "warning": None}


# ---------------------------------------------------------------------------
# 4. Analyst price targets (placed here because it works like the 52-week range)
# ---------------------------------------------------------------------------

def analyst_targets_bar(inputs):
    """EV at the lowest, median and highest analyst price target (12 months ahead)."""
    name = "Analyst price targets (12 months)"
    if not inputs.get("is_listed"):
        return warning_bar(name, "Only for listed companies (analysts follow listed companies).")
    data = analysts.analyst_data(inputs["ticker"])
    price_then = data.get("target_price_today", np.nan)
    if not data.get("target_median", np.nan) > 0 or not price_then > 0 or not inputs["market_cap"] > 0:
        return warning_bar(name, "No analyst price targets for this company.")

    # Target / price on the same day, in the currency of the share price, so
    # the currency of the target does not matter. Then as for the 52-week range:
    # market cap x (target / price) + debt - cash + minority interest.
    debt_cash_minorities = inputs["total_debt"] - inputs["cash"] + inputs["minority_interest"]
    values = {}
    for key in ["target_low", "target_median", "target_high"]:
        values[key] = inputs["market_cap"] * data[key] / price_then + debt_cash_minorities
    analysts_count = int(data.get("target_analysts", 0) or 0)
    recommendation = str(data.get("recommendation") or "n/a").replace("_", " ")

    details = {
        "target_low": data["target_low"],
        "target_median": data["target_median"],
        "target_high": data["target_high"],
        "price_on_target_date": price_then,
        "analysts": analysts_count,
        "recommendation": recommendation,
        "date": data.get("targets_date"),
    }
    explanation = (f"{analysts_count} analysts expect a share price between {data['target_low']:,.2f} and "
                   f"{data['target_high']:,.2f} in 12 months (median {data['target_median']:,.2f}; price on "
                   f"that day {price_then:,.2f}; average recommendation: {recommendation}), plus debt - "
                   f"cash + minority interest. A target is a price in one year, not a value today.")
    return {"name": name, "low": values["target_low"], "mid": values["target_median"],
            "high": values["target_high"], "explanation": explanation, "details": details, "warning": None}


# ---------------------------------------------------------------------------
# 2. Industry multiple
# ---------------------------------------------------------------------------

def industry_peer_multiples(inputs, metric="ev_ebitda", region_filter=None, peer_tickers=None):
    """The industry peers of the company and the median / quartiles of their multiple.

    metric: "ev_ebitda" or "ev_revenue". The peers come from the companies
    table of ml.relative_features.get_context(): its multiples are "EV today /
    value of the last fiscal year". The company itself is never its own peer.
    peer_tickers: None = the industry peers; a list of tickers = the peers the
    user chose in the Multiples tab (only those with a usable multiple count).
    """
    companies = rf.get_context()["companies"]
    universe = pg.peer_universe(companies, metric)      # positive, plausible multiples, no banks
    exclude_ticker = inputs.get("ticker")
    exclude_name = inputs.get("name") if inputs.get("is_listed") else None
    if peer_tickers is not None:
        peers = universe[universe["ticker"].isin(list(peer_tickers)) & (universe["ticker"] != exclude_ticker)]
        level = "your own peers"
        if len(peers) == 0:
            raise ValueError(f"none of your peers has a usable {MULTIPLE_NAMES[metric]}")
    else:
        peers, level = pg.select_peers(universe, inputs["sector"], inputs.get("industry"),
                                       region_filter=region_filter, exclude_ticker=exclude_ticker,
                                       exclude_name=exclude_name)
    multiples = peers[metric]
    return {
        "metric": metric,
        "median": float(multiples.median()),
        "quartile_low": float(multiples.quantile(QUARTILE_LOW)),
        "quartile_high": float(multiples.quantile(QUARTILE_HIGH)),
        "peer_count": int(len(peers)),
        "peer_group": pg.describe_level(level, inputs["sector"], inputs.get("industry")),
        "peers": pg.peer_list(peers, metric),
    }


def industry_multiple_bar(inputs, assumptions=None):
    """EV = peer multiple (25% quartile, median, 75% quartile) x last fiscal-year EBITDA (or revenue)."""
    if assumptions is None:
        assumptions = {}
    metric, reason = choose_multiple(inputs)
    # The user's own peers from the Multiples tab (a tuple of tickers), or None.
    peer_tickers = assumptions.get("peer_tickers")
    name = f"Industry {MULTIPLE_NAMES[metric]} (peer quartiles)"
    if peer_tickers is not None:
        name = f"Industry {MULTIPLE_NAMES[metric]} (your own peers, quartiles)"
    value = base_value(inputs, metric)
    if not value > 0:
        return warning_bar(name, "Revenue of the last fiscal year is not positive: no multiple is meaningful.")

    peers = industry_peer_multiples(inputs, metric, assumptions.get("region_filter", REGION_FILTER), peer_tickers)
    warnings = []
    if reason:
        warnings.append(reason)
    if peers["peer_count"] < pg.MIN_PEERS:
        warnings.append(f"Only {peers['peer_count']} peers: the median is not reliable.")

    details = dict(peers)
    details["base_value"] = value
    explanation = (f"Peers: {peers['peer_group']} ({peers['peer_count']} companies). Median "
                   f"{MULTIPLE_NAMES[metric]} {peers['median']:.1f}x, range = 25%-75% quartile "
                   f"{peers['quartile_low']:.1f}x - {peers['quartile_high']:.1f}x, applied to the last fiscal year.")
    return {
        "name": name,
        "low": peers["quartile_low"] * value,
        "mid": peers["median"] * value,
        "high": peers["quartile_high"] * value,
        "explanation": explanation,
        "details": details,
        "warning": " ".join(warnings) or None,
    }


# ---------------------------------------------------------------------------
# 3. ML-adjusted multiple
# ---------------------------------------------------------------------------

def ml_multiple_bar(inputs, assumptions=None):
    """EV = ML-adjusted multiple (adjusted, low, high) x last fiscal-year EBITDA (or revenue)."""
    if assumptions is None:
        assumptions = {}
    metric, reason = choose_multiple(inputs)
    # The user's own peers from the Multiples tab (a tuple of tickers), or None.
    # The ML model then starts from the median of these peers and adjusts it for
    # how the company differs from THEM (same model, other peers).
    peer_tickers = assumptions.get("peer_tickers")
    name = f"Adjusted {MULTIPLE_NAMES[metric]} (ML, experimental)"
    if peer_tickers is not None:
        name = f"Adjusted {MULTIPLE_NAMES[metric]} (ML, your own peers)"
        peer_tickers = list(peer_tickers)
    value = base_value(inputs, metric)
    if not value > 0:
        return warning_bar(name, "Revenue of the last fiscal year is not positive: no multiple is meaningful.")

    region_filter = assumptions.get("region_filter", REGION_FILTER)
    if inputs.get("is_listed"):
        result = predict_peer.adjusted_multiple(inputs["ticker"], metric=metric, region_filter=region_filter,
                                                peer_tickers=peer_tickers)
    else:
        result = predict_peer.adjusted_multiple(inputs=inputs, metric=metric, region_filter=region_filter,
                                                peer_tickers=peer_tickers)
    if np.isnan(result["adjusted"]):
        return warning_bar(name, "The ML model gave no multiple (no peers found).")

    details = {
        "metric": metric,
        "peer_median_multiple": result["peer_median"],
        "adjusted_multiple": result["adjusted"],
        "low_multiple": result["low"],
        "high_multiple": result["high"],
        "peer_group": result["peer_group"],
        "peer_method": result["peer_method"],
        "waterfall": result["contributions"],
        "peers": result["peers"],
        "base_value": value,
    }
    warnings = []
    if reason:
        warnings.append(reason)
    warnings.extend(result["warnings"])
    peers_text = "similar companies" if peer_tickers is None else "of your own peers"
    explanation = (f"Median of {result['peer_count']} {peers_text} {result['peer_median']:.1f}x, adjusted "
                   f"by the ML model to {result['adjusted']:.1f}x; range {result['low']:.1f}x - "
                   f"{result['high']:.1f}x (typical model error), applied to the last fiscal year.")
    return {
        "name": name,
        "low": result["low"] * value,
        "mid": result["adjusted"] * value,
        "high": result["high"] * value,
        "explanation": explanation,
        "details": details,
        "warning": " ".join(warnings) or None,
    }
