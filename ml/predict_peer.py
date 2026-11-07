"""
predict_peer.py - peer median + ML adjustment for one company (used by the app).

The models are trained by train_peer_models.py. Two functions:

    from ml.predict_peer import adjusted_multiple, adjusted_beta

    result = adjusted_multiple("NESN.SW")                         # EV/EBITDA, default peers
    result = adjusted_multiple("NESN.SW", metric="ev_revenue")    # EV/Revenue (works for loss-makers)
    result = adjusted_multiple("NESN.SW", peer_method="industry") # classic "same industry" peers
    result["peers"]          # the peer list (name, multiple, similarity, ...) for the Comps tab
    result["peer_median"]    # median multiple of the peers (Nestle itself excluded)
    result["adjusted"]       # peer median x ML adjustment
    result["low"], result["high"]   # range for the football field bar
    result["contributions"]  # waterfall: [(text, change in x), ...];
                             # peer_median + sum of the changes = adjusted (exactly)

All multiples are "enterprise value TODAY / EBITDA (revenue) of the LAST FISCAL
YEAR" (peer_groups.fiscal_year_multiples): the model was trained on this basis,
so apply the adjusted multiple to the company's last fiscal-year EBITDA (revenue).

    result = adjusted_beta("NESN.SW")
    result["peer_median"], result["adjusted"]   # UNLEVERED betas
    result["relevered_beta"]  # adjusted beta with the company's own debt (for the CAPM)

For a private company pass a dict instead of a ticker (see
relative_features.metrics_from_inputs for all keys). An optional
"description" (a few English sentences about the business) is turned into a
description vector by the saved text model; it is used to find similar peers
and as a feature. Example:

    adjusted_multiple(inputs={"name": "My AG", "sector": "Industrials",
                              "industry": "Specialty Industrial Machinery", "region": "Switzerland",
                              "description": "We build packaging machines for food companies ...",
                              "revenue_history": [80e6, 90e6, 100e6], "ebitda": 15e6, ...})

peer_method: "similarity" (the most similar companies by description and
financials, similarity_peers.py) or "industry" (same industry, else sector,
peer_groups.py). None = the method that was better in the test (saved in the
model file). region_filter="Switzerland" (or a list of regions) only uses peers
from those regions, if there are enough (else all regions). Note: the models
were trained with peers from all regions, so with a region filter the
adjustment is an approximation.

THE WATERFALL
    The Ridge model predicts an adjustment that is a SUM of one part per feature
    (see train_peer_models.ridge_contributions). The parts are grouped (growth,
    profitability, size, debt, investment, risk, business description; see
    relative_features.WATERFALL_GROUPS). For a multiple the sum is in logs, so
    the parts multiply: adjusted = median x exp(part 1) x exp(part 2) ...
    We apply the groups one after the other and write down how many "x" each
    step adds, so the steps add up exactly to the adjusted multiple:
        median 12.0x -> typical gap -0.1x -> growth +2.1x -> ... = 13.3x
    For beta the parts are simply added.

From the command line:

    python -m ml.predict_peer AAPL NESN.SW ULVR.L
"""

import sys

import joblib
import numpy as np
import pandas as pd

from data_pipeline.beta import relever_beta
from ml import peer_groups as pg
from ml import relative_features as rf
from ml import similarity_peers as sp
from ml import text_features as tf
from ml.train_peer_models import (BETA_MODEL_FILE, MULTIPLE_MODEL_FILE, ridge_contributions,
                                  value_from_target)

# Loaded model files, kept in memory: {path: (file change time, content)}.
_loaded = {}

METRIC_NAMES = {"ev_ebitda": "EV/EBITDA", "ev_revenue": "EV/Revenue", "beta": "unlevered beta"}


def load_models(path):
    """Load a saved model file (again if the file changed since the last time)."""
    if not path.exists():
        raise FileNotFoundError(
            f"{path} does not exist. Train the models first: 'python -m ml.train_all' "
            f"(or press 'Retrain model' in the app).")
    changed = path.stat().st_mtime
    if path not in _loaded or _loaded[path][0] != changed:
        _loaded[path] = (changed, joblib.load(path))
    return _loaded[path][1]


def choose_bundle(models, peer_method):
    """The bundle of one peer method (None = the default method of the model file)."""
    peer_method = peer_method or models["default_peer_method"]
    if peer_method not in ("similarity", "industry"):
        raise ValueError(f"peer_method must be 'similarity' or 'industry', not {peer_method!r}")
    return models[peer_method]


# ---------------------------------------------------------------------------
# Shared steps of both functions
# ---------------------------------------------------------------------------

def company_and_metrics(ticker, inputs, context):
    """(company info dict, metrics dict, description vector or None, warnings list)
    for a ticker or a manual-input dict."""
    if ticker is not None:
        match = context["companies"][context["companies"]["ticker"] == ticker]
        if match.empty:
            raise ValueError(f"{ticker} is not in the database")
        company = match.iloc[0].to_dict()
        vector = None
        if context["vectors"] is not None and ticker in context["vectors"].index:
            vector = context["vectors"].loc[ticker].to_numpy(dtype=float)
            if not np.abs(vector).sum() > 0:
                vector = None
        return company, context["metrics"].loc[ticker].to_dict(), vector, []

    if not inputs or pg.is_missing_text(inputs.get("sector")):
        raise ValueError("Give a ticker, or an inputs dict with at least a 'sector'.")
    company = {"ticker": None, "name": inputs.get("name", "Private company"),
               "sector": inputs.get("sector"), "industry": inputs.get("industry"),
               "region": inputs.get("region")}
    metrics = rf.metrics_from_inputs(inputs)
    vector = tf.description_vector(inputs.get("description"))
    warnings = []
    if vector is None:
        warnings.append("No business description given: similar peers are found by sector and "
                        "financials only, and the description features are treated as missing.")
        text = np.full(len(rf.TEXT_METRICS), np.nan)
    else:
        text = tf.feature_part(vector[None, :])[0]
    metrics.update(dict(zip(rf.TEXT_METRICS, text)))
    return company, metrics, vector, warnings


def similar_peers(universe, company, metrics, vector, context, settings, region_filter):
    """The k most similar companies of the universe (similarity_peers.find_peers).

    Returns (peers table with the columns similarity, text_similarity, distance; level text).
    """
    candidates = universe
    if company.get("ticker") is not None:
        candidates = candidates[(candidates["ticker"] != company["ticker"])
                                & (candidates["name"] != company.get("name"))]
    level = "similarity"
    regions = pg.as_region_list(region_filter)
    if regions is not None:
        in_region = candidates[candidates["region"].isin(regions)]
        if len(in_region) >= settings["k"]:
            candidates, level = in_region, f"similarity ({', '.join(regions)})"
    candidates = candidates.reset_index(drop=True)

    financials = sp.similarity_financials(context["metrics"].reindex(candidates["ticker"]))
    stats = sp.standardization(financials)
    candidate_z = sp.standardize(financials, stats)
    company_z = sp.standardize(sp.similarity_financials(pd.DataFrame([metrics])), stats)[0]
    if context["vectors"] is not None:
        candidate_vectors = tf.normalize_rows(np.nan_to_num(
            context["vectors"].reindex(candidates["ticker"]).to_numpy(dtype=float)))
    else:
        candidate_vectors, vector = np.zeros((len(candidates), 1)), None
    positions, distances, text_similarity = sp.find_peers(
        vector, company_z, company.get("sector"), candidate_vectors, candidate_z,
        candidates["sector"].to_numpy(dtype=object), settings)
    peers = candidates.iloc[positions].copy()
    peers["distance"] = distances
    peers["similarity"] = np.clip(1.0 - distances, 0.0, 1.0)
    peers["text_similarity"] = text_similarity if vector is not None else np.nan
    return peers, level


def peers_and_features(kind, bundle, company, metrics, vector, context, region_filter):
    """Peers (the company itself excluded), peer median and the feature row."""
    universe_kind = "beta" if kind == "beta" else bundle["target"]
    universe = pg.peer_universe(context["companies"], universe_kind)
    if bundle["peer_method"] == "similarity":
        peers, level = similar_peers(universe, company, metrics, vector, context,
                                     bundle["similarity_settings"], region_filter)
    else:
        peers, level = pg.select_peers(universe, company["sector"], company.get("industry"),
                                       region_filter=region_filter, exclude_ticker=company.get("ticker"),
                                       exclude_name=company.get("name") if company.get("ticker") else None)
    medians = rf.peer_metric_medians(context["metrics"], peers["ticker"])
    row = rf.make_feature_row(metrics, medians, company["sector"], company.get("region"),
                              "beta" if kind == "beta" else "multiple", bundle["with_text"])
    features = rf.features_to_table([row], "beta" if kind == "beta" else "multiple", bundle["with_text"])
    value_column = pg.VALUE_COLUMN["beta" if kind == "beta" else bundle["target"]]
    peer_median = float(peers[value_column].median()) if len(peers) else np.nan
    return peers, level, peer_median, features, medians


def group_text(label, metrics, features, parts):
    """Text of one waterfall group, e.g. 'growth: higher forecast revenue growth (+4.1 pp vs peers), ...'."""
    if label == "business description":
        return "business description (text model: how the description differs from the peers')"
    # Name the (at most 2) metrics with the largest effect.
    ranked = sorted(metrics, key=lambda m: -abs(parts.get(rf.feature_name(m), 0.0)))[:2]
    details = [rf.describe_difference(m, features[rf.feature_name(m)].iloc[0]) for m in ranked]
    return f"{label}: " + "; ".join(details)


def waterfall(model_kind, start, constant, parts, features, company, metrics_used):
    """The grouped steps of the waterfall: [(text, change), ...] and the end value.

    Each step is applied to the result of the previous one (multiple: x exp(part),
    beta: + part), so the changes add up exactly to end value - start.
    """
    region = company.get("region") or "unknown region"
    steps = [(f"typical gap of {company['sector']} companies ({region}) to their peer median", constant)]
    for label, group in rf.WATERFALL_GROUPS:
        group = [m for m in group if m in metrics_used]
        if group:
            total = sum(parts[rf.feature_name(m)] for m in group)
            steps.append((group_text(label, group, features, parts), total))

    value, result = start, []
    for text, part in steps:
        new_value = float(value_from_target(model_kind, value, part))
        result.append((text, new_value - value))
        value = new_value
    return result, value


def run_model(kind, bundle, ticker, inputs, region_filter):
    """The common part of adjusted_multiple and adjusted_beta. Returns (result dict, company)."""
    context = rf.get_context()
    company, metrics, vector, warnings = company_and_metrics(ticker, inputs, context)
    peers, level, peer_median, features, medians = peers_and_features(
        kind, bundle, company, metrics, vector, context, region_filter)
    model_kind = "beta" if kind == "beta" else "multiple"
    constant, parts = ridge_contributions(bundle["model"], features, bundle["numeric_features"])
    contributions, adjusted = waterfall(model_kind, peer_median, constant, parts, features, company,
                                        bundle["metrics_used"])
    if not context["with_growth"]:
        warnings.append("No growth model: forecast growth was not used.")
    if len(peers) < pg.MIN_PEERS:
        warnings.append(f"Only {len(peers)} peers: the peer median is not reliable.")

    value_column = pg.VALUE_COLUMN["beta" if kind == "beta" else bundle["target"]]
    sort_by = "similarity" if bundle["peer_method"] == "similarity" else None
    result = {
        "ticker": company.get("ticker"),
        "name": company.get("name"),
        "sector": company.get("sector"),
        "industry": company.get("industry"),
        "region": company.get("region"),
        "metric": kind,
        "metric_name": METRIC_NAMES[kind],
        "peer_method": bundle["peer_method"],
        "peer_group": pg.describe_level(level, company.get("sector"), company.get("industry")),
        "peer_level": level,
        "peer_count": int(len(peers)),
        "peer_median": peer_median,
        "peer_quartiles": ((float(peers[value_column].quantile(0.25)), float(peers[value_column].quantile(0.75)))
                           if len(peers) else (np.nan, np.nan)),
        "peers": pg.peer_list(peers, "beta" if kind == "beta" else bundle["target"], sort_by=sort_by),
        "adjusted": adjusted,
        "contributions": contributions,
        "contributions_detail": dict(parts, typical_gap=constant),
        "log_adjustment" if model_kind == "multiple" else "adjustment": constant + sum(parts.values()),
        "features": features.iloc[0].to_dict(),
        "company_metrics": metrics,
        "peer_metric_medians": medians,
        "warnings": warnings,
        "model_trained_at": bundle["trained_at"],
    }
    return result, company


# ---------------------------------------------------------------------------
# Multiples (EV/EBITDA and EV/Revenue)
# ---------------------------------------------------------------------------

def adjusted_multiple(ticker=None, inputs=None, metric="ev_ebitda", peer_method=None, region_filter=None):
    """Peer median multiple x ML adjustment for a listed company (ticker) or a private one (inputs).

    metric: "ev_ebitda" or "ev_revenue". peer_method: "similarity", "industry" or
    None (the default of the model file). Returns a dict with: peers,
    peer_median, adjusted (also as adjusted_multiple), low, high (range of the
    football field bar), contributions = [(text, change in x), ...]
    (peer_median + sum of the changes = adjusted), actual_multiple (listed
    companies), warnings, and more.
    """
    if metric not in ("ev_ebitda", "ev_revenue"):
        raise ValueError(f"metric must be 'ev_ebitda' or 'ev_revenue', not {metric!r}")
    bundle = choose_bundle(load_models(MULTIPLE_MODEL_FILE)[metric], peer_method)
    result, company = run_model(metric, bundle, ticker, inputs, region_filter)

    if str(company.get("is_bank_or_insurance")).strip().lower() == "true":
        result["warnings"].append("Banks and insurers are valued with other multiples (P/E, P/B): "
                                  "EV multiples are not meaningful for them.")
    if metric == "ev_ebitda":
        source = company if ticker is not None else (inputs or {})
        ebitda = rf.to_number(source.get("ebitda"))
        ebitda_ttm = rf.to_number(source.get("ebitda_ttm"))      # last twelve months (listed companies)
        if ebitda <= 0:
            result["warnings"].append("EBITDA is not positive: EV/EBITDA is not meaningful, "
                                      "use metric='ev_revenue'.")
        elif ebitda_ttm <= 0:
            result["warnings"].append("EBITDA of the last twelve months is not positive (the last fiscal "
                                      "year was still positive): EV/EBITDA is not meaningful, "
                                      "use metric='ev_revenue'.")
    q = bundle["residual_quantiles"]
    adjusted = result["adjusted"]
    result.update({
        "adjusted_multiple": adjusted,
        "low": adjusted * float(np.exp(q["q25"])),
        "high": adjusted * float(np.exp(q["q75"])),
        # Listed companies: today's EV / last fiscal year (the basis of the model and of the
        # peer multiples) and Yahoo's EV / last twelve months (TTM) for information.
        "actual_multiple": rf.to_number(company.get(metric)) if ticker is not None else None,
        "actual_multiple_ttm": rf.to_number(company.get(f"{metric}_ttm")) if ticker is not None else None,
        "basis": "enterprise value today / value of the last fiscal year",
    })
    return result


# ---------------------------------------------------------------------------
# Beta
# ---------------------------------------------------------------------------

def adjusted_beta(ticker=None, inputs=None, peer_method=None, region_filter=None):
    """Peer median unlevered beta + ML adjustment, and the relevered beta of the company.

    Returns a dict with: peer_median (unlevered), adjusted (unlevered, also as
    adjusted_beta), low, high, contributions = [(text, change in beta), ...],
    debt_to_equity, tax_rate, relevered_beta (adjusted beta with the company's
    own debt: beta x (1 + (1 - tax) x D/E), the beta for the CAPM),
    relevered_low, relevered_high, relevered_peer_median, actual betas (listed
    companies), warnings.

    For a private company give inputs["debt_to_equity"] (debt / equity value,
    e.g. a target capital structure) and inputs["tax_rate"].
    """
    bundle = choose_bundle(load_models(BETA_MODEL_FILE), peer_method)
    result, company = run_model("beta", bundle, ticker, inputs, region_filter)
    if str(company.get("is_bank_or_insurance")).strip().lower() == "true":
        result["warnings"].append("Banks and insurers are not in the beta model (their debt is part of the business).")

    q = bundle["residual_quantiles"]
    adjusted = result["adjusted"]
    low, high = adjusted + q["q25"], adjusted + q["q75"]
    source = company if ticker is not None else (inputs or {})
    debt_to_equity = rf.to_number(source.get("debt_to_equity_market" if ticker is not None else "debt_to_equity"))
    tax_rate = rf.to_number(source.get("tax_rate"))
    if np.isnan(debt_to_equity):
        result["warnings"].append("No debt / equity ratio: the relevered beta is missing.")
    result.update({
        "adjusted_beta": adjusted,
        "low": low,
        "high": high,
        "debt_to_equity": debt_to_equity,
        "tax_rate": tax_rate,
        "relevered_beta": relever_beta(adjusted, debt_to_equity, tax_rate),
        "relevered_low": relever_beta(low, debt_to_equity, tax_rate),
        "relevered_high": relever_beta(high, debt_to_equity, tax_rate),
        "relevered_peer_median": relever_beta(result["peer_median"], debt_to_equity, tax_rate),
        "actual_beta_unlevered": company.get("beta_unlevered") if ticker is not None else None,
        "actual_beta_adjusted": company.get("beta_adjusted") if ticker is not None else None,
    })
    return result


# ---------------------------------------------------------------------------
# Printing
# ---------------------------------------------------------------------------

def format_waterfall(result):
    """The waterfall as readable text lines."""
    is_beta = result["metric"] == "beta"
    unit, digits = ("", 3) if is_beta else ("x", 2)
    lines = [f"  peer median {result['metric_name']} ({result['peer_group']}, {result['peer_count']} peers): "
             f"{result['peer_median']:.{digits}f}{unit}"]
    for text, change in result["contributions"]:
        lines.append(f"    {change:+.{digits}f}{unit}  {text}")
    lines.append(f"  = adjusted {result['adjusted']:.{digits}f}{unit} "
                 f"(range {result['low']:.{digits}f}{unit} - {result['high']:.{digits}f}{unit})")
    return lines


def format_peers(result, top=10):
    """The first peers as readable text lines."""
    value = {"beta": "beta_unlevered"}.get(result["metric"], result["metric"])
    lines = []
    for peer in result["peers"][:top]:
        similarity = f" sim {peer['similarity']:.2f}" if peer.get("similarity") is not None else ""
        number = peer.get(value)
        lines.append(f"    {peer['ticker']:10s} {str(peer['name'])[:32]:32s} {number:7.2f}{similarity}"
                     if number is not None else f"    {peer['ticker']:10s} {peer['name']}")
    return lines


if __name__ == "__main__":
    for name in sys.argv[1:] or ["AAPL", "NESN.SW", "ULVR.L"]:
        try:
            results = [adjusted_multiple(name), adjusted_multiple(name, metric="ev_revenue"), adjusted_beta(name)]
        except (ValueError, KeyError) as error:
            print(f"{name}: {error}")
            continue
        for result in results:
            actual = result.get("actual_multiple", result.get("actual_beta_unlevered"))
            print(f"\n{name} {result['name']} - {result['metric_name']}, actual {actual}, "
                  f"peers: {result['peer_method']}")
            print("\n".join(format_waterfall(result)))
            print("\n".join(format_peers(result, top=5)))
            for warning in result["warnings"]:
                print(f"  warning: {warning}")
