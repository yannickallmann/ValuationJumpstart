# AI notice: Created with the assistance of Claude Code (Anthropic).
# Reviewed and adapted by the project team.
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
"description" (a few English sentences about the business) is used to find
similar peers and as a feature. Example:

    adjusted_multiple(inputs={"name": "My AG", "sector": "Industrials",
                              "industry": "Specialty Industrial Machinery", "region": "Switzerland",
                              "description": "We build packaging machines for food companies ...",
                              "revenue_history": [80e6, 90e6, 100e6], "ebitda": 15e6, ...})

peer_method: "similarity" (the most similar companies by description and
financials) or "industry" (same industry, else sector). None = the method that
was better in the test (saved in the model file).
description="..." (listed companies, optional): use this text instead of the
stored business description, e.g. a description the user edited in the app.
It changes the similar peers and the description features. None (the default)
keeps the stored description, so the results stay exactly the same.
region_filter="Switzerland" (or a list of regions) only uses peers from those
regions, if there are enough (else all regions). Note: the models were trained
with peers from all regions, so with a region filter the adjustment is an
approximation.

HOW TO READ THIS FILE
    The work is done in run_model(), in five steps:
        1. the company and its metrics      company_and_metrics()
        2. its peers                         similar_peers() or peer_groups.select_peers()
        3. the features                      company metrics - peer medians
        4. the model's adjustment            split into one part per feature
        5. the waterfall                     waterfall()
    adjusted_multiple() and adjusted_beta() call run_model() and add what is
    special for a multiple (the range) or a beta (relevering).

From the command line:

    python -m ml.predict_peer AAPL NESN.SW ULVR.L
"""

import sys

import joblib
import numpy as np
import pandas as pd

from data_pipeline.beta import relever_beta
from ml import growth_features as gf
from ml import peer_groups as pg
from ml import relative_features as rf
from ml import similarity_peers as sp
from ml import text_features as tf
from ml.train_peer_models import (BETA_MODEL_FILE, MULTIPLE_MODEL_FILE, TARGET_NAMES, ridge_contributions,
                                  value_from_target)

# Loaded model files, kept in memory: {path: (file change time, content)}.
_loaded = {}


def load_bundle(path, metric, peer_method):
    """The saved model ("bundle": the Ridge model plus what belongs to it) for one
    metric and peer method. The file is read again if it changed since the last time.

    peer_method None = the default method of the model file.
    """
    if not path.exists():
        raise FileNotFoundError(f"{path} does not exist. Train the models first: 'python -m ml.train_all'.")
    changed = path.stat().st_mtime
    if path not in _loaded or _loaded[path][0] != changed:
        _loaded[path] = (changed, joblib.load(path))
    models = _loaded[path][1]
    if metric != "beta":
        models = models[metric]             # the multiples file holds both multiples
    peer_method = peer_method or models["default_peer_method"]
    if peer_method not in ("similarity", "industry"):
        raise ValueError(f"peer_method must be 'similarity' or 'industry', not {peer_method!r}")
    return models[peer_method]


# ---------------------------------------------------------------------------
# Step 1: the company and its metrics
# ---------------------------------------------------------------------------

def company_and_metrics(ticker, inputs, context, description=None):
    """For a ticker or a manual-input dict: (company info dict, metrics dict,
    description vector or None, list of warnings).

    description: only for a listed company, a text that replaces its stored
    description (None = the stored one)."""
    if ticker is not None:
        # A listed company: everything is already in the context (the database).
        match = context["companies"][context["companies"]["ticker"] == ticker]
        if match.empty:
            raise ValueError(f"{ticker} is not in the database")
        company = match.iloc[0].to_dict()
        metrics = context["metrics"].loc[ticker].to_dict()
        if description is None:
            vector = None
            if context["vectors"] is not None and ticker in context["vectors"].index:
                vector = context["vectors"].loc[ticker].to_numpy(dtype=float)
                if not np.abs(vector).sum() > 0:
                    vector = None                   # a vector of zeros = no description
            return company, metrics, vector, []
        # The user wrote another description: it is turned into numbers below,
        # exactly like the description of a private company.
    else:
        # A private company: compute the metrics from what was typed in.
        if not inputs or pg.is_missing_text(inputs.get("sector")):
            raise ValueError("Give a ticker, or an inputs dict with at least a 'sector'.")
        company = {"ticker": None, "name": inputs.get("name", "Private company"),
                   "sector": inputs.get("sector"), "industry": inputs.get("industry"),
                   "region": inputs.get("region")}
        metrics = rf.metrics_from_inputs(inputs)
        description = inputs.get("description")

    vector = tf.description_vector(description)
    warnings = []
    if vector is None:
        warnings.append("No business description given: similar peers are found by sector and "
                        "financials only, and the description features are treated as missing.")
        text = np.full(len(rf.TEXT_METRICS), np.nan)
    else:
        text = tf.feature_part(vector[None, :])[0]
    metrics.update(dict(zip(rf.TEXT_METRICS, text)))
    return company, metrics, vector, warnings


# ---------------------------------------------------------------------------
# Step 2: similarity peers (industry peers: peer_groups.select_peers)
# ---------------------------------------------------------------------------

def similar_peers(universe, company, metrics, vector, context, settings, region_filter):
    """The k most similar companies of the universe (similarity_peers.find_peers).

    Returns (peers table, level text, all candidates). The peers table has the
    columns similarity, text_similarity, distance and the parts of the distance
    (see distance_parts_for_app). "All candidates" has the text distance and the
    financial distance of EVERY company that could be a peer, for the map in the app.
    """
    # Who can be a peer: everybody except the company itself (and its other share class).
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

    # The two things the distance compares: standardized financials and description vectors.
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

    # For the app: what made each company close or far (both parts of the distance).
    parts = distance_parts_for_app(vector, company_z, company.get("sector"), candidate_vectors, candidate_z,
                                   candidates["sector"].to_numpy(dtype=object), settings)
    for column, values in parts.items():
        peers[column] = values[positions]
    all_candidates = pd.DataFrame({"ticker": candidates["ticker"], "name": candidates["name"],
                                   "text_distance": parts["text_distance"],
                                   "financial_distance": parts["financial_distance"]})
    return peers, level, all_candidates


def distance_parts_for_app(vector, company_z, company_sector, candidate_vectors, candidate_z,
                           candidate_sectors, settings):
    """The parts of the distance to every candidate, so the app can show WHY a peer was chosen.

    Same formula as similarity_peers.combine:
        distance = text_weight x text distance + (1 - text_weight) x financial distance
                 + sector_penalty x (1 if another sector)
    Returns a dict of arrays (one value per candidate):
        text_distance, financial_distance   the two distances (0 = identical, about 1 = random pair)
        text_part, financial_part, sector_part   their weighted shares of the total distance
        gap_<metric>                        how far apart the company and the candidate are on each
                                            financial figure, in standard deviations
    Without a description the text is not used (text weight 0), as in find_peers.
    """
    text_weight = settings["text_weight"]
    if vector is None:
        text_weight = 0.0
        text_distance = np.zeros(len(candidate_z))
    else:
        text_distance = sp.text_distance(np.asarray(vector)[None, :], candidate_vectors)[0]
    financial_distance = sp.financial_distance(np.asarray(company_z)[None, :], candidate_z)[0]
    different_sector = (np.asarray(candidate_sectors, dtype=object) != company_sector).astype(float)
    parts = {
        "text_distance": text_distance,
        "financial_distance": financial_distance,
        "text_part": text_weight * text_distance,
        "financial_part": (1 - text_weight) * financial_distance,
        "sector_part": settings["sector_penalty"] * different_sector,
    }
    for number, metric in enumerate(sp.SIMILARITY_METRICS):
        parts[f"gap_{metric}"] = np.abs(np.asarray(candidate_z)[:, number] - company_z[number])
    return parts


def own_peers(universe, company, metrics, vector, context, bundle, peer_tickers):
    """The peers the USER chose (a list of tickers) instead of the model's peers.

    Only tickers of the universe are used (a bank, or a company without a usable
    multiple, cannot be a peer); the company itself is never its own peer.
    With the similarity model, the similarity of each chosen peer is computed
    the same way as for the model's own peers (ranked against all companies),
    so the peer table can show it. Returns (peers table, level text, list of
    tickers that were left out).
    """
    if bundle["peer_method"] == "similarity":
        # Rank ALL companies by similarity (k = all), then keep the chosen ones.
        settings = dict(bundle["similarity_settings"], k=len(universe))
        ranked, _, _ = similar_peers(universe, company, metrics, vector, context, settings, None)
    else:
        ranked = universe
    ranked = ranked[ranked["ticker"] != company.get("ticker")]
    peers = ranked[ranked["ticker"].isin(list(peer_tickers))]
    left_out = [ticker for ticker in peer_tickers if ticker not in set(peers["ticker"])]
    return peers, "your own peers", left_out


# ---------------------------------------------------------------------------
# Step 5: the waterfall
# ---------------------------------------------------------------------------

def waterfall(kind, start, constant, parts, features, company, metrics_used):
    """From the peer median to the adjusted value in a few readable steps.

    The Ridge model predicts an adjustment that is a SUM of one part per
    feature (train_peer_models.ridge_contributions). 12 single steps would be
    too many, so the parts are grouped (growth, profitability, size, ...; see
    relative_features.WATERFALL_GROUPS). Each step is applied to the result of
    the previous one (multiple: x exp(part), beta: + part), and we write down
    how much it changed the value. So the changes add up exactly:
        median 12.0x -> typical gap -0.1x -> growth +2.1x -> ... = 13.3x

    Returns ([(text, change), ...], end value).
    """
    region = company.get("region") or "unknown region"
    steps = [(f"typical gap of {company['sector']} companies ({region}) to their peer median", constant)]
    for label, group in rf.WATERFALL_GROUPS:
        group = [metric for metric in group if metric in metrics_used]
        if not group:
            continue
        total = sum(parts[rf.feature_name(metric)] for metric in group)
        if label == "business description":
            text = "business description (text model: how the description differs from the peers')"
        else:
            # Name the (at most 2) metrics of the group with the largest effect, e.g.
            # 'growth: higher forecast revenue growth (+4.1 pp vs peers); ...'.
            ranked = sorted(group, key=lambda metric: -abs(parts.get(rf.feature_name(metric), 0.0)))[:2]
            details = [rf.describe_difference(metric, features[rf.feature_name(metric)].iloc[0])
                       for metric in ranked]
            text = f"{label}: " + "; ".join(details)
        steps.append((text, total))

    value, result = start, []
    for text, part in steps:
        new_value = float(value_from_target(kind, value, part))
        result.append((text, new_value - value))
        value = new_value
    return result, value


# ---------------------------------------------------------------------------
# The five steps together
# ---------------------------------------------------------------------------

def run_model(metric, bundle, ticker, inputs, region_filter, peer_tickers=None, description=None):
    """The common part of adjusted_multiple and adjusted_beta. Returns (result dict, company).

    metric: "ev_ebitda", "ev_revenue" or "beta". bundle: from load_bundle().
    peer_tickers: None = the model chooses the peers; a list of tickers = the user's own peers.
    description: None = the stored description; a text = the user's description (listed companies).
    """
    kind = bundle["kind"]                               # "multiple" or "beta"
    value_column = pg.VALUE_COLUMN[metric]              # the column with the peers' values
    context = rf.get_context()                          # the database, loaded once

    # 1. The company and its metrics.
    company, metrics, vector, warnings = company_and_metrics(ticker, inputs, context, description)

    # 2. Its peers (never the company itself) and their median.
    universe = pg.peer_universe(context["companies"], metric)
    all_candidates = None                   # filled by the similarity search (for the map in the app)
    if peer_tickers is not None:
        peers, level, left_out = own_peers(universe, company, metrics, vector, context, bundle, peer_tickers)
        if left_out:
            warnings.append(f"We left out some of your peers, because they have no usable "
                            f"{TARGET_NAMES[metric]} (or are the company itself): {', '.join(left_out)}.")
    elif bundle["peer_method"] == "similarity":
        peers, level, all_candidates = similar_peers(universe, company, metrics, vector, context,
                                                     bundle["similarity_settings"], region_filter)
    else:
        peers, level = pg.select_peers(universe, company["sector"], company.get("industry"),
                                       region_filter=region_filter, exclude_ticker=company.get("ticker"),
                                       exclude_name=company.get("name") if company.get("ticker") else None)
    if len(peers):
        peer_median = float(peers[value_column].median())
        peer_quartiles = (float(peers[value_column].quantile(0.25)), float(peers[value_column].quantile(0.75)))
    else:
        peer_median, peer_quartiles = np.nan, (np.nan, np.nan)

    # 3. The features: metric of the company - median of the metric over the peers.
    medians = rf.peer_metric_medians(context["metrics"], peers["ticker"])
    row = rf.make_feature_row(metrics, medians, company["sector"], company.get("region"), kind,
                              bundle["with_text"])
    features = rf.features_to_table([row], kind, bundle["with_text"])

    # 4. The adjustment of the Ridge model, split into one part per feature.
    constant, parts = ridge_contributions(bundle["model"], features, bundle["numeric_features"])

    # 5. The waterfall from the peer median to the adjusted value.
    contributions, adjusted = waterfall(kind, peer_median, constant, parts, features, company,
                                        bundle["metrics_used"])

    if not context["with_growth"]:
        warnings.append("No growth model: forecast growth was not used.")
    if len(peers) < pg.MIN_PEERS:
        warnings.append(f"Only {len(peers)} peers: the peer median is not reliable.")

    result = {
        "ticker": company.get("ticker"),
        "name": company.get("name"),
        "sector": company.get("sector"),
        "industry": company.get("industry"),
        "region": company.get("region"),
        "metric": metric,
        "metric_name": TARGET_NAMES[metric],
        "peer_method": bundle["peer_method"],
        "peer_group": pg.describe_level(level, company.get("sector"), company.get("industry")),
        "peer_level": level,
        "peer_count": int(len(peers)),
        "peer_median": peer_median,
        "peer_quartiles": peer_quartiles,
        "peers": pg.peer_list(peers, metric,
                              sort_by="similarity" if bundle["peer_method"] == "similarity" else None),
        # Text and financial distance of every possible peer (similarity search only, else None).
        "similarity_map": None if all_candidates is None else all_candidates.to_dict("list"),
        "similarity_settings": bundle.get("similarity_settings"),
        "adjusted": adjusted,
        "contributions": contributions,
        "contributions_detail": dict(parts, typical_gap=constant),
        "log_adjustment" if kind == "multiple" else "adjustment": constant + sum(parts.values()),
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

def adjusted_multiple(ticker=None, inputs=None, metric="ev_ebitda", peer_method=None, region_filter=None,
                      peer_tickers=None, description=None):
    """Peer median multiple x ML adjustment for a listed company (ticker) or a private one (inputs).

    metric: "ev_ebitda" or "ev_revenue". peer_method: "similarity", "industry" or
    None (the default of the model file). peer_tickers: None (the model chooses
    the peers) or a list of tickers chosen by the user. description: None (the
    stored description) or a text that replaces it (listed companies). Returns a dict with: peers,
    peer_median, adjusted (also as adjusted_multiple), low, high (range of the
    football field bar), contributions = [(text, change in x), ...]
    (peer_median + sum of the changes = adjusted), actual_multiple (listed
    companies), warnings, and more.
    """
    if metric not in ("ev_ebitda", "ev_revenue"):
        raise ValueError(f"metric must be 'ev_ebitda' or 'ev_revenue', not {metric!r}")
    bundle = load_bundle(MULTIPLE_MODEL_FILE, metric, peer_method)
    result, company = run_model(metric, bundle, ticker, inputs, region_filter, peer_tickers, description)

    if gf.is_true(company.get("is_bank_or_insurance")):
        result["warnings"].append("Banks and insurers are valued with other multiples (P/E, P/B): "
                                  "EV multiples are not meaningful for them.")
    if metric == "ev_ebitda":
        source = company if ticker is not None else (inputs or {})
        ebitda = rf.to_number(source.get("ebitda"))
        ebitda_ttm = rf.to_number(source.get("ebitda_ttm"))      # last twelve months (listed companies)
        if ebitda <= 0:
            result["warnings"].append("EBITDA is not positive: EV/EBITDA is not meaningful, "
                                      "use EV/Revenue instead.")
        elif ebitda_ttm <= 0:
            result["warnings"].append("EBITDA of the last twelve months is not positive (the last fiscal "
                                      "year was still positive): EV/EBITDA is not meaningful, "
                                      "use EV/Revenue instead.")

    # The range: in half of the test cases the actual multiple was between
    # adjusted x exp(q25) and adjusted x exp(q75) (train_peer_models.residual_quantiles).
    quantiles = bundle["residual_quantiles"]
    adjusted = result["adjusted"]
    result.update({
        "adjusted_multiple": adjusted,
        "low": adjusted * float(np.exp(quantiles["q25"])),
        "high": adjusted * float(np.exp(quantiles["q75"])),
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

def adjusted_beta(ticker=None, inputs=None, peer_method=None, region_filter=None, description=None):
    """Peer median unlevered beta + ML adjustment, and the relevered beta of the company.

    Returns a dict with: peer_median (unlevered), adjusted (unlevered, also as
    adjusted_beta), low, high, contributions = [(text, change in beta), ...],
    debt_to_equity, tax_rate, relevered_beta (adjusted beta with the company's
    own debt: beta x (1 + (1 - tax) x D/E), the beta for the CAPM),
    relevered_low, relevered_high, relevered_peer_median, actual betas (listed
    companies), warnings.

    For a private company give inputs["debt_to_equity"] (debt / equity value,
    e.g. a target capital structure) and inputs["tax_rate"]. description: as in
    adjusted_multiple.
    """
    bundle = load_bundle(BETA_MODEL_FILE, "beta", peer_method)
    result, company = run_model("beta", bundle, ticker, inputs, region_filter, description=description)
    if gf.is_true(company.get("is_bank_or_insurance")):
        result["warnings"].append("Banks and insurers are not in the beta model (their debt is part of the business).")

    quantiles = bundle["residual_quantiles"]
    adjusted = result["adjusted"]
    low, high = adjusted + quantiles["q25"], adjusted + quantiles["q75"]

    # Relevering: put the company's own debt back into the (unlevered) beta.
    if ticker is not None:
        debt_to_equity = rf.to_number(company.get("debt_to_equity_market"))
        tax_rate = rf.to_number(company.get("tax_rate"))
    else:
        debt_to_equity = rf.to_number((inputs or {}).get("debt_to_equity"))
        tax_rate = rf.to_number((inputs or {}).get("tax_rate"))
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
# Printing (command line)
# ---------------------------------------------------------------------------

def print_result(result):
    """Print the waterfall and the first five peers of one result."""
    if result["metric"] == "beta":
        unit, digits, value_column = "", 3, "beta_unlevered"
        actual = result["actual_beta_unlevered"]
    else:
        unit, digits, value_column = "x", 2, result["metric"]
        actual = result["actual_multiple"]

    print(f"\n{result['ticker']} {result['name']} - {result['metric_name']}, actual {actual}, "
          f"peers: {result['peer_method']}")
    print(f"  peer median {result['metric_name']} ({result['peer_group']}, {result['peer_count']} peers): "
          f"{result['peer_median']:.{digits}f}{unit}")
    for text, change in result["contributions"]:
        print(f"    {change:+.{digits}f}{unit}  {text}")
    print(f"  = adjusted {result['adjusted']:.{digits}f}{unit} "
          f"(range {result['low']:.{digits}f}{unit} - {result['high']:.{digits}f}{unit})")
    for peer in result["peers"][:5]:
        similarity = f" sim {peer['similarity']:.2f}" if peer.get("similarity") is not None else ""
        value = peer.get(value_column)
        value_text = f"{value:7.2f}" if value is not None else "      -"
        print(f"    {peer['ticker']:10s} {str(peer['name'])[:32]:32s} {value_text}{similarity}")
    for warning in result["warnings"]:
        print(f"  warning: {warning}")


if __name__ == "__main__":
    for name in sys.argv[1:] or ["AAPL", "NESN.SW", "ULVR.L"]:
        try:
            results = [adjusted_multiple(name), adjusted_multiple(name, metric="ev_revenue"), adjusted_beta(name)]
        except (ValueError, KeyError) as error:
            print(f"{name}: {error}")
            continue
        for result in results:
            print_result(result)
