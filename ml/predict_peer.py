"""
predict_peer.py - peer median + ML adjustment for one company (used by the app).

The models are trained by train_peer_models.py. Two functions:

    from ml.predict_peer import adjusted_multiple, adjusted_beta

    result = adjusted_multiple("NESN.SW")               # listed company
    result["peer_median"]         # median EV/EBITDA of the peers (Nestle itself excluded)
    result["adjusted_multiple"]   # peer median x ML adjustment
    result["low"], result["high"] # range for the football field bar
    result["contributions"]       # waterfall: [(text, change in x), ...]
    result["peers"]               # the peer list (for the Comps tab)

    result = adjusted_beta("NESN.SW")
    result["peer_median"], result["adjusted_beta"]      # UNLEVERED betas
    result["relevered_beta"]      # adjusted beta with the company's own debt (for the CAPM)

For a private company pass a dict instead of a ticker (see
relative_features.metrics_from_inputs for all keys), e.g.

    adjusted_multiple(inputs={"name": "My GmbH", "sector": "Industrials",
                              "industry": "Specialty Industrial Machinery", "region": "Switzerland",
                              "revenue_history": [80e6, 90e6, 100e6], "ebitda": 15e6, ...})

region_filter="Switzerland" (or a list of regions) only uses peers from those
regions, if there are enough (else all regions, see peer_groups.select_peers).
Note: the model was trained with peers from all regions, so with a region filter
the adjustment is an approximation.

THE WATERFALL
    The Ridge model predicts an adjustment that is a SUM of one part per feature
    (see train_peer_models.ridge_contributions). For the multiple the sum is in
    logs, i.e. the parts multiply: adjusted = median x exp(part 1) x exp(part 2) ...
    We apply the parts one after the other in a fixed order and write down how
    many "x" each step adds, so the steps add up exactly to the adjusted multiple:
        median 12.0x -> typical gap -0.1x -> higher growth +2.1x -> ... = 13.3x
    For beta the parts are simply added.

From the command line:

    python -m ml.predict_peer AAPL NESN.SW ULVR.L
"""

import sys

import joblib
import numpy as np

from data_pipeline.beta import relever_beta
from ml import peer_groups as pg
from ml import relative_features as rf
from ml.train_peer_models import (BETA_MODEL_FILE, MULTIPLE_MODEL_FILE, ridge_contributions,
                                  value_from_target)

# Loaded models, kept in memory: {kind: (file change time, bundle)}.
_loaded = {}


def model_path(kind):
    """Path of the saved model of a kind ("multiple" or "beta")."""
    return MULTIPLE_MODEL_FILE if kind == "multiple" else BETA_MODEL_FILE


def load_bundle(kind):
    """Load a saved peer model (again if the file changed since the last time)."""
    path = model_path(kind)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} does not exist. Train the models first: 'python -m ml.train_all' "
            f"(or press 'Retrain model' in the app).")
    changed = path.stat().st_mtime
    if kind not in _loaded or _loaded[kind][0] != changed:
        _loaded[kind] = (changed, joblib.load(path))
    return _loaded[kind][1]


# ---------------------------------------------------------------------------
# Shared steps of both functions
# ---------------------------------------------------------------------------

def company_and_metrics(ticker, inputs, context):
    """(company info dict, metrics dict, warnings list) for a ticker or a manual-input dict."""
    if ticker is not None:
        match = context["companies"][context["companies"]["ticker"] == ticker]
        if match.empty:
            raise ValueError(f"{ticker} is not in the database")
        company = match.iloc[0].to_dict()
        return company, context["metrics"].loc[ticker].to_dict(), []
    if not inputs or pg.is_missing_text(inputs.get("sector")):
        raise ValueError("Give a ticker, or an inputs dict with at least a 'sector'.")
    company = {"ticker": None, "name": inputs.get("name", "Private company"),
               "sector": inputs.get("sector"), "industry": inputs.get("industry"),
               "region": inputs.get("region")}
    return company, rf.metrics_from_inputs(inputs), []


def peers_and_features(kind, company, metrics, context, region_filter):
    """Peers (leave-one-out for a listed company), peer median and the feature row."""
    universe = pg.peer_universe(context["companies"], kind)
    peers, level = pg.select_peers(universe, company["sector"], company.get("industry"),
                                   region_filter=region_filter, exclude_ticker=company.get("ticker"),
                                   exclude_name=company.get("name") if company.get("ticker") else None)
    medians = rf.peer_metric_medians(context["metrics"], peers["ticker"])
    row = rf.make_feature_row(metrics, medians, company["sector"], company.get("region"), kind)
    features = rf.features_to_table([row], kind)
    peer_median = float(peers[pg.VALUE_COLUMN[kind]].median()) if len(peers) else np.nan
    return peers, level, peer_median, features, medians


def waterfall(kind, start, constant, contributions, features, company):
    """The steps of the waterfall in a fixed order: [(text, change), ...] and the end value.

    Each step is applied to the result of the previous one (multiple: x exp(part),
    beta: + part), so the changes add up exactly to end value - start.
    """
    region = company.get("region") or "unknown region"
    steps = [(f"typical gap of {company['sector']} companies ({region}) to their peer median", constant)]
    for metric in rf.metrics_for(kind):
        feature = rf.feature_name(metric)
        steps.append((rf.describe_difference(metric, features[feature].iloc[0]), contributions[feature]))

    value, result = start, []
    for text, part in steps:
        new_value = float(value_from_target(kind, value, part))
        result.append((text, new_value - value))
        value = new_value
    return result, value


def common_result(kind, company, peers, level, peer_median, features, medians, warnings):
    """The parts of the result that are the same for both functions."""
    return {
        "ticker": company.get("ticker"),
        "name": company.get("name"),
        "sector": company.get("sector"),
        "industry": company.get("industry"),
        "region": company.get("region"),
        "peer_group": pg.describe_level(level, company.get("sector"), company.get("industry")),
        "peer_level": level,
        "peer_count": int(len(peers)),
        "peer_median": peer_median,
        "peers": pg.peer_list(peers, kind),
        "features": features.iloc[0].to_dict(),
        "peer_metric_medians": medians,
        "warnings": warnings,
    }


# ---------------------------------------------------------------------------
# EV/EBITDA multiple
# ---------------------------------------------------------------------------

def adjusted_multiple(ticker=None, inputs=None, region_filter=None):
    """Peer median EV/EBITDA x ML adjustment for a listed company (ticker) or a private one (inputs).

    Returns a dict with: peer_median, peers, peer_group, adjusted_multiple,
    low, high (range of the football field bar), contributions = [(text,
    change in x), ...] (peer_median + sum of the changes = adjusted_multiple),
    actual_multiple (listed companies), warnings, and more.
    """
    bundle = load_bundle("multiple")
    context = rf.get_context()
    company, metrics, warnings = company_and_metrics(ticker, inputs, context)
    if str(company.get("is_bank_or_insurance")).strip().lower() == "true":
        warnings.append("Banks and insurers are valued with other multiples (P/E, P/B): "
                        "EV/EBITDA is not meaningful for them.")
    if ticker is not None and not (company.get("ev_ebitda", np.nan) > 0):
        warnings.append("The company itself has no meaningful EV/EBITDA (e.g. negative EBITDA).")

    peers, level, peer_median, features, medians = peers_and_features(
        "multiple", company, metrics, context, region_filter)
    constant, parts = ridge_contributions(bundle["model"], features, "multiple")
    contributions, adjusted = waterfall("multiple", peer_median, constant, parts, features, company)

    q = bundle["residual_quantiles"]
    result = common_result("multiple", company, peers, level, peer_median, features, medians, warnings)
    result.update({
        "adjusted_multiple": adjusted,
        "low": adjusted * float(np.exp(q["q25"])),
        "high": adjusted * float(np.exp(q["q75"])),
        "contributions": contributions,
        "log_adjustment": constant + sum(parts.values()),
        "actual_multiple": company.get("ev_ebitda") if ticker is not None else None,
        "peer_quartiles": (float(peers["ev_ebitda"].quantile(0.25)), float(peers["ev_ebitda"].quantile(0.75)))
        if len(peers) else (np.nan, np.nan),
        "model_trained_at": bundle["trained_at"],
    })
    if not context["with_growth"]:
        result["warnings"].append("No growth model: forecast growth was not used.")
    return result


# ---------------------------------------------------------------------------
# Beta
# ---------------------------------------------------------------------------

def adjusted_beta(ticker=None, inputs=None, region_filter=None):
    """Peer median unlevered beta + ML adjustment, and the relevered beta of the company.

    Returns a dict with: peer_median (unlevered), adjusted_beta (unlevered),
    low, high, contributions = [(text, change in beta), ...], debt_to_equity,
    tax_rate, relevered_beta (adjusted_beta with the company's own debt:
    beta x (1 + (1 - tax) x D/E), the beta for the CAPM), relevered_low,
    relevered_high, relevered_peer_median, actual betas (listed companies), warnings.

    For a private company give inputs["debt_to_equity"] (debt / equity value,
    e.g. a target capital structure) and inputs["tax_rate"].
    """
    bundle = load_bundle("beta")
    context = rf.get_context()
    company, metrics, warnings = company_and_metrics(ticker, inputs, context)
    if str(company.get("is_bank_or_insurance")).strip().lower() == "true":
        warnings.append("Banks and insurers are not in the beta model (their debt is part of the business).")

    peers, level, peer_median, features, medians = peers_and_features(
        "beta", company, metrics, context, region_filter)
    constant, parts = ridge_contributions(bundle["model"], features, "beta")
    contributions, adjusted = waterfall("beta", peer_median, constant, parts, features, company)

    q = bundle["residual_quantiles"]
    low, high = adjusted + q["q25"], adjusted + q["q75"]
    source = company if ticker is not None else (inputs or {})
    debt_to_equity = rf.to_number(source.get("debt_to_equity_market" if ticker is not None else "debt_to_equity"))
    tax_rate = rf.to_number(source.get("tax_rate"))
    if np.isnan(debt_to_equity):
        warnings.append("No debt / equity ratio: the relevered beta is missing.")

    result = common_result("beta", company, peers, level, peer_median, features, medians, warnings)
    result.update({
        "adjusted_beta": adjusted,
        "low": low,
        "high": high,
        "contributions": contributions,
        "debt_to_equity": debt_to_equity,
        "tax_rate": tax_rate,
        "relevered_beta": relever_beta(adjusted, debt_to_equity, tax_rate),
        "relevered_low": relever_beta(low, debt_to_equity, tax_rate),
        "relevered_high": relever_beta(high, debt_to_equity, tax_rate),
        "relevered_peer_median": relever_beta(peer_median, debt_to_equity, tax_rate),
        "actual_beta_unlevered": company.get("beta_unlevered") if ticker is not None else None,
        "actual_beta_adjusted": company.get("beta_adjusted") if ticker is not None else None,
        "model_trained_at": bundle["trained_at"],
    })
    return result


# ---------------------------------------------------------------------------
# Printing
# ---------------------------------------------------------------------------

def format_waterfall(result, kind):
    """The waterfall as readable text lines."""
    unit = "x" if kind == "multiple" else ""
    digits = 2 if kind == "multiple" else 3
    value_key = "adjusted_multiple" if kind == "multiple" else "adjusted_beta"
    label = "EV/EBITDA" if kind == "multiple" else "unlevered beta"
    lines = [f"  peer median {label} ({result['peer_group']}, {result['peer_count']} peers): "
             f"{result['peer_median']:.{digits}f}{unit}"]
    for text, change in result["contributions"]:
        lines.append(f"    {change:+.{digits}f}{unit}  {text}")
    lines.append(f"  = adjusted {result[value_key]:.{digits}f}{unit} "
                 f"(range {result['low']:.{digits}f}{unit} - {result['high']:.{digits}f}{unit})")
    return lines


if __name__ == "__main__":
    for name in sys.argv[1:] or ["AAPL", "NESN.SW", "ULVR.L"]:
        try:
            multiple = adjusted_multiple(name)
            beta = adjusted_beta(name)
        except (ValueError, KeyError) as error:
            print(f"{name}: {error}")
            continue
        print(f"\n{name} {multiple['name']} - actual EV/EBITDA {multiple['actual_multiple']}")
        print("\n".join(format_waterfall(multiple, "multiple")))
        print(f"{name} - actual unlevered beta {beta['actual_beta_unlevered']}")
        print("\n".join(format_waterfall(beta, "beta")))
        print(f"  relevered with D/E {beta['debt_to_equity']:.2f}: {beta['relevered_beta']:.3f}")
        for warning in multiple["warnings"] + beta["warnings"]:
            print(f"  warning: {warning}")
