"""
relative_features.py - how does a company differ from its peers? (the features
of the peer adjustment models)

The peer models (train_peer_models.py) do not predict a multiple or a beta
from scratch. They start from the PEER MEDIAN and learn how far a company sits
above or below it, depending on how the company differs from its peers. So the
features ("inputs" of the ML model) are RELATIVE:

    feature = metric of the company - median of the same metric over its peers

Example: Apple's EBITDA margin is 35%, the median of its peers is 12%
-> ebitda_margin_vs_peers = +0.23 (23 percentage points higher).

The metrics (all in companies.csv or computed from financials_history.csv):
    predicted_growth    revenue growth forecast of our growth model (ml.predict_growth),
                        average per year over the next 3 years. Growth is the most
                        important driver of a multiple: investors pay more for a
                        company whose profits will grow faster.
    revenue_growth_1y   revenue growth of the last fiscal year
    revenue_cagr_3y     average yearly revenue growth of the last 3 years
    ebitda_margin       EBITDA / revenue (profitability)
    log_revenue_usd     size: log10 of revenue in USD (9 = 1 bn, 10 = 10 bn)
    net_debt_to_ebitda  (debt - cash) / EBITDA (financial risk; multiple model only)
    capex_pct_revenue   investment as share of revenue
    roa                 return on assets = net income / total assets. We use ROA and
                        not ROE, because ROE explodes for companies with very small
                        or negative equity (e.g. after large share buybacks).
    margin_volatility   (beta model only) standard deviation of the yearly EBITDA
                        margin over the history years: how much profitability swings
    growth_volatility   (beta model only) standard deviation of the yearly revenue growth
Plus two categories: sector and region (US / Europe / Switzerland).

The most important function is make_feature_row(). It is used by the training
AND by the app (predict_peer.py), so the features are always computed the same
way. Company metrics come from the database (company_metrics_table) or, for a
private company, from a dict typed in by hand (metrics_from_inputs).
"""

import math

import numpy as np
import pandas as pd

import config
from data_pipeline import load_data
from ml import growth_features as gf
from ml import predict_growth

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

# Every company metric is first clipped ("winsorized") to a sensible range.
# Extreme values are mostly data errors or one-offs (an acquisition doubles
# revenue, EBITDA is almost zero, ...) and would distort a linear model.
METRIC_LIMITS = {
    "predicted_growth": (-0.3, 0.5),
    "revenue_growth_1y": (-0.5, 1.0),
    "revenue_cagr_3y": (-0.3, 0.6),
    "ebitda_margin": (-0.5, 0.8),
    "log_revenue_usd": (6.0, 12.5),
    "net_debt_to_ebitda": (-5.0, 10.0),
    "capex_pct_revenue": (0.0, 0.4),
    "roa": (-0.3, 0.3),
    "margin_volatility": (0.0, 0.3),
    "growth_volatility": (0.0, 0.6),
}
METRICS = list(METRIC_LIMITS.keys())

# Which metrics each model uses. The ORDER is also the order of the steps in
# the waterfall chart of the app.
MULTIPLE_METRICS = [
    "predicted_growth", "revenue_growth_1y", "revenue_cagr_3y", "ebitda_margin",
    "log_revenue_usd", "net_debt_to_ebitda", "capex_pct_revenue", "roa",
]
BETA_METRICS = [
    "predicted_growth", "revenue_growth_1y", "revenue_cagr_3y", "ebitda_margin",
    "log_revenue_usd", "capex_pct_revenue", "roa", "margin_volatility", "growth_volatility",
]
CATEGORICAL_FEATURES = ["sector", "region"]

# Plain-English names of the metrics (for the waterfall and the report) and how
# a difference is shown: "pp" = percentage points, "x" = turns of EBITDA,
# "size" = how many times larger / smaller than the peers.
METRIC_INFO = {
    "predicted_growth": ("forecast revenue growth", "pp"),
    "revenue_growth_1y": ("revenue growth last year", "pp"),
    "revenue_cagr_3y": ("revenue growth last 3 years", "pp"),
    "ebitda_margin": ("EBITDA margin", "pp"),
    "log_revenue_usd": ("size (revenue)", "size"),
    "net_debt_to_ebitda": ("debt (net debt / EBITDA)", "x"),
    "capex_pct_revenue": ("capex in % of revenue", "pp"),
    "roa": ("return on assets", "pp"),
    "margin_volatility": ("swings of the EBITDA margin", "pp"),
    "growth_volatility": ("swings of revenue growth", "pp"),
}

# Volatility is measured over at most this many of the newest fiscal years,
# and only if there are at least this many yearly values.
VOLATILITY_YEARS = 10
VOLATILITY_MIN_VALUES = 3


def metrics_for(kind):
    """The metrics of the multiple model (kind="multiple") or of the beta model (kind="beta")."""
    return MULTIPLE_METRICS if kind == "multiple" else BETA_METRICS


def feature_name(metric):
    """Name of the relative feature of a metric, e.g. 'ebitda_margin_vs_peers'."""
    return f"{metric}_vs_peers"


def numeric_features(kind):
    """Names of the numeric (relative) features of a model."""
    return [feature_name(metric) for metric in metrics_for(kind)]


def feature_columns(kind):
    """All feature columns of a model in the fixed order: numeric, then categories."""
    return numeric_features(kind) + CATEGORICAL_FEATURES


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def to_number(value):
    """Float, or NaN if the value is missing / not a number."""
    return gf.to_number(value)


def clip_metric(name, value):
    """Clip a metric to its range in METRIC_LIMITS (NaN stays NaN)."""
    value = to_number(value)
    if np.isnan(value):
        return np.nan
    low, high = METRIC_LIMITS[name]
    return float(min(max(value, low), high))


def standard_deviation(values):
    """Standard deviation of the non-missing values (NaN if fewer than VOLATILITY_MIN_VALUES)."""
    values = [v for v in values if not np.isnan(v)]
    if len(values) < VOLATILITY_MIN_VALUES:
        return np.nan
    return float(np.std(values, ddof=1))


def volatility_from_history(revenues, ebitdas, consecutive=None):
    """Swings of the EBITDA margin and of revenue growth over the history years.

    revenues, ebitdas: yearly values, oldest -> newest (same length; ebitdas may be None).
    consecutive: optional list of True/False per year: is the year exactly one
    year after the previous one? (growth over a gap of 2 years is not used).
    Returns (margin_volatility, growth_volatility). The standard deviation
    measures how much a series moves around its average: 0 = always the same.
    """
    revenues = [to_number(v) for v in revenues][-VOLATILITY_YEARS:]
    if ebitdas is None:
        ebitdas = [np.nan] * len(revenues)
    ebitdas = [to_number(v) for v in ebitdas][-VOLATILITY_YEARS:]
    if consecutive is None:
        consecutive = [True] * len(revenues)
    consecutive = list(consecutive)[-VOLATILITY_YEARS:]

    margins = []
    for revenue, ebitda in zip(revenues, ebitdas):
        if revenue > 0 and not np.isnan(ebitda):
            margins.append(min(max(ebitda / revenue, -1.0), 1.0))
    growths = []
    for position in range(1, len(revenues)):
        if consecutive[position] and revenues[position - 1] > 0 and revenues[position] > 0:
            growths.append(min(max(revenues[position] / revenues[position - 1] - 1, -0.6), 2.0))
    return standard_deviation(margins), standard_deviation(growths)


def log_revenue(revenue_usd):
    """log10 of revenue in USD (NaN if not positive)."""
    revenue_usd = to_number(revenue_usd)
    return math.log10(revenue_usd) if revenue_usd > 0 else np.nan


# ---------------------------------------------------------------------------
# Growth forecasts of all listed companies (one batch, fast)
# ---------------------------------------------------------------------------

def predict_growth_batch(inputs_list):
    """Growth forecast (growth_3y of ml.predict_growth) for many companies at once.

    Uses the same functions as predict_growth.predict_growth() (the growth
    model's own feature function and predict_from_features), so the numbers are
    exactly the same, but it is much faster because the model predicts all rows
    in one go. Returns a numpy array (NaN where the inputs are None or invalid).
    """
    result = np.full(len(inputs_list), np.nan)
    positions, rows = [], []
    for position, inputs in enumerate(inputs_list):
        if inputs is None:
            continue
        try:
            rows.append(gf.make_feature_row(inputs))
        except ValueError:
            continue                    # inputs the growth model does not accept: no forecast
        positions.append(position)
    if not positions:
        return result
    _, middle, _ = predict_growth.predict_from_features(gf.features_to_table(rows))
    result[positions] = middle
    return result


def growth_inputs_and_history(company, rows, fx, rates):
    """Inputs for the growth model + the history used for the volatility of ONE listed company.

    Same steps as predict_growth.inputs_from_database(): prefer the SEC rows,
    only years with revenue > 0, the newest year is the base year.
    Returns (inputs or None, margin_volatility, growth_volatility).
    """
    if rows is None or rows.empty:
        return None, np.nan, np.nan
    if (rows["source"] == "SEC").any():
        rows = rows[rows["source"] == "SEC"]
    rows = rows[rows["revenue"] > 0].reset_index(drop=True)
    if rows.empty:
        return None, np.nan, np.nan

    inputs = gf.inputs_from_rows(rows, len(rows) - 1, company, fx=fx, rates=rates, use_latest_rate=True)

    dates = list(rows["fiscal_year_end"])
    consecutive = [False] + [gf.is_consecutive(dates[i - 1], dates[i]) for i in range(1, len(dates))]
    margin_vol, growth_vol = volatility_from_history(rows["revenue"], rows["ebitda"], consecutive)
    return inputs, margin_vol, growth_vol


def company_metrics_table(companies, history, fx_rates, macro, with_growth=True):
    """The metrics of ALL companies in the database: one row per ticker (index = ticker).

    companies: companies.csv, history: financials_history.csv (or financials.csv),
    fx_rates: fx_rates.csv, macro: macro.csv.
    with_growth=False skips the growth model (predicted_growth is then NaN).
    """
    history = gf.prepare_history(history)
    rows_by_ticker = {ticker: rows for ticker, rows in history.groupby("ticker", sort=False)}
    fx = gf.fx_per_currency(fx_rates)
    rates = gf.yearly_risk_free_rates(macro)

    inputs_list, margin_vols, growth_vols = [], [], []
    for company in companies.to_dict("records"):
        inputs, margin_vol, growth_vol = growth_inputs_and_history(
            company, rows_by_ticker.get(company["ticker"]), fx, rates)
        inputs_list.append(inputs)
        margin_vols.append(margin_vol)
        growth_vols.append(growth_vol)

    table = pd.DataFrame({"ticker": companies["ticker"].to_numpy()})
    table["predicted_growth"] = predict_growth_batch(inputs_list) if with_growth else np.nan
    for column in ["revenue_growth_1y", "revenue_cagr_3y", "ebitda_margin",
                   "net_debt_to_ebitda", "capex_pct_revenue", "roa"]:
        table[column] = pd.to_numeric(companies[column], errors="coerce").to_numpy()
    table["log_revenue_usd"] = [log_revenue(v) for v in companies["revenue_usd"]]
    table["margin_volatility"] = margin_vols
    table["growth_volatility"] = growth_vols
    for name in METRICS:
        table[name] = [clip_metric(name, v) for v in table[name]]
    return table.set_index("ticker")[METRICS]


# ---------------------------------------------------------------------------
# Metrics of a PRIVATE company (typed in by hand)
# ---------------------------------------------------------------------------

def metrics_from_inputs(inputs):
    """The metrics of a company from a dict typed in by hand (e.g. a private company).

    Possible keys (all optional except sector; money in one currency, full units):
        sector, industry, region          categories (industry: Yahoo industry name)
        revenue_history                   revenues, oldest -> newest (the last = latest year)
        ebitda_history                    EBITDA of the same years (for the margin swings)
        ebitda, ebitda_prev, capex, depreciation_amortization, net_debt,
        fx_to_usd, risk_free_rate         as in ml.predict_growth (growth model inputs)
        net_income, total_assets          for the return on assets
    Every metric can also be given directly, which then wins, e.g.
        {"ebitda_margin": 0.15, "predicted_growth": 0.06, "revenue_usd": 120e6, ...}
    If predicted_growth is not given but revenue_history is, the growth model
    (ml.predict_growth) makes the forecast.
    """
    revenues = [to_number(v) for v in inputs.get("revenue_history") or []]
    revenue = revenues[-1] if revenues else to_number(inputs.get("revenue"))
    ebitda_history = inputs.get("ebitda_history")
    ebitda = to_number(inputs.get("ebitda"))
    if np.isnan(ebitda) and ebitda_history:
        ebitda = to_number(ebitda_history[-1])
    fx_to_usd = to_number(inputs.get("fx_to_usd", 1.0))

    computed = {}
    if len(revenues) >= 2:
        computed["revenue_growth_1y"] = gf.growth_rate(revenues[-2], revenues[-1])
    if len(revenues) >= 4 and revenues[-4] > 0 and revenues[-1] > 0:
        computed["revenue_cagr_3y"] = (revenues[-1] / revenues[-4]) ** (1 / 3) - 1
    if revenue > 0:
        computed["ebitda_margin"] = ebitda / revenue
        computed["capex_pct_revenue"] = abs(to_number(inputs.get("capex"))) / revenue
    computed["log_revenue_usd"] = log_revenue(to_number(inputs.get("revenue_usd", revenue * fx_to_usd)))
    net_debt = to_number(inputs.get("net_debt"))
    computed["net_debt_to_ebitda"] = net_debt / ebitda if ebitda > 0 else np.nan
    total_assets = to_number(inputs.get("total_assets"))
    computed["roa"] = to_number(inputs.get("net_income")) / total_assets if total_assets > 0 else np.nan
    if revenues:
        computed["margin_volatility"], computed["growth_volatility"] = volatility_from_history(
            revenues, ebitda_history)

    if "predicted_growth" not in inputs and revenues and revenues[-1] > 0:
        computed["predicted_growth"] = predict_growth.predict_growth(dict(inputs))["growth_3y"]

    metrics = {}
    for name in METRICS:
        value = inputs.get(name, computed.get(name, np.nan))     # a value typed in directly wins
        metrics[name] = clip_metric(name, value)
    return metrics


# ---------------------------------------------------------------------------
# THE shared feature function (training AND prediction)
# ---------------------------------------------------------------------------

def peer_metric_medians(metrics_table, peer_tickers):
    """Median of every metric over the peers (dict {metric: median}; NaN if no peer has it)."""
    peer_rows = metrics_table.loc[metrics_table.index.intersection(list(peer_tickers))]
    return {name: float(peer_rows[name].median()) if peer_rows[name].notna().any() else np.nan
            for name in METRICS}


def make_feature_row(company_metrics, peer_medians, sector, region, kind):
    """The feature row of ONE company for the multiple model (kind="multiple") or the beta model.

    company_metrics: dict {metric: value} of the company (company_metrics_table
                     row or metrics_from_inputs)
    peer_medians:    dict {metric: median over the peers} (peer_metric_medians)
    Returns {feature name: value}: every numeric feature is
        metric of the company - peer median of the metric
    (NaN if one of the two is missing; the model fills missing values), plus
    sector and region.
    """
    row = {}
    for metric in metrics_for(kind):
        own = to_number(company_metrics.get(metric))
        peer = to_number(peer_medians.get(metric))
        row[feature_name(metric)] = own - peer if not (np.isnan(own) or np.isnan(peer)) else np.nan
    row["sector"] = gf.clean_category(sector)
    row["region"] = gf.clean_category(region)
    return row


def features_to_table(feature_rows, kind):
    """List of feature dicts -> DataFrame with the columns in the fixed order the model expects."""
    table = pd.DataFrame(list(feature_rows), columns=feature_columns(kind))
    table[numeric_features(kind)] = table[numeric_features(kind)].astype(float)
    return table


def describe_difference(metric, difference):
    """Plain-English text for a feature value, e.g. 'higher forecast revenue growth (+4.1 pp vs peers)'."""
    label, unit = METRIC_INFO[metric]
    if difference is None or np.isnan(difference):
        return f"{label}: not available (typical value assumed)"
    if unit == "size":
        # difference is in log10: +1 = 10 times the revenue of the peer median.
        word = "larger" if difference >= 0 else "smaller"
        factor = 10 ** difference
        factor_text = f"{factor:.0f}" if factor >= 10 else f"{factor:.1f}" if factor >= 1 else f"{factor:.2f}"
        return f"{word} company (revenue {factor_text}x the peer median)"
    word = "higher" if difference >= 0 else "lower"
    if unit == "x":
        return f"{word} {label} ({difference:+.1f}x vs peers)"
    return f"{word} {label} ({difference * 100:+.1f} pp vs peers)"


# ---------------------------------------------------------------------------
# Everything the app needs, loaded once
# ---------------------------------------------------------------------------

# Loaded database + metrics of all companies, kept in memory, and the "version"
# (file change times) it was built from.
_context = None
_context_version = None


def file_time(path):
    """Last change time of a file (0 if it does not exist)."""
    return path.stat().st_mtime if path.exists() else 0.0


def context_version():
    """Change times of the files the context depends on. If one changes
    (data update, growth model retrained), the context is built again."""
    return tuple(file_time(path) for path in [
        config.CURRENT_DIR / "companies.csv",
        config.CURRENT_DIR / "financials_history.csv",
        config.CURRENT_DIR / "financials.csv",
        predict_growth.MODEL_FILE,
    ])


def build_context(with_growth=True):
    """Load the database and compute the metrics of all companies (takes a few seconds).

    Returns {"companies": companies.csv, "metrics": company_metrics_table,
    "with_growth": True if the growth model was used}.
    """
    companies = load_data.load_companies()
    history = gf.load_history()
    with_growth = with_growth and predict_growth.MODEL_FILE.exists()
    if with_growth:
        predict_growth.reload_model()           # make sure we use the newest growth model
    metrics = company_metrics_table(companies, history, load_data.load_fx(), load_data.load_macro(),
                                    with_growth=with_growth)
    return {"companies": companies, "metrics": metrics, "with_growth": with_growth}


def get_context():
    """The context of build_context(); built the first time and again whenever the data
    or the growth model file changed."""
    global _context, _context_version
    version = context_version()
    if _context is None or version != _context_version:
        _context = build_context()
        _context_version = version
    return _context


def clear_context():
    """Forget the loaded data (the next get_context() builds it again)."""
    global _context, _context_version
    _context, _context_version = None, None
