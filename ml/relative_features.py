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

The metrics of a company in fiscal year t. They only use information up to
year t (never later years, never the share price), so they can be used to
explain the multiple of year t without "looking into the future" (no LEAKAGE):
    predicted_growth    revenue growth forecast of our growth model (ml.predict_growth),
                        average per year over the next 3 years. Growth is the most
                        important driver of a multiple: investors pay more for a
                        company whose profits will grow faster.
    revenue_growth_1y   revenue growth t-1 -> t
    revenue_cagr_2y     average yearly revenue growth t-2 -> t
    revenue_cagr_3y     average yearly revenue growth t-3 -> t
    ebitda_margin       EBITDA / revenue (profitability)
    margin_change       EBITDA margin of t minus margin of t-1
    log_revenue_usd     size: log10 of revenue in USD (9 = 1 bn, 10 = 10 bn)
    net_debt_to_ebitda  (debt - cash) / EBITDA (financial risk)
    roa                 return on assets = net income / total assets. We use ROA and
                        not ROE, because ROE explodes for companies with very small
                        or negative equity (e.g. after large share buybacks).
    capex_pct_revenue   investment (capex) as share of revenue
    da_pct_revenue      depreciation & amortization as share of revenue
    margin_volatility   "earnings volatility": standard deviation of the yearly EBITDA
                        margin over the years up to t: how much profitability swings
    growth_volatility   (beta model only) standard deviation of the yearly revenue growth
    text_1 ... text_n   the business description as numbers (see text_features.py)
Plus two categories: sector and region (US / Europe / Switzerland).

The most important function is make_feature_row(). It is used by the training
AND by the app (predict_peer.py), so the features are always computed the same
way. Company metrics come from the history (metrics_from_history: every fiscal
year of every company) or, for a private company, from a dict typed in by hand
(metrics_from_inputs).
"""

import math

import numpy as np
import pandas as pd

import config
from data_pipeline import load_data
from ml import growth_features as gf
from ml import peer_groups as pg
from ml import predict_growth
from ml import text_features as tf

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

# Every company metric is first clipped ("winsorized") to a sensible range.
# Extreme values are mostly data errors or one-offs (an acquisition doubles
# revenue, EBITDA is almost zero, ...) and would distort a linear model.
METRIC_LIMITS = {
    "predicted_growth": (-0.3, 0.5),
    "revenue_growth_1y": (-0.5, 1.0),
    "revenue_cagr_2y": (-0.4, 0.8),
    "revenue_cagr_3y": (-0.3, 0.6),
    "ebitda_margin": (-0.5, 0.8),
    "margin_change": (-0.3, 0.3),
    "log_revenue_usd": (6.0, 12.5),
    "net_debt_to_ebitda": (-5.0, 10.0),
    "roa": (-0.3, 0.3),
    "capex_pct_revenue": (0.0, 0.4),
    "da_pct_revenue": (0.0, 0.4),
    "margin_volatility": (0.0, 0.3),
    "growth_volatility": (0.0, 0.6),
}
FINANCIAL_METRICS = list(METRIC_LIMITS.keys())

# The business description as numbers: the first TEXT_FEATURE_DIMS dimensions of
# the description vector (text_features.py). Not clipped.
TEXT_METRICS = [f"text_{i + 1}" for i in range(tf.FEATURE_DIMS)]
METRICS = FINANCIAL_METRICS + TEXT_METRICS

# Which metrics each model uses. The ORDER is also the order inside the
# waterfall groups of the app.
MULTIPLE_METRICS = [
    "predicted_growth", "revenue_growth_1y", "revenue_cagr_2y", "revenue_cagr_3y",
    "ebitda_margin", "margin_change", "roa", "log_revenue_usd", "net_debt_to_ebitda",
    "capex_pct_revenue", "da_pct_revenue", "margin_volatility",
]
BETA_METRICS = [
    "predicted_growth", "revenue_growth_1y", "revenue_cagr_3y", "ebitda_margin", "roa",
    "log_revenue_usd", "net_debt_to_ebitda", "capex_pct_revenue", "margin_volatility",
    "growth_volatility",
]
CATEGORICAL_FEATURES = ["sector", "region"]

# Plain-English names of the metrics (for the waterfall and the report) and how
# a difference is shown: "pp" = percentage points, "x" = turns of EBITDA,
# "size" = how many times larger / smaller than the peers.
METRIC_INFO = {
    "predicted_growth": ("forecast revenue growth", "pp"),
    "revenue_growth_1y": ("revenue growth last year", "pp"),
    "revenue_cagr_2y": ("revenue growth last 2 years", "pp"),
    "revenue_cagr_3y": ("revenue growth last 3 years", "pp"),
    "ebitda_margin": ("EBITDA margin", "pp"),
    "margin_change": ("change of the EBITDA margin", "pp"),
    "log_revenue_usd": ("size (revenue)", "size"),
    "net_debt_to_ebitda": ("debt (net debt / EBITDA)", "x"),
    "roa": ("return on assets", "pp"),
    "capex_pct_revenue": ("capex in % of revenue", "pp"),
    "da_pct_revenue": ("D&A in % of revenue", "pp"),
    "margin_volatility": ("swings of the EBITDA margin", "pp"),
    "growth_volatility": ("swings of revenue growth", "pp"),
}

# The waterfall of the app shows GROUPS of metrics (12 single steps would be
# too many). Each group: (label, metrics). A group's change is the sum of the
# parts of its metrics, so the waterfall still adds up exactly.
WATERFALL_GROUPS = [
    ("growth", ["predicted_growth", "revenue_growth_1y", "revenue_cagr_2y", "revenue_cagr_3y"]),
    ("profitability", ["ebitda_margin", "margin_change", "roa"]),
    ("size", ["log_revenue_usd"]),
    ("debt", ["net_debt_to_ebitda"]),
    ("investment", ["capex_pct_revenue", "da_pct_revenue"]),
    ("risk (swings)", ["margin_volatility", "growth_volatility"]),
    ("business description", TEXT_METRICS),
]

# Volatility is measured over at most this many of the newest fiscal years,
# and only if there are at least this many yearly values.
VOLATILITY_YEARS = 10
VOLATILITY_MIN_VALUES = 3


def metrics_for(kind, with_text=True):
    """The metrics of the multiple models (kind="multiple") or of the beta model (kind="beta")."""
    base = MULTIPLE_METRICS if kind == "multiple" else BETA_METRICS
    return base + (TEXT_METRICS if with_text else [])


def feature_name(metric):
    """Name of the relative feature of a metric, e.g. 'ebitda_margin_vs_peers'."""
    return f"{metric}_vs_peers"


def numeric_features(kind, with_text=True):
    """Names of the numeric (relative) features of a model."""
    return [feature_name(metric) for metric in metrics_for(kind, with_text)]


def feature_columns(kind, with_text=True):
    """All feature columns of a model in the fixed order: numeric, then categories."""
    return numeric_features(kind, with_text) + CATEGORICAL_FEATURES


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def to_number(value):
    """Float, or NaN if the value is missing / not a number."""
    return gf.to_number(value)


def clip_metric(name, value):
    """Clip a metric to its range in METRIC_LIMITS (NaN stays NaN; text metrics are not clipped)."""
    value = to_number(value)
    if np.isnan(value) or name not in METRIC_LIMITS:
        return value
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


def cagr(old, new, years):
    """Average yearly growth from old to new over `years` years (NaN if not both positive)."""
    if not (old > 0) or not (new > 0):
        return np.nan
    return (new / old) ** (1 / years) - 1


def ratio(numerator, denominator):
    """numerator / denominator, NaN if the denominator is not positive."""
    return numerator / denominator if denominator > 0 else np.nan


# ---------------------------------------------------------------------------
# Metrics of every fiscal year of ONE company (only years <= t are used)
# ---------------------------------------------------------------------------

def metrics_from_history(rows, fx_to_usd):
    """The financial metrics of every fiscal year of one company.

    rows: the history rows of ONE company (financials_history.csv), sorted by
    fiscal_year_end, all from one source. fx_to_usd: USD per unit of their currency.
    Returns a DataFrame with one row per input row: ticker, fiscal_year and all
    FINANCIAL_METRICS except predicted_growth (that one comes from the growth model).
    Row t only uses rows 0..t (the past), never later years.
    """
    dates = pd.to_datetime(rows["fiscal_year_end"]).to_list()
    revenue = rows["revenue"].to_numpy(dtype=float)
    ebitda = rows["ebitda"].to_numpy(dtype=float)
    columns = {name: rows[name].to_numpy(dtype=float) if name in rows.columns else np.full(len(rows), np.nan)
               for name in ["net_income", "total_assets", "capex", "depreciation_amortization",
                            "total_debt", "cash"]}
    consecutive = [False] + [gf.is_consecutive(dates[i - 1], dates[i]) for i in range(1, len(rows))]

    result = []
    for t in range(len(rows)):
        # The unbroken chain of up to 3 earlier years with positive revenue (oldest -> t).
        chain = [t]
        while len(chain) <= 3 and chain[0] > 0 and consecutive[chain[0]] and revenue[chain[0] - 1] > 0:
            chain.insert(0, chain[0] - 1)
        if not (revenue[t] > 0):
            chain = [t]
        back = lambda years: revenue[chain[-1 - years]] if len(chain) > years else np.nan

        debt, cash = columns["total_debt"][t], columns["cash"][t]
        net_debt = np.nan if np.isnan(debt) and np.isnan(cash) else np.nan_to_num(debt) - np.nan_to_num(cash)
        margin = ratio(ebitda[t], revenue[t])
        margin_prev = ratio(ebitda[chain[-2]], revenue[chain[-2]]) if len(chain) >= 2 else np.nan
        start = max(0, t + 1 - VOLATILITY_YEARS)
        margin_vol, growth_vol = volatility_from_history(revenue[start:t + 1], ebitda[start:t + 1],
                                                         consecutive[start:t + 1])
        result.append({
            "revenue_growth_1y": cagr(back(1), revenue[t], 1),
            "revenue_cagr_2y": cagr(back(2), revenue[t], 2),
            "revenue_cagr_3y": cagr(back(3), revenue[t], 3),
            "ebitda_margin": margin,
            "margin_change": margin - margin_prev,
            "log_revenue_usd": log_revenue(revenue[t] * fx_to_usd),
            "net_debt_to_ebitda": net_debt / ebitda[t] if ebitda[t] > 0 else np.nan,
            "roa": ratio(columns["net_income"][t], columns["total_assets"][t]),
            "capex_pct_revenue": ratio(abs(columns["capex"][t]), revenue[t]),
            "da_pct_revenue": ratio(abs(columns["depreciation_amortization"][t]), revenue[t]),
            "margin_volatility": margin_vol,
            "growth_volatility": growth_vol,
        })
    table = pd.DataFrame(result)
    for name in table.columns:
        table[name] = [clip_metric(name, v) for v in table[name]]
    table.insert(0, "fiscal_year", rows["fiscal_year"].to_numpy())
    table.insert(0, "ticker", rows["ticker"].to_numpy())
    return table


def preferred_rows(rows):
    """Prefer the SEC rows of a company (longer history), keep only years with revenue > 0."""
    if (rows["source"] == "SEC").any():
        rows = rows[rows["source"] == "SEC"]
    return rows[rows["revenue"] > 0].reset_index(drop=True)


def history_metric_table(companies, history, fx_rates):
    """Financial metrics of EVERY company and fiscal year (one row per ticker + fiscal_year).

    predicted_growth is not included (see growth_feature_table / panel.py).
    """
    history = gf.prepare_history(history)
    fx = gf.fx_per_currency(fx_rates)
    company_fx = dict(zip(companies["ticker"], companies["fx_to_usd"]))
    tables = []
    for ticker, rows in history.groupby("ticker", sort=False):
        rows = preferred_rows(rows)
        if rows.empty:
            continue
        currency = rows["currency"].iloc[-1]
        tables.append(metrics_from_history(rows, fx.get(currency, to_number(company_fx.get(ticker)))))
    return pd.concat(tables, ignore_index=True)


def growth_feature_table(companies, history, fx_rates, macro):
    """The growth model's feature row for EVERY company and fiscal year.

    Same steps as predict_growth.inputs_from_database (SEC rows preferred,
    years with revenue > 0), but for every year, not only the newest one.
    Returns a table: ticker, fiscal_year + growth_features.FEATURE_COLUMNS.
    """
    history = gf.prepare_history(history)
    by_ticker = companies.set_index("ticker").to_dict("index")
    fx = gf.fx_per_currency(fx_rates)
    rates = gf.yearly_risk_free_rates(macro)
    rows_out, keys = [], []
    for ticker, rows in history.groupby("ticker", sort=False):
        company = by_ticker.get(ticker)
        if company is None:
            continue
        company = dict(company, ticker=ticker)
        rows = preferred_rows(rows)
        for position in range(len(rows)):
            inputs = gf.inputs_from_rows(rows, position, company, fx=fx, rates=rates, use_latest_rate=True)
            rows_out.append(gf.make_feature_row(inputs))
            keys.append((ticker, int(rows.loc[position, "fiscal_year"])))
    table = gf.features_to_table(rows_out)
    table.insert(0, "fiscal_year", [year for _, year in keys])
    table.insert(0, "ticker", [ticker for ticker, _ in keys])
    return table


def latest_metrics(metric_table):
    """The newest fiscal year of every company (index = ticker)."""
    newest = metric_table.sort_values(["ticker", "fiscal_year"]).groupby("ticker").tail(1)
    return newest.set_index("ticker")


# ---------------------------------------------------------------------------
# Growth forecasts of many companies at once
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


# ---------------------------------------------------------------------------
# Metrics of a PRIVATE company (typed in by hand)
# ---------------------------------------------------------------------------

def metrics_from_inputs(inputs):
    """The metrics of a company from a dict typed in by hand (e.g. a private company).

    Possible keys (all optional except sector; money in one currency, full units):
        sector, industry, region          categories (industry: Yahoo industry name)
        description                       business description (a few sentences, English)
        revenue_history                   revenues, oldest -> newest (the last = latest year)
        ebitda_history                    EBITDA of the same years (margin change and swings)
        ebitda, ebitda_prev, capex, depreciation_amortization, net_debt,
        fx_to_usd, risk_free_rate         as in ml.predict_growth (growth model inputs)
        net_income, total_assets          for the return on assets
    Every metric can also be given directly, which then wins, e.g.
        {"ebitda_margin": 0.15, "predicted_growth": 0.06, "revenue_usd": 120e6, ...}
    If predicted_growth is not given but revenue_history is, the growth model
    (ml.predict_growth) makes the forecast. The text metrics are filled by
    predict_peer from the description.
    """
    revenues = [to_number(v) for v in inputs.get("revenue_history") or []]
    revenue = revenues[-1] if revenues else to_number(inputs.get("revenue"))
    ebitda_history = [to_number(v) for v in inputs.get("ebitda_history") or []]
    ebitda = to_number(inputs.get("ebitda"))
    if np.isnan(ebitda) and ebitda_history:
        ebitda = ebitda_history[-1]
    ebitda_prev = to_number(inputs.get("ebitda_prev"))
    if np.isnan(ebitda_prev) and len(ebitda_history) >= 2:
        ebitda_prev = ebitda_history[-2]
    fx_to_usd = to_number(inputs.get("fx_to_usd", 1.0))
    back = lambda years: revenues[-1 - years] if len(revenues) > years else np.nan

    computed = {
        "revenue_growth_1y": cagr(back(1), revenue, 1),
        "revenue_cagr_2y": cagr(back(2), revenue, 2),
        "revenue_cagr_3y": cagr(back(3), revenue, 3),
        "ebitda_margin": ratio(ebitda, revenue),
        "margin_change": ratio(ebitda, revenue) - ratio(ebitda_prev, back(1)),
        "log_revenue_usd": log_revenue(to_number(inputs.get("revenue_usd", revenue * fx_to_usd))),
        "net_debt_to_ebitda": to_number(inputs.get("net_debt")) / ebitda if ebitda > 0 else np.nan,
        "roa": ratio(to_number(inputs.get("net_income")), to_number(inputs.get("total_assets"))),
        "capex_pct_revenue": ratio(abs(to_number(inputs.get("capex"))), revenue),
        "da_pct_revenue": ratio(abs(to_number(inputs.get("depreciation_amortization"))), revenue),
    }
    if revenues:
        computed["margin_volatility"], computed["growth_volatility"] = volatility_from_history(
            revenues, ebitda_history or None)
    if "predicted_growth" not in inputs and revenues and revenues[-1] > 0:
        computed["predicted_growth"] = predict_growth.predict_growth(dict(inputs))["growth_3y"]

    metrics = {}
    for name in FINANCIAL_METRICS:
        value = inputs.get(name, computed.get(name, np.nan))     # a value typed in directly wins
        metrics[name] = clip_metric(name, value)
    return metrics


# ---------------------------------------------------------------------------
# THE shared feature function (training AND prediction)
# ---------------------------------------------------------------------------

def peer_metric_medians(metrics_table, peer_tickers):
    """Median of every metric over the peers (dict {metric: median}; NaN if no peer has it)."""
    peer_rows = metrics_table.loc[metrics_table.index.intersection(list(peer_tickers))]
    return {name: float(peer_rows[name].median()) if name in peer_rows and peer_rows[name].notna().any()
            else np.nan for name in METRICS}


def make_feature_row(company_metrics, peer_medians, sector, region, kind, with_text=True):
    """The feature row of ONE company for a multiple model (kind="multiple") or the beta model.

    company_metrics: dict {metric: value} of the company
    peer_medians:    dict {metric: median over the peers} (peer_metric_medians)
    Returns {feature name: value}: every numeric feature is
        metric of the company - peer median of the metric
    (NaN if one of the two is missing; the model fills missing values), plus
    sector and region.
    """
    row = {}
    for metric in metrics_for(kind, with_text):
        own = to_number(company_metrics.get(metric))
        peer = to_number(peer_medians.get(metric))
        row[feature_name(metric)] = own - peer if not (np.isnan(own) or np.isnan(peer)) else np.nan
    row["sector"] = gf.clean_category(sector)
    row["region"] = gf.clean_category(region)
    return row


def features_to_table(feature_rows, kind, with_text=True):
    """List of feature dicts -> DataFrame with the columns in the fixed order the model expects."""
    table = pd.DataFrame(list(feature_rows), columns=feature_columns(kind, with_text))
    table[numeric_features(kind, with_text)] = table[numeric_features(kind, with_text)].astype(float)
    return table


def describe_difference(metric, difference):
    """Plain-English text for a feature value, e.g. 'higher forecast revenue growth (+4.1 pp vs peers)'."""
    label, unit = METRIC_INFO[metric]
    if difference is None or np.isnan(difference):
        return f"{label}: not available"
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
    (data update, growth or text model retrained), the context is built again."""
    return tuple(file_time(path) for path in [
        config.CURRENT_DIR / "companies.csv",
        config.CURRENT_DIR / "financials_history.csv",
        config.CURRENT_DIR / "financials.csv",
        config.CURRENT_DIR / "multiples_history.csv",
        predict_growth.MODEL_FILE,
        tf.VECTORS_FILE,
    ])


def current_metrics_table(companies, history, fx_rates, macro, with_growth=True):
    """The metrics of ALL companies at their newest fiscal year: one row per ticker (index = ticker).

    Financial metrics from metrics_from_history (the same function as in the
    training), predicted_growth from the growth model, text metrics from the
    saved description vectors (if they exist).
    """
    metric_table = history_metric_table(companies, history, fx_rates)
    table = latest_metrics(metric_table).reindex(companies["ticker"])
    table["predicted_growth"] = np.nan
    if with_growth:
        growth = growth_feature_table(companies, history, fx_rates, macro)
        growth = growth.sort_values(["ticker", "fiscal_year"]).groupby("ticker").tail(1)
        _, middle, _ = predict_growth.predict_from_features(growth[gf.FEATURE_COLUMNS])
        forecasts = pd.Series(middle, index=growth["ticker"].to_numpy())
        table["predicted_growth"] = [clip_metric("predicted_growth", v)
                                     for v in forecasts.reindex(table.index)]
    vectors = tf.load_company_vectors()
    if vectors is not None:
        text = tf.feature_part(vectors.reindex(table.index).to_numpy())
        for i, name in enumerate(TEXT_METRICS):
            table[name] = text[:, i]
    else:
        for name in TEXT_METRICS:
            table[name] = np.nan
    return table[METRICS]


def build_context(with_growth=True):
    """Load the database and compute the metrics of all companies (takes some seconds).

    Returns {"companies": companies.csv with today's multiples on the basis of
    the last fiscal year (peer_groups.fiscal_year_multiples), "metrics":
    current_metrics_table, "vectors": full description vectors (DataFrame,
    index = ticker) or None, "with_growth": True if the growth model was used}.
    """
    companies = load_data.load_companies()
    history = gf.load_history()
    fx_rates = load_data.load_fx()
    with_growth = with_growth and predict_growth.MODEL_FILE.exists()
    if with_growth:
        predict_growth.reload_model()           # make sure we use the newest growth model
    metrics = current_metrics_table(companies, history, fx_rates, load_data.load_macro(),
                                    with_growth=with_growth)
    if (config.CURRENT_DIR / "multiples_history.csv").exists():
        companies = pg.fiscal_year_multiples(companies, load_data.load_multiples_history(), fx_rates)
    return {"companies": companies, "metrics": metrics, "vectors": tf.load_company_vectors(),
            "with_growth": with_growth}


def get_context():
    """The context of build_context(); built the first time and again whenever the data
    or the growth / text model files changed."""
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
