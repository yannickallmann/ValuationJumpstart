"""
panel.py - the training data of the multiple models: a PANEL of companies x fiscal years.

The first version of the model learned from ONE snapshot: today's multiple of
~1,850 companies. Now the data pipeline also gives the multiple of every
company at the end of every fiscal year (data/current/multiples_history.csv):
enterprise value at the fiscal year end / EBITDA (or revenue) of that year.
Such a table "many companies x many years" is called a PANEL. It has many more
rows (one per company and year) and lets us test the model on later years
than it was trained on (a "time split").

What this file builds (one row per company and fiscal year, for one multiple):
    actual          the multiple of that year (EV/EBITDA or EV/Revenue)
    metrics         the company's metrics in that year (relative_features), using
                    ONLY the years up to that year (no information from the future)
    predicted_growth  the growth model's forecast, made OUT-OF-FOLD: the forecast
                    of a company always comes from a growth model that was trained
                    WITHOUT this company (see oof_growth)
    peer median     LEAVE-ONE-OUT median multiple of its peers IN THE SAME
                    FISCAL YEAR (the company itself excluded)
    features        metric - peer median of the metric (relative_features.make_feature_row)
    target          log(actual) - log(peer median)

The peers of a row are either the classic industry peers (same rule as
peer_groups.select_peers: industry if >= 8 peers, else sector) or the most
similar companies (similarity_peers.py).

Two kinds of tables are built with the same functions:
    panel       rows of multiples_history.csv (period = fiscal year)
    snapshot    today's multiples of companies.csv (period = "now"), with the
                metrics of the newest fiscal year (comparable with the first
                version of the model)
"""

import warnings

import numpy as np
import pandas as pd
from sklearn.base import clone

import config
from data_pipeline import load_data
from ml import growth_features as gf
from ml import peer_groups as pg
from ml import predict_growth
from ml import relative_features as rf
from ml import similarity_peers as sp
from ml import text_features as tf

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

MULTIPLES_HISTORY_FILE = config.CURRENT_DIR / "multiples_history.csv"

# The two multiples we model (details in peer_groups.MULTIPLES).
TARGETS = pg.MULTIPLES

# Cross-validation: every company gets a fixed fold number 0..FOLDS-1.
FOLDS = 5
RANDOM_SEED = 42

# Time split: learn from fiscal years <= TIME_TRAIN_LAST_YEAR, test on years
# >= TIME_TEST_FIRST_YEAR. The growth forecasts used in the time split come from
# a growth model trained on base years <= TIME_TRAIN_LAST_YEAR - 3 (their
# 3-year targets end in TIME_TRAIN_LAST_YEAR at the latest).
TIME_TRAIN_LAST_YEAR = 2018
TIME_TEST_FIRST_YEAR = 2021

SNAPSHOT = "now"


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def company_folds(tickers, folds=FOLDS, seed=RANDOM_SEED):
    """A fixed fold number (0..folds-1) for every company: {ticker: fold}.

    All rows of a company are always in the same fold ("GroupKFold by
    company"), so a company is never in the training and the test part at once.
    """
    unique = np.array(sorted(set(str(t) for t in tickers)))
    order = np.random.RandomState(seed).permutation(len(unique))
    return {ticker: int(position % folds) for position, ticker in zip(order, unique)}


# ---------------------------------------------------------------------------
# Loading the data
# ---------------------------------------------------------------------------

def load_multiples_history(path=None):
    """multiples_history.csv (one row per company and fiscal year) or None if it does not exist."""
    path = path or MULTIPLES_HISTORY_FILE
    if not path.exists():
        return None
    table = pd.read_csv(path)
    table["fiscal_year"] = pd.to_numeric(table["fiscal_year"], errors="coerce")
    return table[table["fiscal_year"].notna()].astype({"fiscal_year": int})


def load_sources(progress=None, multiples_history=None):
    """Everything the panel needs, loaded and prepared once. Returns a dict.

    multiples_history: optional table to use instead of data/current/multiples_history.csv.
    """
    progress = progress or (lambda message, fraction: None)
    progress("Loading the database", 0.0)
    companies = load_data.load_companies()
    history = gf.load_history()
    fx_rates, macro = load_data.load_fx(), load_data.load_macro()
    if multiples_history is None:
        multiples_history = load_multiples_history()

    progress("Computing the metrics of every company and fiscal year", 0.1)
    metric_table = rf.history_metric_table(companies, history, fx_rates)
    progress("Building the growth model inputs of every company and fiscal year", 0.4)
    growth_features = rf.growth_feature_table(companies, history, fx_rates, macro)
    growth_training = gf.build_training_table(history, companies, macro, fx_rates)
    return {
        "companies": companies,
        "fx_rates": fx_rates,
        "multiples_history": multiples_history,
        "metric_table": metric_table,
        "growth_features": growth_features,
        "growth_training": growth_training,
        "folds": company_folds(companies["ticker"]),
    }


# ---------------------------------------------------------------------------
# Out-of-fold growth forecasts
# ---------------------------------------------------------------------------

def oof_growth(sources, max_train_year=None):
    """Growth forecast of every company and fiscal year, OUT-OF-FOLD.

    For each of the 5 company folds, a copy of the saved growth model (same
    settings) is trained on the growth training rows of the OTHER 4 folds and
    predicts all years of the companies in this fold. So a company's forecast
    never comes from a model that has seen this company.
    max_train_year: only use training rows with base year <= this (for the
    time split, so the growth model has not seen the "future" either).
    Returns a Series indexed by (ticker, fiscal_year).
    """
    template = predict_growth.load_model()
    features, training = sources["growth_features"], sources["growth_training"]
    folds = sources["folds"]
    feature_fold = features["ticker"].map(folds).fillna(-1).to_numpy()
    training_fold = training["ticker"].map(folds).fillna(-1).to_numpy()
    if max_train_year is not None:
        in_time = (training["fiscal_year"] <= max_train_year).to_numpy()
    else:
        in_time = np.ones(len(training), dtype=bool)

    result = np.full(len(features), np.nan)
    for fold in range(FOLDS):
        fit_rows = (training_fold != fold) & in_time
        model = clone(template["model"]).fit(training[fit_rows], training["target"][fit_rows])
        rows = feature_fold == fold
        if rows.any():
            result[rows] = model.predict(features[rows])
    result = np.clip(result, template["target_min"], template["target_max"])
    result = [rf.clip_metric("predicted_growth", value) for value in result]
    return pd.Series(result, index=pd.MultiIndex.from_frame(features[["ticker", "fiscal_year"]]))


def nested_oof_growth(sources, test_fold, max_train_year):
    """Growth forecasts for ONE part of the company + time split (the strictest test).

    In this part the companies of test_fold are the test companies, all other
    companies are training companies, and only base years <= max_train_year
    may be used (their 3-year targets end before the training cut-off).
    - test companies: forecast from a growth model trained on ALL training
      companies (never on the test companies),
    - training companies: forecast OUT-OF-FOLD among the training companies
      (from a model trained on the other training folds), so the training rows
      get forecasts of the same quality as the test rows.
    Returns a Series indexed by (ticker, fiscal_year).
    """
    template = predict_growth.load_model()
    features, training = sources["growth_features"], sources["growth_training"]
    folds = sources["folds"]
    feature_fold = features["ticker"].map(folds).fillna(-1).to_numpy()
    training_fold = training["ticker"].map(folds).fillna(-1).to_numpy()
    in_time = (training["fiscal_year"] <= max_train_year).to_numpy()
    result = np.full(len(features), np.nan)
    for fold in range(FOLDS):
        # fold == test_fold: model on all training folds; otherwise also leave out this fold.
        fit_rows = in_time & (training_fold != test_fold) & (training_fold != fold)
        model = clone(template["model"]).fit(training[fit_rows], training["target"][fit_rows])
        rows = feature_fold == fold
        if rows.any():
            result[rows] = model.predict(features[rows])
    result = np.clip(result, template["target_min"], template["target_max"])
    result = [rf.clip_metric("predicted_growth", value) for value in result]
    return pd.Series(result, index=pd.MultiIndex.from_frame(features[["ticker", "fiscal_year"]]))


def with_growth(rows, forecasts, column="predicted_growth_time"):
    """A copy of rows with the growth forecast column replaced by other forecasts."""
    keys = pd.MultiIndex.from_arrays([rows["ticker"], rows["fiscal_year"]])
    return rows.assign(**{column: forecasts.reindex(keys).to_numpy()})


def with_text(rows, vectors):
    """A copy of rows with the text metrics taken from other description vectors."""
    rows = rows.copy()
    if vectors is not None:
        text = tf.feature_part(vectors.reindex(rows["ticker"]).to_numpy())
    else:
        text = np.full((len(rows), len(rf.TEXT_METRICS)), np.nan)
    for i, name in enumerate(rf.TEXT_METRICS):
        rows[name] = text[:, i]
    return rows


def add_growth_forecasts(sources):
    """Add the out-of-fold forecasts (normal + time-split version) to sources (in place)."""
    sources["growth_oof"] = oof_growth(sources)
    sources["growth_oof_time"] = oof_growth(sources, max_train_year=TIME_TRAIN_LAST_YEAR - 3)
    return sources


# ---------------------------------------------------------------------------
# The rows of one table (panel or snapshot)
# ---------------------------------------------------------------------------

def attach_metrics(rows, sources, vectors):
    """Add the metrics of the fiscal year of every row (financial, growth, text).

    vectors: description vectors (DataFrame, index = ticker) or None.
    """
    metrics = sources["metric_table"].set_index(["ticker", "fiscal_year"])
    keys = pd.MultiIndex.from_arrays([rows["ticker"], rows["fiscal_year"]])
    found = metrics.reindex(keys)
    for name in rf.FINANCIAL_METRICS:
        if name != "predicted_growth":
            rows[name] = found[name].to_numpy()
    rows["predicted_growth"] = sources["growth_oof"].reindex(keys).to_numpy()
    rows["predicted_growth_time"] = sources["growth_oof_time"].reindex(keys).to_numpy()
    if vectors is not None:
        text = tf.feature_part(vectors.reindex(rows["ticker"]).to_numpy())
    else:
        text = np.full((len(rows), len(rf.TEXT_METRICS)), np.nan)
    for i, name in enumerate(rf.TEXT_METRICS):
        rows[name] = text[:, i]
    # Companies without metrics for that year (no history row) cannot be used.
    return rows[rows["log_revenue_usd"].notna()].reset_index(drop=True)


def company_columns(sources):
    """name, region, sector, industry of every company (today's classification)."""
    return sources["companies"].set_index("ticker")[["name", "region", "sector", "industry"]]


def panel_rows(sources, target, vectors, drop_flagged=True):
    """The panel rows of one multiple: usable rows of multiples_history.csv with their metrics."""
    history = sources["multiples_history"]
    if history is None:
        raise FileNotFoundError(f"{MULTIPLES_HISTORY_FILE} does not exist yet.")
    history = history.copy()
    info = company_columns(sources)
    for column in ["sector", "industry", "region"]:
        if column not in history.columns:
            history[column] = info[column].reindex(history["ticker"]).to_numpy()
    usable = history[pg.usable_mask(history, target, drop_flagged)]
    rows = pd.DataFrame({
        "ticker": usable["ticker"].astype(str).to_numpy(),
        "name": info["name"].reindex(usable["ticker"]).to_numpy(),
        "period": usable["fiscal_year"].astype(str).to_numpy(),
        "fiscal_year": usable["fiscal_year"].astype(int).to_numpy(),
        "region": usable["region"].to_numpy(),
        "sector": usable["sector"].to_numpy(),
        "industry": usable["industry"].to_numpy(),
        "actual": pd.to_numeric(usable[TARGETS[target]["value"]]).to_numpy(dtype=float),
    })
    rows = rows.drop_duplicates(["ticker", "fiscal_year"])
    return attach_metrics(rows, sources, vectors)


def snapshot_rows(sources, target, vectors, basis="fiscal_year"):
    """Today's multiples with the metrics of each company's newest fiscal year.

    basis="fiscal_year": EV today / EBITDA (revenue) of the newest fiscal year
                         (peer_groups.fiscal_year_multiples, what the app uses)
    basis="ttm":         Yahoo's EV / EBITDA of the last twelve months (companies.csv,
                         what the first model version used)
    """
    companies = sources["companies"]
    if basis == "fiscal_year":
        companies = pg.fiscal_year_multiples(companies, sources["multiples_history"], sources["fx_rates"])
    usable = companies[pg.snapshot_usable(companies, target)]
    newest = rf.latest_metrics(sources["metric_table"])["fiscal_year"]
    rows = pd.DataFrame({
        "ticker": usable["ticker"].astype(str).to_numpy(),
        "name": usable["name"].to_numpy(),
        "period": SNAPSHOT,
        "fiscal_year": newest.reindex(usable["ticker"]).to_numpy(),
        "region": usable["region"].to_numpy(),
        "sector": usable["sector"].to_numpy(),
        "industry": usable["industry"].to_numpy(),
        "actual": pd.to_numeric(usable[TARGETS[target]["value"]]).to_numpy(dtype=float),
    })
    rows = rows[rows["fiscal_year"].notna()].astype({"fiscal_year": int})
    return attach_metrics(rows, sources, vectors)


def beta_rows(sources, vectors):
    """Today's unlevered betas (companies.csv) with the metrics of each company's newest fiscal year.

    Beta only exists as a snapshot (60 months of prices up to today), so there
    is no panel for beta.
    """
    usable = pg.peer_universe(sources["companies"], "beta")
    newest = rf.latest_metrics(sources["metric_table"])["fiscal_year"]
    rows = pd.DataFrame({
        "ticker": usable["ticker"].astype(str).to_numpy(),
        "name": usable["name"].to_numpy(),
        "period": SNAPSHOT,
        "fiscal_year": newest.reindex(usable["ticker"]).to_numpy(),
        "region": usable["region"].to_numpy(),
        "sector": usable["sector"].to_numpy(),
        "industry": usable["industry"].to_numpy(),
        "actual": pd.to_numeric(usable["beta_unlevered"]).to_numpy(dtype=float),
    })
    rows = rows[rows["fiscal_year"].notna()].astype({"fiscal_year": int})
    return attach_metrics(rows, sources, vectors)


# ---------------------------------------------------------------------------
# Peers of every row (leave-one-out, same period)
# ---------------------------------------------------------------------------

def industry_peer_lists(rows, min_peers=pg.MIN_PEERS):
    """Industry peers of every row: same rule as peer_groups.select_peers, inside the same period.

    Same industry if it has >= min_peers other companies in that period, else
    same sector, else all companies of the period. The row itself is never a
    peer (leave-one-out). Returns (list of position arrays, list of level texts).
    """
    peer_lists, levels = [None] * len(rows), [None] * len(rows)
    for _, positions in rows.groupby("period").indices.items():
        part = rows.iloc[positions]
        by_industry = {key: positions[idx] for key, idx in part.groupby("industry").indices.items()}
        by_sector = {key: positions[idx] for key, idx in part.groupby("sector").indices.items()}
        for position, industry, sector in zip(positions, part["industry"], part["sector"]):
            candidates = by_industry.get(industry, np.array([], dtype=int))
            candidates = candidates[candidates != position]
            level = "industry"
            if len(candidates) < min_peers:
                candidates = by_sector.get(sector, np.array([], dtype=int))
                candidates = candidates[candidates != position]
                level = "sector"
            if len(candidates) < min_peers:
                candidates = positions[positions != position]
                level = "all companies"
            peer_lists[position], levels[position] = candidates, level
    return peer_lists, levels


def similarity_inputs(rows, vectors, stats_mask=None):
    """Description vectors (length 1, zeros if missing) and standardized financials of every row.

    The financials are standardized inside each period (mean / std of that
    period). stats_mask: only these rows (the training companies) are used to
    compute the mean / std, so nothing is "fitted" on test companies.
    """
    if vectors is not None:
        full = vectors.reindex(rows["ticker"]).to_numpy(dtype=float)
        full = tf.normalize_rows(np.nan_to_num(full))
    else:
        full = np.zeros((len(rows), 1))
    financials = sp.similarity_financials(rows)
    z = np.zeros(financials.shape)
    for _, positions in rows.groupby("period").indices.items():
        basis = positions
        if stats_mask is not None and stats_mask[positions].sum() >= 10:
            basis = positions[stats_mask[positions]]
        stats = sp.standardization(financials.iloc[basis])
        z[positions] = sp.standardize(financials.iloc[positions], stats)
    return full, z


def similarity_peer_lists(rows, vectors, settings, k=None, stats_mask=None):
    """The k most similar companies of every row, inside the same period (leave-one-out)."""
    k = k or settings["k"]
    full, z = similarity_inputs(rows, vectors, stats_mask)
    sectors = rows["sector"].to_numpy(dtype=object)
    peer_lists = [None] * len(rows)
    for _, positions in rows.groupby("period").indices.items():
        parts = sp.distance_parts(full[positions], z[positions], sectors[positions],
                                  full[positions], z[positions], sectors[positions])
        neighbours = sp.loo_neighbours(parts, settings, k)
        for row_number, position in enumerate(positions):
            peer_lists[position] = positions[neighbours[row_number]]
    return peer_lists, ["similarity"] * len(rows)


def similarity_errors(rows, vectors, k_values=sp.K_VALUES, kind="multiple", stats_mask=None, row_mask=None):
    """For every grid setting and k: the absolute error of the LOO k-nearest-peer median per row.

    The error is measured in logs for a multiple (|log peer median - log actual|,
    i.e. a percentage error) and directly for beta.
    Returns {(text_weight, sector_penalty, k): numpy array of errors (one per row)}.
    Used to TUNE the weights: the best setting is chosen on training rows only.
    row_mask: only the periods that contain such rows are computed (faster);
    the other rows get NaN.
    """
    full, z = similarity_inputs(rows, vectors, stats_mask)
    sectors = rows["sector"].to_numpy(dtype=object)
    log_actual = rows["actual"].to_numpy(dtype=float)
    if kind == "multiple":
        log_actual = np.log(log_actual)
    max_k = max(k_values)
    errors = {(s["text_weight"], s["sector_penalty"], k): np.full(len(rows), np.nan)
              for s in sp.all_settings() for k in k_values}
    for _, positions in rows.groupby("period").indices.items():
        if row_mask is not None and not row_mask[positions].any():
            continue
        parts = sp.distance_parts(full[positions], z[positions], sectors[positions],
                                  full[positions], z[positions], sectors[positions])
        for settings in sp.all_settings():
            neighbours = positions[sp.loo_neighbours(parts, settings, max_k)]
            for k in k_values:
                medians = np.median(log_actual[neighbours[:, :k]], axis=1)
                errors[(settings["text_weight"], settings["sector_penalty"], k)][positions] = \
                    np.abs(medians - log_actual[positions])
    return errors


def best_similarity_settings(errors, mask=None):
    """The grid setting with the smallest mean error on the rows in mask (all rows if None)."""
    def score(key):
        values = errors[key] if mask is None else errors[key][mask]
        return float(np.nanmean(values))
    best = min(errors, key=score)
    return {"text_weight": best[0], "sector_penalty": best[1], "k": best[2], "mae": score(best)}


# ---------------------------------------------------------------------------
# Peer medians, relative features and the target
# ---------------------------------------------------------------------------

def sector_loo_medians(rows):
    """Baseline: median multiple of all OTHER companies of the same sector in the same period."""
    result = np.full(len(rows), np.nan)
    actual = rows["actual"].to_numpy(dtype=float)
    for _, positions in rows.groupby(["period", "sector"]).indices.items():
        for position in positions:
            others = positions[positions != position]
            if len(others):
                result[position] = np.median(actual[others])
    return result


def add_peer_features(rows, peer_lists, levels, kind="multiple"):
    """Peer median, peer count, sector median, relative features and target of every row.

    Returns a NEW table: the rows + peer_median, peer_level, peer_count,
    sector_median, every feature of relative_features.numeric_features(kind)
    and target = log(actual) - log(peer median) (multiple) or actual - peer
    median (beta).
    """
    table = rows.copy()
    actual = table["actual"].to_numpy(dtype=float)
    # predicted_growth_time = the growth forecast of the time split (see oof_growth).
    metric_names = rf.metrics_for(kind) + ["predicted_growth_time"]
    metrics = table[metric_names].to_numpy(dtype=float)
    peer_median = np.full(len(table), np.nan)
    metric_medians = np.full(metrics.shape, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)      # all-NaN columns are fine
        for position, peers in enumerate(peer_lists):
            if peers is None or len(peers) == 0:
                continue
            peer_median[position] = np.median(actual[peers])
            metric_medians[position] = np.nanmedian(metrics[peers], axis=0)
    table["peer_median"] = peer_median
    with np.errstate(divide="ignore", invalid="ignore"):
        table["log_peer_median"] = np.log(peer_median) if kind == "multiple" else peer_median
    table["peer_level"] = levels
    table["peer_count"] = [0 if peers is None else len(peers) for peers in peer_lists]
    table["sector_median"] = sector_loo_medians(table)
    differences = metrics - metric_medians
    for i, metric in enumerate(metric_names):
        table[rf.feature_name(metric)] = differences[:, i]
    if kind == "multiple":
        table["target"] = np.log(actual) - np.log(peer_median)
    else:
        table["target"] = actual - peer_median
    table = table[np.isfinite(table["target"])].reset_index(drop=True)
    return table


def peer_table(rows, method, vectors=None, settings=None, kind="multiple", stats_mask=None):
    """rows + peers (method "industry" or "similarity") + relative features + target."""
    if method == "industry":
        peer_lists, levels = industry_peer_lists(rows)
    else:
        peer_lists, levels = similarity_peer_lists(rows, vectors, settings or sp.DEFAULT_SETTINGS,
                                                   stats_mask=stats_mask)
    return add_peer_features(rows, peer_lists, levels, kind)
