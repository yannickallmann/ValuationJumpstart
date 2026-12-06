# AI notice: Created with the assistance of Claude Code (Anthropic).
# Reviewed and adapted by the project team.
"""
panel.py - the training data of the peer models: one row per company and fiscal year.

The data pipeline gives the multiple of every company at the end of every
fiscal year (data/current/multiples_history.csv): enterprise value at the
fiscal year end / EBITDA (or revenue) of that year. Such a table "many
companies x many years" is called a PANEL. It has many more rows than one
snapshot of today, and it lets us test the model on later years than it was
trained on.

HOW TO READ THIS FILE (top to bottom = the order in which things are built)

    1. Settings
    2. load_sources()        load the database once, compute the metrics of
                             every company and year
    3. oof_growth()          the growth forecast of every company and year, made
                             by growth models that have NOT seen the company
    4. panel_rows(), snapshot_rows(), beta_rows()
                             the ROWS: one per company and fiscal year (panel)
                             or one per company today (snapshot, beta), with
                             the actual value and the company's metrics
    5. industry_peer_lists(), similarity_peer_lists()
                             the PEERS of every row (never the company itself)
    6. similarity_errors(), best_similarity_settings()
                             tuning the similarity peers
    7. peer_table()          rows + peers -> the table the models learn from:
                             peer median, relative features and target

What one row of the final table (step 7) contains:
    actual          the multiple of that year (EV/EBITDA or EV/Revenue) or the beta
    metrics         the company's metrics in that year (relative_features), using
                    ONLY the years up to that year (no information from the future)
    peer_median     LEAVE-ONE-OUT median of "actual" over its peers IN THE SAME
                    FISCAL YEAR (the company itself excluded)
    features        metric of the company - median of that metric over its peers
    target          log(actual) - log(peer median)   (beta: actual - peer median)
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
# 1. Settings
# ---------------------------------------------------------------------------

MULTIPLES_HISTORY_FILE = config.CURRENT_DIR / "multiples_history.csv"

# Cross-validation: every company gets a fixed fold number 0..FOLDS-1.
FOLDS = 5
RANDOM_SEED = 42

# Time split: learn from fiscal years <= TIME_TRAIN_LAST_YEAR, test on years
# >= TIME_TEST_FIRST_YEAR. The growth forecasts used in the time split come from
# a growth model trained on base years <= TIME_TRAIN_LAST_YEAR - 3 (their
# 3-year targets end in TIME_TRAIN_LAST_YEAR at the latest).
TIME_TRAIN_LAST_YEAR = 2018
TIME_TEST_FIRST_YEAR = 2021

# The "period" of rows that are not a fiscal year of the panel but today's values.
SNAPSHOT = "now"


# ---------------------------------------------------------------------------
# 2. Loading the data
# ---------------------------------------------------------------------------

def company_folds(tickers):
    """A fixed fold number (0-4) for every company: {ticker: fold}.

    The companies are shuffled (always the same way, RANDOM_SEED) and dealt out
    like cards into 5 groups. All rows of a company are always in the same
    fold, so a company is never in the training and the test part at once.
    """
    unique = np.array(sorted(set(str(ticker) for ticker in tickers)))
    order = np.random.RandomState(RANDOM_SEED).permutation(len(unique))
    return {ticker: int(position % FOLDS) for position, ticker in zip(order, unique)}


def load_multiples_history():
    """multiples_history.csv: one row per company and fiscal year."""
    table = pd.read_csv(MULTIPLES_HISTORY_FILE)
    table["fiscal_year"] = pd.to_numeric(table["fiscal_year"], errors="coerce")
    return table[table["fiscal_year"].notna()].astype({"fiscal_year": int})


def load_sources():
    """Everything the panel needs, loaded and prepared once. Returns a dict:

    companies         companies.csv
    fx_rates          fx_rates.csv
    multiples_history multiples_history.csv
    metric_table      the financial metrics of every company and fiscal year
    growth_features   the inputs of the growth model for every company and fiscal year
    growth_training   the training table of the growth model (features + real growth)
    folds             {ticker: fold number}
    (train_peer_models.prepare_sources adds the description vectors and the growth forecasts.)
    """
    companies = load_data.load_companies()
    history = gf.load_history()
    fx_rates, macro = load_data.load_fx(), load_data.load_macro()
    return {
        "companies": companies,
        "fx_rates": fx_rates,
        "multiples_history": load_multiples_history(),
        "metric_table": rf.history_metric_table(companies, history, fx_rates),
        "growth_features": rf.growth_feature_table(companies, history, fx_rates, macro),
        "growth_training": gf.build_training_table(history, companies, macro, fx_rates),
        "folds": company_folds(companies["ticker"]),
    }


# ---------------------------------------------------------------------------
# 3. Growth forecasts the company has not "seen"
# ---------------------------------------------------------------------------

def oof_growth(sources, max_train_year=None, test_fold=None):
    """Growth forecast of every company and fiscal year, OUT-OF-FOLD ("oof").

    The forecast growth is a feature of the peer models. If it came from the
    saved growth model, that model would already have seen the real future
    growth of the company (it was trained on it): the feature would be too
    good. So for each of the 5 company folds, a copy of the growth model (same
    settings) is trained on the companies of the OTHER folds and predicts all
    years of the companies in this fold. A company's forecast never comes from
    a model that has seen this company.

    max_train_year: only train on base years <= this, so the growth model has
                    not seen the "future" of a time split either.
    test_fold:      for the company + time split: the companies of this fold are
                    the test companies of the peer model and are left out of ALL
                    growth models. (Their own forecasts then come from a model
                    trained on all training companies.)
    Returns a Series indexed by (ticker, fiscal_year).
    """
    saved = predict_growth.load_model()
    features, training = sources["growth_features"], sources["growth_training"]
    fold_of_feature_row = features["ticker"].map(sources["folds"]).fillna(-1).to_numpy()
    fold_of_training_row = training["ticker"].map(sources["folds"]).fillna(-1).to_numpy()

    # Which training rows of the growth model may be used at all.
    allowed = np.ones(len(training), dtype=bool)
    if max_train_year is not None:
        allowed &= (training["fiscal_year"] <= max_train_year).to_numpy()
    if test_fold is not None:
        allowed &= fold_of_training_row != test_fold

    forecasts = np.full(len(features), np.nan)
    for fold in range(FOLDS):
        fit_rows = allowed & (fold_of_training_row != fold)
        model = clone(saved["model"]).fit(training[fit_rows], training["target"][fit_rows])
        rows_of_fold = fold_of_feature_row == fold
        if rows_of_fold.any():
            forecasts[rows_of_fold] = model.predict(features[rows_of_fold])

    forecasts = np.clip(forecasts, saved["target_min"], saved["target_max"])
    forecasts = [rf.clip_metric("predicted_growth", value) for value in forecasts]
    return pd.Series(forecasts, index=pd.MultiIndex.from_frame(features[["ticker", "fiscal_year"]]))


def with_growth(rows, forecasts):
    """A copy of rows with the column predicted_growth_time replaced by other forecasts."""
    keys = pd.MultiIndex.from_arrays([rows["ticker"], rows["fiscal_year"]])
    return rows.assign(predicted_growth_time=forecasts.reindex(keys).to_numpy())


def with_text(rows, vectors):
    """A copy of rows with the text metrics (text_1 ... text_12) taken from the given
    description vectors (DataFrame, index = ticker; None = no text: all missing)."""
    rows = rows.copy()
    if vectors is not None:
        text = tf.feature_part(vectors.reindex(rows["ticker"]).to_numpy())
    else:
        text = np.full((len(rows), len(rf.TEXT_METRICS)), np.nan)
    for i, name in enumerate(rf.TEXT_METRICS):
        rows[name] = text[:, i]
    return rows


# ---------------------------------------------------------------------------
# 4. The rows (panel, snapshot, beta)
# ---------------------------------------------------------------------------

def rows_with_metrics(usable, fiscal_year, period, actual_column, sources, vectors):
    """Build the rows for the companies (and years) in `usable` and add their metrics.

    usable:        the usable rows of multiples_history.csv or of companies.csv
    fiscal_year:   the fiscal year of every row (whose metrics are used)
    period:        the group inside which peers are searched: the fiscal year
                   (panel) or SNAPSHOT = "now"
    actual_column: the column with the value we model (ev_ebitda, ev_revenue, beta_unlevered)
    """
    rows = pd.DataFrame({
        "ticker": usable["ticker"].astype(str).to_numpy(),
        "name": usable["name"].to_numpy(),
        "period": period,
        "fiscal_year": fiscal_year,
        "region": usable["region"].to_numpy(),
        "sector": usable["sector"].to_numpy(),
        "industry": usable["industry"].to_numpy(),
        "actual": pd.to_numeric(usable[actual_column]).to_numpy(dtype=float),
    })
    rows = rows[rows["fiscal_year"].notna()].astype({"fiscal_year": int})
    rows = rows.drop_duplicates(["ticker", "fiscal_year"]).copy()

    # The metrics of the fiscal year of every row: financial metrics, the two
    # growth forecasts (normal and time-split version) and the text metrics.
    keys = pd.MultiIndex.from_arrays([rows["ticker"], rows["fiscal_year"]])
    metrics = sources["metric_table"].set_index(["ticker", "fiscal_year"]).reindex(keys)
    for name in rf.FINANCIAL_METRICS:
        if name != "predicted_growth":
            rows[name] = metrics[name].to_numpy()
    rows["predicted_growth"] = sources["growth_oof"].reindex(keys).to_numpy()
    rows["predicted_growth_time"] = sources["growth_oof_time"].reindex(keys).to_numpy()
    rows = with_text(rows, vectors)
    # Companies without metrics for that year (no history row) cannot be used.
    return rows[rows["log_revenue_usd"].notna()].reset_index(drop=True)


def panel_rows(sources, target, vectors, drop_flagged=True):
    """The panel rows of one multiple (target = "ev_ebitda" or "ev_revenue"):
    every usable company x fiscal year of multiples_history.csv, with its metrics."""
    history = sources["multiples_history"]
    usable = history[pg.usable_mask(history, target, drop_flagged)]
    names = sources["companies"].set_index("ticker")["name"]
    usable = usable.assign(name=names.reindex(usable["ticker"]).to_numpy())
    fiscal_year = usable["fiscal_year"].to_numpy()
    return rows_with_metrics(usable, fiscal_year, fiscal_year.astype(str), target, sources, vectors)


def newest_fiscal_year(sources, tickers):
    """The newest fiscal year with metrics of each of the tickers (NaN if there is none)."""
    newest = rf.latest_metrics(sources["metric_table"])["fiscal_year"]
    return newest.reindex(tickers).to_numpy()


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
    fiscal_year = newest_fiscal_year(sources, usable["ticker"])
    return rows_with_metrics(usable, fiscal_year, SNAPSHOT, target, sources, vectors)


def beta_rows(sources, vectors):
    """Today's unlevered betas (companies.csv) with the metrics of each company's newest fiscal year.

    Beta only exists as a snapshot (60 months of prices up to today), so there
    is no panel for beta.
    """
    usable = pg.peer_universe(sources["companies"], "beta")
    fiscal_year = newest_fiscal_year(sources, usable["ticker"])
    return rows_with_metrics(usable, fiscal_year, SNAPSHOT, "beta_unlevered", sources, vectors)


# ---------------------------------------------------------------------------
# 5. The peers of every row (leave-one-out, same period)
# ---------------------------------------------------------------------------
# A "peer list" is, for every row, the POSITIONS (row numbers) of its peers.
# rows.groupby("period").indices gives {period: positions of the rows of that
# period}: peers are always searched inside the same period.

def industry_peer_lists(rows, min_peers=pg.MIN_PEERS):
    """Industry peers of every row: same rule as peer_groups.select_peers, inside the same period.

    Same industry if it has >= min_peers other companies in that period, else
    same sector, else all companies of the period. The row itself is never a
    peer (leave-one-out). Returns (list of position arrays, list of level texts).
    """
    nobody = np.array([], dtype=int)
    peer_lists, levels = [None] * len(rows), [None] * len(rows)
    for positions in rows.groupby("period").indices.values():
        part = rows.iloc[positions]
        by_industry = {key: positions[idx] for key, idx in part.groupby("industry").indices.items()}
        by_sector = {key: positions[idx] for key, idx in part.groupby("sector").indices.items()}
        for position, industry, sector in zip(positions, part["industry"], part["sector"]):
            candidates = by_industry.get(industry, nobody)
            candidates = candidates[candidates != position]
            level = "industry"
            if len(candidates) < min_peers:
                candidates = by_sector.get(sector, nobody)
                candidates = candidates[candidates != position]
                level = "sector"
            if len(candidates) < min_peers:
                candidates = positions[positions != position]
                level = "all companies"
            peer_lists[position], levels[position] = candidates, level
    return peer_lists, levels


def similarity_inputs(rows, vectors, stats_mask=None):
    """What the similarity distance needs for every row: the description vector
    (length 1, zeros if missing) and the standardized financials.

    The financials are standardized inside each period (average and standard
    deviation of that period). stats_mask: only these rows (the training
    companies) are used to compute the average and standard deviation, so
    nothing is "fitted" on test companies.
    """
    if vectors is not None:
        text = vectors.reindex(rows["ticker"]).to_numpy(dtype=float)
        text = tf.normalize_rows(np.nan_to_num(text))
    else:
        text = np.zeros((len(rows), 1))
    financials = sp.similarity_financials(rows)
    z = np.zeros(financials.shape)
    for positions in rows.groupby("period").indices.values():
        basis = positions
        if stats_mask is not None and stats_mask[positions].sum() >= 10:
            basis = positions[stats_mask[positions]]
        stats = sp.standardization(financials.iloc[basis])
        z[positions] = sp.standardize(financials.iloc[positions], stats)
    return text, z


def similarity_peer_lists(rows, vectors, settings, stats_mask=None):
    """The k most similar companies of every row, inside the same period (leave-one-out).

    settings: {"text_weight": ..., "sector_penalty": ..., "k": ...} (similarity_peers.py).
    """
    text, z = similarity_inputs(rows, vectors, stats_mask)
    sectors = rows["sector"].to_numpy(dtype=object)
    peer_lists = [None] * len(rows)
    for positions in rows.groupby("period").indices.values():
        # Distance of every company of the period to every other one.
        parts = sp.distance_parts(text[positions], z[positions], sectors[positions],
                                  text[positions], z[positions], sectors[positions])
        neighbours = sp.loo_neighbours(parts, settings, settings["k"])
        for row_number, position in enumerate(positions):
            peer_lists[position] = positions[neighbours[row_number]]
    return peer_lists, ["similarity"] * len(rows)


# ---------------------------------------------------------------------------
# 6. Tuning the similarity peers
# ---------------------------------------------------------------------------

def similarity_errors(rows, vectors, kind="multiple", stats_mask=None, row_mask=None):
    """How good is the similarity peer median for every setting of the grid?

    For every combination of text weight, sector penalty and k: the absolute
    error of the leave-one-out peer median of every row. The error is measured
    in logs for a multiple (|log peer median - log actual|, a percentage error)
    and directly for beta.
    Returns {(text_weight, sector_penalty, k): array with one error per row}.
    The best setting is then chosen on TRAINING rows only (best_similarity_settings).
    row_mask: only the periods that contain such rows are computed (faster);
    the other rows get NaN.
    """
    text, z = similarity_inputs(rows, vectors, stats_mask)
    sectors = rows["sector"].to_numpy(dtype=object)
    actual = rows["actual"].to_numpy(dtype=float)
    if kind == "multiple":
        actual = np.log(actual)
    largest_k = max(sp.K_VALUES)

    errors = {}
    for settings in sp.all_settings():
        for k in sp.K_VALUES:
            errors[(settings["text_weight"], settings["sector_penalty"], k)] = np.full(len(rows), np.nan)

    for positions in rows.groupby("period").indices.values():
        if row_mask is not None and not row_mask[positions].any():
            continue
        parts = sp.distance_parts(text[positions], z[positions], sectors[positions],
                                  text[positions], z[positions], sectors[positions])
        for settings in sp.all_settings():
            # The largest_k nearest peers, nearest first: the first k of them are
            # the peers for a smaller k.
            neighbours = positions[sp.loo_neighbours(parts, settings, largest_k)]
            for k in sp.K_VALUES:
                peer_medians = np.median(actual[neighbours[:, :k]], axis=1)
                key = (settings["text_weight"], settings["sector_penalty"], k)
                errors[key][positions] = np.abs(peer_medians - actual[positions])
    return errors


def best_similarity_settings(errors, mask=None):
    """The setting of the grid with the smallest average error on the rows in mask (all rows if None)."""
    best_key, best_error = None, np.inf
    for key, values in errors.items():
        error = float(np.nanmean(values if mask is None else values[mask]))
        if error < best_error:
            best_key, best_error = key, error
    return {"text_weight": best_key[0], "sector_penalty": best_key[1], "k": best_key[2], "mae": best_error}


# ---------------------------------------------------------------------------
# 7. Peer medians, relative features and the target
# ---------------------------------------------------------------------------

def sector_loo_medians(rows):
    """Baseline: median "actual" of all OTHER companies of the same sector in the same period."""
    result = np.full(len(rows), np.nan)
    actual = rows["actual"].to_numpy(dtype=float)
    for positions in rows.groupby(["period", "sector"]).indices.values():
        for position in positions:
            others = positions[positions != position]
            if len(others):
                result[position] = np.median(actual[others])
    return result


def peer_table(rows, method, vectors=None, settings=None, kind="multiple", stats_mask=None):
    """rows + their peers -> the table the peer models learn from.

    method: "industry" or "similarity" (then vectors and settings are needed).
    Returns a NEW table: the rows plus
        peer_median, peer_level, peer_count, sector_median
        one feature per metric: metric of the company - median of the metric over its peers
        target = log(actual) - log(peer median) (multiple) or actual - peer median (beta)
    Rows without a target (no peers) are dropped.
    """
    if method == "industry":
        peer_lists, levels = industry_peer_lists(rows)
    else:
        peer_lists, levels = similarity_peer_lists(rows, vectors, settings or sp.DEFAULT_SETTINGS, stats_mask)

    table = rows.copy()
    actual = table["actual"].to_numpy(dtype=float)
    # predicted_growth_time = the growth forecast for the splits by time (see oof_growth).
    metric_names = rf.metrics_for(kind) + ["predicted_growth_time"]
    metrics = table[metric_names].to_numpy(dtype=float)

    # For every row: the median of "actual" and of every metric over its peers.
    peer_median = np.full(len(table), np.nan)
    metric_medians = np.full(metrics.shape, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)      # a metric missing for all peers is fine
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

    # The relative features: how the company differs from its peers.
    differences = metrics - metric_medians
    for i, metric in enumerate(metric_names):
        table[rf.feature_name(metric)] = differences[:, i]

    if kind == "multiple":
        table["target"] = np.log(actual) - np.log(peer_median)
    else:
        table["target"] = actual - peer_median
    return table[np.isfinite(table["target"])].reset_index(drop=True)
