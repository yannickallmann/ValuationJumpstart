"""
train_peer_models.py - trains and evaluates the "peer median + ML adjustment" models.

THE IDEA
    A classic comps valuation takes the median multiple (EV/EBITDA or
    EV/Revenue) or the median unlevered beta of the PEERS. But a company that
    grows faster or is more profitable than its peers usually deserves a HIGHER
    multiple. The ML model learns how far a company's value sits above or below
    its peer median, depending on how the company differs from its peers
    (features: see relative_features.py):

        adjusted multiple = peer median x ML adjustment
        adjusted beta     = peer median + ML adjustment

    Because the app model is a linear formula (Ridge regression), the
    adjustment can be split into one part per feature and shown as a waterfall:
        peer median 12.0x -> +2.1x higher growth -> -0.8x lower margin -> 13.3x

THE MODELS
    multiples  trained on the PANEL (panel.py): every company x fiscal year with
               a usable multiple, ~20,000 rows. Two multiples:
               EV/EBITDA  (only companies with EBITDA > 0)
               EV/Revenue (also loss-making companies, revenue > 0)
               target = log(multiple) - log(peer median multiple of the SAME fiscal year)
               We use logarithms ("log") because multiples are ratios: a company
               at 15x vs a median of 10x is +50%, and log(15) - log(10) = 0.405 =
               log(1.5). The model then predicts a PERCENTAGE adjustment.
    beta       today's unlevered betas (one row per company).
               target = beta_unlevered - peer median beta_unlevered

    Two PEER METHODS for each model:
    industry   same industry (if >= 8 peers), else same sector (peer_groups.py)
    similarity the k most similar companies by business description and
               financials (similarity_peers.py); the weights are tuned

    The peer median of each row is a LEAVE-ONE-OUT median: the company itself
    is never one of its peers.

HOW WE TEST IT
    A test must only use information the model could have had. Two kinds of
    information can "leak" from the test rows into the training:
    - the COMPANY: if the model has seen Nestle 2015, testing it on Nestle 2023
      is too easy (the model may just remember Nestle's typical premium),
    - the TIME: if the model has seen other companies in 2023, it knows the
      market mood of 2023 (e.g. high multiples everywhere in software), which
      an analyst valuing a company in 2023 with a model from 2018 would not know.
    So the MAIN test is the company + time split: 5 company folds; for each fold
    the model learns from the OTHER companies' fiscal years <= 2018 and is tested
    on THIS fold's companies' fiscal years >= 2021 (2019-2020 are a gap). Inside
    each part, everything that is fitted (text model, growth model, the
    standardization and weights of the similarity peers, the hyperparameters
    with an inner GroupKFold) only uses the training rows. Peer medians may use
    other companies' multiples of the SAME year (market data known at that
    time), but never the company itself.
    Two less strict splits are reported as secondary results, labelled with
    what they leak:
    - company split ("cv"): 5-fold GroupKFold by company, all years (leaks time),
    - time split: all companies, train <= 2018, test >= 2021 (leaks the company).
    Snapshot test: the models of the company split also predict TODAY's
    multiples of their test companies (comparable with the first model version).
    Errors: MAE = mean absolute error (average distance to the actual value,
    in turns "x" for multiples and in beta units for beta), median absolute
    error, the % of rows where a method is closer to the actual value than the
    classic industry peer median, and the TRAIN MAE (on the rows the model
    learned from; much lower than the test MAE = overfitting).
    Baselines (simple rules without ML): the industry peer median and the
    sector median (both leave-one-out, same year).

    Ridge regression (the app model): a linear formula with a penalty that
    keeps the weights small (less overfitting). Gradient boosting (comparison):
    many small decision trees; can learn non-linear patterns but cannot be
    shown as a simple waterfall.

RANGE (for the football field bar)
    adjusted value x exp(25% and 75% quantile of the log errors in the main
    split) for multiples, adjusted beta + the 25% / 75% quantile of the errors
    for beta.
    So in about half of the test cases the actual value was inside the range.

Run from the project folder (the growth model must exist, see ml.train_all):

    python -m ml.train_peer_models

More experiments (text representations, data filters, neural network) are in
ml/experiments.py.
"""

import json
import sys
import time
from datetime import datetime

import joblib
import numpy as np
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

import config
from ml import panel
from ml import peer_groups as pg
from ml import relative_features as rf
from ml import text_features as tf

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

MODELS_DIR = config.PROJECT_ROOT / "models"
MULTIPLE_MODEL_FILE = MODELS_DIR / "multiple_model.joblib"
BETA_MODEL_FILE = MODELS_DIR / "beta_model.joblib"
REPORT_FILE = MODELS_DIR / "peer_models_report.json"
# The report of the first model version (one snapshot, EV/EBITDA and beta,
# industry peers), kept to show how far we came (see docs/ml_learning_log.md).
ITERATION_1_REPORT = MODELS_DIR / "archive" / "iteration_1_snapshot" / "peer_models_report.json"

MULTIPLE_TARGETS = ["ev_ebitda", "ev_revenue"]
PEER_METHODS = ["similarity", "industry"]
KIND_NAMES = {"ev_ebitda": "EV/EBITDA", "ev_revenue": "EV/Revenue", "beta": "unlevered beta"}

# HYPERPARAMETERS are the settings of a model that are not learned from the
# data but chosen by us (e.g. how strong the Ridge penalty is). We choose them
# by an INNER cross-validation that only uses the training rows of a split and
# is also grouped by company (INNER_FOLDS folds): try every candidate, keep the
# one with the smallest error on the inner held-out companies. The test rows of
# the outer split are never used for this choice.
INNER_FOLDS = 3

# Ridge: the penalty strength alpha (larger = smaller weights = more cautious).
RIDGE_ALPHAS = [1.0, 10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0]

# Gradient boosting: tree size (max_leaf_nodes = depth of the trees), minimum
# rows per leaf and learning rate (how big each correction step is).
BOOSTING_GRID = [
    {"max_leaf_nodes": 7, "min_samples_leaf": 50, "learning_rate": 0.05},
    {"max_leaf_nodes": 15, "min_samples_leaf": 30, "learning_rate": 0.05},
    {"max_leaf_nodes": 15, "min_samples_leaf": 100, "learning_rate": 0.1},
    {"max_leaf_nodes": 31, "min_samples_leaf": 20, "learning_rate": 0.1},
]
BOOSTING_FIXED = {"max_iter": 200, "l2_regularization": 1.0}
# Neural network (stage E, ml/experiments.py): size of the hidden layers and penalty alpha.
MLP_GRID = [{"hidden_layer_sizes": hidden, "alpha": alpha}
            for hidden in [(32,), (64, 32)] for alpha in [0.01, 1.0]]
# Used when tuning is switched off (fast experiments).
BOOSTING_DEFAULT = {"max_leaf_nodes": 15, "min_samples_leaf": 30, "learning_rate": 0.05}

# The training target is "winsorized" to this range (multiple: log difference,
# exp(1.5) = 4.5 times the peer median; beta: +/- 1.0). A few extreme rows
# (EBITDA almost zero, data errors) would otherwise pull the whole formula.
# The evaluation uses the real, unclipped values.
TARGET_LIMITS = {"multiple": (-1.5, 1.5), "beta": (-1.0, 1.0)}

# Range of the football field bar: these quantiles of the cross-validated errors.
RANGE_QUANTILES = (0.25, 0.75)

REGIONS = ["US", "Europe", "Switzerland"]

# Names of the methods in the results tables.
SECTOR = "Baseline: sector median (LOO, same year)"
INDUSTRY = "Baseline: industry peer median (LOO, same year)"
SIMILARITY = "Similarity peer median (no ML)"
MODEL_NAMES = {"ridge": "Ridge", "boosting": "gradient boosting", "mlp": "neural network (MLP)"}


def method_name(peer_method, model):
    """E.g. 'Similarity peers + Ridge'."""
    return f"{peer_method.capitalize()} peers + {MODEL_NAMES[model]}"


# One "natural" step per metric for the coefficients in plain words: 5
# percentage points for ratios, 10 times the revenue for size, 1 turn of EBITDA for debt.
WORDS_STEP = {"pp": 0.05, "size": 1.0, "x": 1.0}


# ---------------------------------------------------------------------------
# Target: value <-> "how far above / below the peer median"
# ---------------------------------------------------------------------------

def target_from_values(kind, actual, peer_median):
    """Multiple: log(actual) - log(peer median). Beta: actual - peer median."""
    actual, peer_median = np.asarray(actual, dtype=float), np.asarray(peer_median, dtype=float)
    if kind == "multiple":
        return np.log(actual) - np.log(peer_median)
    return actual - peer_median


def value_from_target(kind, peer_median, target):
    """The opposite: multiple = peer median x exp(target), beta = peer median + target."""
    peer_median, target = np.asarray(peer_median, dtype=float), np.asarray(target, dtype=float)
    if kind == "multiple":
        return peer_median * np.exp(target)
    return peer_median + target


def clipped_target(kind, target):
    """The target winsorized to TARGET_LIMITS (for training only)."""
    low, high = TARGET_LIMITS[kind]
    return np.clip(np.asarray(target, dtype=float), low, high)


# ---------------------------------------------------------------------------
# The models
# ---------------------------------------------------------------------------

def make_ridge(numeric, alpha=100.0):
    """Ridge regression with the preparation steps (the app model).

    - SimpleImputer fills a missing number with the median of the training rows
      and adds a 0/1 column "was missing" (add_indicator), because a linear
      formula cannot work with missing values,
    - StandardScaler rescales every number to mean 0 and standard deviation 1,
      so that one penalty fits all features,
    - OneHotEncoder turns sector and region into 0/1 columns
      (sector_Technology = 1 or 0, ...). Unknown categories become all 0.
    """
    numeric_steps = Pipeline([
        ("impute", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)),
        ("scale", StandardScaler()),
    ])
    prepare = ColumnTransformer([
        ("numeric", numeric_steps, list(numeric)),
        ("category", OneHotEncoder(handle_unknown="ignore", sparse_output=False), rf.CATEGORICAL_FEATURES),
    ])
    return Pipeline([("prepare", prepare), ("model", Ridge(alpha=alpha))])


def make_boosting(numeric, settings=None):
    """Gradient boosting (comparison model). It handles missing values itself;
    sector and region are turned into category numbers by the OrdinalEncoder."""
    prepare = ColumnTransformer(
        [
            ("category", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan),
             rf.CATEGORICAL_FEATURES),
            ("numeric", "passthrough", list(numeric)),
        ],
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")
    model = HistGradientBoostingRegressor(categorical_features=rf.CATEGORICAL_FEATURES,
                                          early_stopping=False, random_state=panel.RANDOM_SEED,
                                          **BOOSTING_FIXED, **(settings or BOOSTING_DEFAULT))
    return Pipeline([("prepare", prepare), ("model", model)])


def make_mlp(numeric, hidden_layer_sizes=(32,), alpha=0.01):
    """A small neural network ("multi-layer perceptron", stage E) with the preparation steps.

    Inputs: like Ridge (missing values filled + "was missing" flags, all numbers
    standardized - neural networks need inputs on the same scale - and sector /
    region one-hot). Early stopping: 10% of the training rows are kept aside and
    training stops when the error on them stops falling (against overfitting).
    """
    ridge = make_ridge(numeric)
    network = MLPRegressor(hidden_layer_sizes=hidden_layer_sizes, alpha=alpha, early_stopping=True,
                           validation_fraction=0.1, n_iter_no_change=15, max_iter=300,
                           random_state=panel.RANDOM_SEED)
    return Pipeline([("prepare", ridge.named_steps["prepare"]), ("model", network)])


def make_model(model, numeric, settings):
    """model = "ridge" (settings = {"alpha": ...}), "boosting" (a BOOSTING_GRID entry)
    or "mlp" (a MLP_GRID entry)."""
    if model == "ridge":
        return make_ridge(numeric, **settings)
    if model == "mlp":
        return make_mlp(numeric, **settings)
    return make_boosting(numeric, settings)


def candidates(model, tune=True):
    """The hyperparameter candidates of a model."""
    if model == "ridge":
        return [{"alpha": alpha} for alpha in RIDGE_ALPHAS]
    if model == "mlp":
        return MLP_GRID
    return BOOSTING_GRID if tune else [BOOSTING_DEFAULT]


def tune(model, train, numeric, kind, time_growth=False, tune_boosting=True):
    """Choose the hyperparameters of a model by inner cross-validation on the training rows only.

    The inner folds are grouped by company (GroupKFold), like the outer split,
    so the choice is tested on companies the inner model has not seen.
    Returns the best settings (dict) and its inner MAE (in target units).
    """
    options = candidates(model, tune_boosting)
    if len(options) == 1:
        return options[0], None
    features = model_input(train, numeric, time_growth)
    target = train["target"].to_numpy(dtype=float)
    clipped = clipped_target(kind, target)
    groups = train["ticker"].to_numpy()
    scores = []
    for settings in options:
        errors = []
        for fit_rows, check_rows in GroupKFold(n_splits=INNER_FOLDS).split(features, groups=groups):
            fitted = make_model(model, numeric, settings).fit(features.iloc[fit_rows], clipped[fit_rows])
            errors.append(np.mean(np.abs(fitted.predict(features.iloc[check_rows]) - target[check_rows])))
        scores.append((float(np.mean(errors)), settings))
    best_error, best = min(scores, key=lambda pair: pair[0])
    return best, best_error


def model_input(table, numeric, time_growth=False):
    """The feature columns of a table. time_growth=True uses the growth forecast
    of the time split (a growth model that only saw base years <= 2015)."""
    features = table[list(numeric) + rf.CATEGORICAL_FEATURES].copy()
    growth = rf.feature_name("predicted_growth")
    if time_growth and growth in features.columns:
        features[growth] = table[rf.feature_name("predicted_growth_time")]
    return features


# ---------------------------------------------------------------------------
# Splitting a Ridge prediction into one part per feature (for the waterfall)
# ---------------------------------------------------------------------------

def ridge_contributions(pipeline, feature_table, numeric):
    """Split the Ridge prediction of ONE company into parts that add up exactly.

    A Ridge prediction is: intercept + sum over all prepared columns of
    (weight x prepared value). We give every numeric feature the part of its
    columns (the value and its "was missing" column), MEASURED AGAINST a
    company that is exactly like its peers (all differences = 0). Everything
    else (intercept, sector, region, and the formula's value for a company
    that equals its peers) goes into one "typical gap" constant.

    Returns (constant, {feature name: contribution}); constant + sum of the
    contributions = pipeline.predict(feature_table) (in target units: log
    difference for a multiple, beta units for beta).
    """
    prepare = pipeline.named_steps["prepare"]
    weights = pipeline.named_steps["model"].coef_
    intercept = float(pipeline.named_steps["model"].intercept_)
    names = list(prepare.get_feature_names_out())

    reference = feature_table.copy()
    for column in numeric:
        reference[column] = 0.0                    # "exactly like the peers"
    parts_company = prepare.transform(feature_table)[0] * weights
    parts_reference = prepare.transform(reference)[0] * weights

    contributions = {}
    used = np.zeros(len(names), dtype=bool)
    for feature in numeric:
        columns = np.array([name in (f"numeric__{feature}", f"numeric__missingindicator_{feature}")
                            for name in names])
        used |= columns
        contributions[feature] = float(parts_company[columns].sum() - parts_reference[columns].sum())
    constant = intercept + float(parts_reference[used].sum()) + float(parts_company[~used].sum())
    return constant, contributions


def coefficients_in_words(pipeline, kind, metrics):
    """The Ridge weights in plain words, e.g.
    '+5 pp forecast revenue growth vs peers -> multiple +6.1%'."""
    prepare = pipeline.named_steps["prepare"]
    weights = pipeline.named_steps["model"].coef_
    names = list(prepare.get_feature_names_out())
    scaler = prepare.named_transformers_["numeric"].named_steps["scale"]
    numeric_names = [name.split("__", 1)[1] for name in names if name.startswith("numeric__")]

    def effect_text(effect):
        return f"multiple {np.exp(effect) - 1:+.1%}" if kind == "multiple" else f"unlevered beta {effect:+.3f}"

    lines = []
    for metric in metrics:
        feature = rf.feature_name(metric)
        weight = weights[names.index(f"numeric__{feature}")]
        scale = scaler.scale_[numeric_names.index(feature)]
        if metric in rf.METRIC_INFO:
            label, unit = rf.METRIC_INFO[metric]
            step = WORDS_STEP[unit]
            step_text = {"pp": f"+{step * 100:.0f} pp {label}", "size": f"10 times the revenue ({label})",
                         "x": f"+{step:.0f}x {label}"}[unit]
        else:
            # Text dimensions have no natural unit: one standard deviation.
            step, step_text = scale, f"+1 standard deviation of description dimension {metric}"
        effect = weight / scale * step
        lines.append({"feature": feature, "effect_per_step": float(effect),
                      "text": f"{step_text} vs peers -> {effect_text(effect)}"})

    # Categories: shown relative to the average category (so the numbers are comparable).
    for prefix in rf.CATEGORICAL_FEATURES:
        columns = [(name.split(f"category__{prefix}_", 1)[1], weights[i])
                   for i, name in enumerate(names) if name.startswith(f"category__{prefix}_")]
        if not columns:
            continue
        average = np.mean([w for _, w in columns])
        for category, weight in sorted(columns, key=lambda pair: -pair[1]):
            lines.append({"feature": f"{prefix}={category}", "effect_per_step": float(weight - average),
                          "text": f"{prefix} {category} (vs the average {prefix}) -> "
                                  f"{effect_text(weight - average)}"})
    return lines


# ---------------------------------------------------------------------------
# Error measures
# ---------------------------------------------------------------------------

def segments(regions):
    """The groups we report errors for: all rows and each region."""
    regions = np.asarray(regions)
    groups = {"overall": np.ones(len(regions), dtype=bool)}
    for region in REGIONS:
        groups[region] = regions == region
    return groups


def error_summary(actual, regions, predicted, reference, kind):
    """MAE, median absolute error and '% closer than the reference' (industry peer median) per region."""
    actual, predicted, reference = (np.asarray(a, dtype=float) for a in (actual, predicted, reference))
    errors = np.abs(predicted - actual)
    reference_errors = np.abs(reference - actual)
    digits = 2 if kind == "multiple" else 3
    summary = {}
    for name, mask in segments(regions).items():
        if mask.sum() == 0:
            continue
        summary[name] = {
            "mae": round(float(errors[mask].mean()), digits),
            "median_ae": round(float(np.median(errors[mask])), digits),
            # Ties (the same error, e.g. the reference itself) count as not closer.
            "closer_than_industry_median_pct": round(float((errors[mask] < reference_errors[mask]).mean() * 100), 1),
            "rows": int(mask.sum()),
        }
        if kind == "multiple":
            log_errors = np.abs(np.log(predicted[mask]) - np.log(actual[mask]))
            summary[name]["mae_log"] = round(float(log_errors.mean()), 4)
    return summary


def summarize(predictions, rows, mask, kind):
    """error_summary of every method on the rows in mask (only rows every method predicted)."""
    complete = mask.copy()
    for values in predictions.values():
        complete &= np.isfinite(values)
    reference = predictions[INDUSTRY][complete]
    return {method: error_summary(rows["actual"].to_numpy()[complete], rows["region"].to_numpy()[complete],
                                  values[complete], reference, kind)
            for method, values in predictions.items()}


def residual_quantiles(residuals, regions):
    """25% and 75% quantile of the cross-validated errors in target units (overall and per region).

    multiple: log(actual) - log(adjusted multiple)  -> range = adjusted x exp(q)
    beta:     actual - adjusted beta                -> range = adjusted + q
    """
    residuals = np.asarray(residuals, dtype=float)
    ok = np.isfinite(residuals)
    result = {}
    for name, mask in segments(regions).items():
        mask = mask & ok
        if mask.sum() >= 10:
            low, high = np.quantile(residuals[mask], RANGE_QUANTILES)
            key = "" if name == "overall" else f"_{name}"
            result[f"q25{key}"], result[f"q75{key}"] = float(low), float(high)
    return result


# ---------------------------------------------------------------------------
# Evaluation of one model kind (stages B and D)
# ---------------------------------------------------------------------------

class TableCache:
    """Peer tables of one set of rows, built only once per peer setting.

    stats_mask: rows (training companies) used for the standardization of the
    similarity financials.
    """

    def __init__(self, rows, vectors, kind, stats_mask=None):
        self.rows, self.vectors, self.kind, self.stats_mask, self.tables = rows, vectors, kind, stats_mask, {}

    def get(self, method, settings=None):
        key = (method,) if method == "industry" else (method, settings["text_weight"],
                                                       settings["sector_penalty"], settings["k"])
        if key not in self.tables:
            self.tables[key] = panel.peer_table(self.rows, method, self.vectors, settings, self.kind,
                                                self.stats_mask)
        return self.tables[key]


def fit_and_predict(model, numeric, kind, train, tests, settings, time_growth=False):
    """Fit one model with the given settings on train; return (fitted model, train
    predictions, [target predictions for each table in tests])."""
    fitted = make_model(model, numeric, settings).fit(model_input(train, numeric, time_growth),
                                                      clipped_target(kind, train["target"]))
    train_predictions = fitted.predict(model_input(train, numeric, time_growth))
    return fitted, train_predictions, [fitted.predict(model_input(test, numeric, time_growth))
                                       if len(test) else np.array([]) for test in tests]


def put(array, table, values):
    """Write values into array at the positions table['row_id']."""
    array[table["row_id"].to_numpy()] = values


def value_mae(kind, table, target_predictions):
    """MAE in value units (turns of EBITDA / revenue, or beta) of target predictions on a table."""
    predicted = value_from_target(kind, table["peer_median"], target_predictions)
    return float(np.mean(np.abs(predicted - table["actual"].to_numpy(dtype=float))))


# The splits, from the strictest (the MAIN evaluation) to the less strict ones.
MAIN_SPLIT = "company_time_split"
SPLIT_EXPLANATIONS = {
    "company_time_split": "MAIN: other companies AND later years (train: other companies, years <= 2018; "
                          "test: held-out companies, years >= 2021). Nothing leaks.",
    "cv": "secondary: company split only (all years). Leaks TIME: the training rows contain other "
          "companies' later years (the same market regime as the test rows).",
    "time_split": "secondary: time split only (all companies). Leaks the COMPANY: the same companies "
                  "are in the training years and in the test years.",
}


def split_definitions(rows, folds, kind):
    """The splits of the evaluation: {name: [(train mask, test mask, test fold or None), ...]}.

    company_time_split  the MAIN test: for each company fold, train on the OTHER
                        companies' years <= 2018 and test on THIS fold's companies'
                        years >= 2021. 2019-2020 are a gap (their 3-year growth
                        targets and market regime would overlap with the test years).
    cv                  5 folds by company: train on 4/5 of the companies (all years),
                        test on the other 1/5 (all years). Leaks time.
    time_split          train on fiscal years <= 2018 (all companies), test on years
                        >= 2021. Leaks the company.
    Beta only has one date (today), so for beta there is only the company split.
    """
    fold_of_row = rows["ticker"].map(folds).to_numpy()
    splits = {}
    if kind == "multiple":
        early = (rows["fiscal_year"] <= panel.TIME_TRAIN_LAST_YEAR).to_numpy()
        late = (rows["fiscal_year"] >= panel.TIME_TEST_FIRST_YEAR).to_numpy()
        if early.sum() > 200 and late.sum() > 50:
            splits["company_time_split"] = [((fold_of_row != fold) & early, (fold_of_row == fold) & late, fold)
                                            for fold in range(panel.FOLDS)]
    splits["cv"] = [(fold_of_row != fold, fold_of_row == fold, None) for fold in range(panel.FOLDS)]
    if kind == "multiple" and "company_time_split" in splits:
        splits["time_split"] = [(early, late, None)]
    return splits


def main_split(result):
    """The strictest split that exists in a result (company + time for multiples, company for beta)."""
    return MAIN_SPLIT if MAIN_SPLIT in result else "cv"


def evaluate_kind(rows, sources, vector_factory, kind="multiple", with_text=True, snapshots=None,
                  models=("ridge", "boosting"), tune_boosting=True, splits_to_run=None,
                  extra_numeric=(), progress=None):
    """Evaluate all methods for one target on all splits (stages B-E).

    rows:           panel rows (or beta rows) from panel.py
    sources:        panel.load_sources (+ add_growth_forecasts)
    vector_factory: function(train_tickers or None) -> description vectors (DataFrame,
                    index = ticker) fitted only on those companies (None = all), or
                    a function returning None (no text at all)
    snapshots:      optional {name: snapshot rows}; the models of the company folds
                    (cv split) also predict today's values of their test companies.
    extra_numeric:  extra feature columns (e.g. "log_peer_median" for the MLP test)

    In every part of a split, everything that is FITTED only uses the training
    rows: the similarity weights and k, the model hyperparameters (inner
    GroupKFold), the scalers inside the model pipelines. In the main split
    (company + time) additionally the text model (TF-IDF + SVD), the
    standardization of the similarity financials and the growth model (nested
    out-of-fold, base years <= 2015) are fitted on the training companies only.
    The TRAIN error (on the rows the model learned from) is reported next to the
    TEST error: a much smaller train error than test error means OVERFITTING
    (the model learned the training rows by heart instead of general rules).
    """
    progress = progress or (lambda message: None)
    folds = sources["folds"]
    numeric = rf.numeric_features(kind, with_text) + list(extra_numeric)
    global_vectors = vector_factory(None)
    rows = panel.with_text(rows, global_vectors).assign(row_id=np.arange(len(rows)))
    global_cache = TableCache(rows, global_vectors, kind)
    global_errors = {}
    snapshots = {name: (panel.with_text(table, global_vectors).assign(row_id=np.arange(len(table))), None)
                 for name, table in (snapshots or {}).items()}
    snapshots = {name: (table, TableCache(table, global_vectors, kind)) for name, (table, _) in snapshots.items()}

    def empty(n):
        return np.full(n, np.nan)

    industry = global_cache.get("industry")
    result = {
        "rows": int(len(rows)),
        "companies": int(rows["ticker"].nunique()),
        "rows_per_region": {region: int((rows["region"] == region).sum()) for region in REGIONS},
        "industry_peer_levels": {level: int(n) for level, n in industry["peer_level"].value_counts().items()},
        "median_industry_peer_count": float(industry["peer_count"].median()),
        "split_explanations": SPLIT_EXPLANATIONS,
    }
    residuals = {}
    splits = split_definitions(rows, folds, kind)
    if splits_to_run:
        splits = {name: parts for name, parts in splits.items() if name in splits_to_run}

    for split, parts in splits.items():
        time_growth = split != "cv"
        predictions = {SECTOR: empty(len(rows)), INDUSTRY: empty(len(rows)), SIMILARITY: empty(len(rows))}
        put(predictions[INDUSTRY], industry, industry["peer_median"])
        put(predictions[SECTOR], industry, industry["sector_median"])
        snap_predictions = {}
        if split == "cv":
            for name, (snap_rows, snap_cache) in snapshots.items():
                snap_industry = snap_cache.get("industry")
                snap_predictions[name] = {SECTOR: empty(len(snap_rows)), INDUSTRY: empty(len(snap_rows)),
                                          SIMILARITY: empty(len(snap_rows))}
                put(snap_predictions[name][INDUSTRY], snap_industry, snap_industry["peer_median"])
                put(snap_predictions[name][SECTOR], snap_industry, snap_industry["sector_median"])
        train_errors, split_residuals = {}, {method: empty(len(rows)) for method in PEER_METHODS}
        chosen = {"similarity_settings": [], **{f"{model}_settings": {m: [] for m in PEER_METHODS}
                                                for model in models}}
        train_rows_per_part, test_rows = [], np.zeros(len(rows), dtype=bool)

        for number, (train_mask, test_mask, test_fold) in enumerate(parts):
            progress(f"{split}, part {number + 1} of {len(parts)}: preparing")
            if test_fold is not None:
                # Strict: refit text model, growth model and standardization on the training companies.
                train_tickers = set(rows["ticker"][rows["ticker"].map(folds) != test_fold])
                vectors = vector_factory(train_tickers)
                part_rows = panel.with_text(rows, vectors)
                part_rows = panel.with_growth(part_rows, panel.nested_oof_growth(
                    sources, test_fold, panel.TIME_TRAIN_LAST_YEAR - 3))
                cache = TableCache(part_rows, vectors, kind, stats_mask=train_mask)
                errors = panel.similarity_errors(part_rows, vectors, kind=kind, stats_mask=train_mask,
                                                 row_mask=train_mask)
            else:
                cache = global_cache
                if not global_errors:
                    global_errors.update(panel.similarity_errors(rows, global_vectors, kind=kind))
                errors = global_errors
            settings = panel.best_similarity_settings(errors, train_mask)
            chosen["similarity_settings"].append(settings)
            train_rows_per_part.append(int(train_mask.sum()))
            test_rows |= test_mask
            for method in PEER_METHODS:
                progress(f"{split}, part {number + 1} of {len(parts)}, {method} peers")
                table = cache.get(method, settings if method == "similarity" else None)
                ids = table["row_id"].to_numpy()
                train, test = table[train_mask[ids]], table[test_mask[ids]]
                tests, snap_tests = [test], []
                if split == "cv":
                    for name, (snap_rows, snap_cache) in snapshots.items():
                        snap_table = snap_cache.get(method, settings if method == "similarity" else None)
                        snap_test = snap_table[snap_table["ticker"].map(folds).to_numpy() == number]
                        snap_tests.append((name, snap_test))
                        tests.append(snap_test)
                if method == "similarity":
                    put(predictions[SIMILARITY], test, test["peer_median"])
                    for name, snap_test in snap_tests:
                        put(snap_predictions[name][SIMILARITY], snap_test, snap_test["peer_median"])
                for model in models:
                    name_m = method_name(method, model)
                    predictions.setdefault(name_m, empty(len(rows)))
                    best, _ = tune(model, train, numeric, kind, time_growth, tune_boosting)
                    chosen[f"{model}_settings"][method].append(best)
                    _, train_predicted, predicted = fit_and_predict(model, numeric, kind, train, tests, best,
                                                                    time_growth)
                    train_errors.setdefault(name_m, []).append(value_mae(kind, train, train_predicted))
                    put(predictions[name_m], test, value_from_target(kind, test["peer_median"], predicted[0]))
                    if model == "ridge":
                        put(split_residuals[method], test, test["target"].to_numpy() - predicted[0])
                    for (name, snap_test), values in zip(snap_tests, predicted[1:]):
                        snap_predictions[name].setdefault(name_m, empty(len(snapshots[name][0])))
                        put(snap_predictions[name][name_m], snap_test,
                            value_from_target(kind, snap_test["peer_median"], values))

        result[split] = summarize(predictions, rows, test_rows, kind)
        for name_m, values in train_errors.items():
            result[split][name_m]["overall"]["train_mae"] = round(float(np.mean(values)), 3)
        result[f"{split}_rows"] = {"train_rows_per_part": train_rows_per_part,
                                   "test_rows": int(test_rows.sum())}
        result[f"{split}_settings"] = chosen
        residuals[split] = split_residuals
        for name, values in snap_predictions.items():
            snap_rows = snapshots[name][0]
            result[name] = summarize(values, snap_rows, np.ones(len(snap_rows), dtype=bool), kind)

    if not global_errors and "ridge" in models:
        global_errors.update(panel.similarity_errors(rows, global_vectors, kind=kind))
    settings_all = panel.best_similarity_settings(global_errors) if global_errors else None
    result["similarity_settings_all_rows"] = settings_all
    return {"result": result, "residuals": residuals, "rows": rows, "cache": global_cache,
            "settings_all": settings_all}


# ---------------------------------------------------------------------------
# Final models (trained on all rows)
# ---------------------------------------------------------------------------

def final_bundle(evaluation, method, kind, target_name, with_text, trained_at):
    """Fit the final Ridge on ALL rows for one peer method and pack everything the app needs.

    The range of the football field bar uses the errors of the MAIN split
    (the most honest estimate of the error on new companies and new years).
    """
    numeric = rf.numeric_features(kind, with_text)
    settings = evaluation["settings_all"] if method == "similarity" else None
    table = evaluation["cache"].get(method, settings)
    best, _ = tune("ridge", table, numeric, kind)
    fitted = make_ridge(numeric, **best).fit(model_input(table, numeric), clipped_target(kind, table["target"]))
    rows = evaluation["rows"]
    split = main_split(evaluation["result"])
    quantiles = residual_quantiles(evaluation["residuals"][split][method], rows["region"])
    ridge_name = method_name(method, "ridge")
    return {
        "target": target_name,
        "kind": kind,
        "peer_method": method,
        "model": fitted,
        "model_name": "Ridge regression",
        "numeric_features": numeric,
        "categorical_features": rf.CATEGORICAL_FEATURES,
        "metrics_used": rf.metrics_for(kind, with_text),
        "with_text": with_text,
        "similarity_settings": settings,
        "residual_quantiles": quantiles,
        "residual_quantiles_split": split,
        "target_limits": TARGET_LIMITS[kind],
        "min_peers": pg.MIN_PEERS,
        "alpha": float(fitted.named_steps["model"].alpha),
        "train_mae_all_rows": round(value_mae(kind, table, fitted.predict(model_input(table, numeric))), 3),
        "test_results_main_split": evaluation["result"][split][ridge_name],
        "coefficients_in_words": coefficients_in_words(fitted, kind, rf.metrics_for(kind, with_text)),
        "trained_at": trained_at,
        "training_rows": int(len(table)),
        "sklearn_version": sklearn.__version__,
    }


def better_method(result):
    """The peer method whose Ridge model has the smaller MAE in the main split."""
    split = main_split(result)
    return min(PEER_METHODS, key=lambda m: result[split][method_name(m, "ridge")]["overall"]["mae"])


# ---------------------------------------------------------------------------
# Main function
# ---------------------------------------------------------------------------

def no_progress(message, fraction):
    """Default progress function: print the message."""
    print(f"[{fraction:4.0%}] {message}", flush=True)


def prepare_sources(progress, multiples_history=None):
    """Text model + all inputs of the panel (incl. out-of-fold growth forecasts)."""
    sources = panel.load_sources(lambda message, fraction: progress(message, 0.02 + 0.1 * fraction),
                                 multiples_history=multiples_history)
    progress("Fitting the text model (TF-IDF + SVD of the business descriptions)", 0.12)
    sources["text_report"] = tf.train_and_save(sources["companies"])
    sources["vectors"] = tf.load_company_vectors()
    progress("Out-of-fold growth forecasts (5 growth models, each without one fold of companies)", 0.15)
    panel.add_growth_forecasts(sources)
    return sources


def text_vector_factory(sources):
    """function(train_tickers) -> TF-IDF + SVD description vectors fitted on those companies
    (None = all companies: the saved vectors)."""
    def vectors(train_tickers):
        if train_tickers is None:
            return sources["vectors"]
        return tf.tfidf_vectors(sources["companies"], train_tickers)
    return vectors


def train_and_save(progress=None, multiples_history=None, with_text=True):
    """Train, evaluate and save all peer models. Returns the report (a dict).

    progress: optional function progress(message, fraction between 0 and 1),
    e.g. for a progress bar in Streamlit.
    """
    progress = progress or no_progress
    started = time.time()
    trained_at = datetime.now().isoformat(timespec="seconds")
    sources = prepare_sources(progress, multiples_history)
    vectors = sources["vectors"]
    if sources["multiples_history"] is None:
        raise FileNotFoundError(f"{panel.MULTIPLES_HISTORY_FILE} is missing: the multiple models need it.")

    report = {
        "trained_at": trained_at,
        "companies_in_database": int(len(sources["companies"])),
        "min_peers": pg.MIN_PEERS,
        "folds": f"{panel.FOLDS}-fold GroupKFold by company (fixed fold per company, seed {panel.RANDOM_SEED})",
        "time_split": f"train fiscal years <= {panel.TIME_TRAIN_LAST_YEAR}, test >= {panel.TIME_TEST_FIRST_YEAR}",
        "company_time_split": "5 company folds; train on the other companies' years <= "
                              f"{panel.TIME_TRAIN_LAST_YEAR}, test on the fold's years >= {panel.TIME_TEST_FIRST_YEAR}",
        "hyperparameters": f"tuned by {INNER_FOLDS}-fold GroupKFold (by company) on the training rows of each split",
        "snapshot": "today's EV / EBITDA (revenue) of the last fiscal year (what the app uses)",
        "snapshot_ttm": "today's EV / Yahoo TTM EBITDA (revenue) from companies.csv (what iteration 1 used)",
        "text_model": sources["text_report"],
        "with_text_features": with_text,
        "sklearn_version": sklearn.__version__,
    }
    if ITERATION_1_REPORT.exists():
        with open(ITERATION_1_REPORT, encoding="utf-8") as file:
            old = json.load(file)
        report["iteration_1_snapshot"] = {
            "description": "first version: one snapshot (today's multiples), EV/EBITDA and beta, "
                           "industry peers, Ridge adjustment, 5-fold KFold",
            "trained_at": old.get("trained_at"),
            "ev_ebitda": old.get("multiple", {}).get("results"),
            "beta": old.get("beta", {}).get("results"),
        }
    multiple_bundles = {"trained_at": trained_at}
    for number, target in enumerate(MULTIPLE_TARGETS):
        start = 0.2 + 0.3 * number
        say = lambda message, s=start: progress(f"{KIND_NAMES[target]}: {message}", s)
        say("building the panel")
        rows = panel.panel_rows(sources, target, vectors)
        snapshots = {"snapshot": panel.snapshot_rows(sources, target, vectors, basis="fiscal_year"),
                     "snapshot_ttm": panel.snapshot_rows(sources, target, vectors, basis="ttm")}
        evaluation = evaluate_kind(rows, sources, text_vector_factory(sources), "multiple", with_text,
                                   snapshots, progress=say)
        say("training the final models on all rows")
        bundles = {method: final_bundle(evaluation, method, "multiple", target, with_text, trained_at)
                   for method in PEER_METHODS}
        bundles["default_peer_method"] = better_method(evaluation["result"])
        multiple_bundles[target] = bundles
        report[target] = dict(evaluation["result"], default_peer_method=bundles["default_peer_method"],
                              years=[int(rows["fiscal_year"].min()), int(rows["fiscal_year"].max())],
                              coefficients_in_words={m: bundles[m]["coefficients_in_words"] for m in PEER_METHODS},
                              residual_quantiles={m: bundles[m]["residual_quantiles"] for m in PEER_METHODS},
                              ridge_alpha={m: bundles[m]["alpha"] for m in PEER_METHODS})

    progress("Beta: evaluating and training", 0.85)
    rows = panel.beta_rows(sources, vectors)
    evaluation = evaluate_kind(rows, sources, text_vector_factory(sources), "beta", with_text,
                               progress=lambda message: progress(f"beta: {message}", 0.85))
    beta_bundles = {method: final_bundle(evaluation, method, "beta", "beta_unlevered", with_text, trained_at)
                    for method in PEER_METHODS}
    beta_bundles["default_peer_method"] = better_method(evaluation["result"])
    beta_bundles["trained_at"] = trained_at
    report["beta"] = dict(evaluation["result"], default_peer_method=beta_bundles["default_peer_method"],
                          coefficients_in_words={m: beta_bundles[m]["coefficients_in_words"] for m in PEER_METHODS},
                          residual_quantiles={m: beta_bundles[m]["residual_quantiles"] for m in PEER_METHODS},
                          ridge_alpha={m: beta_bundles[m]["alpha"] for m in PEER_METHODS})

    progress("Saving", 0.97)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(multiple_bundles, MULTIPLE_MODEL_FILE, compress=3)
    joblib.dump(beta_bundles, BETA_MODEL_FILE, compress=3)
    report["duration_seconds"] = round(time.time() - started, 1)
    with open(REPORT_FILE, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=2, default=float)
    done = [f"{KIND_NAMES[t]} MAE {report[t][main_split(report[t])][method_name(report[t]['default_peer_method'], 'ridge')]['overall']['mae']:.2f}x"
            for t in MULTIPLE_TARGETS]
    progress("Done: " + ", ".join(done), 1.0)
    return report


# ---------------------------------------------------------------------------
# Printing the results
# ---------------------------------------------------------------------------

def results_table_markdown(results, kind, reference_name=INDUSTRY):
    """Results dict -> Markdown table (MAE per region, median AE and % closer overall)."""
    unit = "x" if kind == "multiple" else ""
    digits = 2 if kind == "multiple" else 3
    first = next(iter(results.values()))
    present = [s for s in ["overall"] + REGIONS if s in first]
    lines = ["| Method | " + " | ".join(f"MAE {s}" for s in present)
             + " | Median AE | Closer than industry median | Train MAE | Rows |",
             "|---|" + "---:|" * (len(present) + 4)]
    order = sorted(results, key=lambda m: results[m]["overall"]["mae"])
    for method in order:
        summary = results[method]
        cells = [f"{summary[s]['mae']:.{digits}f}{unit}" for s in present]
        closer = "-" if method == reference_name else f"{summary['overall']['closer_than_industry_median_pct']:.1f}%"
        train = summary["overall"].get("train_mae")
        train_text = "-" if train is None else f"{train:.{digits}f}{unit}"
        lines.append(f"| {method} | " + " | ".join(cells)
                     + f" | {summary['overall']['median_ae']:.{digits}f}{unit} | {closer} | {train_text} | "
                       f"{summary['overall']['rows']:,} |")
    return "\n".join(lines)


def print_report(report):
    """Print the most important numbers of the report."""
    for target in MULTIPLE_TARGETS + ["beta"]:
        section = report.get(target)
        if not section:
            continue
        kind = "beta" if target == "beta" else "multiple"
        print(f"\n=== {KIND_NAMES[target]} ({section['rows']:,} rows, {section['companies']:,} companies, "
              f"{section['rows_per_region']}) ===")
        print(f"Similarity settings (all rows): {section['similarity_settings_all_rows']}")
        print(f"Default peer method: {section['default_peer_method']}")
        for split, title in [("company_time_split", "MAIN: company + time split"),
                             ("cv", "secondary: company split (leaks time)"),
                             ("time_split", "secondary: time split (leaks the company)")]:
            if split in section:
                print(f"\n{title} (training rows per part {section[split + '_rows']['train_rows_per_part']}, "
                      f"test rows {section[split + '_rows']['test_rows']:,}):")
                print(results_table_markdown(section[split], kind))
        for split, title in [("snapshot", "today's EV / last fiscal year"), ("snapshot_ttm", "today's EV / TTM")]:
            if split in section:
                print(f"\nSnapshot test ({title}, fold models):")
                print(results_table_markdown(section[split], kind))
        for method in PEER_METHODS:
            print(f"\nRidge coefficients ({method} peers, alpha {section['ridge_alpha'][method]}):")
            for line in section["coefficients_in_words"][method][:14]:
                print(f"  {line['text']}")
    print(f"\nSaved {MULTIPLE_MODEL_FILE.name}, {BETA_MODEL_FILE.name}, {REPORT_FILE.name} in {MODELS_DIR}")
    print(f"Duration: {report['duration_seconds']} s")


if __name__ == "__main__":
    final_report = train_and_save()
    print_report(final_report)
    sys.exit(0)
