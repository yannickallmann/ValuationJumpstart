# AI notice: Created with the assistance of Claude Code (Anthropic).
# Reviewed and adapted by the project team.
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

THE THREE MODELS (TARGETS below)
    ev_ebitda, ev_revenue   trained on the PANEL (panel.py): every company x
               fiscal year with a usable multiple, ~20,000 rows.
               target = log(multiple) - log(peer median multiple of the SAME year)
               We use logarithms ("log") because multiples are ratios: a company
               at 15x vs a median of 10x is +50%, and log(15) - log(10) = 0.405 =
               log(1.5). The model then predicts a PERCENTAGE adjustment.
    beta       today's unlevered betas (one row per company).
               target = beta_unlevered - peer median beta_unlevered

    Each model exists for two PEER METHODS:
    industry   same industry (if >= 8 peers), else same sector (peer_groups.py)
    similarity the k most similar companies by business description and
               financials (similarity_peers.py); its weights are tuned

    The peer median of each row is a LEAVE-ONE-OUT median: the company itself
    is never one of its peers.

HOW WE TEST IT
    A test must only use information the model could have had. Two kinds of
    information can "leak" from the test rows into the training:
    - the COMPANY: if the model has seen Nestle 2015, testing it on Nestle 2023
      is too easy (the model may just remember Nestle's typical premium),
    - the TIME: if the model has seen other companies in 2023, it knows the
      market mood of 2023, which an analyst with a model from 2018 would not.
    So there are three splits (see split_definitions):
    - company_time_split  the MAIN test: other companies AND later years
    - cv                  company split only, all years (leaks time)
    - time_split          time split only, all companies (leaks the company)
    Plus a snapshot test: the models of the company split also predict TODAY's
    multiples of their test companies (what the app does).
    Baselines (simple rules without ML): the industry peer median and the
    sector median. Errors: see error_summary.

HOW TO READ THIS FILE (top to bottom)
    1. Settings
    2. The target and the models (Ridge = the app model, gradient boosting and
       a neural network = comparisons) and how their settings are tuned
    3. Explaining a Ridge model (the waterfall parts, the weights in words)
    4. Error measures
    5. The evaluation: split_definitions() and evaluate_kind()
    6. The final models: final_bundle()
    7. train_and_save(): the whole run, step by step

Run from the project folder (the growth model must exist, see ml.train_all):

    python -m ml.train_peer_models

More experiments (text representations, data filters, neural network) are in
ml/experiments.py.
"""

import json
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
from ml import relative_features as rf
from ml import text_features as tf

# ---------------------------------------------------------------------------
# 1. Settings
# ---------------------------------------------------------------------------

MODELS_DIR = config.PROJECT_ROOT / "models"
MULTIPLE_MODEL_FILE = MODELS_DIR / "multiple_model.joblib"
BETA_MODEL_FILE = MODELS_DIR / "beta_model.joblib"
REPORT_FILE = MODELS_DIR / "peer_models_report.json"

# What we model -> the KIND of model. The kind decides how the target is
# computed: "multiple" = in logs (a percentage adjustment), "beta" = a plain difference.
TARGETS = {"ev_ebitda": "multiple", "ev_revenue": "multiple", "beta": "beta"}
TARGET_NAMES = {"ev_ebitda": "EV/EBITDA", "ev_revenue": "EV/Revenue", "beta": "unlevered beta"}
PEER_METHODS = ["similarity", "industry"]
REGIONS = ["US", "Europe", "Switzerland"]

# HYPERPARAMETERS are the settings of a model that are not learned from the
# data but chosen by us (e.g. how strong the Ridge penalty is). We choose them
# by an INNER cross-validation that only uses the training rows of a split
# (see tune). These are the candidates:
INNER_FOLDS = 3
CANDIDATES = {
    # Ridge: the penalty strength alpha (larger = smaller weights = more cautious).
    "ridge": [{"alpha": 1.0}, {"alpha": 10.0}, {"alpha": 30.0}, {"alpha": 100.0}, {"alpha": 300.0},
              {"alpha": 1000.0}, {"alpha": 3000.0}],
    # Gradient boosting: tree size (max_leaf_nodes), minimum rows per leaf and
    # learning rate (how big each correction step is).
    "boosting": [
        {"max_leaf_nodes": 7, "min_samples_leaf": 50, "learning_rate": 0.05},
        {"max_leaf_nodes": 15, "min_samples_leaf": 30, "learning_rate": 0.05},
        {"max_leaf_nodes": 15, "min_samples_leaf": 100, "learning_rate": 0.1},
        {"max_leaf_nodes": 31, "min_samples_leaf": 20, "learning_rate": 0.1},
    ],
    # Neural network (only in ml/experiments.py): size of the hidden layers and penalty alpha.
    "mlp": [
        {"hidden_layer_sizes": (32,), "alpha": 0.01},
        {"hidden_layer_sizes": (32,), "alpha": 1.0},
        {"hidden_layer_sizes": (64, 32), "alpha": 0.01},
        {"hidden_layer_sizes": (64, 32), "alpha": 1.0},
    ],
}
# Gradient boosting settings when tuning is switched off (faster experiments).
BOOSTING_DEFAULT = {"max_leaf_nodes": 15, "min_samples_leaf": 30, "learning_rate": 0.05}

# The training target is "winsorized" to this range (multiple: log difference,
# exp(1.5) = 4.5 times the peer median; beta: +/- 1.0). A few extreme rows
# (EBITDA almost zero, data errors) would otherwise pull the whole formula.
# The evaluation uses the real, unclipped values.
TARGET_LIMITS = {"multiple": (-1.5, 1.5), "beta": (-1.0, 1.0)}

# Range of the football field bar: these quantiles of the test errors.
RANGE_QUANTILES = (0.25, 0.75)

# Names of the methods in the results tables.
SECTOR = "Baseline: sector median (LOO, same year)"
INDUSTRY = "Baseline: industry peer median (LOO, same year)"
SIMILARITY = "Similarity peer median (no ML)"
MODEL_NAMES = {"ridge": "Ridge", "boosting": "gradient boosting", "mlp": "neural network (MLP)"}


def method_name(peer_method, model):
    """E.g. 'Similarity peers + Ridge'."""
    return f"{peer_method.capitalize()} peers + {MODEL_NAMES[model]}"


# ---------------------------------------------------------------------------
# 2. The target and the models
# ---------------------------------------------------------------------------

def value_from_target(kind, peer_median, target):
    """From the model's prediction back to a value: multiple = peer median x exp(target),
    beta = peer median + target. (The target itself is computed in panel.peer_table.)"""
    peer_median, target = np.asarray(peer_median, dtype=float), np.asarray(target, dtype=float)
    if kind == "multiple":
        return peer_median * np.exp(target)
    return peer_median + target


def clipped_target(kind, target):
    """The target winsorized to TARGET_LIMITS (for training only)."""
    low, high = TARGET_LIMITS[kind]
    return np.clip(np.asarray(target, dtype=float), low, high)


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


def make_boosting(numeric, **settings):
    """Gradient boosting (comparison model): many small decision trees. It can learn
    non-linear patterns but cannot be shown as a simple waterfall. It handles missing
    values itself; sector and region become category numbers (OrdinalEncoder)."""
    prepare = ColumnTransformer(
        [
            ("category", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan),
             rf.CATEGORICAL_FEATURES),
            ("numeric", "passthrough", list(numeric)),
        ],
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")
    model = HistGradientBoostingRegressor(categorical_features=rf.CATEGORICAL_FEATURES, early_stopping=False,
                                          random_state=panel.RANDOM_SEED, max_iter=200, l2_regularization=1.0,
                                          **settings)
    return Pipeline([("prepare", prepare), ("model", model)])


def make_mlp(numeric, hidden_layer_sizes=(32,), alpha=0.01):
    """A small neural network ("multi-layer perceptron", only used in ml/experiments.py).

    Inputs prepared like for Ridge (neural networks need inputs on the same
    scale). Early stopping: 10% of the training rows are kept aside and training
    stops when the error on them stops falling (against overfitting).
    """
    network = MLPRegressor(hidden_layer_sizes=hidden_layer_sizes, alpha=alpha, early_stopping=True,
                           validation_fraction=0.1, n_iter_no_change=15, max_iter=300,
                           random_state=panel.RANDOM_SEED)
    return Pipeline([("prepare", make_ridge(numeric).named_steps["prepare"]), ("model", network)])


def make_model(model, numeric, settings):
    """model = "ridge", "boosting" or "mlp"; settings = one entry of CANDIDATES[model]."""
    if model == "ridge":
        return make_ridge(numeric, **settings)
    if model == "boosting":
        return make_boosting(numeric, **settings)
    return make_mlp(numeric, **settings)


def model_input(table, numeric, time_growth=False):
    """The feature columns of a peer table (panel.peer_table).

    time_growth=True: use the growth forecast of a growth model that has not seen
    the test years (column predicted_growth_time) instead of the normal one.
    """
    features = table[list(numeric) + rf.CATEGORICAL_FEATURES].copy()
    growth = rf.feature_name("predicted_growth")
    if time_growth and growth in features.columns:
        features[growth] = table[rf.feature_name("predicted_growth_time")]
    return features


def fit_model(model, numeric, kind, train, settings, time_growth=False):
    """One model with the given settings, fitted on the rows of train (target clipped)."""
    return make_model(model, numeric, settings).fit(model_input(train, numeric, time_growth),
                                                    clipped_target(kind, train["target"]))


def tune(model, train, numeric, kind, time_growth=False, tune_boosting=True):
    """Choose the hyperparameters of a model by an inner cross-validation on the training rows only.

    The training rows are cut into INNER_FOLDS parts by company (GroupKFold).
    Every candidate is fitted on 2 parts and checked on the third, 3 times; the
    candidate with the smallest average error wins. The test rows of the outer
    split are never used for this choice.
    """
    options = CANDIDATES[model]
    if model == "boosting" and not tune_boosting:
        return BOOSTING_DEFAULT
    target = train["target"].to_numpy(dtype=float)
    groups = train["ticker"].to_numpy()
    scores = []
    for settings in options:
        errors = []
        for fit_rows, check_rows in GroupKFold(n_splits=INNER_FOLDS).split(train, groups=groups):
            fitted = fit_model(model, numeric, kind, train.iloc[fit_rows], settings, time_growth)
            predicted = fitted.predict(model_input(train.iloc[check_rows], numeric, time_growth))
            errors.append(np.mean(np.abs(predicted - target[check_rows])))
        scores.append(float(np.mean(errors)))
    return options[int(np.argmin(scores))]


# ---------------------------------------------------------------------------
# 3. Explaining a Ridge model
# ---------------------------------------------------------------------------

def ridge_contributions(pipeline, feature_table, numeric):
    """Split the Ridge prediction of ONE company into parts that add up exactly (for the waterfall).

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
    '+5 pp forecast revenue growth vs peers -> multiple +6.1%'.

    The weights belong to the standardized features, so each one is first
    converted back: effect of one "natural" step = weight / standard deviation x step.
    """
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
            # One natural step per unit: 5 percentage points for ratios, 10 times
            # the revenue for size (1 in log10), 1 turn of EBITDA for debt.
            label, unit = rf.METRIC_INFO[metric]
            step = {"pp": 0.05, "size": 1.0, "x": 1.0}[unit]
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
# 4. Error measures
# ---------------------------------------------------------------------------

def segments(regions):
    """The groups we report errors for: all rows and each region. {name: True/False per row}."""
    regions = np.asarray(regions)
    groups = {"overall": np.ones(len(regions), dtype=bool)}
    for region in REGIONS:
        groups[region] = regions == region
    return groups


def error_summary(actual, regions, predicted, reference, kind):
    """The errors of one method, overall and per region:

    mae          mean absolute error: average distance to the actual value
                 (in turns "x" for multiples, in beta units for beta)
    median_ae    median absolute error (less sensitive to a few huge errors)
    closer_than_industry_median_pct   % of rows where the method is closer to the
                 actual value than the reference (the classic industry peer median)
    mae_log      (multiples) MAE in logs = roughly the average percentage error
    """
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
    """error_summary of every method on the rows in mask.

    predictions: {method name: one predicted value per row}. Only rows that
    EVERY method predicted are used, so all methods are compared on the same rows.
    """
    complete = mask.copy()
    for values in predictions.values():
        complete &= np.isfinite(values)
    reference = predictions[INDUSTRY][complete]
    return {method: error_summary(rows["actual"].to_numpy()[complete], rows["region"].to_numpy()[complete],
                                  values[complete], reference, kind)
            for method, values in predictions.items()}


def value_mae(kind, table, target_predictions):
    """MAE in value units (turns of EBITDA / revenue, or beta) of target predictions on a peer table."""
    predicted = value_from_target(kind, table["peer_median"], target_predictions)
    return float(np.mean(np.abs(predicted - table["actual"].to_numpy(dtype=float))))


def residual_quantiles(residuals, regions):
    """25% and 75% quantile of the test errors in target units (overall and per region).

    They give the range of the football field bar:
    multiple: log(actual) - log(adjusted multiple)  -> range = adjusted x exp(q)
    beta:     actual - adjusted beta                -> range = adjusted + q
    So in about half of the test cases the actual value was inside the range.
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
# 5. The evaluation
# ---------------------------------------------------------------------------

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
    """The splits of the evaluation: {name: [(train mask, test mask, strict fold or None), ...]}.

    Every company has a fixed fold number 0-4 (panel.company_folds). A split has
    one or more PARTS; each part says which rows are for training and which for
    testing (True/False per row).

    company_time_split  5 parts. Part i: train on the companies NOT in fold i,
                        fiscal years <= 2018; test on the companies of fold i, years
                        >= 2021. 2019-2020 are a gap (their 3-year growth targets and
                        market regime would overlap with the test years).
                        "strict fold" = i: everything is refitted without fold i.
    cv                  5 parts. Part i: train on the companies not in fold i (all
                        years), test on the companies of fold i (all years).
    time_split          1 part: train on years <= 2018, test on years >= 2021.
    Beta only has one date (today), so for beta there is only the company split.
    """
    fold_of_row = rows["ticker"].map(folds).to_numpy()
    all_folds = range(panel.FOLDS)
    splits = {}
    if kind == "multiple":
        early = (rows["fiscal_year"] <= panel.TIME_TRAIN_LAST_YEAR).to_numpy()
        late = (rows["fiscal_year"] >= panel.TIME_TEST_FIRST_YEAR).to_numpy()
        splits["company_time_split"] = [((fold_of_row != fold) & early, (fold_of_row == fold) & late, fold)
                                        for fold in all_folds]
    splits["cv"] = [(fold_of_row != fold, fold_of_row == fold, None) for fold in all_folds]
    if kind == "multiple":
        splits["time_split"] = [(early, late, None)]
    return splits


def main_split(result):
    """The strictest split that exists in a result (company + time for multiples, company for beta)."""
    return MAIN_SPLIT if MAIN_SPLIT in result else "cv"


def empty(length):
    """An array of `length` missing values (NaN), to be filled in step by step."""
    return np.full(length, np.nan)


def put(array, table, values):
    """Write values into array at the positions table['row_id'] (the row numbers of the full table)."""
    array[table["row_id"].to_numpy()] = values


def new_peer_tables(rows, vectors, kind, stats_mask=None):
    """A store for the peer tables of one set of rows (see peer_table).

    Building a peer table (peers, peer medians and relative features of every
    row) takes a while, and the same table is needed in several parts of the
    evaluation, so every table is only built once and kept in "built".
    stats_mask: the training rows (see panel.similarity_inputs).
    """
    return {"rows": rows.assign(row_id=np.arange(len(rows))), "vectors": vectors, "kind": kind,
            "stats_mask": stats_mask, "built": {}}


def peer_table(store, method, similarity_settings=None):
    """The peer table of a store for one peer method (panel.peer_table), built only the first time."""
    if method == "industry":
        key, settings = "industry", None
    else:
        settings = similarity_settings
        key = (settings["text_weight"], settings["sector_penalty"], settings["k"])
    if key not in store["built"]:
        store["built"][key] = panel.peer_table(store["rows"], method, store["vectors"], settings,
                                               store["kind"], store["stats_mask"])
    return store["built"][key]


def baseline_predictions(store):
    """The 'predictions' of the methods without ML for all rows of a store: the industry
    peer median and the sector median. The similarity peer median is filled in later
    (its peers depend on the tuned similarity settings)."""
    industry = peer_table(store, "industry")
    predictions = {name: empty(len(store["rows"])) for name in [SECTOR, INDUSTRY, SIMILARITY]}
    put(predictions[INDUSTRY], industry, industry["peer_median"])
    put(predictions[SECTOR], industry, industry["sector_median"])
    return predictions


def strict_store(rows, sources, make_vectors, kind, train_mask, test_fold):
    """Everything that is FITTED, fitted again WITHOUT the test companies of one fold
    (for the company + time split). Returns (store of peer tables, similarity errors).

    - the text model (TF-IDF + SVD) only sees the descriptions of the training companies,
    - the growth forecasts come from growth models that have not seen the test
      companies and only base years <= 2015 (their 3-year targets end by 2018),
    - the similarity financials are standardized with the training rows only.
    """
    train_tickers = set(rows["ticker"][rows["ticker"].map(sources["folds"]) != test_fold])
    vectors = make_vectors(train_tickers)
    growth = panel.oof_growth(sources, max_train_year=panel.TIME_TRAIN_LAST_YEAR - 3, test_fold=test_fold)
    part_rows = panel.with_growth(panel.with_text(rows, vectors), growth)
    errors = panel.similarity_errors(part_rows, vectors, kind=kind, stats_mask=train_mask, row_mask=train_mask)
    return new_peer_tables(part_rows, vectors, kind, stats_mask=train_mask), errors


def evaluate_kind(rows, sources, make_vectors, kind="multiple", with_text=True, snapshots=None,
                  models=("ridge", "boosting"), tune_boosting=True, splits_to_run=None,
                  extra_numeric=(), progress=None):
    """Evaluate all methods for one target on all splits.

    rows:           panel rows (or beta rows) from panel.py
    sources:        from prepare_sources()
    make_vectors:   function(train_tickers or None) -> description vectors (DataFrame,
                    index = ticker) from a text model fitted only on those companies
                    (None = all), or a function returning None (no text at all)
    kind:           "multiple" or "beta"
    snapshots:      optional {name: snapshot rows}: today's values. The models of the
                    company split ("cv") also predict them for their test companies.
    The other arguments are only used by ml/experiments.py: which models to
    compare, whether gradient boosting is tuned, which splits to run, extra
    feature columns.

    What happens, for every split and every part of it:
        1. choose the similarity settings (text weight, sector penalty, k) on the training rows
        2. for both peer methods: take the peer table, cut it into training and test rows
        3. for every model: tune it, fit it on the training rows, predict the test rows
    At the end the predictions of all parts of a split are compared with the
    actual values (summarize). The TRAIN error is reported next to the TEST
    error: a much smaller train error means OVERFITTING (the model learned the
    training rows by heart instead of general rules).

    Returns a dict: "result" (all numbers, goes into the report) and what
    final_bundle() needs ("residuals", "rows", "store", "settings_all").
    """
    if progress is None:
        def progress(message):
            pass                                    # no progress messages wanted
    folds = sources["folds"]
    numeric = rf.numeric_features(kind, with_text) + list(extra_numeric)

    # The "normal" setup, used wherever nothing has to be refitted: description
    # vectors from the text model of all companies.
    vectors = make_vectors(None)
    store = new_peer_tables(panel.with_text(rows, vectors), vectors, kind)
    rows = store["rows"]
    snapshot_stores = {name: new_peer_tables(panel.with_text(table, vectors), vectors, kind)
                       for name, table in (snapshots or {}).items()}
    similarity_errors = None            # computed when it is first needed (it takes a while)

    industry = peer_table(store, "industry")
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
        # In the splits by time, the growth forecast must come from a growth
        # model that has not seen the test years either (see model_input).
        time_growth = split != "cv"

        # The rows we predict in this split: its own test rows and, in the
        # company split, also the snapshots. predictions[test set][method] =
        # one value per row of that test set, filled in part by part.
        test_stores = {split: store}
        if split == "cv":
            test_stores.update(snapshot_stores)
        predictions = {}
        for name, test_store in test_stores.items():
            predictions[name] = baseline_predictions(test_store)

        # What we collect while going through the parts:
        ridge_residuals = {"similarity": empty(len(rows)), "industry": empty(len(rows))}   # errors of the app model
        train_maes = {}                                  # {method name: [train MAE of each part]}
        chosen = {"similarity_settings": []}             # the tuned settings of each part
        for model in models:
            chosen[f"{model}_settings"] = {"similarity": [], "industry": []}
        train_rows_per_part = []
        test_rows = np.zeros(len(rows), dtype=bool)      # True for every row that was a test row

        for number, (train_mask, test_mask, strict_fold) in enumerate(parts):
            progress(f"{split}, part {number + 1} of {len(parts)}: preparing")
            if strict_fold is not None:
                part_store, errors = strict_store(rows, sources, make_vectors, kind, train_mask, strict_fold)
            else:
                if similarity_errors is None:
                    similarity_errors = panel.similarity_errors(rows, vectors, kind=kind)
                part_store, errors = store, similarity_errors

            # 1. The similarity settings with the smallest error on the TRAINING rows.
            settings = panel.best_similarity_settings(errors, train_mask)
            chosen["similarity_settings"].append(settings)
            train_rows_per_part.append(int(train_mask.sum()))
            test_rows |= test_mask

            for method in PEER_METHODS:
                progress(f"{split}, part {number + 1} of {len(parts)}, {method} peers")
                # 2. Training and test rows of this part (with the peers of this method).
                table = peer_table(part_store, method, settings)
                row_ids = table["row_id"].to_numpy()
                train = table[train_mask[row_ids]]
                tests = {split: table[test_mask[row_ids]]}
                if split == "cv":
                    # Snapshot rows of the test companies of this part (fold number = part number).
                    for name, snapshot_store in snapshot_stores.items():
                        snapshot_table = peer_table(snapshot_store, method, settings)
                        tests[name] = snapshot_table[snapshot_table["ticker"].map(folds).to_numpy() == number]
                if method == "similarity":
                    for name, test in tests.items():
                        put(predictions[name][SIMILARITY], test, test["peer_median"])

                # 3. Tune, fit and predict with every model.
                for model in models:
                    name_m = method_name(method, model)
                    best = tune(model, train, numeric, kind, time_growth, tune_boosting)
                    chosen[f"{model}_settings"][method].append(best)
                    fitted = fit_model(model, numeric, kind, train, best, time_growth)
                    train_predicted = fitted.predict(model_input(train, numeric, time_growth))
                    if name_m not in train_maes:
                        train_maes[name_m] = []
                    train_maes[name_m].append(value_mae(kind, train, train_predicted))
                    for name, test in tests.items():
                        if name_m not in predictions[name]:
                            predictions[name][name_m] = empty(len(test_stores[name]["rows"]))
                        if len(test) == 0:
                            continue
                        predicted = fitted.predict(model_input(test, numeric, time_growth))
                        put(predictions[name][name_m], test, value_from_target(kind, test["peer_median"], predicted))
                        if name == split and model == "ridge":
                            # Errors of the app model in target units, for the range of the bar.
                            put(ridge_residuals[method], test, test["target"].to_numpy() - predicted)

        # All parts are done: compare the predictions with the actual values.
        result[split] = summarize(predictions[split], rows, test_rows, kind)
        for name_m, values in train_maes.items():
            result[split][name_m]["overall"]["train_mae"] = round(float(np.mean(values)), 3)
        result[f"{split}_rows"] = {"train_rows_per_part": train_rows_per_part, "test_rows": int(test_rows.sum())}
        result[f"{split}_settings"] = chosen
        residuals[split] = ridge_residuals
        if split == "cv":
            for name, snapshot_store in snapshot_stores.items():
                snapshot_rows = snapshot_store["rows"]
                result[name] = summarize(predictions[name], snapshot_rows,
                                         np.ones(len(snapshot_rows), dtype=bool), kind)

    # The similarity settings of the final models: the best ones on ALL rows.
    if similarity_errors is None:
        similarity_errors = panel.similarity_errors(rows, vectors, kind=kind)
    settings_all = panel.best_similarity_settings(similarity_errors)
    result["similarity_settings_all_rows"] = settings_all
    return {"result": result, "residuals": residuals, "rows": rows, "store": store,
            "settings_all": settings_all}


# ---------------------------------------------------------------------------
# 6. The final models (trained on all rows)
# ---------------------------------------------------------------------------

def final_bundle(evaluation, method, kind, with_text, trained_at):
    """Fit the final Ridge on ALL rows for one peer method and pack everything the app needs.

    The range of the football field bar uses the errors of the MAIN split
    (the most honest estimate of the error on new companies and new years).
    """
    numeric = rf.numeric_features(kind, with_text)
    table = peer_table(evaluation["store"], method, evaluation["settings_all"])
    best = tune("ridge", table, numeric, kind)
    fitted = fit_model("ridge", numeric, kind, table, best)
    split = main_split(evaluation["result"])
    return {
        "kind": kind,
        "peer_method": method,
        "model": fitted,
        "numeric_features": numeric,
        "metrics_used": rf.metrics_for(kind, with_text),
        "with_text": with_text,
        "similarity_settings": evaluation["settings_all"] if method == "similarity" else None,
        "residual_quantiles": residual_quantiles(evaluation["residuals"][split][method],
                                                 evaluation["rows"]["region"]),
        "alpha": float(best["alpha"]),
        "coefficients_in_words": coefficients_in_words(fitted, kind, rf.metrics_for(kind, with_text)),
        "trained_at": trained_at,
        "training_rows": int(len(table)),
    }


def better_method(result):
    """The peer method whose Ridge model has the smaller MAE in the main split."""
    split = main_split(result)
    return min(PEER_METHODS, key=lambda m: result[split][method_name(m, "ridge")]["overall"]["mae"])


# ---------------------------------------------------------------------------
# 7. The whole run
# ---------------------------------------------------------------------------

def prepare_sources(progress):
    """Load the database and prepare everything the evaluation needs (a dict, see panel.load_sources):
    the metrics of every company and year, the text model and the growth forecasts."""
    progress("Loading the database and computing the metrics of every company and fiscal year", 0.02)
    sources = panel.load_sources()
    progress("Fitting the text model (TF-IDF + SVD of the business descriptions)", 0.12)
    sources["text_report"] = tf.train_and_save(sources["companies"])
    sources["vectors"] = tf.load_company_vectors()
    progress("Out-of-fold growth forecasts (5 growth models, each without one fold of companies)", 0.15)
    sources["growth_oof"] = panel.oof_growth(sources)
    sources["growth_oof_time"] = panel.oof_growth(sources, max_train_year=panel.TIME_TRAIN_LAST_YEAR - 3)
    return sources


def text_vector_factory(sources):
    """The make_vectors function of evaluate_kind for our text model (TF-IDF + SVD):
    function(train_tickers) -> description vectors from a text model fitted on those
    companies only (None = all companies: the saved vectors)."""
    def make_vectors(train_tickers):
        if train_tickers is None:
            return sources["vectors"]
        return tf.tfidf_vectors(sources["companies"], train_tickers)
    return make_vectors


def print_progress(message, fraction):
    """The default progress function: print the message with the % done."""
    print(f"[{fraction:4.0%}] {message}", flush=True)


def train_and_save(progress=None, with_text=True):
    """Train, evaluate and save all peer models. Returns the report (a dict).

    progress: optional function progress(message, fraction between 0 and 1),
    e.g. for a progress bar in Streamlit. Default: print the message.
    """
    if progress is None:
        progress = print_progress
    started = time.time()
    trained_at = datetime.now().isoformat(timespec="seconds")

    # --- 1. Load and prepare the data ----------------------------------------
    sources = prepare_sources(progress)
    vectors = sources["vectors"]

    report = {
        "trained_at": trained_at,
        "companies_in_database": int(len(sources["companies"])),
        "folds": f"{panel.FOLDS} company folds (fixed fold per company, seed {panel.RANDOM_SEED})",
        "time_split": f"train fiscal years <= {panel.TIME_TRAIN_LAST_YEAR}, test >= {panel.TIME_TEST_FIRST_YEAR}",
        "hyperparameters": f"tuned by {INNER_FOLDS}-fold GroupKFold (by company) on the training rows of each split",
        "snapshot": "today's EV / EBITDA (revenue) of the last fiscal year (what the app uses)",
        "snapshot_ttm": "today's EV / Yahoo TTM EBITDA (revenue) from companies.csv (what the first version used)",
        "text_model": sources["text_report"],
        "with_text_features": with_text,
        "sklearn_version": sklearn.__version__,
    }

    # --- 2. One target after the other: evaluate, then train the final models ---
    all_bundles = {}
    for number, (target, kind) in enumerate(TARGETS.items()):
        def say(message, name=TARGET_NAMES[target], fraction=0.2 + 0.25 * number):
            progress(f"{name}: {message}", fraction)

        say("building the rows")
        if kind == "multiple":
            # The panel: one row per company and fiscal year. Snapshots: today's multiples.
            rows = panel.panel_rows(sources, target, vectors)
            snapshots = {"snapshot": panel.snapshot_rows(sources, target, vectors, basis="fiscal_year"),
                         "snapshot_ttm": panel.snapshot_rows(sources, target, vectors, basis="ttm")}
        else:
            rows, snapshots = panel.beta_rows(sources, vectors), None

        evaluation = evaluate_kind(rows, sources, text_vector_factory(sources), kind, with_text,
                                   snapshots, progress=say)

        say("training the final models on all rows")
        bundles = {method: final_bundle(evaluation, method, kind, with_text, trained_at)
                   for method in PEER_METHODS}
        # The app uses the peer method that was better in the main split (unless told otherwise).
        bundles["default_peer_method"] = better_method(evaluation["result"])
        all_bundles[target] = bundles

        report[target] = dict(
            evaluation["result"],
            default_peer_method=bundles["default_peer_method"],
            coefficients_in_words={m: bundles[m]["coefficients_in_words"] for m in PEER_METHODS},
            residual_quantiles={m: bundles[m]["residual_quantiles"] for m in PEER_METHODS},
            ridge_alpha={m: bundles[m]["alpha"] for m in PEER_METHODS},
        )
        if kind == "multiple":
            report[target]["years"] = [int(rows["fiscal_year"].min()), int(rows["fiscal_year"].max())]

    # --- 3. Save ---------------------------------------------------------------
    # Two model files: the two multiples together, and beta.
    progress("Saving", 0.97)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"ev_ebitda": all_bundles["ev_ebitda"], "ev_revenue": all_bundles["ev_revenue"]},
                MULTIPLE_MODEL_FILE, compress=3)
    joblib.dump(all_bundles["beta"], BETA_MODEL_FILE, compress=3)
    report["duration_seconds"] = round(time.time() - started, 1)
    with open(REPORT_FILE, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=2, default=float)
    progress("Done", 1.0)
    return report


# ---------------------------------------------------------------------------
# Printing the results
# ---------------------------------------------------------------------------

def results_table_markdown(results, kind):
    """Results of one split -> Markdown table, best method first (MAE overall and per
    region, median error, % closer than the industry median, train MAE, rows)."""
    unit, digits = ("x", 2) if kind == "multiple" else ("", 3)

    def number(value):
        return f"{value:.{digits}f}{unit}"

    first = next(iter(results.values()))
    present = [name for name in ["overall"] + REGIONS if name in first]
    lines = ["| Method | " + " | ".join(f"MAE {name}" for name in present)
             + " | Median AE | Closer than industry median | Train MAE | Rows |",
             "|---|" + "---:|" * (len(present) + 4)]
    for method in sorted(results, key=lambda m: results[m]["overall"]["mae"]):
        overall = results[method]["overall"]
        cells = [number(results[method][name]["mae"]) for name in present]
        cells.append(number(overall["median_ae"]))
        cells.append("-" if method == INDUSTRY else f"{overall['closer_than_industry_median_pct']:.1f}%")
        cells.append(number(overall["train_mae"]) if "train_mae" in overall else "-")
        cells.append(f"{overall['rows']:,}")
        lines.append(f"| {method} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def print_report(report):
    """Print the most important numbers of the report."""
    titles = {"company_time_split": "MAIN: company + time split",
              "cv": "secondary: company split (leaks time)",
              "time_split": "secondary: time split (leaks the company)",
              "snapshot": "snapshot test: today's EV / last fiscal year",
              "snapshot_ttm": "snapshot test: today's EV / last twelve months"}
    for target, kind in TARGETS.items():
        section = report[target]
        print(f"\n=== {TARGET_NAMES[target]} ({section['rows']:,} rows, {section['companies']:,} companies, "
              f"{section['rows_per_region']}) ===")
        print(f"Similarity settings (all rows): {section['similarity_settings_all_rows']}")
        print(f"Default peer method: {section['default_peer_method']}")
        for split, title in titles.items():
            if split in section:
                print(f"\n{title}:")
                print(results_table_markdown(section[split], kind))
        for method in PEER_METHODS:
            print(f"\nRidge coefficients ({method} peers, alpha {section['ridge_alpha'][method]}):")
            for line in section["coefficients_in_words"][method][:14]:
                print(f"  {line['text']}")
    print(f"\nSaved {MULTIPLE_MODEL_FILE.name}, {BETA_MODEL_FILE.name}, {REPORT_FILE.name} in {MODELS_DIR}")
    print(f"Duration: {report['duration_seconds']} s")


if __name__ == "__main__":
    print_report(train_and_save())
