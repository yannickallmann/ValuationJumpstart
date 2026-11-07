"""
train_growth_model.py - trains, evaluates and saves the revenue growth model.

The model forecasts the average yearly revenue growth of a company over the
next 3 years (see growth_features.py for the exact definition and features).

What this file does:
    1. build the training table (one row per company and base year)
    2. split it into a TRAINING set and a TEST set. The model only learns from
       the training set; the test set is kept secret and only used at the end
       to measure how good the forecasts are on companies the model has never
       seen. Main split: 80% / 20% of the COMPANIES (not of the rows), so no
       company is in both sets. Extra check: a split by TIME (learn from the
       past, test on later years).
    3. compute simple BASELINES (rules of thumb, no ML), e.g. "last year's
       growth simply continues". ML is only worth it if it beats them.
    4. train two ML models: Ridge regression (a linear formula, easy to
       explain) and Gradient Boosting (many small decision trees, can learn
       non-linear patterns). The one with the smaller test error wins.
    5. train two QUANTILE models that give a range (10% and 90% quantile):
       the real growth should fall inside this range in about 80% of the cases.
       The range is then "calibrated": widened by a fixed margin so that it
       really contains 80% of the cases in a cross-validation (see
       calibrate_range_margin).
    6. train the final models again on ALL data and save them to
       models/growth_model.joblib, plus a report models/growth_model_report.json.

Error measure: MAE = mean absolute error = the average distance between the
forecast and the real growth, in percentage points (pp). Example: forecast 5%,
real 8% -> error 3 pp. Lower is better.

The app calls train_and_save() from its "Retrain model" button.
From the command line (in the project folder):

    python -m ml.train_growth_model
    python -m ml.train_growth_model --compare-variants    # also compare feature variants (+5 min)
"""

import json
import sys
import time
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

import config
from ml import growth_features as gf

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

MODELS_DIR = config.PROJECT_ROOT / "models"
MODEL_FILE = MODELS_DIR / "growth_model.joblib"
REPORT_FILE = MODELS_DIR / "growth_model_report.json"

# Fixed random seed, so the split (and the results) are the same every run.
RANDOM_SEED = 42

# Share of the companies that go into the test set.
TEST_SHARE = 0.2

# Time split: learn from base years up to 2016 (their 3-year targets end in
# 2019 at the latest), test on base years from 2019 on. So the model has only
# seen information up to 2019, like a forecaster standing at the end of 2019.
# (2017 and 2018 are left out: their targets would overlap with the test years.)
TIME_SPLIT_LAST_TRAIN_YEAR = 2016
TIME_SPLIT_FIRST_TEST_YEAR = 2019

# The forecast range: 10% and 90% quantile -> 80% of the cases should be inside.
QUANTILE_LOW = 0.1
QUANTILE_HIGH = 0.9

# "Light tuning": settings we try for each model. Each combination is tested
# with cross-validation on the training set (the test set is not used).
RIDGE_ALPHAS = [0.1, 1.0, 10.0, 100.0]
BOOSTING_SETTINGS = [
    {"learning_rate": lr, "max_leaf_nodes": leaves, "min_samples_leaf": min_leaf}
    for lr in [0.05, 0.1]
    for leaves in [15, 31]
    for min_leaf in [20, 80]
]
BOOSTING_ITERATIONS = 200
CROSS_VALIDATION_FOLDS = 3

# Names of the ML models (the values are the "loss" of the boosting model).
MODEL_NAMES = {
    "ridge": "Ridge regression",
    "boosting_squared": "Gradient boosting (squared error)",
    "boosting_absolute": "Gradient boosting (absolute error)",
}
BASELINE_NAMES = {
    "baseline_last_year": "Baseline: last year's growth continues",
    "baseline_sector_median": "Baseline: sector median",
    "baseline_past_cagr": "Baseline: past 3y CAGR continues",
}


# ---------------------------------------------------------------------------
# The models
# ---------------------------------------------------------------------------

def make_ridge(alpha=1.0, features=None):
    """Ridge regression = linear regression with a penalty for large coefficients.

    The forecast is a weighted sum of the features. Before that:
    - SimpleImputer fills missing numbers with the median and adds a 0/1
      column "was missing" (add_indicator), because a linear model cannot
      handle missing values,
    - StandardScaler rescales every number to mean 0 and standard deviation 1,
      so the coefficients can be compared with each other,
    - OneHotEncoder turns a category like sector into 0/1 columns
      (sector_Technology = 1 or 0, ...). Unknown categories become all 0.
    features = (numeric features, categorical features); default: the ones of
    growth_features.MODEL_NUMERIC_FEATURES / MODEL_CATEGORICAL_FEATURES.
    """
    numeric_features, categorical_features = features or model_features()
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ("scale", StandardScaler()),
    ])
    prepare = ColumnTransformer([
        ("numeric", numeric, numeric_features),
        ("category", OneHotEncoder(handle_unknown="ignore"), categorical_features),
    ])
    return Pipeline([("prepare", prepare), ("model", Ridge(alpha=alpha))])


def make_boosting(loss="squared_error", quantile=None, features=None, **settings):
    """Gradient boosting = many small decision trees, each one corrects the errors of the ones before.

    HistGradientBoosting can handle missing values (NaN) itself. Categories
    (sector, region) are turned into numbers 0, 1, 2, ... by the OrdinalEncoder
    and then treated as categories by the model. loss = what the model
    minimises: "squared_error" (classic), "absolute_error" (less sensitive to
    outliers, targets the median) or "quantile" (for the forecast range).
    """
    numeric_features, categorical_features = features or model_features()
    prepare = ColumnTransformer(
        [
            ("category", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan),
             categorical_features),
            ("numeric", "passthrough", numeric_features),
        ],
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")
    model = HistGradientBoostingRegressor(
        loss=loss,
        quantile=quantile,
        max_iter=BOOSTING_ITERATIONS,
        categorical_features=categorical_features,
        early_stopping=False,
        random_state=RANDOM_SEED,
        **settings,
    )
    return Pipeline([("prepare", prepare), ("model", model)])


def model_features():
    """The features the models use: (numeric, categorical), see growth_features."""
    return gf.MODEL_NUMERIC_FEATURES, gf.MODEL_CATEGORICAL_FEATURES


def make_model(key, settings, features=None):
    """Build one of the models in MODEL_NAMES with the given settings."""
    if key == "ridge":
        return make_ridge(features=features, **settings)
    loss = "squared_error" if key == "boosting_squared" else "absolute_error"
    return make_boosting(loss=loss, features=features, **settings)


def cross_validated_mae(key, settings, train, features=None):
    """Average MAE of a model over CROSS_VALIDATION_FOLDS folds of the training set.

    Cross-validation: the training set is cut into 3 parts (by company); the
    model learns on 2 parts and is tested on the third, 3 times. This lets us
    compare settings without touching the test set.
    """
    folds = GroupKFold(n_splits=min(CROSS_VALIDATION_FOLDS, train["ticker"].nunique()))
    errors = []
    for fit_rows, check_rows in folds.split(train, groups=train["ticker"]):
        fit, check = train.iloc[fit_rows], train.iloc[check_rows]
        model = make_model(key, settings, features).fit(fit, fit["target"])
        errors.append(np.mean(np.abs(model.predict(check) - check["target"])))
    return float(np.mean(errors))


def tune(key, train, features=None):
    """Try all settings for one model and return the best one (smallest cross-validated MAE)."""
    candidates = [{"alpha": alpha} for alpha in RIDGE_ALPHAS] if key == "ridge" else BOOSTING_SETTINGS
    scores = [(cross_validated_mae(key, settings, train, features), settings) for settings in candidates]
    best_score, best_settings = min(scores, key=lambda pair: pair[0])
    return best_settings


# ---------------------------------------------------------------------------
# Baselines (simple rules, no ML)
# ---------------------------------------------------------------------------

def sector_medians(train):
    """Median target per sector in the training set (and the overall median as fallback)."""
    return train.groupby("sector")["target"].median().to_dict(), float(train["target"].median())


def baseline_predictions(train, test):
    """Forecasts of the three baselines for the rows of test (learned only from train)."""
    medians, overall = sector_medians(train)
    sector_median = test["sector"].map(medians).fillna(overall).to_numpy()
    last_year = test["growth_1y"].fillna(pd.Series(sector_median, index=test.index))
    past_cagr = test["cagr_3y_past"].fillna(pd.Series(sector_median, index=test.index))
    clip = lambda values: np.clip(np.asarray(values, dtype=float), gf.TARGET_MIN, gf.TARGET_MAX)
    return {
        "baseline_last_year": clip(last_year),
        "baseline_sector_median": clip(sector_median),
        "baseline_past_cagr": clip(past_cagr),
    }


# ---------------------------------------------------------------------------
# Measuring errors
# ---------------------------------------------------------------------------

def segments(data):
    """The groups we report errors for: all rows, each region, each data source."""
    groups = {"overall": np.ones(len(data), dtype=bool)}
    for region in ["US", "Europe", "Switzerland"]:
        groups[region] = (data["region"] == region).to_numpy()
    for source in ["SEC", "Yahoo"]:
        groups[source] = (data["source"] == source).to_numpy()
    return groups


def error_summary(data, predictions):
    """MAE and median absolute error (both in percentage points) per segment."""
    errors = np.abs(np.asarray(predictions) - data["target"].to_numpy())
    summary = {}
    for name, mask in segments(data).items():
        if mask.sum() == 0:
            continue
        summary[name] = {
            "mae_pp": round(float(errors[mask].mean() * 100), 2),
            "median_ae_pp": round(float(np.median(errors[mask]) * 100), 2),
            "rows": int(mask.sum()),
        }
    return summary


def interval_coverage(data, low, high):
    """Share of rows whose real growth lies inside [low, high] (should be about 80%), per segment."""
    inside = (data["target"].to_numpy() >= low) & (data["target"].to_numpy() <= high)
    width = (high - low) * 100
    result = {}
    for name, mask in segments(data).items():
        if mask.sum() == 0:
            continue
        result[name] = {
            "coverage": round(float(inside[mask].mean()), 3),
            "average_width_pp": round(float(width[mask].mean()), 1),
            "rows": int(mask.sum()),
        }
    return result


def describe_rows(data):
    """Number of rows and companies, overall and per region / source."""
    result = {}
    for name, mask in segments(data).items():
        result[name] = {"rows": int(mask.sum()), "companies": int(data.loc[mask, "ticker"].nunique())}
    if len(data):
        result["base_years"] = [int(data["fiscal_year"].min()), int(data["fiscal_year"].max())]
    return result


def predict_range(low_model, high_model, features, margin=0.0):
    """Low and high forecast, widened by margin on both sides.

    Sorted, because two separate quantile models can 'cross' (low > high).
    """
    low, high = low_model.predict(features), high_model.predict(features)
    return np.minimum(low, high) - margin, np.maximum(low, high) + margin


# ---------------------------------------------------------------------------
# One complete evaluation on one train/test split
# ---------------------------------------------------------------------------

def evaluate_split(train, test, progress, start, end, features=None, model_keys=None):
    """Tune and fit the ML models on train, measure all models and baselines on test.

    features = (numeric, categorical) feature lists (default: the chosen ones),
    model_keys = which models of MODEL_NAMES (default: all).
    Returns (results, fitted models, tuned settings, test predictions).
    """
    model_keys = model_keys or list(MODEL_NAMES)
    results, fitted, settings, predictions = {}, {}, {}, {}

    for key, values in baseline_predictions(train, test).items():
        predictions[key] = values

    for number, key in enumerate(model_keys):
        progress(f"Tuning and training: {MODEL_NAMES[key]}",
                 start + (end - start) * number / len(model_keys))
        settings[key] = tune(key, train, features)
        fitted[key] = make_model(key, settings[key], features).fit(train, train["target"])
        predictions[key] = fitted[key].predict(test)

    for key, values in predictions.items():
        name = MODEL_NAMES.get(key) or BASELINE_NAMES[key]
        results[name] = error_summary(test, values)
    return results, fitted, settings, predictions


def best_model_key(results):
    """Key of the ML model with the smallest overall test MAE."""
    keys = [key for key in MODEL_NAMES if MODEL_NAMES[key] in results]
    return min(keys, key=lambda key: results[MODEL_NAMES[key]]["overall"]["mae_pp"])


def fit_quantile_models(train, settings, features=None):
    """The two quantile models (10% and 90%) with the tuned boosting settings."""
    low = make_boosting(loss="quantile", quantile=QUANTILE_LOW, features=features, **settings)
    high = make_boosting(loss="quantile", quantile=QUANTILE_HIGH, features=features, **settings)
    return low.fit(train, train["target"]), high.fit(train, train["target"])


def calibrate_range_margin(train, settings, features=None):
    """How much the 10%-90% range must be widened to really contain 80% of the cases.

    Quantile models are often over-confident for companies they have never
    seen: their range is too narrow. So we test them in a cross-validation on
    the training set (learn on 2/3 of the companies, check on the other 1/3)
    and measure for every row how far the real growth lies OUTSIDE the range
    (negative = inside). The 80% quantile of these distances is the margin we
    add on both sides; with it, 80% of the rows of the cross-validation are
    inside. (This method is called "conformalized quantile regression".)
    """
    folds = GroupKFold(n_splits=min(CROSS_VALIDATION_FOLDS, train["ticker"].nunique()))
    distances = []
    for fit_rows, check_rows in folds.split(train, groups=train["ticker"]):
        fit, check = train.iloc[fit_rows], train.iloc[check_rows]
        low_model, high_model = fit_quantile_models(fit, settings, features)
        low, high = predict_range(low_model, high_model, check)
        target = check["target"].to_numpy()
        distances.append(np.maximum(low - target, target - high))
    return float(np.quantile(np.concatenate(distances), QUANTILE_HIGH - QUANTILE_LOW))


def region_means(test, predictions):
    """Mean real growth vs. mean forecast per region (in %). A big difference
    ("bias") would mean the model is systematically too high or too low for a region."""
    result = {}
    for region in ["US", "Europe", "Switzerland"]:
        mask = (test["region"] == region).to_numpy()
        if mask.sum() == 0:
            continue
        actual = test["target"].to_numpy()[mask].mean()
        predicted = np.asarray(predictions)[mask].mean()
        result[region] = {"mean_actual_pct": round(float(actual * 100), 2),
                          "mean_predicted_pct": round(float(predicted * 100), 2),
                          "bias_pp": round(float((predicted - actual) * 100), 2),
                          "rows": int(mask.sum())}
    return result


def sector_growth_table(table):
    """Median, 10% and 90% quantile of the real 3-year growth per sector (and of all rows).

    Used by predict_growth as a fallback when a company has too little history.
    """
    def summary(values):
        return {"median": float(values.median()), "low": float(values.quantile(QUANTILE_LOW)),
                "high": float(values.quantile(QUANTILE_HIGH)), "rows": int(len(values))}
    sectors = {sector: summary(group["target"]) for sector, group in table.groupby("sector")}
    return {"sectors": sectors, "all": summary(table["target"])}


# ---------------------------------------------------------------------------
# Explaining the models
# ---------------------------------------------------------------------------

def ridge_coefficients(ridge_pipeline, top=12):
    """The largest Ridge coefficients (in pp of growth per 1 standard deviation / per category)."""
    names = ridge_pipeline.named_steps["prepare"].get_feature_names_out()
    coefficients = ridge_pipeline.named_steps["model"].coef_
    table = sorted(zip(names, coefficients), key=lambda pair: -abs(pair[1]))[:top]
    return [{"feature": name.split("__", 1)[-1], "coefficient_pp": round(float(value * 100), 2)}
            for name, value in table]


def feature_importance(model, test):
    """Permutation importance: how much worse (MAE in pp) the model gets if one
    feature is shuffled randomly. A big number = the model relies on that feature."""
    numeric, categorical = model_features()
    columns = numeric + categorical
    result = permutation_importance(
        model, test[columns], test["target"], scoring="neg_mean_absolute_error",
        n_repeats=5, random_state=RANDOM_SEED,
    )
    importances = sorted(zip(columns, result.importances_mean), key=lambda pair: -pair[1])
    return [{"feature": name, "mae_increase_pp": round(float(value * 100), 2)} for name, value in importances]


# ---------------------------------------------------------------------------
# Feature variants (which features should the model use?)
# ---------------------------------------------------------------------------

# Problem: all European and Swiss training rows come from the base years
# 2021-2022 (Yahoo has only 4-5 years). A "region" feature would therefore
# learn "post-COVID years" instead of geography. The same can happen with the
# interest rate of each region (Swiss rates of 0-1% look like the US low-rate
# years 2012-2021). We tested 4 variants and kept the best / simplest one
# (see docs/ml_growth_model.md). Run them again with
# python -m ml.train_growth_model --compare-variants
FEATURE_VARIANTS = {
    "a": {"description": "all features: region + risk-free rate of the region",
          "numeric": gf.NUMERIC_FEATURES, "categorical": ["sector", "region"], "rate": "region"},
    "b": {"description": "no region, risk-free rate of the region",
          "numeric": gf.NUMERIC_FEATURES, "categorical": ["sector"], "rate": "region"},
    "c": {"description": "no region, US 10y rate for all companies (global rate regime)",
          "numeric": gf.NUMERIC_FEATURES, "categorical": ["sector"], "rate": "us"},
    "d": {"description": "no region, no interest rate",
          "numeric": [name for name in gf.NUMERIC_FEATURES if name != "risk_free_rate"],
          "categorical": ["sector"], "rate": None},
}
VARIANT_MODELS = ["ridge", "boosting_absolute"]


def table_for_rate(table, rate):
    """The training table with the risk_free_rate column of a variant (US rate for all if rate = "us")."""
    if rate == "us":
        return table.assign(risk_free_rate=table["us_rate"])
    return table


def compare_variants(table, train_rows, test_rows, progress):
    """Evaluate every feature variant on the company split and on the time split."""
    comparison = {}
    for name, variant in FEATURE_VARIANTS.items():
        data = table_for_rate(table, variant["rate"])
        features = (variant["numeric"], variant["categorical"])

        def part(message, fraction, name=name):
            progress(f"Variant {name}: {message}", 0.0)

        train, test = data.iloc[train_rows], data.iloc[test_rows]
        results, _, _, predictions = evaluate_split(train, test, part, 0, 0, features, VARIANT_MODELS)
        past = data[data["fiscal_year"] <= TIME_SPLIT_LAST_TRAIN_YEAR]
        future = data[data["fiscal_year"] >= TIME_SPLIT_FIRST_TEST_YEAR]
        time_results, _, _, _ = evaluate_split(past, future, part, 0, 0, features, VARIANT_MODELS)
        train_mask, test_mask = company_time_masks(data, train_rows, test_rows)
        both_results, _, _, both_predictions = evaluate_split(data[train_mask], data[test_mask], part, 0, 0,
                                                              features, VARIANT_MODELS)
        comparison[name] = {
            "description": variant["description"],
            "company_split": {MODEL_NAMES[k]: results[MODEL_NAMES[k]] for k in VARIANT_MODELS},
            "time_split": {MODEL_NAMES[k]: time_results[MODEL_NAMES[k]] for k in VARIANT_MODELS},
            "company_time_split": {MODEL_NAMES[k]: both_results[MODEL_NAMES[k]] for k in VARIANT_MODELS},
            "region_means_company_time_split": {MODEL_NAMES[k]: region_means(data[test_mask], both_predictions[k])
                                                for k in VARIANT_MODELS},
            "region_means_company_split": {MODEL_NAMES[k]: region_means(test, predictions[k])
                                           for k in VARIANT_MODELS},
        }
    return comparison


# ---------------------------------------------------------------------------
# Main function
# ---------------------------------------------------------------------------

def no_progress(message, fraction):
    """Default progress function: print the message."""
    print(f"[{fraction:4.0%}] {message}", flush=True)


def company_time_masks(table, train_rows, test_rows):
    """Rows of the company + time split: training companies' base years <= 2016 /
    test companies' base years >= 2019 (positions of the main company split)."""
    in_train = np.zeros(len(table), dtype=bool)
    in_train[train_rows] = True
    in_test = np.zeros(len(table), dtype=bool)
    in_test[test_rows] = True
    early = (table["fiscal_year"] <= TIME_SPLIT_LAST_TRAIN_YEAR).to_numpy()
    late = (table["fiscal_year"] >= TIME_SPLIT_FIRST_TEST_YEAR).to_numpy()
    return in_train & early, in_test & late


def train_errors(fitted, train):
    """MAE (pp) of every fitted model on its own training rows (to compare with the test MAE:
    a much smaller train error would mean overfitting)."""
    return {MODEL_NAMES[key]: round(float(np.mean(np.abs(model.predict(train) - train["target"])) * 100), 2)
            for key, model in fitted.items()}


def company_time_split_evaluation(table, train_rows, test_rows, progress):
    """The strictest check: OTHER companies AND later years at once.

    Train on the training companies of the main split, base years <= 2016;
    test on the test companies of the main split, base years >= 2019. The
    company split alone leaks time (the model sees other companies' later
    years, i.e. the same market phase), the time split alone leaks the company
    (the same companies before and after); this split leaks neither. It uses
    fewer rows: the training companies' years 2017-2023 and the test
    companies' years before 2019 are not used.
    """
    train_mask, test_mask = company_time_masks(table, train_rows, test_rows)
    train, test = table[train_mask], table[test_mask]
    if train["ticker"].nunique() < CROSS_VALIDATION_FOLDS or len(test) == 0:
        return {"skipped": "not enough rows for a company + time split"}
    results, fitted, settings, _ = evaluate_split(train, test, progress, 0.8, 0.85)
    return {
        "description": (f"train: training companies, base years <= {TIME_SPLIT_LAST_TRAIN_YEAR}; "
                        f"test: other companies, base years >= {TIME_SPLIT_FIRST_TEST_YEAR}"),
        "train": describe_rows(train),
        "test": describe_rows(test),
        "settings": settings,
        "results": results,
        "train_mae_pp": train_errors(fitted, train),
    }


def time_split_evaluation(table, progress):
    """Extra check: learn from the past (base years <= 2016), test on later years (>= 2019)."""
    train = table[table["fiscal_year"] <= TIME_SPLIT_LAST_TRAIN_YEAR]
    test = table[table["fiscal_year"] >= TIME_SPLIT_FIRST_TEST_YEAR]
    if train["ticker"].nunique() < CROSS_VALIDATION_FOLDS or len(test) == 0:
        return {"skipped": "not enough rows for a time split"}
    results, _, settings, _ = evaluate_split(train, test, progress, 0.55, 0.8)
    return {
        "description": (f"train on base years <= {TIME_SPLIT_LAST_TRAIN_YEAR}, "
                        f"test on base years >= {TIME_SPLIT_FIRST_TEST_YEAR}"),
        "train": describe_rows(train),
        "test": describe_rows(test),
        "settings": settings,
        "results": results,
    }


def train_and_save(progress=None, with_variant_comparison=False):
    """Train, evaluate and save the growth model. Returns the report (a dict).

    progress: optional function progress(message, fraction between 0 and 1),
    e.g. for a progress bar in Streamlit.
    with_variant_comparison: also compare the feature variants (FEATURE_VARIANTS,
    takes about 5 extra minutes); the result is added to the report.
    """
    progress = progress or no_progress
    started = time.time()

    progress("Building the training table", 0.0)
    table = gf.load_training_table()
    if table["ticker"].nunique() < 10:
        raise ValueError(f"Only {table['ticker'].nunique()} companies with enough history: too few to train.")

    # --- Main split: 80% / 20% of the companies -----------------------------
    splitter = GroupShuffleSplit(n_splits=1, test_size=TEST_SHARE, random_state=RANDOM_SEED)
    train_rows, test_rows = next(splitter.split(table, groups=table["ticker"]))

    variants = None
    if with_variant_comparison:
        variants = compare_variants(table, train_rows, test_rows, progress)

    # From here on: the chosen features (growth_features.MODEL_..._FEATURES and RATE_SOURCE).
    table = table_for_rate(table, gf.RATE_SOURCE)
    train, test = table.iloc[train_rows], table.iloc[test_rows]

    results, fitted, settings, predictions = evaluate_split(train, test, progress, 0.05, 0.45)
    best_key = best_model_key(results)

    # The quantile models use the tuned settings of the boosting model (absolute error).
    progress("Training and calibrating the forecast range (quantile models)", 0.45)
    quantile_settings = settings["boosting_absolute"]
    low_model, high_model = fit_quantile_models(train, quantile_settings)
    margin = calibrate_range_margin(train, quantile_settings)
    low, high = predict_range(low_model, high_model, test)
    coverage_raw = interval_coverage(test, low, high)
    low, high = predict_range(low_model, high_model, test, margin)
    coverage = interval_coverage(test, low, high)

    progress("Explaining the models", 0.5)
    coefficients = ridge_coefficients(fitted["ridge"])
    importance = feature_importance(fitted[best_key], test)

    # --- Extra checks: split by time, and by company AND time ---------------
    time_split = time_split_evaluation(table, progress)
    company_time_split = company_time_split_evaluation(table, train_rows, test_rows, progress)
    if variants is None and REPORT_FILE.exists():
        # Keep the variant comparison of an earlier run (it is only recomputed with --compare-variants).
        with open(REPORT_FILE, encoding="utf-8") as file:
            variants = json.load(file).get("feature_variants")

    # --- Final models on ALL data -------------------------------------------
    progress("Training the final models on all data", 0.85)
    final_model = make_model(best_key, settings[best_key]).fit(table, table["target"])
    final_low, final_high = fit_quantile_models(table, quantile_settings)
    final_margin = calibrate_range_margin(table, quantile_settings)

    numeric, categorical = model_features()
    trained_at = datetime.now().isoformat(timespec="seconds")
    report = {
        "final": True,
        "trained_at": trained_at,
        "duration_seconds": None,
        "target": (f"average yearly revenue growth over the next {gf.TARGET_YEARS} years, "
                   f"winsorized to [{gf.TARGET_MIN}, {gf.TARGET_MAX}]"),
        "features": numeric + categorical,
        "rate_source": gf.RATE_SOURCE,
        "data": {"all": describe_rows(table), "train": describe_rows(train), "test": describe_rows(test)},
        "chosen_model": MODEL_NAMES[best_key],
        "settings": settings,
        "quantile_settings": quantile_settings,
        "results_company_split": results,
        "region_means_company_split": region_means(test, predictions[best_key]),
        "range_margin_pp": round(margin * 100, 2),
        "range_margin_final_pp": round(final_margin * 100, 2),
        "interval_coverage_company_split": coverage,
        "interval_coverage_without_calibration": coverage_raw,
        "ridge_top_coefficients": coefficients,
        "feature_importance": importance,
        "time_split": time_split,
        "company_time_split": company_time_split,
        "train_mae_pp_company_split": train_errors(fitted, train),
        "feature_variants": variants,
        "sklearn_version": sklearn.__version__,
    }

    bundle = {
        "model": final_model,
        "quantile_low": final_low,
        "quantile_high": final_high,
        "range_margin": final_margin,
        "model_name": MODEL_NAMES[best_key],
        "feature_columns": numeric + categorical,
        "numeric_features": numeric,
        "categorical_features": categorical,
        "rate_source": gf.RATE_SOURCE,
        "target_min": gf.TARGET_MIN,
        "target_max": gf.TARGET_MAX,
        "sector_growth": sector_growth_table(table),
        "trained_at": trained_at,
        "training_rows": len(table),
        "training_companies": int(table["ticker"].nunique()),
        "metrics": {
            "test_mae_pp": results[MODEL_NAMES[best_key]]["overall"]["mae_pp"],
            "interval_coverage": coverage["overall"]["coverage"],
            "results_company_split": results,
        },
        "sklearn_version": sklearn.__version__,
    }

    progress("Saving", 0.95)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, MODEL_FILE, compress=3)
    report["duration_seconds"] = round(time.time() - started, 1)
    with open(REPORT_FILE, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)
    progress(f"Done: {MODEL_NAMES[best_key]}, test MAE "
             f"{bundle['metrics']['test_mae_pp']:.2f} pp", 1.0)
    return report


# ---------------------------------------------------------------------------
# Printing the results
# ---------------------------------------------------------------------------

def results_table_markdown(results, columns=("overall", "US", "Europe", "Switzerland", "SEC", "Yahoo")):
    """Results dict -> Markdown table: MAE (pp) per method and segment, median AE overall."""
    present = [c for c in columns if any(c in r for r in results.values())]
    lines = ["| Method | " + " | ".join(f"MAE {c}" for c in present) + " | Median AE overall |",
             "|---|" + "---:|" * (len(present) + 1)]
    for name, summary in sorted(results.items(), key=lambda item: item[1]["overall"]["mae_pp"]):
        cells = [f"{summary[c]['mae_pp']:.2f}" if c in summary else "-" for c in present]
        lines.append(f"| {name} | " + " | ".join(cells) + f" | {summary['overall']['median_ae_pp']:.2f} |")
    return "\n".join(lines)


def variants_table_markdown(variants):
    """Feature variants -> Markdown table: MAE (pp) per split and model, bias per region."""
    lines = ["| Variant | Model | MAE company split | MAE time split | MAE company + time | "
             "Bias Europe | Bias Switzerland | Bias US |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for name, variant in variants.items():
        for model, summary in variant["company_split"].items():
            bias = variant["region_means_company_split"][model]
            cells = [f"{bias[r]['bias_pp']:+.2f}" if r in bias else "-" for r in ["Europe", "Switzerland", "US"]]
            lines.append(f"| ({name}) {variant['description']} | {model} | {summary['overall']['mae_pp']:.2f} | "
                         f"{variant['time_split'][model]['overall']['mae_pp']:.2f} | "
                         f"{variant.get('company_time_split', {}).get(model, {}).get('overall', {}).get('mae_pp', float('nan')):.2f} | "
                         + " | ".join(cells) + " |")
    return "\n".join(lines)


def print_report(report):
    """Print the most important numbers of the report."""
    data = report["data"]
    print("\nData (rows / companies):")
    for split in ["all", "train", "test"]:
        parts = [f"{k} {v['rows']}/{v['companies']}" for k, v in data[split].items() if isinstance(v, dict)]
        print(f"  {split:6s} " + ", ".join(parts))
    print("\nCompany split (80/20 by company), test errors in percentage points:")
    print(results_table_markdown(report["results_company_split"]))
    print(f"\nForecast range 10%-90% on the test set (should cover ~80%), calibrated with a "
          f"margin of {report['range_margin_pp']:+.2f} pp on both sides (without calibration: "
          f"{report['interval_coverage_without_calibration']['overall']['coverage']:.1%}):")
    for name, values in report["interval_coverage_company_split"].items():
        print(f"  {name:12s} coverage {values['coverage']:.1%}, average width "
              f"{values['average_width_pp']:.1f} pp ({values['rows']} rows)")
    print(f"Train MAE (pp) on the training rows: {report.get('train_mae_pp_company_split')}")
    if "results" in report["time_split"]:
        print(f"\nTime split ({report['time_split']['description']}):")
        print(results_table_markdown(report["time_split"]["results"]))
    both = report.get("company_time_split", {})
    if "results" in both:
        print(f"\nCompany + time split ({both['description']}; train rows {both['train']['overall']['rows']}, "
              f"test rows {both['test']['overall']['rows']}):")
        print(results_table_markdown(both["results"]))
        print(f"Train MAE (pp): {both['train_mae_pp']}")
    print("\nRidge: largest coefficients (pp per standard deviation / category):")
    for item in report["ridge_top_coefficients"]:
        print(f"  {item['feature']:40s} {item['coefficient_pp']:+.2f}")
    print(f"\nFeature importance of the chosen model ({report['chosen_model']}), MAE increase in pp:")
    for item in report["feature_importance"]:
        print(f"  {item['feature']:20s} {item['mae_increase_pp']:+.2f}")
    print("\nMean real vs. forecast growth per region (test set, chosen model):")
    for region, values in report["region_means_company_split"].items():
        print(f"  {region:12s} real {values['mean_actual_pct']:6.2f}%, forecast "
              f"{values['mean_predicted_pct']:6.2f}%, bias {values['bias_pp']:+.2f} pp ({values['rows']} rows)")
    if report.get("feature_variants"):
        print("\nFeature variants:\n" + variants_table_markdown(report["feature_variants"]))
    print(f"\nChosen model: {report['chosen_model']} with features {report['features']} "
          f"(rate: {report['rate_source']}). Saved to {MODEL_FILE}")
    print(f"Duration: {report['duration_seconds']} s")


if __name__ == "__main__":
    final_report = train_and_save(with_variant_comparison="--compare-variants" in sys.argv)
    print_report(final_report)
    sys.exit(0)
