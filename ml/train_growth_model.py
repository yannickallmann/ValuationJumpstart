# AI notice: Created with the assistance of Claude Code (Anthropic).
# Reviewed and adapted by the project team.
"""
train_growth_model.py - trains, evaluates and saves the revenue growth model.

The model forecasts the average yearly revenue growth of a company over the
next 3 years (see growth_features.py for the exact definition and the features).

How to read this file: the first half defines the building blocks (the two
models, the tuning, the baselines, the error measure). The second half is ONE
function, train_and_save(), that runs top to bottom like a notebook:

    1. build the training table (one row per company and base year)
    2. split the COMPANIES 80% / 20% into a training set and a test set. The
       model only learns from the training set; the test set shows how good
       the forecasts are for companies the model has never seen.
    3. compare on the test set:
       - three BASELINES (rules of thumb, no ML), e.g. "last year's growth
         simply continues". ML is only worth it if it beats them.
       - Ridge regression (a linear formula, easy to explain)
       - Gradient boosting (many small decision trees, can learn non-linear patterns)
    4. the forecast RANGE: two more boosting models for the 10% and the 90%
       quantile. The real growth should be inside this range in 80% of the cases.
    5. explain the models (largest coefficients, feature importance)
    6. extra checks, split by TIME: learn from the past, test on later years;
       and the strictest check: past years of the training companies,
       later years of the test companies (split by company AND time)
    7. train the final models on ALL data and save them

Error measure: MAE = mean absolute error = the average distance between the
forecast and the real growth, in percentage points (pp). Example: forecast 5%,
real 8% -> error 3 pp. Lower is better.

Run it from the project folder (takes about 2 minutes):

    python -m ml.train_growth_model

The app calls train_and_save() from its "Retrain model" button.
"""

import json
import time
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, GroupKFold, GroupShuffleSplit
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

# Tuning: the settings we try for each model ("model__" = a setting of the
# step called "model" in the pipeline). The best combination is found with
# cross-validation on the training set, see tune().
RIDGE_GRID = {"model__alpha": [0.1, 1.0, 10.0, 100.0]}
BOOSTING_GRID = {
    "model__learning_rate": [0.05, 0.1],
    "model__max_leaf_nodes": [15, 31],
    "model__min_samples_leaf": [20, 80],
}
CROSS_VALIDATION_FOLDS = 3

RIDGE = "Ridge regression"
BOOSTING = "Gradient boosting"
REGIONS = ["US", "Europe", "Switzerland"]


# ---------------------------------------------------------------------------
# The two models
# ---------------------------------------------------------------------------

def make_ridge():
    """Ridge regression = linear regression with a penalty (alpha) for large coefficients.

    The forecast is a weighted sum of the features. A linear model needs some
    preparation of the data first:
    - SimpleImputer fills missing numbers with the median and adds a 0/1
      column "was missing" (add_indicator),
    - StandardScaler rescales every number to mean 0 and standard deviation 1,
      so the coefficients can be compared with each other,
    - OneHotEncoder turns the sector into 0/1 columns (sector_Technology = 1
      or 0, ...). A sector the model has never seen becomes all 0.
    """
    numbers = Pipeline([
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ("scale", StandardScaler()),
    ])
    prepare = ColumnTransformer([
        ("numeric", numbers, gf.NUMERIC_FEATURES),
        ("category", OneHotEncoder(handle_unknown="ignore"), gf.MODEL_CATEGORICAL_FEATURES),
    ])
    return Pipeline([("prepare", prepare), ("model", Ridge())])


def make_boosting():
    """Gradient boosting = many small decision trees, each one corrects the errors of the ones before.

    It needs almost no preparation: it handles missing values itself, and the
    sector only has to be turned into a number 0, 1, 2, ... (OrdinalEncoder).
    loss="absolute_error" means the model minimises the MAE directly; this is
    less sensitive to outliers than the classic squared error (we tried both,
    absolute error was better: see docs/ml_growth_model.md).
    """
    prepare = ColumnTransformer(
        [
            ("category", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan),
             gf.MODEL_CATEGORICAL_FEATURES),
            ("numeric", "passthrough", gf.NUMERIC_FEATURES),
        ],
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")
    model = HistGradientBoostingRegressor(
        loss="absolute_error",
        max_iter=200,
        categorical_features=gf.MODEL_CATEGORICAL_FEATURES,
        early_stopping=False,
        random_state=RANDOM_SEED,
    )
    return Pipeline([("prepare", prepare), ("model", model)])


def tune(model, grid, train):
    """Try every combination of settings in grid and return the model with the best one, fitted on train.

    Cross-validation: the training set is cut into 3 parts (by company, so no
    company is in two parts). The model learns on 2 parts and is tested on the
    third, 3 times. The settings with the smallest average MAE win. This lets
    us compare settings without ever touching the test set.
    """
    search = GridSearchCV(model, grid, scoring="neg_mean_absolute_error",
                          cv=GroupKFold(n_splits=CROSS_VALIDATION_FOLDS))
    search.fit(train, train["target"], groups=train["ticker"])
    return search.best_estimator_


def quantile_model(boosting, quantile):
    """A copy of the tuned boosting model that forecasts a quantile instead of the middle.

    quantile=0.1: the real growth is below this forecast in only 10% of the cases.
    """
    return clone(boosting).set_params(model__loss="quantile", model__quantile=quantile)


def calibrate_range_margin(boosting, train):
    """How much the 10%-90% range must be widened to really contain 80% of the cases.

    Quantile models are often over-confident for companies they have never
    seen: their range is too narrow. So we test them in a cross-validation on
    the training set and measure for every row how far the real growth lies
    OUTSIDE the range (negative = inside). The 80% quantile of these distances
    is the margin we add on both sides: with it, 80% of the rows are inside.
    (This method is called "conformalized quantile regression".)
    """
    distances = []
    folds = GroupKFold(n_splits=CROSS_VALIDATION_FOLDS)
    for fit_rows, check_rows in folds.split(train, groups=train["ticker"]):
        fit, check = train.iloc[fit_rows], train.iloc[check_rows]
        low = quantile_model(boosting, QUANTILE_LOW).fit(fit, fit["target"]).predict(check)
        high = quantile_model(boosting, QUANTILE_HIGH).fit(fit, fit["target"]).predict(check)
        low, high = np.minimum(low, high), np.maximum(low, high)     # the two models can "cross"
        distances.append(np.maximum(low - check["target"], check["target"] - high))
    return float(np.quantile(np.concatenate(distances), QUANTILE_HIGH - QUANTILE_LOW))


# ---------------------------------------------------------------------------
# Baselines and error measure
# ---------------------------------------------------------------------------

def baseline_predictions(train, test):
    """Forecasts of three simple rules for the rows of test (no ML).

    Where a company has no past growth, the sector median is used instead.
    """
    # The typical (median) growth of each sector in the training set; for a
    # sector that is not in the training set, the median of all rows.
    medians = train.groupby("sector")["target"].median()
    sector_median = test["sector"].map(medians).fillna(train["target"].median())
    predictions = {
        "Baseline: last year's growth continues": test["growth_1y"].fillna(sector_median),
        "Baseline: past 3y CAGR continues": test["cagr_3y_past"].fillna(sector_median),
        "Baseline: sector median": sector_median,
    }
    # Keep the forecasts inside the range of the target, like the models.
    for name in predictions:
        predictions[name] = predictions[name].clip(gf.TARGET_MIN, gf.TARGET_MAX).to_numpy()
    return predictions


def mae_by_region(data, predictions):
    """MAE in percentage points: overall and per region. Example: {"overall": 8.58, "US": 8.62, ...}."""
    errors = np.abs(predictions - data["target"].to_numpy()) * 100
    result = {"overall": round(float(errors.mean()), 2)}
    for region in REGIONS:
        in_region = (data["region"] == region).to_numpy()
        if in_region.any():
            result[region] = round(float(errors[in_region].mean()), 2)
    return result


def compare_models(train, test):
    """Tune and fit both ML models on train, then measure them and the baselines on test.

    Returns (results, models): results = {method name: MAE overall and per region},
    models = {RIDGE: fitted model, BOOSTING: fitted model}.
    """
    models = {
        RIDGE: tune(make_ridge(), RIDGE_GRID, train),
        BOOSTING: tune(make_boosting(), BOOSTING_GRID, train),
    }
    predictions = baseline_predictions(train, test)
    for name, model in models.items():
        predictions[name] = model.predict(test)
    results = {}
    for name, values in predictions.items():
        results[name] = mae_by_region(test, values)
    return results, models


def count_rows(data):
    """Number of rows and companies, overall and per region."""
    result = {"overall": {"rows": len(data), "companies": int(data["ticker"].nunique())}}
    for region in REGIONS:
        part = data[data["region"] == region]
        result[region] = {"rows": len(part), "companies": int(part["ticker"].nunique())}
    return result


# ---------------------------------------------------------------------------
# The training run, top to bottom
# ---------------------------------------------------------------------------

def print_progress(message, fraction):
    """The default progress function: print the message with the % done."""
    print(f"[{fraction:4.0%}] {message}", flush=True)


def train_and_save(progress=None):
    """Train, evaluate and save the growth model. Returns the report (a dict).

    progress: optional function progress(message, fraction between 0 and 1),
    e.g. for a progress bar in Streamlit. Default: print the message.
    """
    if progress is None:
        progress = print_progress
    started = time.time()

    # --- 1. The training table ---------------------------------------------
    progress("Building the training table", 0.0)
    table = gf.load_training_table()

    # --- 2. Split the companies 80% / 20% ----------------------------------
    # We split by COMPANY (group = ticker), not by row: all years of a company
    # go to the same side. Otherwise the model could "recognise" a test
    # company from its other years and look better than it really is.
    splitter = GroupShuffleSplit(n_splits=1, test_size=TEST_SHARE, random_state=RANDOM_SEED)
    train_rows, test_rows = next(splitter.split(table, groups=table["ticker"]))
    train, test = table.iloc[train_rows], table.iloc[test_rows]

    # --- 3. Baselines vs. Ridge vs. Gradient boosting ----------------------
    progress("Tuning and training Ridge and Gradient boosting", 0.05)
    results, models = compare_models(train, test)
    # The model with the smaller test error becomes the model of the app.
    if results[RIDGE]["overall"] <= results[BOOSTING]["overall"]:
        best_name = RIDGE
    else:
        best_name = BOOSTING

    # MAE on the training rows themselves. If it is much smaller than the test
    # MAE, the model has memorised the training data ("overfitting").
    train_mae = {}
    for name, model in models.items():
        train_mae[name] = mae_by_region(train, model.predict(train))["overall"]

    # --- 4. The forecast range (10% and 90% quantile) ----------------------
    progress("Training and calibrating the forecast range", 0.45)
    low = quantile_model(models[BOOSTING], QUANTILE_LOW).fit(train, train["target"]).predict(test)
    high = quantile_model(models[BOOSTING], QUANTILE_HIGH).fit(train, train["target"]).predict(test)
    low, high = np.minimum(low, high), np.maximum(low, high)
    margin = calibrate_range_margin(models[BOOSTING], train)

    # Coverage = share of test rows whose real growth is inside the range (goal: 80%).
    actual = test["target"].to_numpy()
    coverage_without_margin = float(((actual >= low) & (actual <= high)).mean())
    coverage = float(((actual >= low - margin) & (actual <= high + margin)).mean())
    average_width = float((high - low).mean() + 2 * margin)

    # --- 5. Explain the models ---------------------------------------------
    progress("Explaining the models", 0.55)
    # Ridge: the 12 largest coefficients, in pp of growth per 1 standard
    # deviation of a number (or per sector).
    ridge = models[RIDGE]
    names = []
    for name in ridge.named_steps["prepare"].get_feature_names_out():
        names.append(name.split("__", 1)[-1])           # "numeric__growth_1y" -> "growth_1y"
    coefficients = pd.Series(ridge.named_steps["model"].coef_ * 100, index=names)
    coefficients = coefficients.sort_values(key=abs, ascending=False, kind="stable").head(12)
    coefficients = coefficients.round(2).to_dict()

    # Permutation importance: how much worse (MAE in pp) the best model gets on
    # the test set if ONE feature is shuffled randomly. Big number = important.
    shuffled = permutation_importance(models[best_name], test[gf.MODEL_FEATURES], test["target"],
                                      scoring="neg_mean_absolute_error", n_repeats=5, random_state=RANDOM_SEED)
    importance = pd.Series(shuffled.importances_mean * 100, index=gf.MODEL_FEATURES)
    importance = importance.sort_values(ascending=False, kind="stable").round(2).to_dict()

    # --- 6. Extra check: split by time -------------------------------------
    # The company split lets the model see OTHER companies in the same years
    # (the same boom or crisis). Here it must forecast years it has never seen.
    progress("Time split: learn from the past, test on later years", 0.6)
    past = table[table["fiscal_year"] <= TIME_SPLIT_LAST_TRAIN_YEAR]
    later = table[table["fiscal_year"] >= TIME_SPLIT_FIRST_TEST_YEAR]
    time_results, _ = compare_models(past, later)

    # The strictest check: learn from the past of the TRAINING companies, test
    # on the later years of the TEST companies (new years AND new companies).
    # The Growth tab shows its result (ui/tab_growth.growth_test_text).
    progress("Strictest check: new years of new companies", 0.7)
    strict_past = train[train["fiscal_year"] <= TIME_SPLIT_LAST_TRAIN_YEAR]
    strict_later = test[test["fiscal_year"] >= TIME_SPLIT_FIRST_TEST_YEAR]
    strict_results, _ = compare_models(strict_past, strict_later)

    # --- 7. Final models on ALL data, and save -----------------------------
    # The test set has done its job (measuring), so the models the app uses
    # can learn from every row we have. They keep the tuned settings.
    progress("Training the final models on all data", 0.85)
    bundle = {
        "model": clone(models[best_name]).fit(table, table["target"]),
        "quantile_low": quantile_model(models[BOOSTING], QUANTILE_LOW).fit(table, table["target"]),
        "quantile_high": quantile_model(models[BOOSTING], QUANTILE_HIGH).fit(table, table["target"]),
        "range_margin": calibrate_range_margin(models[BOOSTING], table),
        "model_name": best_name,
        "target_min": gf.TARGET_MIN,
        "target_max": gf.TARGET_MAX,
        # Median, 10% and 90% quantile of the real growth per sector: the
        # fallback of predict_growth when a company has too little history.
        "sector_growth": table.groupby("sector")["target"].quantile([QUANTILE_LOW, 0.5, QUANTILE_HIGH]).unstack(),
        "overall_growth": table["target"].quantile([QUANTILE_LOW, 0.5, QUANTILE_HIGH]),
        "test_mae_pp": results[best_name]["overall"],
        "trained_at": datetime.now().isoformat(timespec="seconds"),
    }
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, MODEL_FILE, compress=3)

    report = {
        "trained_at": bundle["trained_at"],
        "duration_seconds": round(time.time() - started, 1),
        "sklearn_version": sklearn.__version__,
        "features": gf.MODEL_FEATURES,
        "data": {"all": count_rows(table), "train": count_rows(train), "test": count_rows(test)},
        "chosen_model": best_name,
        "settings": {RIDGE: models[RIDGE].named_steps["model"].get_params(),
                     BOOSTING: models[BOOSTING].named_steps["model"].get_params()},
        "results_company_split": results,
        "train_mae_pp": train_mae,
        "range": {
            "margin_pp": round(margin * 100, 2),
            "final_margin_pp": round(bundle["range_margin"] * 100, 2),
            "coverage": round(coverage, 3),
            "coverage_without_margin": round(coverage_without_margin, 3),
            "average_width_pp": round(average_width * 100, 1),
        },
        "ridge_top_coefficients_pp": coefficients,
        "feature_importance_pp": importance,
        "time_split": {
            "train": count_rows(past),
            "test": count_rows(later),
            "results": time_results,
        },
        "strict_split": {
            "train": count_rows(strict_past),
            "test": count_rows(strict_later),
            "results": strict_results,
        },
    }
    with open(REPORT_FILE, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)
    progress(f"Done: {best_name}, test MAE {bundle['test_mae_pp']:.2f} pp", 1.0)
    return report


# ---------------------------------------------------------------------------
# Printing the results
# ---------------------------------------------------------------------------

def print_results(results):
    """One line per method, best first: MAE overall and per region."""
    table = pd.DataFrame(results).T.sort_values("overall")      # one row per method, one column per region
    for name, mae in table.iterrows():
        regions = ", ".join(f"{region} {mae[region]:.2f}" for region in REGIONS if region in mae)
        print(f"  {name:40s} {mae['overall']:6.2f}   ({regions})")


def print_report(report):
    """Print the most important numbers of the report."""
    print("\nData:")
    for part, counts in report["data"].items():
        print(f"  {part:6s} {counts['overall']['rows']} rows of {counts['overall']['companies']} companies")

    print("\nCompany split (80/20 by company): test MAE in percentage points")
    print_results(report["results_company_split"])
    print(f"  MAE on the training rows: {report['train_mae_pp']}")

    time_split = report["time_split"]
    print(f"\nTime split (train on base years <= {TIME_SPLIT_LAST_TRAIN_YEAR}: "
          f"{time_split['train']['overall']['rows']} rows, test on >= {TIME_SPLIT_FIRST_TEST_YEAR}: "
          f"{time_split['test']['overall']['rows']} rows): test MAE in percentage points")
    print_results(time_split["results"])
    strict_split = report["strict_split"]
    print(f"\nStrictest check (past of the training companies -> later years of the test companies: "
          f"{strict_split['test']['overall']['rows']} rows): test MAE in percentage points")
    print_results(strict_split["results"])

    forecast_range = report["range"]
    print(f"\nForecast range 10%-90%: contains {forecast_range['coverage']:.1%} of the test rows "
          f"(goal 80%; without the margin of {forecast_range['margin_pp']:.2f} pp: "
          f"{forecast_range['coverage_without_margin']:.1%}), average width {forecast_range['average_width_pp']:.1f} pp")

    print("\nRidge: largest coefficients (pp of growth per standard deviation / per sector):")
    for name, value in report["ridge_top_coefficients_pp"].items():
        print(f"  {name:40s} {value:+.2f}")

    print(f"\nFeature importance of {report['chosen_model']} (MAE increase in pp if the feature is shuffled):")
    for name, value in report["feature_importance_pp"].items():
        print(f"  {name:40s} {value:+.2f}")

    print(f"\nChosen model: {report['chosen_model']}. Saved to {MODEL_FILE} ({report['duration_seconds']} s)")


if __name__ == "__main__":
    print_report(train_and_save())
