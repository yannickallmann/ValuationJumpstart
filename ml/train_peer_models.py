"""
train_peer_models.py - trains and evaluates the two "peer median + ML adjustment" models.

THE IDEA
    A classic comps valuation takes the median EV/EBITDA multiple (or the
    median unlevered beta) of the peers. But a company that grows faster or is
    more profitable than its peers usually deserves a HIGHER multiple. The ML
    model learns from ~2,000 listed companies how far a company's value sits
    above or below its peer median, depending on how the company differs from
    its peers (features: see relative_features.py):

        adjusted multiple = peer median x ML adjustment
        adjusted beta     = peer median + ML adjustment

    Because the model is a linear formula (Ridge regression), the adjustment can
    be split into one part per feature and shown as a waterfall, e.g.
        industry median 12.0x -> +2.1x higher growth -> -0.8x lower margin -> 13.3x

THE TWO MODELS
    multiple  rows = companies with usable_for_multiples (no banks/insurers,
              EBITDA > 0, plausible multiple).
              target = log(EV/EBITDA) - log(peer median EV/EBITDA)
              We use logarithms ("log") because multiples are ratios: a company
              at 15x vs a median of 10x is +50%, and log(15) - log(10) = 0.405 =
              log(1.5). The model then predicts a PERCENTAGE adjustment.
    beta      rows = companies with an unlevered beta from >= 36 months of
              prices (no banks/insurers).
              target = beta_unlevered - peer median beta_unlevered (a simple difference)

    The peer median of each company is a LEAVE-ONE-OUT median: the company
    itself is not one of its peers (see peer_groups.py).

HOW WE TEST IT (cross-validation)
    5-fold cross-validation: the companies are shuffled and cut into 5 parts
    ("folds"). The model learns on 4 parts and predicts the 5th part, which it
    has never seen; this is repeated 5 times, so every company gets exactly one
    "out-of-sample" prediction. We then ask: is the adjusted value closer to the
    ACTUAL value of the company than the plain peer median?
    Errors: MAE = mean absolute error (average distance to the actual value,
    in turns of EBITDA "x" for the multiple and in beta units for beta),
    median absolute error, and the % of companies where a method is closer to
    the actual value than the peer median.
    Baselines (simple rules without ML): the peer median, the sector median
    (leave-one-out) and the median of all companies.

THE MODELS WE COMPARE
    Ridge regression (used in the app): a linear formula with a penalty that
    keeps the weights small (less overfitting). Its additive structure gives
    the waterfall.
    Gradient boosting (comparison only): many small decision trees. Can learn
    non-linear patterns, but cannot be shown as a simple waterfall.

RANGE (for the football field bar)
    The range is adjusted value x exp(25% and 75% quantile of the cross-validated
    log errors) for the multiple, and adjusted beta + the 25% / 75% quantile of
    the errors for beta. So in about half of the test cases the actual value
    was inside the range. Simple and honest.

Run from the project folder:

    python -m ml.train_peer_models

The app calls train_and_save() (through ml.train_all) from its "Retrain model" button.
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
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

import config
from ml import peer_groups as pg
from ml import relative_features as rf

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

MODELS_DIR = config.PROJECT_ROOT / "models"
MULTIPLE_MODEL_FILE = MODELS_DIR / "multiple_model.joblib"
BETA_MODEL_FILE = MODELS_DIR / "beta_model.joblib"
REPORT_FILE = MODELS_DIR / "peer_models_report.json"

KINDS = ["multiple", "beta"]
KIND_NAMES = {"multiple": "EV/EBITDA multiple", "beta": "unlevered beta"}
UNIT = {"multiple": "x", "beta": ""}

# Fixed random seed, so the folds (and the results) are the same every run.
RANDOM_SEED = 42
FOLDS = 5

# Ridge tries these penalty strengths (alpha) and keeps the best one
# (RidgeCV picks it with an internal leave-one-out test on the training rows).
RIDGE_ALPHAS = [0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0]

# Settings of the comparison model (gradient boosting), no tuning.
BOOSTING_SETTINGS = {"learning_rate": 0.05, "max_iter": 300, "max_leaf_nodes": 15,
                     "min_samples_leaf": 30, "l2_regularization": 1.0}

# The training target is "winsorized" to this range (multiple: log difference,
# exp(1.5) = 4.5 times the peer median; beta: +/- 1.0). A few extreme companies
# (EBITDA almost zero, data errors) would otherwise pull the whole formula.
# The evaluation uses the real, unclipped values.
TARGET_LIMITS = {"multiple": (-1.5, 1.5), "beta": (-1.0, 1.0)}

# Range of the football field bar: these quantiles of the cross-validated errors.
RANGE_QUANTILES = (0.25, 0.75)

REGIONS = ["US", "Europe", "Switzerland"]

# Names of the methods in the results tables.
RIDGE = "ML: peer median + Ridge adjustment (app)"
BOOSTING = "ML: peer median + gradient boosting (comparison)"
PEER = "Baseline: peer median (leave-one-out)"
SECTOR = "Baseline: sector median (leave-one-out)"
OVERALL = "Baseline: median of all companies"

# One "natural" step per metric for the coefficients in plain words: 5
# percentage points for ratios, 10 times the revenue for size, 1 turn of EBITDA for debt.
WORDS_STEP = {"pp": 0.05, "size": 1.0, "x": 1.0}


def model_file(kind):
    """Path of the saved model of a kind ("multiple" or "beta")."""
    return MULTIPLE_MODEL_FILE if kind == "multiple" else BETA_MODEL_FILE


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


# ---------------------------------------------------------------------------
# The models
# ---------------------------------------------------------------------------

def make_ridge(kind):
    """Ridge regression with the preparation steps (the app model).

    - SimpleImputer fills a missing number with the median of the training rows
      and adds a 0/1 column "was missing" (add_indicator), because a linear
      formula cannot work with missing values,
    - StandardScaler rescales every number to mean 0 and standard deviation 1,
      so that one penalty fits all features,
    - OneHotEncoder turns sector and region into 0/1 columns
      (sector_Technology = 1 or 0, ...). Unknown categories become all 0.
    """
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)),
        ("scale", StandardScaler()),
    ])
    prepare = ColumnTransformer([
        ("numeric", numeric, rf.numeric_features(kind)),
        ("category", OneHotEncoder(handle_unknown="ignore", sparse_output=False), rf.CATEGORICAL_FEATURES),
    ])
    return Pipeline([("prepare", prepare), ("model", RidgeCV(alphas=RIDGE_ALPHAS))])


def make_boosting(kind):
    """Gradient boosting (comparison model). It handles missing values itself;
    sector and region are turned into category numbers by the OrdinalEncoder."""
    prepare = ColumnTransformer(
        [
            ("category", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan),
             rf.CATEGORICAL_FEATURES),
            ("numeric", "passthrough", rf.numeric_features(kind)),
        ],
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")
    model = HistGradientBoostingRegressor(categorical_features=rf.CATEGORICAL_FEATURES,
                                          early_stopping=False, random_state=RANDOM_SEED,
                                          **BOOSTING_SETTINGS)
    return Pipeline([("prepare", prepare), ("model", model)])


def clipped_target(kind, target):
    """The target winsorized to TARGET_LIMITS (for training only)."""
    low, high = TARGET_LIMITS[kind]
    return np.clip(target, low, high)


# ---------------------------------------------------------------------------
# Splitting a Ridge prediction into one part per feature (for the waterfall)
# ---------------------------------------------------------------------------

def ridge_contributions(pipeline, feature_table, kind):
    """Split the Ridge prediction of ONE company into parts that add up exactly.

    A Ridge prediction is: intercept + sum over all prepared columns of
    (weight x prepared value). We give every numeric feature the part of its
    columns (the value and its "was missing" column), MEASURED AGAINST a
    company that is exactly like its peers (all differences = 0). Everything
    else (intercept, sector, region, and the formula's value for a company
    that equals its peers) goes into one "typical gap" constant.

    Returns (constant, {feature name: contribution}); constant + sum of the
    contributions = pipeline.predict(feature_table) (in target units: log
    difference for the multiple, beta units for beta).
    """
    prepare = pipeline.named_steps["prepare"]
    weights = pipeline.named_steps["model"].coef_
    intercept = float(pipeline.named_steps["model"].intercept_)
    names = list(prepare.get_feature_names_out())

    reference = feature_table.copy()
    for column in rf.numeric_features(kind):
        reference[column] = 0.0                    # "exactly like the peers"
    parts_company = prepare.transform(feature_table)[0] * weights
    parts_reference = prepare.transform(reference)[0] * weights

    contributions = {}
    used = np.zeros(len(names), dtype=bool)
    for feature in rf.numeric_features(kind):
        columns = np.array([name in (f"numeric__{feature}", f"numeric__missingindicator_{feature}")
                            for name in names])
        used |= columns
        contributions[feature] = float(parts_company[columns].sum() - parts_reference[columns].sum())
    constant = intercept + float(parts_reference[used].sum()) + float(parts_company[~used].sum())
    return constant, contributions


def coefficients_in_words(pipeline, kind):
    """The Ridge weights in plain words, e.g.
    '+5 pp forecast revenue growth vs peers -> multiple +6.1%'."""
    prepare = pipeline.named_steps["prepare"]
    weights = pipeline.named_steps["model"].coef_
    names = list(prepare.get_feature_names_out())
    scaler = prepare.named_transformers_["numeric"].named_steps["scale"]
    numeric_names = [name.split("__", 1)[1] for name in names if name.startswith("numeric__")]

    lines = []
    for metric in rf.metrics_for(kind):
        feature = rf.feature_name(metric)
        position = numeric_names.index(feature)
        weight = weights[names.index(f"numeric__{feature}")]
        label, unit = rf.METRIC_INFO[metric]
        step = WORDS_STEP[unit]
        effect = weight / scaler.scale_[position] * step       # effect of one "natural step"
        step_text = {"pp": f"+{step * 100:.0f} pp {label}",
                     "size": f"10 times the revenue ({label})",
                     "x": f"+{step:.0f}x {label}"}[unit]
        if kind == "multiple":
            effect_text = f"multiple {np.exp(effect) - 1:+.1%}"
        else:
            effect_text = f"unlevered beta {effect:+.3f}"
        lines.append({"feature": feature, "effect_per_step": float(effect),
                      "text": f"{step_text} vs peers -> {effect_text}"})

    # Categories: shown relative to the average category (so the numbers are comparable).
    for prefix in ["sector", "region"]:
        columns = [(name.split(f"category__{prefix}_", 1)[1], weights[i])
                   for i, name in enumerate(names) if name.startswith(f"category__{prefix}_")]
        if not columns:
            continue
        average = np.mean([w for _, w in columns])
        for category, weight in sorted(columns, key=lambda pair: -pair[1]):
            effect = weight - average
            effect_text = (f"multiple {np.exp(effect) - 1:+.1%}" if kind == "multiple"
                           else f"unlevered beta {effect:+.3f}")
            lines.append({"feature": f"{prefix}={category}", "effect_per_step": float(effect),
                          "text": f"{prefix} {category} (vs the average {prefix}) -> {effect_text}"})
    return lines


# ---------------------------------------------------------------------------
# Training table
# ---------------------------------------------------------------------------

def build_training_table(kind, context):
    """One row per usable company: actual value, LOO peer median, features, target.

    context: relative_features.build_context() (database + metrics of all companies).
    """
    companies, metrics = context["companies"], context["metrics"]
    universe = pg.peer_universe(companies, kind)
    value_column = pg.VALUE_COLUMN[kind]
    loo = pg.loo_peer_table(universe, kind)

    feature_rows = []
    for company, peers in zip(universe.to_dict("records"), loo["peer_tickers"]):
        medians = rf.peer_metric_medians(metrics, peers)
        feature_rows.append(rf.make_feature_row(metrics.loc[company["ticker"]].to_dict(), medians,
                                                company["sector"], company["region"], kind))
    table = pd.concat([
        universe[["ticker", "name", "region", "sector", "industry"]].reset_index(drop=True),
        pd.DataFrame({"actual": universe[value_column].astype(float).to_numpy()}),
        loo[["peer_median", "peer_level", "peer_count", "sector_median"]].reset_index(drop=True),
        rf.features_to_table(feature_rows, kind).drop(columns=rf.CATEGORICAL_FEATURES),
    ], axis=1)
    table["target"] = target_from_values(kind, table["actual"], table["peer_median"])
    # The features and the model need valid peer medians (multiples > 0).
    keep = np.isfinite(table["target"])
    return table[keep].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Cross-validation and error measures
# ---------------------------------------------------------------------------

def cross_validate(table, kind, progress, start, end):
    """Out-of-sample predictions (as values: multiple or beta) of every method for every row.

    Returns ({method: predicted values}, ridge target predictions, chosen alphas).
    """
    features = table[rf.feature_columns(kind)]
    # Gradient boosting cannot work with a column that is completely empty
    # (e.g. no growth model yet): such a column is set to 0 for it.
    boosting_features = features.copy()
    for column in rf.numeric_features(kind):
        if boosting_features[column].isna().all():
            boosting_features[column] = 0.0
    target = clipped_target(kind, table["target"].to_numpy())
    predictions = {RIDGE: np.full(len(table), np.nan), BOOSTING: np.full(len(table), np.nan),
                   OVERALL: np.full(len(table), np.nan)}
    ridge_target = np.full(len(table), np.nan)
    alphas = []

    folds = KFold(n_splits=FOLDS, shuffle=True, random_state=RANDOM_SEED)
    for number, (fit_rows, test_rows) in enumerate(folds.split(table)):
        progress(f"{KIND_NAMES[kind]}: cross-validation fold {number + 1} of {FOLDS}",
                 start + (end - start) * number / FOLDS)
        ridge = make_ridge(kind).fit(features.iloc[fit_rows], target[fit_rows])
        boosting = make_boosting(kind).fit(boosting_features.iloc[fit_rows], target[fit_rows])
        alphas.append(float(ridge.named_steps["model"].alpha_))
        ridge_target[test_rows] = ridge.predict(features.iloc[test_rows])
        peer_median = table["peer_median"].to_numpy()[test_rows]
        predictions[RIDGE][test_rows] = value_from_target(kind, peer_median, ridge_target[test_rows])
        predictions[BOOSTING][test_rows] = value_from_target(
            kind, peer_median, boosting.predict(boosting_features.iloc[test_rows]))
        predictions[OVERALL][test_rows] = np.median(table["actual"].to_numpy()[fit_rows])

    predictions[PEER] = table["peer_median"].to_numpy()
    sector = table["sector_median"].to_numpy()
    predictions[SECTOR] = np.where(np.isnan(sector), predictions[OVERALL], sector)
    return predictions, ridge_target, alphas


def segments(table):
    """The groups we report errors for: all rows and each region."""
    groups = {"overall": np.ones(len(table), dtype=bool)}
    for region in REGIONS:
        groups[region] = (table["region"] == region).to_numpy()
    return groups


def error_summary(table, kind, predicted, peer_prediction):
    """MAE, median absolute error and '% closer than the peer median', per segment."""
    actual = table["actual"].to_numpy()
    errors = np.abs(predicted - actual)
    peer_errors = np.abs(peer_prediction - actual)
    digits = 2 if kind == "multiple" else 3
    summary = {}
    for name, mask in segments(table).items():
        if mask.sum() == 0:
            continue
        summary[name] = {
            "mae": round(float(errors[mask].mean()), digits),
            "median_ae": round(float(np.median(errors[mask])), digits),
            # Ties (the same error, e.g. the peer median itself) count as not closer.
            "closer_than_peer_median_pct": round(float((errors[mask] < peer_errors[mask]).mean() * 100), 1),
            "rows": int(mask.sum()),
        }
        if kind == "multiple":
            summary[name]["median_ape_pct"] = round(float(np.median(errors[mask] / actual[mask]) * 100), 1)
    return summary


def residual_quantiles(table, kind, ridge_target):
    """25% and 75% quantile of the cross-validated errors in target units.

    multiple: log(actual) - log(adjusted multiple)  -> range = adjusted x exp(q)
    beta:     actual - adjusted beta                -> range = adjusted + q
    """
    residuals = table["target"].to_numpy() - ridge_target
    low, high = np.quantile(residuals, RANGE_QUANTILES)
    result = {"q25": float(low), "q75": float(high)}
    for name, mask in segments(table).items():
        if mask.sum() >= 10:
            q = np.quantile(residuals[mask], RANGE_QUANTILES)
            result[f"q25_{name}"], result[f"q75_{name}"] = float(q[0]), float(q[1])
    return result


def describe_table(table, kind):
    """Row counts, peer levels and how often each feature is available."""
    numeric = rf.numeric_features(kind)
    return {
        "rows": int(len(table)),
        "rows_per_region": {region: int((table["region"] == region).sum()) for region in REGIONS},
        "peer_level_counts": {level: int(count) for level, count in table["peer_level"].value_counts().items()},
        "median_peer_count": float(table["peer_count"].median()),
        "feature_available_pct": {f: round(float(table[f].notna().mean() * 100), 1) for f in numeric},
        "actual_median": float(table["actual"].median()),
    }


# ---------------------------------------------------------------------------
# Training one kind of model
# ---------------------------------------------------------------------------

def train_kind(kind, context, progress, start, end):
    """Build the table, cross-validate, refit on all rows. Returns (bundle, report section)."""
    progress(f"{KIND_NAMES[kind]}: building the training table", start)
    table = build_training_table(kind, context)
    if len(table) < 5 * FOLDS:
        raise ValueError(f"Only {len(table)} usable companies for the {KIND_NAMES[kind]}: too few to train.")

    predictions, ridge_target, alphas = cross_validate(table, kind, progress, start + 0.05 * (end - start),
                                                       start + 0.85 * (end - start))
    results = {method: error_summary(table, kind, values, predictions[PEER])
               for method, values in predictions.items()}
    quantiles = residual_quantiles(table, kind, ridge_target)

    progress(f"{KIND_NAMES[kind]}: training the final model on all rows", start + 0.9 * (end - start))
    final = make_ridge(kind).fit(table[rf.feature_columns(kind)], clipped_target(kind, table["target"]))
    trained_at = datetime.now().isoformat(timespec="seconds")
    words = coefficients_in_words(final, kind)
    metrics = {"results": results, "residual_quantiles": quantiles}

    bundle = {
        "kind": kind,
        "model": final,
        "model_name": "Ridge regression",
        "feature_columns": rf.feature_columns(kind),
        "numeric_features": rf.numeric_features(kind),
        "categorical_features": rf.CATEGORICAL_FEATURES,
        "metrics_used": rf.metrics_for(kind),
        "residual_quantiles": quantiles,
        "target_limits": TARGET_LIMITS[kind],
        "min_peers": pg.MIN_PEERS,
        "alpha": float(final.named_steps["model"].alpha_),
        "metrics": metrics,
        "trained_at": trained_at,
        "training_rows": int(len(table)),
        "used_growth_model": bool(context["with_growth"]),
        "sklearn_version": sklearn.__version__,
    }
    report = {
        "target": ("log(EV/EBITDA) - log(LOO peer median EV/EBITDA)" if kind == "multiple"
                   else "beta_unlevered - LOO peer median beta_unlevered"),
        "data": describe_table(table, kind),
        "cross_validation": f"{FOLDS}-fold KFold, shuffled, random_state={RANDOM_SEED}",
        "ridge_alpha_per_fold": alphas,
        "ridge_alpha_final": bundle["alpha"],
        "results": results,
        "residual_quantiles": quantiles,
        "coefficients_in_words": words,
    }
    return bundle, report, table, predictions


# ---------------------------------------------------------------------------
# Main function
# ---------------------------------------------------------------------------

def no_progress(message, fraction):
    """Default progress function: print the message."""
    print(f"[{fraction:4.0%}] {message}", flush=True)


def train_and_save(progress=None):
    """Train, evaluate and save both peer models. Returns the report (a dict).

    progress: optional function progress(message, fraction between 0 and 1),
    e.g. for a progress bar in Streamlit.
    """
    progress = progress or no_progress
    started = time.time()

    progress("Loading the database and the growth forecasts of all companies", 0.0)
    context = rf.build_context()
    report = {
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "used_growth_model": bool(context["with_growth"]),
        "companies_in_database": int(len(context["companies"])),
        "min_peers": pg.MIN_PEERS,
        "peer_rule": (f"same industry if >= {pg.MIN_PEERS} usable peers, else same sector, "
                      "else all; the company itself is excluded (leave-one-out)"),
        "sklearn_version": sklearn.__version__,
    }
    if not context["with_growth"]:
        report["warning"] = "No growth model found: the feature predicted_growth is empty."

    bundles = {}
    for number, kind in enumerate(KINDS):
        start, end = 0.05 + 0.45 * number, 0.05 + 0.45 * (number + 1)
        try:
            bundles[kind], report[kind], _, _ = train_kind(kind, context, progress, start, end)
        except ValueError as error:
            # E.g. a database without beta columns: train the other model anyway.
            report[kind] = {"skipped": str(error)}
            progress(f"{KIND_NAMES[kind]}: skipped ({error})", end)
    if not bundles:
        raise ValueError(f"No model could be trained: {report['multiple']['skipped']}")

    progress("Saving", 0.97)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    for kind, bundle in bundles.items():
        joblib.dump(bundle, model_file(kind), compress=3)
    report["duration_seconds"] = round(time.time() - started, 1)
    with open(REPORT_FILE, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)
    done = [f"{kind} MAE {report[kind]['results'][RIDGE]['overall']['mae']:.3g}{UNIT[kind]}" for kind in bundles]
    progress("Done: " + ", ".join(done), 1.0)
    return report


# ---------------------------------------------------------------------------
# Printing the results
# ---------------------------------------------------------------------------

def results_table_markdown(results, kind):
    """Results dict -> Markdown table (MAE per segment, median AE and % closer overall)."""
    unit = UNIT[kind]
    present = [s for s in ["overall"] + REGIONS if s in results[PEER]]
    header = ("| Method | " + " | ".join(f"MAE {s}" for s in present)
              + " | Median AE overall | Closer than peer median (overall) |")
    lines = [header, "|---|" + "---:|" * (len(present) + 2)]
    digits = 2 if kind == "multiple" else 3
    for method in [RIDGE, BOOSTING, PEER, SECTOR, OVERALL]:
        summary = results[method]
        cells = [f"{summary[s]['mae']:.{digits}f}{unit}" for s in present]
        closer = "-" if method == PEER else f"{summary['overall']['closer_than_peer_median_pct']:.1f}%"
        lines.append(f"| {method} | " + " | ".join(cells)
                     + f" | {summary['overall']['median_ae']:.{digits}f}{unit} | {closer} |")
    return "\n".join(lines)


def closer_table_markdown(results):
    """% of companies where the Ridge adjustment is closer than the peer median, per region."""
    present = [s for s in ["overall"] + REGIONS if s in results[RIDGE]]
    lines = ["| | " + " | ".join(present) + " |", "|---|" + "---:|" * len(present)]
    lines.append("| ML (Ridge) closer than peer median | "
                 + " | ".join(f"{results[RIDGE][s]['closer_than_peer_median_pct']:.1f}%" for s in present) + " |")
    lines.append("| Rows | " + " | ".join(str(results[RIDGE][s]["rows"]) for s in present) + " |")
    return "\n".join(lines)


def print_report(report):
    """Print the most important numbers of the report."""
    if report.get("warning"):
        print(f"\nWARNING: {report['warning']}")
    for kind in KINDS:
        section = report[kind]
        print(f"\n=== {KIND_NAMES[kind]} ===")
        if "skipped" in section:
            print(f"Skipped: {section['skipped']}")
            continue
        data = section["data"]
        print(f"Target: {section['target']}")
        print(f"Rows: {data['rows']} {data['rows_per_region']}; peer levels {data['peer_level_counts']}, "
              f"median peer count {data['median_peer_count']:.0f}")
        print(f"Features available (%): {data['feature_available_pct']}")
        print(f"\n{section['cross_validation']}, out-of-sample errors:")
        print(results_table_markdown(section["results"], kind))
        print()
        print(closer_table_markdown(section["results"]))
        q = section["residual_quantiles"]
        if kind == "multiple":
            print(f"\nRange: adjusted x {np.exp(q['q25']):.3f} ... x {np.exp(q['q75']):.3f}")
        else:
            print(f"\nRange: adjusted {q['q25']:+.3f} ... {q['q75']:+.3f}")
        print(f"Ridge alpha (final): {section['ridge_alpha_final']}")
        print("Ridge coefficients in plain words:")
        for line in section["coefficients_in_words"]:
            print(f"  {line['text']}")
    print(f"\nSaved {MULTIPLE_MODEL_FILE.name}, {BETA_MODEL_FILE.name}, {REPORT_FILE.name} in {MODELS_DIR}")
    print(f"Duration: {report['duration_seconds']} s")


if __name__ == "__main__":
    final_report = train_and_save()
    print_report(final_report)
    sys.exit(0)
