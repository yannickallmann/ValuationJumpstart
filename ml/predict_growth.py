# AI notice: Created with the assistance of Claude Code (Anthropic).
# Reviewed and adapted by the project team.
"""
predict_growth.py - forecast the revenue growth of one company with the saved model.

The model is trained by train_growth_model.py and saved in
models/growth_model.joblib. Here we load it and use it:

    from ml.predict_growth import inputs_from_database, predict_growth

    inputs = inputs_from_database("AAPL")        # listed company: from the database
    result = predict_growth(inputs)
    result["growth_3y"]      # forecast: average yearly revenue growth, next 3 years
    result["growth_low"]     # low end of the range (10% quantile)
    result["growth_high"]    # high end of the range (90% quantile)
    result["path"]           # growth rate of each of the next 5 years (for the DCF)

For a private company, build the inputs dict by hand (see
growth_features.make_feature_row for the meaning of each key). Money values
must be in full currency units (80_000_000, not "80" for 80 million), because
the size of the company (revenue in USD) is one of the features:

    predict_growth({"revenue_history": [80e6, 90e6, 100e6], "ebitda": 15e6, "ebitda_prev": 13e6,
                    "capex": 4e6, "depreciation_amortization": 3e6, "net_debt": 20e6,
                    "sector": "Industrials", "region": "Switzerland",
                    "fx_to_usd": 1.22, "risk_free_rate": 0.005})

From the command line, example forecasts for a few companies:

    python -m ml.predict_growth AAPL NESN.SW ULVR.L
"""

import sys

import joblib
import numpy as np

from data_pipeline import load_data
from ml import growth_features as gf
from ml.train_growth_model import MODEL_FILE

# Long-term growth the forecast fades towards (2% = roughly inflation + a bit of real growth).
DEFAULT_TERMINAL_GROWTH = 0.02

# The model needs at least this many years of revenue (= at least one past
# growth rate). With fewer, predict_growth returns the sector median instead.
MIN_REVENUE_YEARS = 2

# The loaded model is kept here, so the file is only read once.
_loaded_model = None


def load_model():
    """Load models/growth_model.joblib (only the first time, then it is kept in memory).

    Returns the "bundle" saved by train_growth_model.train_and_save: a dict with
    the model, the two quantile models and a few numbers.
    """
    global _loaded_model
    if _loaded_model is None:
        if not MODEL_FILE.exists():
            raise FileNotFoundError(f"{MODEL_FILE} does not exist. Train the model first: "
                                    f"'python -m ml.train_growth_model'.")
        _loaded_model = joblib.load(MODEL_FILE)
    return _loaded_model


def reload_model():
    """Forget the loaded model and read the file again (call this after retraining)."""
    global _loaded_model
    _loaded_model = None
    return load_model()


def inputs_from_database(ticker):
    """Build the inputs dict for a listed company from the database (latest fiscal year).

    The rows are turned into inputs exactly like in the training table
    (growth_features.inputs_from_rows).
    """
    companies = load_data.load_companies()
    match = companies[companies["ticker"] == ticker]
    if match.empty:
        raise ValueError(f"{ticker} is not in the database")
    company = dict(match.iloc[0])

    history = gf.prepare_history(gf.load_history())
    rows = history[history["ticker"] == ticker]
    if (rows["source"] == "SEC").any():
        rows = rows[rows["source"] == "SEC"]          # prefer the SEC rows (longer, official)
    rows = rows[rows["revenue"] > 0].reset_index(drop=True)
    if rows.empty:
        raise ValueError(f"{ticker} has no annual revenue in the database")

    # The newest year is the base year t. The risk-free rate is the average of
    # that calendar year (or of the latest year we have, if it is newer).
    inputs = gf.inputs_from_rows(
        rows, len(rows) - 1, company,
        fx=gf.fx_per_currency(load_data.load_fx()),
        rates=gf.yearly_risk_free_rates(load_data.load_macro()),
        use_latest_rate=True,
    )
    if gf.is_true(company.get("is_bank_or_insurance")):
        inputs["warning"] = ("Banks and insurers are not in the training data (their revenue "
                             "means something different), so this forecast is not reliable.")
    return inputs


def predict_from_features(features):
    """Low, middle and high forecast for a table of feature rows (one row per company).

    features: DataFrame from growth_features.features_to_table. Returns three
    numpy arrays (low, middle, high). Predicting many companies in one call is
    much faster than calling predict_growth() for each one.
    """
    bundle = load_model()
    middle = bundle["model"].predict(features)
    # The range: 10% and 90% quantile models, widened by the calibrated margin
    # (see train_growth_model.calibrate_range_margin).
    low = bundle["quantile_low"].predict(features) - bundle["range_margin"]
    high = bundle["quantile_high"].predict(features) + bundle["range_margin"]

    # Make sure low <= middle <= high (the three are separate models and can
    # "cross"), and stay inside the range the model was trained on.
    low, middle, high = np.sort(np.vstack([low, middle, high]), axis=0)
    low, middle, high = [np.clip(values, bundle["target_min"], bundle["target_max"])
                         for values in (low, middle, high)]
    return low, middle, high


def growth_path(predicted_cagr, terminal_growth=DEFAULT_TERMINAL_GROWTH, years=5):
    """Yearly growth rates for the next `years` years (for a DCF).

    Years 1-3: the predicted 3-year average growth (the model forecasts an
    average, so we use it for each of the 3 years).
    Years 4-5: the growth "fades" in equal steps towards terminal_growth, the
    long-term growth rate of the DCF. High (or negative) growth rarely lasts:
    competitors catch up, markets mature, a crisis ends. Example with 15% and
    terminal 2%: 15%, 15%, 15%, 10.7%, 6.3% (the step after year 5 would reach 2%).
    """
    path = []
    fade_years = max(years - gf.TARGET_YEARS, 0)
    for year in range(1, years + 1):
        if year <= gf.TARGET_YEARS:
            path.append(float(predicted_cagr))
        else:
            step = (year - gf.TARGET_YEARS) / (fade_years + 1)    # 1/3, 2/3 for years 4 and 5
            path.append(float(predicted_cagr + (terminal_growth - predicted_cagr) * step))
    return path


def predict_growth(inputs, terminal_growth=DEFAULT_TERMINAL_GROWTH):
    """Forecast for one company. inputs: dict, see growth_features.make_feature_row.

    Returns {"growth_3y", "growth_low", "growth_high", "path", "features",
    "model_name", "warning"}. All growth rates are decimals (0.05 = 5% per year).
    "warning" is a text if the forecast is not reliable (else None).
    """
    bundle = load_model()
    warnings = [inputs["warning"]] if inputs.get("warning") else []

    features = gf.features_to_table([gf.make_feature_row(inputs)])   # same function as in training
    revenue_years = len(gf.clean_revenue_history(inputs["revenue_history"]))

    if revenue_years >= MIN_REVENUE_YEARS:
        low, middle, high = [float(values[0]) for values in predict_from_features(features)]
        model_name = bundle["model_name"]
    else:
        # Too little history: the model knows nothing about the company's own
        # growth. Use what companies of its sector really grew in the training
        # data (10% quantile, median, 90% quantile) instead.
        sector = features.loc[0, "sector"]
        by_sector = bundle["sector_growth"]
        low, middle, high = by_sector.loc[sector] if sector in by_sector.index else bundle["overall_growth"]
        low, middle, high = float(low), float(middle), float(high)
        model_name = "Sector median (too little history for the model)"
        warnings.append(f"Only {revenue_years} year of revenue: at least {MIN_REVENUE_YEARS} are needed "
                        f"for the model, so this is the median growth of the sector.")

    return {
        "growth_3y": middle,
        "growth_low": low,
        "growth_high": high,
        "path": growth_path(middle, terminal_growth),
        "features": features.iloc[0].to_dict(),
        "model_name": model_name,
        "warning": " ".join(warnings) or None,
    }


if __name__ == "__main__":
    for ticker in sys.argv[1:] or ["AAPL", "NESN.SW", "ULVR.L"]:
        try:
            inputs = inputs_from_database(ticker)
        except ValueError as error:             # not in the database, or no revenue
            print(f"{ticker:12s} {error}")
            continue
        result = predict_growth(inputs)
        path = ", ".join(f"{growth:.1%}" for growth in result["path"])
        print(f"{ticker:12s} growth {result['growth_3y']:6.1%} per year "
              f"(range {result['growth_low']:6.1%} to {result['growth_high']:6.1%}); path: {path} "
              f"[base year {inputs['base_fiscal_year']}, {inputs['source']}]")
        if result["warning"]:
            print(f"{'':12s} warning: {result['warning']}")
