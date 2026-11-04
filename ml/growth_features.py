"""
growth_features.py - turns a company's financial history into "features".

A machine learning (ML) model cannot read an annual report. It needs a short
list of numbers per company, the so-called FEATURES (for example "revenue
growth of the last year" or "EBITDA margin"). From these features it learns to
predict the TARGET, the number we want to forecast:

    target = average yearly revenue growth over the NEXT 3 years
           = (revenue[t+3] / revenue[t]) ** (1/3) - 1

"t" is the BASE YEAR: the last fiscal year we know. This average yearly growth
rate is called CAGR (compound annual growth rate). Example: revenue grows from
100 to 133.1 in 3 years -> (133.1 / 100) ** (1/3) - 1 = 0.10 = 10% per year.

The most important function is make_feature_row(inputs). It is used by BOTH
the training (train_growth_model.py) and the prediction (predict_growth.py).
Because both use the very same function, the features can never be computed
differently in training and in the app.

All features can also be typed in by hand for a PRIVATE company (no share
price, no market cap, no multiples), so the model works for private companies.

build_training_table() builds the training data: one row per company and base
year, with the features of year t and the real growth of the 3 years after t.
"""

import math

import numpy as np
import pandas as pd

from data_pipeline import load_data

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

# Number of years over which the future growth (the target) is measured.
TARGET_YEARS = 3

# Two fiscal years count as "consecutive" if their year ends are this many
# days apart (normally 365; 52/53-week years and changed year ends differ a bit).
MIN_DAYS_BETWEEN_YEARS = 300
MAX_DAYS_BETWEEN_YEARS = 430

# The target is "winsorized": values outside this range are set to the limit
# (-50% / +100% per year). Extreme values are mostly acquisitions, spin-offs or
# other one-offs, not normal growth, and they would distort the training.
TARGET_MIN = -0.5
TARGET_MAX = 1.0

# Every feature is clipped to a sensible range, for the same reason
# (a margin of -3000% for a start-up with almost no revenue is not helpful).
FEATURE_LIMITS = {
    "growth_1y": (-0.6, 2.0),
    "growth_prev": (-0.6, 2.0),
    "cagr_3y_past": (-0.5, 1.0),
    "log_revenue_usd": (5.0, 12.5),       # 10^5 = 100 thousand USD, 10^12.5 = 3 trillion USD
    "ebitda_margin": (-1.0, 1.0),
    "margin_change": (-0.5, 0.5),
    "capex_pct_revenue": (0.0, 0.5),
    "da_pct_revenue": (0.0, 0.5),
    "net_debt_to_ebitda": (-5.0, 15.0),
    "ebitda_negative": (0.0, 1.0),
    "risk_free_rate": (-0.02, 0.2),
}

# All features make_feature_row computes: numbers and text categories.
NUMERIC_FEATURES = list(FEATURE_LIMITS.keys())
CATEGORICAL_FEATURES = ["sector", "region"]
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# The features the model really uses (chosen with the variant comparison in
# train_growth_model.py, variant "b", see docs/ml_growth_model.md). "region" is
# computed too, but only used to report the errors per region: all European
# and Swiss training rows are from 2021-2022, so a region feature would learn
# "post-COVID years" instead of geography.
MODEL_NUMERIC_FEATURES = NUMERIC_FEATURES
MODEL_CATEGORICAL_FEATURES = ["sector"]

# Which interest rate goes into the feature risk_free_rate:
# "region" = 10-year yield of the company's region, "us" = US 10-year yield for
# all companies (a "global interest rate regime"), None = not used.
RATE_SOURCE = "region"

# Which 10-year government bond yield (from macro.csv / FRED) is the
# "risk-free rate" of a region. Germany is used for all of Europe (EUR proxy).
RATE_SERIES_PER_REGION = {
    "US": "DGS10",
    "Switzerland": "IRLTLT01CHM156N",
    "Europe": "IRLTLT01DEM156N",
}

# Used when a category is missing.
UNKNOWN = "Unknown"


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def to_number(value):
    """Turn a value into a float; None, text and empty values become NaN (= missing)."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return np.nan
    return number if math.isfinite(number) else np.nan


def growth_rate(old, new):
    """Growth from old to new (0.1 = +10%). NaN if old is missing or not positive."""
    if not (old > 0) or not (new > 0):
        return np.nan
    return new / old - 1


def clip_feature(name, value):
    """Clip a feature into its range from FEATURE_LIMITS (NaN stays NaN)."""
    if np.isnan(value):
        return np.nan
    low, high = FEATURE_LIMITS[name]
    return float(min(max(value, low), high))


def clean_category(value):
    """Category text, or 'Unknown' if it is missing."""
    if value is None or (isinstance(value, float) and np.isnan(value)) or str(value).strip() == "":
        return UNKNOWN
    return str(value).strip()


def clean_revenue_history(revenue_history):
    """Keep the newest unbroken run of positive revenues (oldest -> newest), at most 4 values.

    Example: [None, 80, 90, 100] -> [80, 90, 100]. Raises an error if the
    newest revenue (year t) is missing or not positive.
    """
    values = [to_number(value) for value in revenue_history]
    if not values or not (values[-1] > 0):
        raise ValueError("revenue_history must end with a positive revenue (the base year t)")
    kept = []
    for value in reversed(values):          # walk back from the newest year
        if not (value > 0):
            break                           # a gap: older values are not consecutive any more
        kept.insert(0, value)
    return kept[-(TARGET_YEARS + 1):]


# ---------------------------------------------------------------------------
# THE shared feature function (training AND prediction)
# ---------------------------------------------------------------------------

def make_feature_row(inputs):
    """Turn the inputs of ONE company into the feature row the model needs.

    inputs is a dict with these keys (money in any currency, but all the same):
        revenue_history            revenues of consecutive fiscal years, oldest -> newest,
                                   1-4 values; the last one is the base year t
        ebitda, ebitda_prev        EBITDA of year t and of year t-1
        capex                      capital expenditure of year t (positive number)
        depreciation_amortization  D&A of year t
        net_debt                   debt minus cash at the end of year t
        sector, region             e.g. "Technology", "US" / "Europe" / "Switzerland"
        fx_to_usd                  US dollars per 1 unit of the currency (1.0 for USD)
        risk_free_rate             10-year government bond yield of year t (0.04 = 4%)
    Missing values are allowed (None / NaN): the model can handle them.

    Returns a dict {feature name: value} with all FEATURE_COLUMNS.
    """
    revenues = clean_revenue_history(inputs["revenue_history"])
    revenue = revenues[-1]
    revenue_prev = revenues[-2] if len(revenues) >= 2 else np.nan

    ebitda = to_number(inputs.get("ebitda"))
    ebitda_prev = to_number(inputs.get("ebitda_prev"))
    capex = abs(to_number(inputs.get("capex")))          # capex is money spent: always positive
    depreciation = abs(to_number(inputs.get("depreciation_amortization")))
    net_debt = to_number(inputs.get("net_debt"))
    fx_to_usd = to_number(inputs.get("fx_to_usd"))

    row = {}

    # Past growth. growth_1y = last year, growth_prev = the year before,
    # cagr_3y_past = average yearly growth of the last 3 years (if we have them).
    row["growth_1y"] = growth_rate(revenue_prev, revenue)
    row["growth_prev"] = growth_rate(revenues[-3], revenue_prev) if len(revenues) >= 3 else np.nan
    if len(revenues) >= 4:
        row["cagr_3y_past"] = (revenue / revenues[-4]) ** (1 / 3) - 1
    else:
        row["cagr_3y_past"] = np.nan

    # Size: small companies usually grow faster (and less predictably) than
    # giants. We use log10 of revenue in USD (9 = 1 billion USD, 10 = 10 billion)
    # because sizes range from millions to hundreds of billions.
    revenue_usd = revenue * fx_to_usd
    row["log_revenue_usd"] = math.log10(revenue_usd) if revenue_usd > 0 else np.nan

    # Profitability. EBITDA margin = EBITDA / revenue (operating profit before
    # depreciation as a share of revenue). margin_change = margin now - margin last year.
    row["ebitda_margin"] = ebitda / revenue
    margin_prev = ebitda_prev / revenue_prev if revenue_prev > 0 else np.nan
    row["margin_change"] = row["ebitda_margin"] - margin_prev

    # Investment. Capex (capital expenditure) = money spent on machines,
    # buildings, ... A company that invests a lot (compared to its depreciation,
    # D&A) is often expanding.
    row["capex_pct_revenue"] = capex / revenue
    row["da_pct_revenue"] = depreciation / revenue

    # Debt. Net debt / EBITDA = how many years of EBITDA it would take to pay
    # back the debt. Only meaningful if EBITDA is positive.
    row["net_debt_to_ebitda"] = net_debt / ebitda if ebitda > 0 else np.nan
    row["ebitda_negative"] = float(ebitda <= 0) if not np.isnan(ebitda) else np.nan

    # Interest rate environment of year t (as a decimal, 0.04 = 4%).
    row["risk_free_rate"] = to_number(inputs.get("risk_free_rate"))

    for name in NUMERIC_FEATURES:
        row[name] = clip_feature(name, to_number(row[name]))

    row["sector"] = clean_category(inputs.get("sector"))
    row["region"] = clean_category(inputs.get("region"))
    return row


def features_to_table(feature_rows):
    """List of feature dicts -> DataFrame with the columns in the fixed order the model expects."""
    table = pd.DataFrame(list(feature_rows), columns=FEATURE_COLUMNS)
    table[NUMERIC_FEATURES] = table[NUMERIC_FEATURES].astype(float)
    return table


# ---------------------------------------------------------------------------
# Helpers to build the inputs dict from database rows
# ---------------------------------------------------------------------------

def yearly_risk_free_rates(macro):
    """Average 10-year yield per series and calendar year, as decimal.

    Returns a dict {(series, year): rate}. Example: {("DGS10", 2020): 0.0089}.
    """
    macro = macro.copy()
    macro["year"] = pd.to_datetime(macro["date"]).dt.year
    averages = macro.groupby(["series", "year"])["value"].mean() / 100   # percent -> decimal
    return averages.to_dict()


def risk_free_rate_for(rates, region, year, use_latest_if_missing=False):
    """Risk-free rate of a region in a calendar year (NaN if not available).

    With use_latest_if_missing=True, a year after the last year in macro.csv
    gets the rate of the latest year (used for predictions of the newest year).
    """
    series = RATE_SERIES_PER_REGION.get(region)
    if series is None:
        return np.nan
    if (series, year) in rates:
        return rates[(series, year)]
    if use_latest_if_missing:
        years = [y for (s, y) in rates if s == series and y <= year]
        if years:
            return rates[(series, max(years))]
    return np.nan


def fx_per_currency(fx_rates):
    """Dict {currency: USD per 1 unit}, from fx_rates.csv. USD is always 1."""
    rates = dict(zip(fx_rates["currency"], fx_rates["usd_per_unit"]))
    rates["USD"] = 1.0
    return rates


def is_consecutive(earlier_date, later_date):
    """True if two fiscal year ends are about one year apart (300-430 days)."""
    days = (later_date - earlier_date).days
    return MIN_DAYS_BETWEEN_YEARS <= days <= MAX_DAYS_BETWEEN_YEARS


def consecutive_positions_back(company_rows, position, years_back):
    """Positions of up to years_back earlier rows that form an unbroken chain of years
    with positive revenue, ending at position. Returned oldest -> newest (incl. position)."""
    dates = company_rows["fiscal_year_end"].to_numpy()
    revenues = company_rows["revenue"].to_numpy()
    chain = [position]
    current = position
    while len(chain) <= years_back and current > 0:
        before = current - 1
        if not (revenues[before] > 0):
            break
        if not is_consecutive(pd.Timestamp(dates[before]), pd.Timestamp(dates[current])):
            break
        chain.insert(0, before)
        current = before
    return chain


def inputs_from_rows(company_rows, position, company, fx, rates, use_latest_rate=False, rate_source=None):
    """Build the inputs dict (see make_feature_row) for base year = company_rows[position].

    company_rows: the rows of ONE company from financials_history, sorted by date.
    company: its row of companies.csv (sector, region, ...).
    Used by the training table AND by predict_growth.inputs_from_database.
    rate_source: which interest rate goes into risk_free_rate ("region" or
    "us", default RATE_SOURCE).
    """
    chain = consecutive_positions_back(company_rows, position, TARGET_YEARS)
    base = company_rows.iloc[position]
    previous = company_rows.iloc[chain[-2]] if len(chain) >= 2 else None

    # Net debt = debt - cash. A missing debt or cash value counts as 0, unless both are missing.
    debt, cash = to_number(base.get("total_debt")), to_number(base.get("cash"))
    if np.isnan(debt) and np.isnan(cash):
        net_debt = np.nan
    else:
        net_debt = np.nan_to_num(debt) - np.nan_to_num(cash)

    # Exchange rate of the currency of these rows (SEC rows are in USD,
    # Yahoo rows in the reporting currency). Approximation: today's FX rate.
    currency = base.get("currency")
    fx_to_usd = fx.get(currency, to_number(company.get("fx_to_usd")))

    region = company.get("region")
    year = int(base["fiscal_year"])
    rate_region = "US" if (rate_source or RATE_SOURCE) == "us" else region
    return {
        "revenue_history": [float(company_rows.iloc[p]["revenue"]) for p in chain],
        "ebitda": to_number(base.get("ebitda")),
        "ebitda_prev": to_number(previous.get("ebitda")) if previous is not None else np.nan,
        "capex": to_number(base.get("capex")),
        "depreciation_amortization": to_number(base.get("depreciation_amortization")),
        "net_debt": net_debt,
        "sector": company.get("sector"),
        "region": region,
        "fx_to_usd": fx_to_usd,
        "risk_free_rate": risk_free_rate_for(rates, rate_region, year, use_latest_if_missing=use_latest_rate),
        # Extra information (not used by the model):
        "ticker": base.get("ticker"),
        "base_fiscal_year": year,
        "currency": currency,
        "source": base.get("source", "Yahoo"),
    }


def future_growth(company_rows, position):
    """The TARGET: average yearly revenue growth over the next 3 years after position.

    NaN if the 3 following fiscal years are not all there (consecutive, revenue > 0).
    """
    last = position + TARGET_YEARS
    if last >= len(company_rows):
        return np.nan
    chain = consecutive_positions_back(company_rows, last, TARGET_YEARS)
    if len(chain) < TARGET_YEARS + 1 or chain[0] != position:
        return np.nan
    revenue_now = company_rows.iloc[position]["revenue"]
    revenue_later = company_rows.iloc[last]["revenue"]
    if not (revenue_now > 0) or not (revenue_later > 0):
        return np.nan
    cagr = (revenue_later / revenue_now) ** (1 / TARGET_YEARS) - 1
    return float(min(max(cagr, TARGET_MIN), TARGET_MAX))      # winsorize


def is_true(value):
    """True for True / "True" / "true" (a CSV column can be read as bool or as text)."""
    return str(value).strip().lower() == "true"


def is_bank_or_insurer(company):
    """The flag is_bank_or_insurance from companies.csv."""
    return is_true(company.get("is_bank_or_insurance"))


def is_secondary_listing(company):
    """True for the second share class of a company listed twice (e.g. GOOG next to GOOGL).

    Only the primary listing is used for training: otherwise the same company
    could be in the training AND the test set under two tickers, and its
    history would be counted twice.
    """
    return "is_primary_listing" in company and not is_true(company.get("is_primary_listing"))


# ---------------------------------------------------------------------------
# Training table
# ---------------------------------------------------------------------------

def prepare_history(history):
    """Sort financials_history and parse the dates."""
    history = history.copy()
    history["fiscal_year_end"] = pd.to_datetime(history["fiscal_year_end"])
    if "source" not in history.columns:
        history["source"] = "Yahoo"
    if "fiscal_year" not in history.columns:
        history["fiscal_year"] = history["fiscal_year_end"].dt.year
    return history.sort_values(["ticker", "fiscal_year_end"]).reset_index(drop=True)


def build_training_table(history, companies, macro, fx_rates):
    """One row per company and base year t with the features of t and the target.

    Banks and insurers are left out: their "revenue" (interest and premium
    income) means something different than for other companies. Second share
    classes (is_primary_listing = False, e.g. GOOG next to GOOGL) are left out
    too, so no company is counted twice.
    Returns a DataFrame with columns ticker, fiscal_year, source, plus all
    FEATURE_COLUMNS (risk_free_rate = rate of the region), us_rate (US 10-year
    yield of the same year, for the variant comparison), plus "target".
    """
    history = prepare_history(history)
    companies_by_ticker = companies.set_index("ticker").to_dict("index")
    fx = fx_per_currency(fx_rates)
    rates = yearly_risk_free_rates(macro)

    rows = []
    for ticker, company_rows in history.groupby("ticker", sort=True):
        company = companies_by_ticker.get(ticker)
        if company is None or is_bank_or_insurer(company) or is_secondary_listing(company):
            continue
        company = dict(company, ticker=ticker)
        company_rows = company_rows.reset_index(drop=True)
        for position in range(len(company_rows)):
            if not (company_rows.loc[position, "revenue"] > 0):
                continue
            target = future_growth(company_rows, position)
            if np.isnan(target):
                continue
            inputs = inputs_from_rows(company_rows, position, company, fx, rates, rate_source="region")
            row = make_feature_row(inputs)          # the SAME function as in predict_growth
            row["ticker"] = ticker
            row["fiscal_year"] = inputs["base_fiscal_year"]
            row["source"] = inputs["source"]
            row["us_rate"] = clip_feature("risk_free_rate", risk_free_rate_for(rates, "US", row["fiscal_year"]))
            row["target"] = target
            rows.append(row)

    columns = ["ticker", "fiscal_year", "source"] + FEATURE_COLUMNS + ["us_rate", "target"]
    table = pd.DataFrame(rows, columns=columns)
    table[NUMERIC_FEATURES] = table[NUMERIC_FEATURES].astype(float)
    return table


def load_history():
    """financials_history.csv if it exists, otherwise financials.csv (Yahoo only, short)."""
    try:
        return load_data.load_financials_history()
    except FileNotFoundError:
        return load_data.load_financials()


def load_training_table():
    """Build the training table from the live database in data/current."""
    return build_training_table(
        history=load_history(),
        companies=load_data.load_companies(),
        macro=load_data.load_macro(),
        fx_rates=load_data.load_fx(),
    )
