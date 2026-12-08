# AI notice: Created with the assistance of Claude Code (Anthropic).
# Reviewed and adapted by the project team.
"""
growth_features.py - turns a company's financial history into "features".

A machine learning (ML) model cannot read an annual report. It needs a short
list of numbers per company, the FEATURES (for example "revenue growth of the
last year" or "EBITDA margin"). From these it learns to predict the TARGET:

    target = average yearly revenue growth over the NEXT 3 years
           = (revenue[t+3] / revenue[t]) ** (1/3) - 1          (a "CAGR")

"t" is the BASE YEAR: the last fiscal year we know. Example: revenue grows
from 100 to 133.1 in 3 years -> (133.1 / 100) ** (1/3) - 1 = 10% per year.

How to read this file (top to bottom = the order in which things happen):

    1. Settings
    2. Small helpers
    3. make_feature_row()      inputs of ONE company  ->  its features
    4. inputs_from_rows()      rows of the database   ->  those inputs
    5. build_training_table()  the whole database     ->  one row per company
                               and base year: features of t + the real growth after t

make_feature_row() is used by BOTH the training (train_growth_model.py) and the
prediction (predict_growth.py). Because both call the very same function, the
features can never be computed differently in training and in the app.

All inputs can also be typed in by hand for a PRIVATE company (no share price
or market value is needed), so the model works for private companies too.
"""

import math

import numpy as np
import pandas as pd

from data_pipeline import load_data

# ---------------------------------------------------------------------------
# 1. Settings
# ---------------------------------------------------------------------------

# Number of years over which the future growth (the target) is measured.
TARGET_YEARS = 3

# The target is "winsorized": values outside this range are set to the limit
# (-50% / +100% per year). Extreme values are mostly acquisitions, spin-offs or
# other one-offs, not normal growth, and they would distort the training.
TARGET_MIN = -0.5
TARGET_MAX = 1.0

# Every numeric feature with its sensible range. Values outside are clipped to
# the limit, for the same reason (a margin of -3000% for a start-up with almost
# no revenue is not helpful).
FEATURE_LIMITS = {
    "growth_1y": (-0.6, 2.0),             # revenue growth of the last year
    "growth_prev": (-0.6, 2.0),           # revenue growth of the year before
    "cagr_3y_past": (-0.5, 1.0),          # average yearly growth of the last 3 years
    "log_revenue_usd": (5.0, 12.5),       # size: 10^5 = 100 thousand USD, 10^12.5 = 3 trillion USD
    "ebitda_margin": (-1.0, 1.0),         # EBITDA / revenue
    "margin_change": (-0.5, 0.5),         # margin now - margin last year
    "capex_pct_revenue": (0.0, 0.5),      # investments / revenue
    "da_pct_revenue": (0.0, 0.5),         # depreciation / revenue
    "net_debt_to_ebitda": (-5.0, 15.0),   # leverage
    "ebitda_negative": (0.0, 1.0),        # 1 if the company makes an operating loss
    "risk_free_rate": (-0.02, 0.2),       # 10-year government bond yield of year t
}
NUMERIC_FEATURES = list(FEATURE_LIMITS)

# The columns of one feature row, in a fixed order: the 11 numbers above plus
# two texts, "sector" and "region". make_feature_row() fills exactly these
# columns, and features_to_table() / build_training_table() put them in this
# order, so the training table and a prediction always look the same.
# Not every column is used for learning: see MODEL_FEATURES below.
FEATURE_COLUMNS = NUMERIC_FEATURES + ["sector", "region"]

# The columns the model really learns from: the 11 numbers and the sector,
# but NOT the region. Why: a training row needs the revenue 3 years after the
# base year. For the US we have SEC data back to 2006, but for Europe and
# Switzerland Yahoo only has 4-5 years, so their base years are almost all
# 2022 (a few 2021 and 2023). A region feature could not tell "Europe" apart
# from "the years 2022-2023", so it would learn a time effect and call it
# geography. Without it, the model learns ONE set of rules (how past growth,
# margins, size, debt, sector and interest rates relate to future growth)
# from all rows, about 92% of them US, and applies these rules to every
# company. The assumption behind this: the rules are similar in all regions.
# We still keep the region to report the error per region, which shows
# whether the rules also work for Europe and Switzerland.
# Limitation: the European and Swiss training rows have no past growth (their
# base year 2022 is the first Yahoo year), so these features are empty for
# them. The model can still notice "no past growth = probably not US", and the
# Europe/Switzerland test error is measured on such rows only. In the app,
# European companies do have past growth, so that case is less well tested.
MODEL_CATEGORICAL_FEATURES = ["sector"]
MODEL_FEATURES = NUMERIC_FEATURES + MODEL_CATEGORICAL_FEATURES

# Which 10-year government bond yield (from macro.csv / FRED) is the
# "risk-free rate" of a currency. The rate must match the currency of the
# numbers: a Polish company reporting in zloty gets the Polish yield, not
# the German one. Used here (feature "risk_free_rate") and in the DCF
# (valuation/inputs.py).
RATE_SERIES_PER_CURRENCY = {
    "USD": "DGS10",
    "CHF": "IRLTLT01CHM156N",
    "EUR": "IRLTLT01DEM156N",      # German Bund = the usual risk-free rate for euros
    "GBP": "IRLTLT01GBM156N",
    "SEK": "IRLTLT01SEM156N",
    "DKK": "IRLTLT01DKM156N",
    "NOK": "IRLTLT01NOM156N",
    "PLN": "IRLTLT01PLM156N",
}

# Fallback if the currency has no series of its own (e.g. a rare currency).
RATE_SERIES_PER_REGION = {
    "US": "DGS10",
    "Switzerland": "IRLTLT01CHM156N",
    "Europe": "IRLTLT01DEM156N",
}

# Two fiscal years count as "consecutive" if their year ends are this many
# days apart (normally 365; 52/53-week years and changed year ends differ a bit).
MIN_DAYS_BETWEEN_YEARS = 300
MAX_DAYS_BETWEEN_YEARS = 430


# ---------------------------------------------------------------------------
# 2. Small helpers
# ---------------------------------------------------------------------------

def to_number(value):
    """Turn a value into a float; None, text and empty values become NaN (= missing)."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return np.nan
    return number if math.isfinite(number) else np.nan


def growth_rate(old, new):
    """Growth from old to new (0.1 = +10%). NaN if one of them is missing or not positive."""
    if not (old > 0) or not (new > 0):
        return np.nan
    return new / old - 1


def clean_category(value):
    """Category text (e.g. the sector), or 'Unknown' if it is missing."""
    if value is None or (isinstance(value, float) and np.isnan(value)) or str(value).strip() == "":
        return "Unknown"
    return str(value).strip()


def is_true(value):
    """True for True / "True" / "true" (a CSV column can be read as bool or as text)."""
    return str(value).strip().lower() == "true"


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
# 3. THE shared feature function (training AND prediction)
# ---------------------------------------------------------------------------

def make_feature_row(inputs):
    """Turn the inputs of ONE company into the feature row the model needs.

    inputs is a dict with these keys (money in any currency, but all the same):
        revenue_history            revenues of consecutive fiscal years, oldest -> newest,
                                   1-4 values; the last one is the base year t
        ebitda, ebitda_prev        EBITDA of year t and of year t-1
        capex                      capital expenditure of year t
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

    # Past growth: last year, the year before, and the 3-year average (if we have 4 revenues).
    row["growth_1y"] = growth_rate(revenue_prev, revenue)
    row["growth_prev"] = growth_rate(revenues[-3], revenue_prev) if len(revenues) >= 3 else np.nan
    row["cagr_3y_past"] = (revenue / revenues[-4]) ** (1 / 3) - 1 if len(revenues) >= 4 else np.nan

    # Size: small companies usually grow faster (and less predictably) than
    # giants. We use log10 of revenue in USD (9 = 1 billion USD, 10 = 10 billion)
    # because sizes range from millions to hundreds of billions.
    revenue_usd = revenue * fx_to_usd
    row["log_revenue_usd"] = math.log10(revenue_usd) if revenue_usd > 0 else np.nan

    # Profitability: EBITDA margin and how it changed since last year.
    row["ebitda_margin"] = ebitda / revenue
    margin_prev = ebitda_prev / revenue_prev if revenue_prev > 0 else np.nan
    row["margin_change"] = row["ebitda_margin"] - margin_prev

    # Investment: a company that invests a lot (compared to its depreciation)
    # is often expanding.
    row["capex_pct_revenue"] = capex / revenue
    row["da_pct_revenue"] = depreciation / revenue

    # Debt: net debt / EBITDA = how many years of EBITDA it would take to pay
    # back the debt. Only meaningful if EBITDA is positive.
    row["net_debt_to_ebitda"] = net_debt / ebitda if ebitda > 0 else np.nan
    row["ebitda_negative"] = float(ebitda <= 0) if not np.isnan(ebitda) else np.nan

    # Interest rate environment of year t.
    row["risk_free_rate"] = to_number(inputs.get("risk_free_rate"))

    # Clip every number into its range from FEATURE_LIMITS (missing stays missing).
    for name, (low, high) in FEATURE_LIMITS.items():
        value = to_number(row[name])
        row[name] = value if np.isnan(value) else float(min(max(value, low), high))

    row["sector"] = clean_category(inputs.get("sector"))
    row["region"] = clean_category(inputs.get("region"))
    return row


def features_to_table(feature_rows):
    """List of feature dicts -> DataFrame with the columns in the fixed order the model expects."""
    table = pd.DataFrame(list(feature_rows), columns=FEATURE_COLUMNS)
    table[NUMERIC_FEATURES] = table[NUMERIC_FEATURES].astype(float)
    return table


# ---------------------------------------------------------------------------
# 4. From database rows to the inputs of make_feature_row
# ---------------------------------------------------------------------------

def yearly_risk_free_rates(macro):
    """Average 10-year yield per series and calendar year, as decimal.

    Returns a dict {(series, year): rate}. Example: {("DGS10", 2020): 0.0089}.
    """
    macro = macro.copy()
    macro["year"] = pd.to_datetime(macro["date"]).dt.year
    averages = macro.groupby(["series", "year"])["value"].mean() / 100   # percent -> decimal
    return averages.to_dict()


def rate_series_for(currency, region):
    """FRED series of the risk-free rate: the one of the currency, else the one of the region."""
    series = RATE_SERIES_PER_CURRENCY.get(currency)
    if series is None:
        series = RATE_SERIES_PER_REGION.get(region)
    return series


def risk_free_rate_for(rates, currency, region, year, use_latest_if_missing=False):
    """Risk-free rate of a currency (else region) in a calendar year (NaN if not available).

    With use_latest_if_missing=True, a year after the last year in macro.csv
    gets the rate of the latest year (used for predictions of the newest year).
    """
    series = rate_series_for(currency, region)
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
    """Walk back from row `position`, year by year, as long as the years are consecutive
    and have positive revenue (at most years_back steps).

    Returns the row positions oldest -> newest, including `position` itself.
    Example: years 2019, 2020, 2022, 2023 and position = 3 (2023) -> [2, 3],
    because 2021 is missing.
    """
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


def inputs_from_rows(company_rows, position, company, fx, rates, use_latest_rate=False):
    """Build the inputs dict (see make_feature_row) for base year = company_rows[position].

    company_rows: the rows of ONE company from financials_history, sorted by date.
    company: its row of companies.csv as a dict (sector, region, ...).
    fx, rates: from fx_per_currency() and yearly_risk_free_rates().
    Used for the training table AND for predictions (predict_growth.inputs_from_database).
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
        "risk_free_rate": risk_free_rate_for(rates, currency, region, year, use_latest_if_missing=use_latest_rate),
        # Extra information (not used by the model):
        "ticker": base.get("ticker"),
        "base_fiscal_year": year,
        "currency": currency,
        "source": base.get("source", "Yahoo"),
    }


def future_growth(company_rows, position):
    """The TARGET: average yearly revenue growth over the 3 years after `position`.

    NaN if the 3 following fiscal years are not all there (consecutive, revenue > 0).
    """
    last = position + TARGET_YEARS
    if last >= len(company_rows):
        return np.nan                       # the future has not happened yet
    chain = consecutive_positions_back(company_rows, last, TARGET_YEARS)
    if len(chain) < TARGET_YEARS + 1 or chain[0] != position:
        return np.nan                       # a year is missing in between
    revenue_now = company_rows.iloc[position]["revenue"]
    revenue_later = company_rows.iloc[last]["revenue"]
    if not (revenue_now > 0) or not (revenue_later > 0):
        return np.nan
    cagr = (revenue_later / revenue_now) ** (1 / TARGET_YEARS) - 1
    return float(min(max(cagr, TARGET_MIN), TARGET_MAX))      # winsorize


# ---------------------------------------------------------------------------
# 5. The training table
# ---------------------------------------------------------------------------

def load_history():
    """financials_history.csv if it exists, otherwise financials.csv (Yahoo only, short)."""
    try:
        return load_data.load_financials_history()
    except FileNotFoundError:
        return load_data.load_financials()


def prepare_history(history):
    """Sort the financial history by company and date, and parse the dates."""
    history = history.copy()
    history["fiscal_year_end"] = pd.to_datetime(history["fiscal_year_end"])
    if "source" not in history.columns:
        history["source"] = "Yahoo"
    if "fiscal_year" not in history.columns:
        history["fiscal_year"] = history["fiscal_year_end"].dt.year
    return history.sort_values(["ticker", "fiscal_year_end"]).reset_index(drop=True)


def build_training_table(history, companies, macro, fx_rates):
    """One row per company and base year t: the features of t and the target (growth after t).

    Left out:
    - banks and insurers: their "revenue" (interest and premium income) means
      something different than for other companies,
    - second share classes (e.g. GOOG next to GOOGL): otherwise the same
      company could be in the training AND the test set under two tickers.
    Returns a DataFrame with the columns ticker, fiscal_year, source,
    all FEATURE_COLUMNS and "target".
    """
    history = prepare_history(history)
    companies_by_ticker = companies.set_index("ticker").to_dict("index")
    fx = fx_per_currency(fx_rates)
    rates = yearly_risk_free_rates(macro)

    rows = []
    for ticker, company_rows in history.groupby("ticker", sort=True):
        company = companies_by_ticker.get(ticker)
        if company is None:
            continue
        if is_true(company.get("is_bank_or_insurance")) or not is_true(company.get("is_primary_listing", True)):
            continue
        company_rows = company_rows.reset_index(drop=True)

        # Every fiscal year of the company can be a base year t, as long as we
        # know the revenue 3 years later (otherwise there is no target to learn from).
        for position in range(len(company_rows)):
            if not (company_rows.loc[position, "revenue"] > 0):
                continue
            target = future_growth(company_rows, position)
            if np.isnan(target):
                continue
            inputs = inputs_from_rows(company_rows, position, company, fx, rates)
            row = make_feature_row(inputs)          # the SAME function as in predict_growth
            row["ticker"] = ticker
            row["fiscal_year"] = inputs["base_fiscal_year"]
            row["source"] = inputs["source"]
            row["target"] = target
            rows.append(row)

    table = pd.DataFrame(rows, columns=["ticker", "fiscal_year", "source"] + FEATURE_COLUMNS + ["target"])
    table[NUMERIC_FEATURES] = table[NUMERIC_FEATURES].astype(float)
    return table


def load_training_table():
    """Build the training table from the live database in data/current."""
    return build_training_table(
        history=load_history(),
        companies=load_data.load_companies(),
        macro=load_data.load_macro(),
        fx_rates=load_data.load_fx(),
    )
