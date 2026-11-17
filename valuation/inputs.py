"""
inputs.py - collect everything the valuation needs about ONE company in one plain dict.

All valuation methods (DCF, LBO, multiples, 52-week range) start from the same
dict, so they all use the same numbers. A listed company gets the dict from
our database; a private company types the same dict in by hand.

Listed company:

    from valuation.inputs import inputs_from_database
    inputs = inputs_from_database("NESN.SW")

Private company (the minimum; money in full units of its own currency):

    inputs = {
        "name": "Example Machines AG",
        "sector": "Industrials",                         # Yahoo sector name
        "industry": "Specialty Industrial Machinery",    # Yahoo industry name
        "region": "Switzerland",                         # "US", "Europe" or "Switzerland"
        "revenue_history": [80e6, 90e6, 100e6],          # last 3 fiscal years, oldest first
        "ebitda_history": [12e6, 14e6, 15e6],            # EBITDA of the same years
        "net_debt": 20e6,                                # debt minus cash today
    }
    inputs = complete_inputs(inputs)      # fills the rest from the industry medians

Optional keys of a private company: currency, fx_to_usd, minority_interest,
da_pct_revenue, capex_pct_revenue, nwc_change_pct_revenue, tax_rate,
debt_to_equity, interest_expense, total_debt, description (a few sentences
about the business, used to find similar peers in the ML multiple).

All money values are in the REPORTING currency of the company ("currency").

HOW TO READ THIS FILE
    1. inputs_from_database(ticker)   a listed company: companies.csv + financials_history.csv
    2. complete_inputs(inputs)        fills what is missing (both listed and private):
                                      ratios from the industry median, currency,
                                      risk-free rate, ...
    3. industry_median(...)           the helper of step 2: median of a column over
                                      the companies of the same industry (else sector)
"""

import numpy as np
import pandas as pd

import config
from data_pipeline import load_data
from ml import growth_features as gf
from ml import peer_groups as pg
from ml import predict_growth

# How many past fiscal years we keep (the DCF uses the last 3 for the average margin).
YEARS_TO_KEEP = 4

# The ratios the DCF needs as "% of revenue" (or the tax rate). If a company has
# no value, we take the median of its industry (see industry_median).
RATIOS_FROM_INDUSTRY = ["da_pct_revenue", "capex_pct_revenue", "nwc_change_pct_revenue", "tax_rate"]

# Currency of a private company if it does not say otherwise.
DEFAULT_CURRENCY_PER_REGION = {"US": "USD", "Switzerland": "CHF", "Europe": "EUR"}

# The 10-year government bond yield of the CURRENCY the cash flows are in
# (FRED series in macro.csv). A company with no match uses its region's series.
RATE_SERIES_PER_CURRENCY = {
    "USD": "DGS10",
    "CHF": "IRLTLT01CHM156N",
    "EUR": "IRLTLT01DEM156N",      # German Bund = the usual risk-free rate for euros
    "GBP": "IRLTLT01GBM156N",
}


def to_number(value):
    """A value from the CSV as a float (NaN if it is missing or not a number)."""
    return gf.to_number(value)


def inputs_from_database(ticker):
    """Build the inputs dict of a listed company from data/current."""
    # --- 1. The company's row in companies.csv ----------------------------
    companies = load_data.load_companies()
    match = companies[companies["ticker"] == ticker]
    if match.empty:
        raise ValueError(f"{ticker} is not in our database.")
    company = match.iloc[0]

    # --- 2. Its last fiscal years -------------------------------------------
    # The SAME rows the ML models use (financials_history: SEC filings for US
    # companies, Yahoo for the others). So the DCF starts from the same base
    # year as the growth forecast, and the multiples are applied to the same
    # EBITDA they were computed with. (Yahoo's financials.csv sometimes lags a
    # year behind the SEC, or defines EBITDA a bit differently.)
    history = gf.prepare_history(gf.load_history())
    years = history[history["ticker"] == ticker]
    if (years["source"] == "SEC").any():
        years = years[years["source"] == "SEC"]
    years = years[years["revenue"] > 0].tail(YEARS_TO_KEEP)
    if years.empty:
        raise ValueError(f"We have no yearly revenue for {ticker} in our database.")

    # The history is in the currency of the statements (SEC: USD). Convert it
    # into the reporting currency of companies.csv (usually the same: factor 1).
    reporting_currency = company["financial_currency"]
    fx_rates = gf.fx_per_currency(load_data.load_fx())
    fiscal_years, revenue_history, ebitda_history = [], [], []
    for position in range(len(years)):
        year = years.iloc[position]
        factor = 1.0
        if year["currency"] != reporting_currency:
            factor = fx_rates.get(year["currency"], np.nan) / to_number(company["fx_to_usd"])
        fiscal_years.append(str(year["fiscal_year_end"])[:10])
        revenue_history.append(float(year["revenue"]) * factor)
        ebitda_history.append(to_number(year["ebitda"]) * factor)

    # --- 3. Cost of debt: interest expense / debt of the same year ----------
    # The interest expense is sometimes missing for the newest year, so we
    # take the newest year that has both numbers (a ratio: no currency needed).
    interest_expense, debt_for_interest = np.nan, np.nan
    for position in range(len(years) - 1, -1, -1):        # newest year first
        year = years.iloc[position]
        if to_number(year["interest_expense"]) > 0 and to_number(year["total_debt"]) > 0:
            interest_expense = abs(to_number(year["interest_expense"]))
            debt_for_interest = to_number(year["total_debt"])
            break

    # Debt, cash and minority interest of TODAY (companies.csv), the same
    # numbers Yahoo's enterprise value uses. A missing minority interest is 0.
    total_debt = np.nan_to_num(to_number(company["total_debt"]))
    cash = np.nan_to_num(to_number(company["cash"]))
    minority_interest = np.nan_to_num(to_number(company["minority_interest"]))

    inputs = {
        # Who the company is
        "ticker": ticker,
        "name": company["name"],
        "is_listed": True,
        "sector": company["sector"],
        "industry": company["industry"],
        "region": company["region"],
        "currency": reporting_currency,
        "fx_to_usd": to_number(company["fx_to_usd"]),
        "is_bank_or_insurance": gf.is_true(company["is_bank_or_insurance"]),
        "description": company["business_summary"],
        # History of the last fiscal years (oldest first), reporting currency
        "history_source": years["source"].iloc[-1],
        "fiscal_years": fiscal_years,
        "revenue_history": revenue_history,
        "ebitda_history": ebitda_history,
        # Last fiscal year: the EBITDA all EV/EBITDA multiples are applied to
        "ebitda": ebitda_history[-1],
        "interest_expense": interest_expense,
        "debt_for_interest": debt_for_interest,
        # Ratios (3-year averages computed by the data pipeline)
        "da_pct_revenue": to_number(company["da_pct_revenue"]),
        "capex_pct_revenue": to_number(company["capex_pct_revenue"]),
        "nwc_change_pct_revenue": to_number(company["nwc_change_pct_revenue"]),
        "tax_rate": to_number(company["tax_rate"]),
        # Today: balance sheet and market
        "total_debt": total_debt,
        "cash": cash,
        "net_debt": total_debt - cash,
        "minority_interest": minority_interest,
        "debt_to_equity": to_number(company["debt_to_equity_market"]),
        "shares_outstanding": to_number(company["shares_outstanding"]),
        "price": to_number(company["price"]),
        "low_52w": to_number(company["low_52w"]),
        "high_52w": to_number(company["high_52w"]),
        "market_cap": to_number(company["market_cap"]),
        "enterprise_value": to_number(company["enterprise_value"]),
        "ebitda_ttm": to_number(company["ebitda_ttm"]),       # last twelve months (only for a check)
    }

    # --- 4. The inputs of the growth model --------------------------------
    # Exactly the inputs the ML model was trained with (SEC history for US
    # companies), so the DCF uses the same forecast as the ML part of the app.
    # Banks have no forecast (the DCF is not meaningful for them anyway).
    if not inputs["is_bank_or_insurance"]:
        inputs["growth_model_inputs"] = predict_growth.inputs_from_database(ticker)
    return inputs


def complete_inputs(inputs):
    """Fill what is missing, for a listed or a private company. Returns a new dict.

    Every value that we had to fill is listed in inputs["filled_in"], so the
    app can show which numbers are estimates.
    """
    inputs = dict(inputs)           # a copy: never change the caller's dict
    filled_in = list(inputs.get("filled_in", []))

    # --- 1. Check the minimum -----------------------------------------------
    for key in ["sector", "region", "revenue_history", "ebitda_history"]:
        if inputs.get(key) is None:
            raise ValueError(f"The inputs need at least '{key}'.")
    if len(inputs["revenue_history"]) != len(inputs["ebitda_history"]):
        raise ValueError("revenue_history and ebitda_history must have the same number of years.")
    if inputs.get("is_listed") is None:
        inputs["is_listed"] = False
    if inputs.get("name") is None:
        inputs["name"] = "Private company"
    if inputs.get("is_bank_or_insurance") is None:
        # The same rule as the data pipeline (process.is_bank_or_insurance):
        # Yahoo industries like "Banks - Regional" or "Insurance - Life".
        industry_text = str(inputs.get("industry") or "").lower()
        inputs["is_bank_or_insurance"] = "bank" in industry_text or "insurance" in industry_text

    # --- 2. Last-year values from the history -------------------------------
    if inputs.get("ebitda") is None:
        inputs["ebitda"] = inputs["ebitda_history"][-1]
    if inputs.get("ebitda_prev") is None and len(inputs["ebitda_history"]) >= 2:
        inputs["ebitda_prev"] = inputs["ebitda_history"][-2]

    # --- 3. Debt: a private company may only give net debt ------------------
    if inputs.get("net_debt") is None:
        raise ValueError("The inputs need 'net_debt' (debt minus cash).")
    if inputs.get("total_debt") is None:
        # Without more detail we treat positive net debt as debt and negative
        # net debt as cash. Only the cost-of-debt fallback depends on this split.
        inputs["total_debt"] = max(inputs["net_debt"], 0.0)
        inputs["cash"] = max(-inputs["net_debt"], 0.0)
        filled_in.append("total_debt and cash (we split your net debt)")
    if inputs.get("minority_interest") is None:
        inputs["minority_interest"] = 0.0
        filled_in.append("minority_interest (we assume 0)")

    # --- 4. Currency and the risk-free rate ---------------------------------
    if inputs.get("currency") is None:
        inputs["currency"] = DEFAULT_CURRENCY_PER_REGION.get(inputs["region"], "USD")
        filled_in.append(f"currency ({inputs['currency']}, from the region)")
    if inputs.get("fx_to_usd") is None:
        fx_rates = gf.fx_per_currency(load_data.load_fx())
        inputs["fx_to_usd"] = fx_rates.get(inputs["currency"], np.nan)
    if inputs.get("risk_free_rate") is None:
        # The rate of the currency of the cash flows (else of the region).
        series = RATE_SERIES_PER_CURRENCY.get(inputs["currency"])
        if series is None:
            series = gf.RATE_SERIES_PER_REGION.get(inputs["region"], "DGS10")
        inputs["risk_free_rate"] = float(load_data.latest_risk_free_rate(series))
        inputs["risk_free_rate_series"] = series

    # --- 5. Ratios: the company's own value, else the industry median -------
    companies = load_data.load_companies()
    for column in RATIOS_FROM_INDUSTRY:
        if np.isnan(to_number(inputs.get(column))):
            value, group = industry_median(companies, column, inputs["sector"], inputs.get("industry"))
            inputs[column] = value
            filled_in.append(f"{column} (median of the {group})")
    if np.isnan(to_number(inputs.get("debt_to_equity"))):
        value, group = industry_median(companies, "debt_to_equity_market", inputs["sector"], inputs.get("industry"))
        inputs["debt_to_equity"] = value
        filled_in.append(f"debt_to_equity (median of the {group})")
    if np.isnan(to_number(inputs.get("tax_rate"))):
        inputs["tax_rate"] = config.DEFAULT_TAX_RATE
        filled_in.append("tax_rate (our standard rate)")

    inputs["filled_in"] = filled_in
    return inputs


def industry_median(companies, column, sector, industry):
    """Median of `column` over the companies of the same industry (if at least
    pg.MIN_PEERS have a value), else of the same sector, else of all companies.

    Banks and insurers are left out: their ratios mean something different.
    Returns (median, text saying which group was used).
    """
    usable = companies[~pg.true_flag(companies["is_bank_or_insurance"])]
    values = pd.to_numeric(usable[column], errors="coerce")
    usable = usable[values.notna()]
    values = values[values.notna()]

    same_industry = values[usable["industry"] == industry]
    if len(same_industry) >= pg.MIN_PEERS:
        return float(same_industry.median()), f"industry {industry}"
    same_sector = values[usable["sector"] == sector]
    if len(same_sector) >= pg.MIN_PEERS:
        return float(same_sector.median()), f"sector {sector}"
    return float(values.median()), "all companies"
