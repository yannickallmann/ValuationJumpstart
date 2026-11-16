"""
screener.py - a table of ALL companies to find the ones that look cheap (value investing).

THE IDEA
Value investing means buying a good company for less than it is worth. So a
screener needs two things for every company: is it CHEAP, and is it GOOD?
A cheap but bad company is a "value trap" (it is cheap for a reason).

CHEAP is measured in two ways:
1. Classic ratios: what you pay compared with what the company earns or owns.
       P/E         market cap / net income
       EV/EBITDA   enterprise value / EBITDA of the last fiscal year
       EV/Sales    enterprise value / revenue of the last fiscal year
       P/B         market cap / equity in the balance sheet ("book value")
       FCF yield   free cash flow / market cap
2. Our own models: what is the company worth according to them, compared with
   its price ("upside": +30% = the model value is 30% above the price)?
       DCF upside  equity value of our DCF / market cap - 1
       ML upside   equity value at the ML-adjusted multiple / market cap - 1.
                   The ML multiple says what multiple a company with this
                   growth, margin and size deserves compared with its peers.

GOOD (quality): return on assets, EBITDA margin, low debt (net debt / EBITDA)
and the revenue growth forecast of our ML model.

THE SCORES
Raw numbers cannot be compared across industries (software always has a
higher EV/EBITDA than steel), and our DCF is conservative for almost every
company. So every measure is turned into a RANK INSIDE THE SECTOR: 100 = the
cheapest (or best) company of its sector, 0 = the most expensive (worst).
    value score   = average rank of the 7 cheapness measures
    quality score = average rank of the 4 quality measures
Interesting companies have a high value score AND a high quality score.

This is a starting point for research, not investment advice: the numbers
come from a snapshot of the database, and the models are simple.

HOW TO READ THIS FILE
    1. company_row(ticker, ...)     all numbers of ONE company
    2. add_scores(table)            the ranks inside the sector and the two scores
    3. build_screener_table()       steps 1 and 2 for all companies
    4. save / load                  data/screener.csv (the app only reads this file)

Valuing about 1,950 companies takes a while (about 30 minutes), so the table
is computed once and saved. Run this again after a data update or retraining:

    python -m valuation.screener
"""

import sys
import time

import numpy as np
import pandas as pd

import config
from data_pipeline import load_data
from valuation import dcf
from valuation import market_bars
from valuation.inputs import complete_inputs, inputs_from_database

SCREENER_FILE = config.PROJECT_ROOT / "data" / "screener.csv"

# The measures that go into the two scores: (column, True if a HIGHER value is better).
# Cheapness is measured with "yields" (earnings / price instead of price /
# earnings): a yield also works for a loss-making company (negative yield =
# expensive), while a negative P/E means nothing.
VALUE_MEASURES = [
    ("earnings_yield", True),       # net income / market cap     (= 1 / P/E)
    ("ebitda_yield", True),         # EBITDA / enterprise value   (= 1 / EV/EBITDA)
    ("sales_yield", True),          # revenue / enterprise value  (= 1 / EV/Sales)
    ("book_yield", True),           # equity / market cap         (= 1 / P/B)
    ("fcf_yield", True),            # free cash flow / market cap
    ("dcf_upside", True),
    ("ml_upside", True),
]
QUALITY_MEASURES = [
    ("roa", True),                  # return on assets
    ("ebitda_margin", True),
    ("net_debt_to_ebitda", False),  # less debt is better
    ("growth_forecast", True),      # ML revenue growth forecast, next 3 years
]

# A company needs at least this many of the 7 value measures to get a value score.
MIN_VALUE_MEASURES = 4

# Upsides are cut off at these values: a company with almost no market cap
# compared with its debt would otherwise show an upside of thousands of percent.
UPSIDE_MIN = -1.0
UPSIDE_MAX = 3.0

# Errors that mean "this company cannot be valued with this method".
DATA_ERRORS = (ValueError, KeyError, TypeError, ZeroDivisionError)


# ---------------------------------------------------------------------------
# 1. One company
# ---------------------------------------------------------------------------

def ratio(numerator, denominator):
    """numerator / denominator, or NaN if one of them is missing or the denominator is not positive."""
    if pd.isna(numerator) or pd.isna(denominator) or not denominator > 0:
        return np.nan
    return float(numerator) / float(denominator)


def upside(fair_enterprise_value, inputs):
    """How far the model value is above the price: fair equity value / market cap - 1.

    Equity value = enterprise value - net debt - minority interest (what is
    left for the shareholders).
    """
    if fair_enterprise_value is None or pd.isna(fair_enterprise_value):
        return np.nan
    fair_equity = fair_enterprise_value - inputs["net_debt"] - inputs["minority_interest"]
    value = ratio(fair_equity, inputs["market_cap"]) - 1
    if np.isnan(value):
        return np.nan
    return float(min(max(value, UPSIDE_MIN), UPSIDE_MAX))


def company_row(ticker, company, last_year):
    """All screener numbers of one company (a dict), or None if it cannot be valued.

    company:   its row of companies.csv
    last_year: its newest row of financials.csv (equity, free cash flow), or None
    """
    try:
        inputs = complete_inputs(inputs_from_database(ticker))
    except ValueError:
        return None                                 # e.g. no revenue in the database
    market_cap = inputs["market_cap"]
    enterprise_value = inputs["enterprise_value"]
    revenue = inputs["revenue_history"][-1]

    row = {
        "ticker": ticker,
        "name": inputs["name"],
        "region": inputs["region"],
        "sector": inputs["sector"],
        "industry": inputs["industry"],
        "currency": inputs["currency"],
        "market_cap_usd": market_cap * inputs["fx_to_usd"],
        # --- Classic ratios (what an investor usually looks at) ---
        "pe": ratio(market_cap, company["net_income"]),
        "ev_ebitda": ratio(enterprise_value, inputs["ebitda"]),
        "ev_sales": ratio(enterprise_value, revenue),
        "pb": np.nan,
        # --- The same as yields (used for the ranks) ---
        # A loss gives a negative yield (= expensive), which a P/E cannot show.
        "earnings_yield": ratio(company["net_income"], market_cap),
        "ebitda_yield": ratio(inputs["ebitda"], enterprise_value),
        "sales_yield": ratio(revenue, enterprise_value),
        "book_yield": np.nan,
        "fcf_yield": np.nan,
        # --- Quality ---
        "roa": company["roa"],
        "ebitda_margin": ratio(inputs["ebitda"], revenue),
        "net_debt_to_ebitda": inputs["net_debt"] / inputs["ebitda"] if inputs["ebitda"] > 0 else np.nan,
        "growth_forecast": np.nan,
        # --- Our models ---
        "dcf_upside": np.nan,
        "ml_upside": np.nan,
        "wacc": np.nan,
    }
    if last_year is not None:
        row["pb"] = ratio(market_cap, last_year["total_equity"])
        row["book_yield"] = ratio(last_year["total_equity"], market_cap)
        row["fcf_yield"] = ratio(last_year["free_cash_flow"], market_cap)

    # The DCF (value, discount rate and the ML growth forecast it uses).
    try:
        result = dcf.run_dcf(inputs)
        row["growth_forecast"] = result["forecast"]["growth_forecast"]["growth_3y"]
        if "error" not in result:
            row["dcf_upside"] = upside(result["enterprise_value"], inputs)
            row["wacc"] = result["wacc_parts"]["wacc"]
    except DATA_ERRORS:
        pass

    # The ML-adjusted multiple (EV/EBITDA, or EV/Revenue for loss-makers).
    try:
        bar = market_bars.ml_multiple_bar(inputs)
        row["ml_upside"] = upside(bar["mid"], inputs)
    except DATA_ERRORS:
        pass
    return row


# ---------------------------------------------------------------------------
# 2. Ranks inside the sector and the two scores
# ---------------------------------------------------------------------------

def sector_rank(table, column, higher_is_better):
    """Rank of every company inside its sector, from 0 (worst) to 100 (best). Missing stays missing."""
    ranks = table.groupby("sector")[column].rank(pct=True, ascending=higher_is_better)
    return ranks * 100


def add_scores(table):
    """Add value_score and quality_score (0-100, average of the ranks inside the sector)."""
    table = table.copy()
    value_ranks = pd.DataFrame(index=table.index)
    for column, higher_is_better in VALUE_MEASURES:
        value_ranks[column] = sector_rank(table, column, higher_is_better)
    quality_ranks = pd.DataFrame(index=table.index)
    for column, higher_is_better in QUALITY_MEASURES:
        quality_ranks[column] = sector_rank(table, column, higher_is_better)

    table["value_score"] = value_ranks.mean(axis=1)
    # Too few measures: the score would rest on one or two numbers.
    table.loc[value_ranks.notna().sum(axis=1) < MIN_VALUE_MEASURES, "value_score"] = np.nan
    table["quality_score"] = quality_ranks.mean(axis=1)
    return table


# ---------------------------------------------------------------------------
# 3. All companies
# ---------------------------------------------------------------------------

def build_screener_table(tickers=None):
    """The screener table for all companies (or only the given tickers).

    Banks and insurers are left out: enterprise value, EBITDA and our DCF do
    not fit them (see football_field.py).
    """
    companies = load_data.load_companies()
    companies = companies[~companies["is_bank_or_insurance"].astype(str).str.lower().eq("true")]
    if tickers is not None:
        companies = companies[companies["ticker"].isin(tickers)]

    # The newest fiscal year of every company in financials.csv.
    financials = load_data.load_financials().sort_values("fiscal_year_end")
    newest_years = financials.groupby("ticker").tail(1).set_index("ticker")

    rows = []
    started = time.time()
    for number, (_, company) in enumerate(companies.iterrows(), start=1):
        ticker = company["ticker"]
        last_year = newest_years.loc[ticker] if ticker in newest_years.index else None
        row = company_row(ticker, company, last_year)
        if row is not None:
            rows.append(row)
        if number % 50 == 0:
            print(f"  {number} of {len(companies)} companies ({time.time() - started:.0f} s)", flush=True)
    return add_scores(pd.DataFrame(rows))


# ---------------------------------------------------------------------------
# 4. Save and load
# ---------------------------------------------------------------------------

def load_screener_table():
    """The saved table (data/screener.csv), or None if it was never built."""
    if not SCREENER_FILE.exists():
        return None
    return pd.read_csv(SCREENER_FILE)


if __name__ == "__main__":
    # Optional: only some tickers, for a quick test (the file is then NOT saved).
    chosen = sys.argv[1:] or None
    screener = build_screener_table(chosen)
    if chosen:
        print(screener.round(3).T.to_string())
    else:
        screener.to_csv(SCREENER_FILE, index=False)
        print(f"Saved {len(screener)} companies to {SCREENER_FILE}")
        best = screener.sort_values("value_score", ascending=False).head(15)
        print(best[["ticker", "name", "sector", "value_score", "quality_score", "pe", "ev_ebitda",
                    "dcf_upside", "ml_upside"]].round(2).to_string(index=False))
