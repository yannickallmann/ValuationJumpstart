# AI notice: Created with the assistance of Claude Code (Anthropic, Claude Opus 5.5).
# Reviewed and adapted by the project team.
"""
football_field.py - the bars of the football field, as enterprise values.

A football field shows the value of a company according to several methods
as horizontal bars. Every bar is a RANGE of enterprise values (EV = the value
of the whole business for shareholders and lenders):

    Bar(method="52-week range", low=4.2e12, high=5.2e12, explanation="...")

THE INTERFACE FOR ALL METHODS
-----------------------------
Every valuation method returns one Bar:

    method        name shown on the chart, e.g. "DCF"
    low, high     lowest and highest enterprise value of the method, in the
                  REPORTING currency of the company (the currency of its
                  annual report and of enterprise_value in companies.csv)
    explanation   one or two sentences: how the range was computed (shown on
                  mouse-over in the app)
    available     False if the method cannot be computed (then low / high
                  are None and the explanation says why), e.g. a module that
                  is not built yet

A new method (e.g. DCF) only needs a function that returns such a Bar; the
app then shows it automatically (see ui/tab_football_field.py).

THE BARS OF TODAY
-----------------
    bar_52_week_range      share price range of the last year, as EV
    bar_industry_multiple  industry peers: 25% / 75% quartile of their
                           multiples x the company's EBITDA (or revenue)
    bar_ml_multiple        similar companies + ML adjustment: the range of
                           the peer model x the company's EBITDA (or revenue)
    planned_bar            placeholder for a method that is not built yet

This file does not use Streamlit: it only computes. The inputs (company
row, fiscal-year figures, results of the peer model) are passed in by the
app, which loads and caches them.
"""

from dataclasses import dataclass

import pandas as pd


@dataclass
class Bar:
    """One bar of the football field: a range of enterprise values of one method."""
    method: str
    low: float = None
    high: float = None
    explanation: str = ""
    available: bool = True


# ---------------------------------------------------------------------------
# Which multiple the football field uses
# ---------------------------------------------------------------------------

def choose_metric(ebitda, model_warnings=()):
    """'ev_ebitda' or 'ev_revenue': the multiple the football field uses for this company.

    The rule is fixed (it does not depend on the switch in the Multiples tab):
    EV/EBITDA, the classic multiple. EV/Revenue only if EV/EBITDA is not
    meaningful: the EBITDA of the last fiscal year is missing or not
    positive, or the peer model itself recommends EV/Revenue (e.g. when the
    EBITDA of the last twelve months is negative).
    """
    if not is_number(ebitda) or ebitda <= 0:
        return "ev_revenue"
    if any("ev_revenue" in warning for warning in model_warnings):
        return "ev_revenue"
    return "ev_ebitda"


# ---------------------------------------------------------------------------
# The bars
# ---------------------------------------------------------------------------

def bar_52_week_range(company):
    """52-week range: the lowest and highest share price of the last year, as enterprise value.

    EV = market cap + debt - cash + minority interests. The market cap at the
    52-week low (high) is today's market cap x low (high) / today's price.
    (Scaling today's market cap is safer than price x number of shares: for
    companies with several share classes the number of shares in the
    database counts only one class.) Prices are in the reporting currency.
    """
    method = "52-week range"
    price, market_cap = company.get("price"), company.get("market_cap")
    low_price, high_price = company.get("low_52w"), company.get("high_52w")
    if not all(is_number(v) and v > 0 for v in [price, market_cap, low_price, high_price]):
        return Bar(method, explanation="No share price data.", available=False)

    other_claims = (number_or_zero(company.get("total_debt")) - number_or_zero(company.get("cash"))
                    + number_or_zero(company.get("minority_interest")))
    low = market_cap * low_price / price + other_claims
    high = market_cap * high_price / price + other_claims
    return Bar(method, low, high,
               explanation=(f"Share price between {low_price:,.2f} and {high_price:,.2f} "
                            f"in the last 52 weeks (today {price:,.2f}, reporting currency), "
                            f"plus net debt and minority interests."))


def bar_industry_multiple(industry_result, base_value, metric_name, fiscal_year):
    """Industry multiple: 25% and 75% quartile of the industry peers' multiples x base value.

    industry_result: result of adjusted_multiple(..., peer_method="industry").
    base_value: EBITDA (or revenue) of the company's last fiscal year.
    """
    method = f"Industry multiple ({metric_name})"
    quartiles = industry_result.get("peer_quartiles") if industry_result else None
    if not quartiles or not is_number(base_value) or base_value <= 0:
        return Bar(method, explanation="No industry multiple available.", available=False)
    q1, q3 = quartiles
    median = industry_result["peer_median"]
    base_name = "EBITDA" if metric_name == "EV/EBITDA" else "revenue"
    group, count = industry_result["peer_group"], industry_result["peer_count"]
    return Bar(method, q1 * base_value, q3 * base_value,
               explanation=(f"Peers: {group} ({count} companies). "
                            f"Median {metric_name} {median:.1f}x, range = 25%-75% "
                            f"quartile {q1:.1f}x - {q3:.1f}x, applied to the {base_name} of fiscal "
                            f"year {fiscal_year}."))


def bar_ml_multiple(ml_result, base_value, metric_name, fiscal_year):
    """ML-adjusted multiple: the range of the peer model (similar companies) x base value.

    ml_result: result of adjusted_multiple(..., peer_method="similarity").
    base_value: EBITDA (or revenue) of the company's last fiscal year.
    """
    method = f"ML-adjusted multiple ({metric_name})"
    if not ml_result or not is_number(base_value) or base_value <= 0:
        return Bar(method, explanation="No ML-adjusted multiple available.", available=False)
    low, high, adjusted = ml_result["low"], ml_result["high"], ml_result["adjusted"]
    base_name = "EBITDA" if metric_name == "EV/EBITDA" else "revenue"
    return Bar(method, low * base_value, high * base_value,
               explanation=(f"Median of {ml_result['peer_count']} similar companies "
                            f"{ml_result['peer_median']:.1f}x, adjusted by the ML model to "
                            f"{adjusted:.1f}x; range {low:.1f}x - {high:.1f}x (typical model "
                            f"error), applied to the {base_name} of fiscal year {fiscal_year}."))


def planned_bar(method):
    """Placeholder for a valuation method that is not built yet (shown as 'coming soon')."""
    return Bar(method, explanation="Coming soon: this module is not built yet.", available=False)


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def is_number(value):
    """True for a real number; False for None and NaN (missing)."""
    return value is not None and not pd.isna(value)


def number_or_zero(value):
    """The value, or 0 if it is missing (a missing debt or cash value counts as 0)."""
    return value if is_number(value) else 0.0
