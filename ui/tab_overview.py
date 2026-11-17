# AI notice: Created with the assistance of Claude Code (Anthropic, Claude Opus 5.5).
# Reviewed and adapted by the project team.
"""
tab_overview.py - the "Overview" tab: who the company is and its key figures.

The user should see at a glance which company is valued and which numbers go
into the valuation, before looking at the results. The tab shows:

    1. name, ticker, country, exchange, sector, industry, region,
    2. FINANCIALS of the last fiscal year: revenue, EBITDA, EBITDA margin,
       revenue growth. The last fiscal year is the basis of both ML models
       and of the multiples, so the overview shows the same numbers the
       valuation uses (not the "last twelve months" figures),
    3. MARKET figures of today: share price, market capitalisation, net debt
       and enterprise value,
    4. the business description (folded away). It is also the text the peer
       model uses to find similar companies.

Currencies: amounts are in the REPORTING currency of the company (the
currency of its annual report, e.g. EUR for Unilever), the share price in
the TRADING currency (as quoted on the stock exchange, e.g. GBP in London).
"""

import streamlit as st

from ui.data import fiscal_year_figures, growth_forecast
from ui.formatting import fmt_money, fmt_pct, is_number


def render(company):
    """Fill the Overview tab. company: one row of companies.csv as a dict (see ui/pick_company.py)."""
    st.subheader(company["name"])
    st.caption(f"Ticker {company['ticker']}, {company['country']}, "
               f"listed on {company['exchange']}")

    # Who the company is: one line of text. (Not as metric "cards": they are
    # made for short numbers and cut long names such as "Drug Manufacturers -
    # Specialty & Generic" with "...". A text line wraps instead.)
    st.markdown(f"**Sector:** {company['sector']} &nbsp;&nbsp;&nbsp; "
                f"**Industry:** {company['industry']} &nbsp;&nbsp;&nbsp; "
                f"**Region:** {company['region']}")
    st.caption("Before we show any result, here are the numbers that go into the valuation, "
               "so you can check them first.")

    show_financials(company)
    show_market(company)
    show_description(company)


# ---------------------------------------------------------------------------
# The parts of the tab
# ---------------------------------------------------------------------------

def show_financials(company):
    """Revenue, EBITDA, margin and growth of the last fiscal year (reporting currency)."""
    currency = company["financial_currency"]
    year, revenue, ebitda = fiscal_year_figures(company["ticker"])
    margin = ebitda / revenue if is_number(ebitda) and is_number(revenue) and revenue > 0 else None

    st.markdown(f"**Financials** (fiscal year {year or 'n/a'}, {currency})")
    col_revenue, col_ebitda, col_margin, col_growth = st.columns(4)
    col_revenue.metric("Revenue", fmt_money(revenue))
    col_ebitda.metric("EBITDA", fmt_money(ebitda),
                      help="Earnings before interest, taxes, depreciation and amortisation. We use "
                           "it as the operating profit before investment costs.")
    col_margin.metric("EBITDA margin", fmt_pct(margin), help="EBITDA / revenue: how much of each "
                                                             "franc, dollar or euro of sales is left as EBITDA.")
    col_growth.metric("Revenue growth", fmt_pct(revenue_growth(company["ticker"]), signed=True),
                      help="How much the revenue grew compared with the fiscal year before.")


def show_market(company):
    """Share price, market capitalisation, net debt and enterprise value of today."""
    currency = company["financial_currency"]
    net_debt = None
    if is_number(company["total_debt"]) or is_number(company["cash"]):
        # A missing debt or cash value counts as 0, unless both are missing.
        net_debt = ((company["total_debt"] if is_number(company["total_debt"]) else 0)
                    - (company["cash"] if is_number(company["cash"]) else 0))

    st.markdown(f"**Market** (today, {currency}; share price in {company['trading_currency']})")
    col_price, col_cap, col_debt, col_ev = st.columns(4)
    price = company["price_local"]
    col_price.metric("Share price",
                     f"{company['trading_currency']} {price:,.2f}" if is_number(price) else "n/a",
                     help="The latest share price in our data, in the currency of the stock exchange.")
    col_cap.metric("Market cap", fmt_money(company["market_cap"]),
                   help="Market capitalisation = share price x number of shares, so what the "
                        "market pays for the equity.")
    col_debt.metric("Net debt", fmt_money(net_debt),
                    help="Debt minus cash. A negative number means the company has more cash than debt.")
    col_ev.metric("Enterprise value", fmt_money(company["enterprise_value"]),
                  help="The value of the whole business for shareholders and lenders: market cap "
                       "+ net debt + minority interests. We show every valuation method in our app "
                       "as enterprise value, so this is the number to compare them with.")


def show_description(company):
    """The business description of the company (folded away)."""
    description = company.get("business_summary")
    if not isinstance(description, str) or not description.strip():
        return
    with st.expander("What does the company do?"):
        st.write(description)
        st.caption("Source: Yahoo Finance. Our peer model also reads this text to find "
                   "similar companies (see the Multiples tab).")


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def revenue_growth(ticker):
    """Revenue growth of the last fiscal year compared with the year before (None if unknown).

    Uses the revenue history of the growth model (the same numbers as the
    chart in the Growth tab).
    """
    try:
        inputs, _ = growth_forecast(ticker)
    except ValueError:
        return None
    history = inputs["revenue_history"]
    if len(history) < 2 or not history[-2] > 0:
        return None
    return history[-1] / history[-2] - 1
