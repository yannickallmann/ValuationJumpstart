"""
private_company.py - the input form for a PRIVATE company (in the sidebar).

A private company is not in our database and has no share price. The user
types in a few numbers; everything else is filled in from the medians of the
industry (valuation/inputs.complete_inputs), and the app says what was filled in.

    company, inputs = private_company_form()

    inputs   the dict the valuation needs (valuation/inputs.py), money in full
             currency units
    company  a small dict in the shape the tabs expect from a listed company
             (name, currency, ...), so the same tabs can show the result

What the user types in (the minimum for a valuation):
    name, region, sector and industry      to find comparable listed companies
    a short description (optional)         for the similarity peers of the ML multiple
    revenue and EBITDA of the last 3 years for the growth forecast and the margin
    net debt (debt minus cash)             to get from enterprise value to equity value
"""

import pandas as pd
import streamlit as st

from ui.data import completed_private_inputs, load_companies, private_default_assumptions
from ui.formatting import fmt_money, fmt_pct
from valuation.inputs import DEFAULT_CURRENCY_PER_REGION

REGIONS = ["Switzerland", "Europe", "US"]

# The example the form starts with, so the user sees a result right away.
EXAMPLE_NAME = "Example Machines AG"
EXAMPLE_SECTOR = "Industrials"
EXAMPLE_INDUSTRY = "Specialty Industrial Machinery"
EXAMPLE_REVENUES = [80.0, 90.0, 100.0]          # in millions, oldest first
EXAMPLE_EBITDAS = [12.0, 14.0, 15.0]
EXAMPLE_NET_DEBT = 20.0

MILLION = 1e6

# Readable names for the list "Filled in for you" of the Inputs tab.
READABLE_NAMES = {
    "da_pct_revenue": "D&A in % of revenue",
    "capex_pct_revenue": "Capex in % of revenue",
    "nwc_change_pct_revenue": "Increase in working capital in % of revenue",
    "tax_rate": "Tax rate",
    "debt_to_equity": "Debt / equity",
    "minority_interest": "Minority interest",
    "total_debt and cash": "Debt and cash",
    "currency": "Currency",
}


def private_company_form():
    """Show the form; return (company dict for the tabs, inputs dict for the valuation)."""
    companies = load_companies()
    st.header("Private company")

    # --- 1. Who is the company? -------------------------------------------------
    name = st.text_input("Name", EXAMPLE_NAME)
    region = st.selectbox("Region", REGIONS, help="Decides the currency and the risk-free interest rate.")
    currency = DEFAULT_CURRENCY_PER_REGION[region]

    # Sector and industry use the names of our database (Yahoo Finance), so
    # that listed companies of the same industry can be found as peers.
    sectors = sorted(companies["sector"].dropna().unique())
    sector = st.selectbox("Sector", sectors, index=sectors.index(EXAMPLE_SECTOR))
    industries = sorted(companies[companies["sector"] == sector]["industry"].dropna().unique())
    industry_index = industries.index(EXAMPLE_INDUSTRY) if EXAMPLE_INDUSTRY in industries else 0
    industry = st.selectbox("Industry", industries, index=industry_index)
    description = st.text_area(
        "What does the company do? (optional, in English)", "",
        help="Two or three sentences. They are compared with the descriptions of the listed "
             "companies to find the most similar ones as peers.")

    # --- 2. The numbers -----------------------------------------------------------
    st.markdown(f"**Figures in millions of {currency}**")
    year_labels = ["2 years ago", "Last year", "Latest year"]
    revenues, ebitdas = [], []
    for position, label in enumerate(year_labels):
        col_revenue, col_ebitda = st.columns(2)
        revenue = col_revenue.number_input(f"Revenue, {label.lower()}", min_value=0.1,
                                           value=EXAMPLE_REVENUES[position], step=1.0)
        ebitda = col_ebitda.number_input(f"EBITDA, {label.lower()}", value=EXAMPLE_EBITDAS[position], step=1.0)
        revenues.append(revenue * MILLION)
        ebitdas.append(ebitda * MILLION)
    net_debt = st.number_input("Net debt (debt minus cash)", value=EXAMPLE_NET_DEBT, step=1.0,
                               help="Negative if the company has more cash than debt.")

    inputs = {
        "name": name,
        "region": region,
        "sector": sector,
        "industry": industry,
        "revenue_history": revenues,
        "ebitda_history": ebitdas,
        "net_debt": net_debt * MILLION,
    }
    if description.strip():
        inputs["description"] = description.strip()

    # The tabs were written for a listed company (one row of companies.csv).
    # This dict has the fields they read. "PRIVATE" stands in for the ticker.
    company = {
        "ticker": "PRIVATE",
        "name": name,
        "financial_currency": currency,
        "enterprise_value": None,               # no share price, so no market value
        "is_bank_or_insurance": False,
        "default_assumptions": private_default_assumptions(inputs),
    }
    return company, inputs


def show_inputs(inputs):
    """The Inputs tab: what the valuation uses, and which numbers were filled in for the user."""
    st.subheader("Inputs of the valuation")
    complete = completed_private_inputs(inputs)
    currency = complete["currency"]
    lines = [
        ("Sector / industry", f"{complete['sector']} / {complete['industry']}"),
        ("Currency", currency),
        ("Revenue, latest year", fmt_money(complete["revenue_history"][-1], currency)),
        ("EBITDA, latest year", fmt_money(complete["ebitda"], currency)),
        ("Net debt", fmt_money(complete["net_debt"], currency)),
        ("Risk-free rate (10-year government bond)", fmt_pct(complete["risk_free_rate"])),
        ("D&A (% of revenue)", fmt_pct(complete["da_pct_revenue"])),
        ("Capex (% of revenue)", fmt_pct(complete["capex_pct_revenue"])),
        ("Increase in working capital (% of revenue)", fmt_pct(complete["nwc_change_pct_revenue"])),
        ("Tax rate", fmt_pct(complete["tax_rate"])),
        ("Debt / equity", f"{complete['debt_to_equity']:.2f}"),
    ]
    st.dataframe(pd.DataFrame(lines, columns=["", "Value"]), hide_index=True, width="stretch")
    st.markdown("**Filled in for you** (you did not type these in; change them under "
                "*Valuation assumptions* in the sidebar):")
    for text in complete["filled_in"]:
        # Replace the internal names by readable ones.
        for internal_name, readable in READABLE_NAMES.items():
            text = text.replace(internal_name, readable)
        st.markdown(f"- {text}")
    st.caption("A private company has no share price, so there is no 52-week range, and its beta "
               "is a total beta (see the DCF tab): its owner cannot spread the risk like the "
               "shareholders of a listed company.")
