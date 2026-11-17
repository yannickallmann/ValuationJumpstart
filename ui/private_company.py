"""
private_company.py - the input form for a PRIVATE company and the Inputs tab.

A private company is not in our database and has no share price. The user
types in a few numbers; everything else is filled in from the medians of the
industry (valuation/inputs.complete_inputs), and the app says what was filled in.

    private_company_form()                         # step 1: shows the form
    company, inputs = stored_private_company()     # steps 2 and 3: what was typed in

    inputs   the dict the valuation needs (valuation/inputs.py), money in full
             currency units
    company  a small dict in the shape the tabs expect from a listed company
             (name, currency, ...), so the same tabs can show the result

What the user types in (the minimum for a valuation):
    name, region, sector and industry      to find comparable listed companies
    a short description (optional)         for the similarity peers of the ML multiple
    revenue and EBITDA of the last 3 years for the growth forecast and the margin
    net debt (debt minus cash)             to get from enterprise value to equity value

HOW THE FORM REMEMBERS
The numbers of the last valuation are kept in st.session_state["private_form"]
(what the app remembers between two runs, see app.py) when the user presses
"Continue". The later steps use these stored numbers, and the form shows them
again when the user comes back to change something.
"""

import pandas as pd
import streamlit as st

from ui.data import completed_private_inputs, load_companies, private_default_assumptions
from ui.formatting import fmt_money, fmt_pct
from valuation.inputs import DEFAULT_CURRENCY_PER_REGION

REGIONS = ["Switzerland", "Europe", "US"]

# The example the form starts with, so the user can try the app right away.
EXAMPLE = {
    "name": "Example Machines AG",
    "region": "Switzerland",
    "sector": "Industrials",
    "industry": "Specialty Industrial Machinery",
    "description": "",
    "revenues": [80.0, 90.0, 100.0],            # in millions, oldest first
    "ebitdas": [12.0, 14.0, 15.0],
    "net_debt": 20.0,
}
YEAR_LABELS = ["2 years ago", "last year", "latest year"]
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


def position_of(value, options):
    """Where value is in the list of options (0 if it is not there)."""
    if value in options:
        return options.index(value)
    return 0


def private_company_form():
    """Show the form. "Continue" stores the numbers and goes to the next step."""
    companies = load_companies()
    stored = st.session_state.get("private_form")       # the numbers of the last valuation
    start = stored if stored is not None else EXAMPLE    # what the boxes show at first

    with st.container():
        # --- 1. Who is the company? ---------------------------------------------
        col_name, col_region = st.columns([2, 1])
        name = col_name.text_input("Name", start["name"])
        region = col_region.selectbox("Region", REGIONS, index=position_of(start["region"], REGIONS),
                                      help="We use it to set the currency and the risk-free interest rate.")
        currency = DEFAULT_CURRENCY_PER_REGION[region]

        # Sector and industry use the names of our database (Yahoo Finance), so
        # that listed companies of the same industry can be found as peers.
        col_sector, col_industry = st.columns(2)
        sectors = sorted(companies["sector"].dropna().unique())
        sector = col_sector.selectbox("Sector", sectors, index=position_of(start["sector"], sectors))
        industries = sorted(companies[companies["sector"] == sector]["industry"].dropna().unique())
        industry = col_industry.selectbox("Industry", industries,
                                          index=position_of(start["industry"], industries))
        description = st.text_area(
            "What does the company do? (optional, in English)", start["description"], height=80,
            help="Two or three sentences are enough. We compare them with the descriptions of the "
                 "listed companies to find the most similar ones as peers.")

        # --- 2. The numbers --------------------------------------------------------
        st.markdown(f"**Figures in millions of {currency}**")
        revenues, ebitdas = [], []
        revenue_columns = st.columns(3)
        ebitda_columns = st.columns(3)
        for position, label in enumerate(YEAR_LABELS):
            revenue = revenue_columns[position].number_input(
                f"Revenue, {label}", min_value=0.1, value=float(start["revenues"][position]), step=1.0)
            ebitda = ebitda_columns[position].number_input(
                f"EBITDA, {label}", value=float(start["ebitdas"][position]), step=1.0)
            revenues.append(revenue)
            ebitdas.append(ebitda)
        col_debt, col_button = st.columns([1, 2])
        net_debt = col_debt.number_input("Net debt (debt minus cash)", value=float(start["net_debt"]), step=1.0,
                                         help="Type a negative number if the company has more cash than debt.")
        col_button.write("")                # moves the button down to the height of the box
        col_button.write("")
        if col_button.button("Continue", type="primary"):
            typed = {"name": name, "region": region, "sector": sector, "industry": industry,
                     "description": description, "revenues": revenues, "ebitdas": ebitdas,
                     "net_debt": net_debt}
            if typed != stored:
                # New figures give new baselines, so own assumption values start again.
                st.session_state["assumptions"]["PRIVATE"] = {}
            st.session_state["private_form"] = typed
            st.session_state["private_step"] = 2
            st.rerun()                  # run the app again right away: step 2 is shown


def stored_private_company():
    """(company dict for the tabs, inputs dict for the valuation) from the stored form."""
    stored = st.session_state["private_form"]

    # The inputs dict of the valuation (money in full units, not millions).
    inputs = {
        "name": stored["name"],
        "region": stored["region"],
        "sector": stored["sector"],
        "industry": stored["industry"],
        "revenue_history": [value * MILLION for value in stored["revenues"]],
        "ebitda_history": [value * MILLION for value in stored["ebitdas"]],
        "net_debt": stored["net_debt"] * MILLION,
    }
    if stored["description"].strip():
        inputs["description"] = stored["description"].strip()

    # The tabs were written for a listed company (one row of companies.csv).
    # This dict has the fields they read. "PRIVATE" stands in for the ticker.
    company = {
        "ticker": "PRIVATE",
        "name": stored["name"],
        "financial_currency": DEFAULT_CURRENCY_PER_REGION[stored["region"]],
        "enterprise_value": None,               # no share price, so no market value
        "is_bank_or_insurance": False,
        "default_assumptions": private_default_assumptions(inputs),
    }
    return company, inputs


def show_inputs(inputs):
    """The Inputs tab: what the valuation uses, and which numbers were filled in for the user."""
    st.subheader("What goes into the valuation")
    st.caption("These are the figures our valuation works with: the ones you typed in, plus a few "
               "we had to estimate.")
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
    st.markdown("**What we filled in for you.** You didn't type these in, so we estimated them, "
                "mostly from listed companies of the same industry. You can change them under "
                "*All assumptions*:")
    for text in complete["filled_in"]:
        # Replace the internal names by readable ones.
        for internal_name, readable in READABLE_NAMES.items():
            text = text.replace(internal_name, readable)
        st.markdown(f"- {text}")
    st.caption("A private company has no share price, so we can't show a 52-week range. We also use "
               "a total beta for it (see the DCF tab), because its owner can't spread the risk the "
               "way the shareholders of a listed company can.")
