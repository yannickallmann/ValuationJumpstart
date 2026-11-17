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

What the user types in. The form starts empty.
  Required (the minimum for a valuation):
    name, region, sector and industry      to find comparable listed companies
    revenue and EBITDA of the latest year  the basis of every method
    net debt (debt minus cash)             to get from enterprise value to equity value
  Optional (the valuation gets better):
    revenue and EBITDA of the 2 years      for the growth forecast (without them the
    before                                 growth model uses the industry's growth)
    a short description                    for the similarity peers of the ML multiple
"Continue" checks the form (missing_fields) and lists what is still missing.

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
from ui.style import hint
from valuation.inputs import DEFAULT_CURRENCY_PER_REGION

REGIONS = ["Switzerland", "Europe", "US"]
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

# An empty form (used the first time; afterwards the form shows what was typed in last).
EMPTY_FORM = {
    "name": "", "region": None, "sector": None, "industry": None, "description": "",
    "revenues": [None, None, None],             # in millions, oldest first
    "ebitdas": [None, None, None],
    "net_debt": None,
}


def position_of(value, options):
    """Where value is in the list of options (None = nothing chosen yet)."""
    if value in options:
        return options.index(value)
    return None


def missing_fields(typed):
    """The problems of the typed-in form, as a list of texts (empty list = all fine).

    Required: name, region, sector, industry, revenue and EBITDA of the latest
    year, net debt. The two older years are optional, but a year counts only
    with both revenue and EBITDA, and "2 years ago" only together with "last year".
    """
    problems = []
    for key, label in [("name", "Name"), ("region", "Region"), ("sector", "Sector"),
                       ("industry", "Industry"), ("net_debt", "Net debt")]:
        if typed[key] is None or typed[key] == "":
            problems.append(f"{label} is missing.")
    if typed["revenues"][2] is None or typed["ebitdas"][2] is None:
        problems.append("Revenue and EBITDA of the latest year are missing.")
    for position, label in enumerate(YEAR_LABELS):
        revenue, ebitda = typed["revenues"][position], typed["ebitdas"][position]
        if revenue is not None and revenue <= 0:
            problems.append(f"Revenue, {label}, must be more than 0.")
        if position < 2 and (revenue is None) != (ebitda is None):
            problems.append(f"For {label}, please give both revenue and EBITDA (or neither).")
    if typed["revenues"][0] is not None and typed["revenues"][1] is None:
        problems.append("If you give the figures of 2 years ago, please also give last year's.")
    return problems


def private_company_form():
    """Show the form. "Continue" checks it, stores the numbers and goes to the next step."""
    companies = load_companies()
    stored = st.session_state.get("private_form")       # the numbers of the last valuation
    start = stored if stored is not None else EMPTY_FORM

    # --- 1. Required ---------------------------------------------------------------
    # Required fields have a red star in their label (":red[*]" is how Streamlit colours text).
    col_name, col_region = st.columns([2, 1])
    name = col_name.text_input("Name :red[*]", start["name"], placeholder="e.g. Muster AG")
    region = col_region.selectbox("Region :red[*]", REGIONS, index=position_of(start["region"], REGIONS),
                                  placeholder="Choose a region",
                                  help="We use it to set the currency and the risk-free interest rate.")

    # Sector and industry use the names of our database (Yahoo Finance), so
    # that listed companies of the same industry can be found as peers.
    col_sector, col_industry = st.columns(2)
    sectors = sorted(companies["sector"].dropna().unique())
    sector = col_sector.selectbox("Sector :red[*]", sectors, index=position_of(start["sector"], sectors),
                                  placeholder="Choose a sector")
    industries = []
    if sector is not None:
        industries = sorted(companies[companies["sector"] == sector]["industry"].dropna().unique())
    if sector is None:
        industry_placeholder = "Choose the sector first"
    else:
        industry_placeholder = "Choose an industry"
    industry = col_industry.selectbox("Industry :red[*]", industries, index=position_of(start["industry"], industries),
                                      placeholder=industry_placeholder, disabled=sector is None)

    currency = "the local currency"
    if region is not None:
        currency = DEFAULT_CURRENCY_PER_REGION[region]
    hint(f"All figures in millions of {currency}.")
    col_revenue, col_ebitda, col_debt = st.columns(3)
    revenue_latest = col_revenue.number_input("Revenue, latest year :red[*]", value=start["revenues"][2],
                                              min_value=0.0, step=1.0, placeholder="e.g. 100")
    ebitda_latest = col_ebitda.number_input("EBITDA, latest year :red[*]", value=start["ebitdas"][2], step=1.0,
                                            placeholder="e.g. 15")
    net_debt = col_debt.number_input("Net debt (debt minus cash) :red[*]", value=start["net_debt"], step=1.0,
                                     placeholder="e.g. 20",
                                     help="Type a negative number if the company has more cash than debt.")

    # --- 2. Optional (no star) ----------------------------------------------------------
    older_years_help = ("With the two years before, our growth model can see how the company developed. "
                        "Without them it uses the typical growth of the industry.")
    revenue_columns = st.columns(2)
    ebitda_columns = st.columns(2)
    older_revenues, older_ebitdas = [], []
    for position, label in enumerate(YEAR_LABELS[:2]):
        older_revenues.append(revenue_columns[position].number_input(
            f"Revenue, {label}", value=start["revenues"][position], min_value=0.0, step=1.0,
            help=older_years_help))
        older_ebitdas.append(ebitda_columns[position].number_input(
            f"EBITDA, {label}", value=start["ebitdas"][position], step=1.0, help=older_years_help))
    description = st.text_area(
        "What does the company do? (in English)", start["description"], height=80,
        placeholder="e.g. We build packaging machines for the food industry and sell them worldwide.",
        help="Two or three sentences are enough. We compare them with the descriptions of the "
             "listed companies to find the most similar ones as peers.")

    # --- 3. Continue ---------------------------------------------------------------------
    typed = {"name": name.strip(), "region": region, "sector": sector, "industry": industry,
             "description": description, "revenues": older_revenues + [revenue_latest],
             "ebitdas": older_ebitdas + [ebitda_latest], "net_debt": net_debt}
    if st.button("Continue", type="primary"):
        problems = missing_fields(typed)
        if problems:
            st.error("Please complete the form:\n\n- " + "\n- ".join(problems))
            return
        if typed != stored:
            # New figures give new baselines, so own assumption values start again.
            st.session_state["assumptions"]["PRIVATE"] = {}
        st.session_state["private_form"] = typed
        st.session_state["private_step"] = 2
        st.rerun()                  # run the app again right away: step 2 is shown


def stored_private_company():
    """(company dict for the tabs, inputs dict for the valuation) from the stored form."""
    stored = st.session_state["private_form"]

    # Only the years with figures (the two older years are optional), oldest first.
    revenue_history, ebitda_history = [], []
    for revenue, ebitda in zip(stored["revenues"], stored["ebitdas"]):
        if revenue is not None and ebitda is not None:
            revenue_history.append(revenue * MILLION)
            ebitda_history.append(ebitda * MILLION)

    # The inputs dict of the valuation (money in full units, not millions).
    inputs = {
        "name": stored["name"],
        "region": stored["region"],
        "sector": stored["sector"],
        "industry": stored["industry"],
        "revenue_history": revenue_history,
        "ebitda_history": ebitda_history,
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
