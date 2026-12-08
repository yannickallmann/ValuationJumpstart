# AI notice: Created with the assistance of Claude Code (Anthropic).
# Reviewed and adapted by the project team.
"""
private_company.py - the input form for a PRIVATE company and the Inputs tab.

A private company is not in our database and has no share price. The user
types in the figures of the company; whatever is left empty is filled in from
the medians of the industry (valuation/inputs.complete_inputs), and the app
says what was filled in.

    private_company_form()                         # step 1: the page title "Company figures",
                                                   # a short intro and the form
    company, inputs = stored_private_company()     # steps 2 and 3: what was typed in

    inputs   the dict the valuation needs (valuation/inputs.py), money in full
             currency units
    company  a small dict in the shape the tabs expect from a listed company
             (name, currency, ...), so the same tabs can show the result

What the user types in. The form starts empty; required fields have a red star.
  1. The company      name*, region*, currency, sector*, industry*, description
                      (the description finds the most similar listed companies)
  2. Revenue and      revenue* and EBITDA* of the latest year; the 3 years before
     EBITDA           are optional (the growth model learns from the past growth)
  3. Latest year      D&A, capex, increase in working capital, tax rate, interest
                      expense, net income (optional: else the industry median)
  4. Balance sheet    debt*, cash*, minority interest, total assets
"Continue" checks the form (missing_fields) and lists what is still missing.
Each part has a title (form_section) with its explanation behind the "?".

HOW THE FORM REMEMBERS
The numbers of the last valuation are kept in st.session_state["private_form"]
(what the app remembers between two runs, see app.py) when the user presses
"Continue". The later steps use these stored numbers, and the form shows them
again when the user comes back to change something.
"""

import pandas as pd
import streamlit as st

from data_pipeline import load_data
from ui.data import completed_private_inputs, load_companies, private_default_assumptions
from ui.formatting import fmt_about, fmt_money, fmt_pct
from ui.style import RED, hint
from valuation.inputs import DEFAULT_CURRENCY_PER_REGION

REGIONS = ["Switzerland", "Europe", "US"]
YEAR_LABELS = ["3 years ago", "2 years ago", "last year", "latest year"]     # oldest first
MILLION = 1e6
STAR = " :red[*]"           # required fields: Streamlit shows ":red[*]" as a red star

# Shown in grey in the empty description field; it disappears as soon as the user types.
DESCRIPTION_PLACEHOLDER = (
    "What makes a good description: write 3 to 5 sentences in English, like the company profile "
    "on a stock exchange website. Say WHAT you sell, using the usual words of your industry "
    "(e.g. \"packaging machines\", \"contract manufacturing\", \"veterinary clinics\"), WHO your "
    "customers are (consumers, hospitals, car makers, ...), HOW you earn money (one-off sales, "
    "subscriptions, service contracts) and WHERE you sell. Leave out marketing words like "
    "\"leading\" or \"innovative\" and your brand names: every company uses them, so they don't "
    "help us find similar companies.")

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
    "name": "", "region": None, "currency": None, "sector": None, "industry": None, "description": "",
    "revenues": [None, None, None, None],           # in millions, oldest first (see YEAR_LABELS)
    "ebitdas": [None, None, None, None],
    "depreciation": None, "capex": None, "nwc_increase": None, "tax_rate": None,
    "interest_expense": None, "net_income": None,
    "debt": None, "cash": None, "minority_interest": None, "total_assets": None,
}


# The titles of the parts of the form ("Basics", ...): a little bigger and brighter than the
# labels of the fields below them, with little space above and below. Each title sits in a
# container whose key starts with "form_section_"; the CSS finds them by that start.
# The container that holds this CSS is hidden, so it takes no space on the page.
FORM_CSS = """
<style>
.st-key-form_css { display: none; }
[class*="st-key-form_section_"] h3 { padding: 0.25rem 0 0 0; }
</style>
"""

# Extra space (in pixels) above the title of every part except the first.
SECTION_GAP = 16


def form_section(number, text, help_text):
    """The title of one part of the form, with its explanation behind the "?"."""
    if number > 1:
        st.space(SECTION_GAP)
    with st.container(key=f"form_section_{number}"):
        st.subheader(text, anchor=False, help=help_text)


def position_of(value, options):
    """Where value is in the list of options (None = nothing chosen yet)."""
    if value in options:
        return options.index(value)
    return None


def money_input(column, label, value, required=False, negative_allowed=False, placeholder=None, help=None):
    """One number field in millions. Empty = None (then we use the industry median)."""
    if required:
        label = label + STAR
    min_value = 0.0
    if negative_allowed:
        min_value = None
    return column.number_input(label, value=value, min_value=min_value, step=1.0,
                               placeholder=placeholder, help=help)


def missing_fields(typed):
    """The problems of the typed-in form, as a list of texts (empty list = all fine).

    Required: name, region, sector, industry, revenue and EBITDA of the latest
    year, debt and cash. The older years are optional, but a year counts only
    with both revenue and EBITDA, and there must be no gap between the years.
    """
    problems = []
    for key, label in [("name", "Name"), ("region", "Region"), ("sector", "Sector"),
                       ("industry", "Industry"), ("debt", "Debt"), ("cash", "Cash")]:
        if typed[key] is None or typed[key] == "":
            problems.append(f"{label} is missing.")
    if typed["revenues"][-1] is None or typed["ebitdas"][-1] is None:
        problems.append("Revenue and EBITDA of the latest year are missing.")
    for position, label in enumerate(YEAR_LABELS):
        revenue, ebitda = typed["revenues"][position], typed["ebitdas"][position]
        if revenue is not None and revenue <= 0:
            problems.append(f"Revenue, {label}, must be more than 0.")
        if position < len(YEAR_LABELS) - 1:
            if (revenue is None) != (ebitda is None):
                problems.append(f"For {label}, please give both revenue and EBITDA (or neither).")
            # No gaps: a year needs the year after it (e.g. "3 years ago" needs "2 years ago").
            if revenue is not None and typed["revenues"][position + 1] is None:
                problems.append(f"If you give the figures of {label}, please also give those of "
                                f"{YEAR_LABELS[position + 1]}.")
    if typed["tax_rate"] is not None and typed["tax_rate"] > 60:
        problems.append("The tax rate is in percent and should be at most 60.")
    return problems


def go_home():
    """The "Back" button: back to the start page."""
    st.session_state["screen"] = "home"


def private_company_form():
    """Show the form. "Continue" checks it, stores the numbers and goes to the next step."""
    companies = load_companies()
    stored = st.session_state.get("private_form")       # the numbers of the last valuation
    start = EMPTY_FORM
    if stored is not None and len(stored.get("revenues", [])) == len(YEAR_LABELS):
        start = stored

    # --- 0. Title and a short intro ------------------------------------------------------
    st.title("Company figures")
    hint(f'For companies that are not listed. Enter the details below. All figures are in millions of '
         f'the local currency; fields with <span style="color: {RED}">*</span> are required.')
    with st.container(key="form_css"):
        st.markdown(FORM_CSS, unsafe_allow_html=True)

    # --- 1. The company -------------------------------------------------------------
    form_section(1, "Basics",
                 "Who the company is. Sector and industry use the names of our database, so that we can "
                 "find listed companies of the same industry as peers.")
    col_name, col_region, col_currency = st.columns([2, 1, 1])
    name = col_name.text_input("Name" + STAR, start["name"], placeholder="e.g. Muster AG")
    region = col_region.selectbox("Region" + STAR, REGIONS, index=position_of(start["region"], REGIONS),
                                  placeholder="Choose a region",
                                  help="We use it for the risk-free interest rate and the default currency.")
    # The currencies we have an exchange rate for (the growth model needs revenue in USD).
    # "GBp" (UK pence) is only a quoting unit of share prices, not a currency of
    # financial statements, so it is left out.
    currencies = sorted(load_data.load_fx()["currency"].unique())
    if "GBp" in currencies:
        currencies.remove("GBp")
    currency_default = start["currency"]
    if currency_default is None and region is not None:
        currency_default = DEFAULT_CURRENCY_PER_REGION[region]
    currency = col_currency.selectbox("Currency", currencies, index=position_of(currency_default, currencies),
                                      placeholder="From the region",
                                      help="The currency of the figures below. Empty: the usual currency "
                                           "of the region.")

    # Sector and industry use the names of our database (Yahoo Finance), so
    # that listed companies of the same industry can be found as peers.
    col_sector, col_industry = st.columns(2)
    sectors = sorted(companies["sector"].dropna().unique())
    sector = col_sector.selectbox("Sector" + STAR, sectors, index=position_of(start["sector"], sectors),
                                  placeholder="Choose a sector")
    industries = []
    if sector is not None:
        industries = sorted(companies[companies["sector"] == sector]["industry"].dropna().unique())
    if sector is None:
        industry_placeholder = "Choose the sector first"
    else:
        industry_placeholder = "Choose an industry"
    industry = col_industry.selectbox("Industry" + STAR, industries, index=position_of(start["industry"], industries),
                                      placeholder=industry_placeholder, disabled=sector is None)
    description = st.text_area(
        "Business description", start["description"], height=170, placeholder=DESCRIPTION_PLACEHOLDER,
        help=f"We compare the description with those of {fmt_about(len(companies))} listed companies and take the most "
             "similar ones as peers for the ML multiple and the beta.")

    # --- 2. Revenue and EBITDA per year -----------------------------------------------
    if currency is not None:
        unit = currency
    elif region is not None:
        unit = DEFAULT_CURRENCY_PER_REGION[region]
    else:
        unit = "the local currency"
    form_section(2, "Revenue and EBITDA",
                 f"All figures in millions of {unit}. The latest year is required. With the years before, "
                 f"our growth model can see how the company developed; without them it uses the typical "
                 f"growth of the sector.")
    revenue_columns = st.columns(len(YEAR_LABELS))
    ebitda_columns = st.columns(len(YEAR_LABELS))
    revenues, ebitdas = [], []
    for position, label in enumerate(YEAR_LABELS):
        is_latest = position == len(YEAR_LABELS) - 1
        revenues.append(money_input(revenue_columns[position], f"Revenue, {label}", start["revenues"][position],
                                    required=is_latest))
        ebitdas.append(money_input(ebitda_columns[position], f"EBITDA, {label}", start["ebitdas"][position],
                                   required=is_latest, negative_allowed=True))

    # --- 3. More figures of the latest year (optional) ------------------------------
    form_section(3, "More figures of the latest year",
                 f"Optional, in millions of {unit} (the tax rate in %). What you leave empty, we take from "
                 f"listed companies of the same industry (the median), and the Inputs tab of the valuation "
                 f"lists it.")
    col_1, col_2, col_3 = st.columns(3)
    depreciation = money_input(col_1, "Depreciation and amortization (D&A)", start["depreciation"])
    capex = money_input(col_2, "Capex (investments)", start["capex"])
    nwc_increase = money_input(col_3, "Increase in working capital", start["nwc_increase"], negative_allowed=True,
                               help="Inventory plus receivables minus payables: how much more money was "
                                    "tied up in them than a year before. Negative if it went down.")
    col_4, col_5, col_6 = st.columns(3)
    tax_rate = col_4.number_input("Tax rate, %", value=start["tax_rate"], min_value=0.0, step=1.0,
                                  help="Taxes on profit divided by the profit before taxes.")
    interest_expense = money_input(col_5, "Interest expense", start["interest_expense"],
                                   help="Interest paid on the debt. Interest / debt gives the cost of debt "
                                        "in the WACC.")
    net_income = money_input(col_6, "Net income", start["net_income"], negative_allowed=True,
                             help="Profit after taxes. With total assets it gives the return on assets, "
                                  "which our peer model compares with the peers.")

    # --- 4. Balance sheet today ----------------------------------------------------------
    form_section(4, "Balance sheet today",
                 f"In millions of {unit}. Debt minus cash is the net debt, which we subtract from the "
                 f"enterprise value to get the value of the shares.")
    col_debt, col_cash, col_minority, col_assets = st.columns(4)
    debt = money_input(col_debt, "Debt", start["debt"], required=True,
                       help="Bank loans, bonds and leases. 0 if the company has no debt.")
    cash = money_input(col_cash, "Cash", start["cash"], required=True)
    minority_interest = money_input(col_minority, "Minority interest", start["minority_interest"],
                                    help="The part of subsidiaries that belongs to other owners. "
                                         "Empty = 0.")
    total_assets = money_input(col_assets, "Total assets", start["total_assets"])

    # --- 5. Continue ---------------------------------------------------------------------
    typed = {"name": name.strip(), "region": region, "currency": currency, "sector": sector,
             "industry": industry, "description": description, "revenues": revenues, "ebitdas": ebitdas,
             "depreciation": depreciation, "capex": capex, "nwc_increase": nwc_increase,
             "tax_rate": tax_rate, "interest_expense": interest_expense, "net_income": net_income,
             "debt": debt, "cash": cash, "minority_interest": minority_interest,
             "total_assets": total_assets}
    # "Back" and "Continue" side by side, like on the other pages.
    st.space(16)
    col_back, col_next, _ = st.columns([1, 1, 4])
    col_back.button("Back", on_click=go_home, width="stretch")
    if col_next.button("Continue", type="primary", width="stretch"):
        problems = missing_fields(typed)
        if problems:
            st.error("Please complete the form:\n\n- " + "\n- ".join(problems))
            return
        if typed != stored:
            # New figures give new baselines and new peers, so own assumption values
            # and own peers start again.
            st.session_state["assumptions"]["PRIVATE"] = {}
            st.session_state.get("peers", {}).pop("PRIVATE", None)
        st.session_state["private_form"] = typed
        st.session_state["private_step"] = 2
        st.rerun()                  # run the app again right away: step 2 is shown


def stored_private_company():
    """(company dict for the tabs, inputs dict for the valuation) from the stored form."""
    stored = st.session_state["private_form"]

    # Only the years with figures (the older years are optional), oldest first.
    revenue_history, ebitda_history = [], []
    for revenue, ebitda in zip(stored["revenues"], stored["ebitdas"]):
        if revenue is not None and ebitda is not None:
            revenue_history.append(revenue * MILLION)
            ebitda_history.append(ebitda * MILLION)
    latest_revenue = stored["revenues"][-1]         # in millions, like the other typed figures

    # The inputs dict of the valuation (money in full units, not millions).
    inputs = {
        "name": stored["name"],
        "region": stored["region"],
        "sector": stored["sector"],
        "industry": stored["industry"],
        "revenue_history": revenue_history,
        "ebitda_history": ebitda_history,
        "total_debt": stored["debt"] * MILLION,
        "cash": stored["cash"] * MILLION,
        "net_debt": (stored["debt"] - stored["cash"]) * MILLION,
    }
    if stored["currency"] is not None:
        inputs["currency"] = stored["currency"]
    if stored["description"].strip():
        inputs["description"] = stored["description"].strip()

    # Optional figures: only what was typed in. Empty ones are filled by
    # complete_inputs from the industry median (and listed in the Inputs tab).
    # The DCF works with ratios to revenue; the growth model also wants the amounts.
    if stored["depreciation"] is not None:
        inputs["da_pct_revenue"] = stored["depreciation"] / latest_revenue
        inputs["depreciation_amortization"] = stored["depreciation"] * MILLION
    if stored["capex"] is not None:
        inputs["capex_pct_revenue"] = stored["capex"] / latest_revenue
        inputs["capex"] = stored["capex"] * MILLION
    if stored["nwc_increase"] is not None:
        inputs["nwc_change_pct_revenue"] = stored["nwc_increase"] / latest_revenue
    if stored["tax_rate"] is not None:
        inputs["tax_rate"] = stored["tax_rate"] / 100           # typed in percent
    if stored["interest_expense"] is not None:
        inputs["interest_expense"] = stored["interest_expense"] * MILLION
        inputs["debt_for_interest"] = stored["debt"] * MILLION     # cost of debt = interest / debt (DCF)
    if stored["net_income"] is not None:
        inputs["net_income"] = stored["net_income"] * MILLION
    if stored["total_assets"] is not None:
        inputs["total_assets"] = stored["total_assets"] * MILLION
    if stored["minority_interest"] is not None:
        inputs["minority_interest"] = stored["minority_interest"] * MILLION

    currency = stored["currency"]
    if currency is None:
        currency = DEFAULT_CURRENCY_PER_REGION[stored["region"]]

    # The tabs were written for a listed company (one row of companies.csv).
    # This dict has the fields they read. "PRIVATE" stands in for the ticker.
    company = {
        "ticker": "PRIVATE",
        "name": stored["name"],
        "financial_currency": currency,
        "enterprise_value": None,               # no share price, so no market value
        "is_bank_or_insurance": False,
        "default_assumptions": private_default_assumptions(inputs),
        # For the Multiples tab, which finds the peers from these figures.
        "sector": stored["sector"],
        "industry": stored["industry"],
        "region": stored["region"],
        "private_inputs": inputs,
    }
    return company, inputs


def show_inputs(inputs):
    """The Inputs tab: what the valuation uses, and which numbers were filled in for the user."""
    st.subheader("What goes into the valuation")
    hint("The figures you typed in, plus the ones we had to estimate.")
    complete = completed_private_inputs(inputs)
    currency = complete["currency"]
    lines = [
        ("Sector / industry", f"{complete['sector']} / {complete['industry']}"),
        ("Currency", currency),
        ("Revenue, latest year", fmt_money(complete["revenue_history"][-1], currency)),
        ("EBITDA, latest year", fmt_money(complete["ebitda"], currency)),
        ("Debt", fmt_money(complete["total_debt"], currency)),
        ("Cash", fmt_money(complete["cash"], currency)),
        ("Net debt", fmt_money(complete["net_debt"], currency)),
        ("Risk-free rate (10-year government bond)", fmt_pct(complete["risk_free_rate"])),
        ("D&A (% of revenue)", fmt_pct(complete["da_pct_revenue"])),
        ("Capex (% of revenue)", fmt_pct(complete["capex_pct_revenue"])),
        ("Increase in working capital (% of revenue)", fmt_pct(complete["nwc_change_pct_revenue"])),
        ("Tax rate", fmt_pct(complete["tax_rate"])),
        ("Debt / equity", f"{complete['debt_to_equity']:.2f}"),
    ]
    st.dataframe(pd.DataFrame(lines, columns=["", "Value"]), hide_index=True, width="stretch")
    if complete["filled_in"]:
        st.markdown("**What we filled in for you.** You didn't type these in, so we estimated them, "
                    "mostly from listed companies of the same industry. You can change them under "
                    "*All assumptions*:")
        for text in complete["filled_in"]:
            # Replace the internal names by readable ones.
            for internal_name, readable in READABLE_NAMES.items():
                text = text.replace(internal_name, readable)
            st.markdown(f"- {text}")
    hint("A private company has no share price, so there is no 52-week range. We use a total beta for it "
         "(see the DCF tab), because its owner can't spread the risk like the shareholders of a listed "
         "company can.")
