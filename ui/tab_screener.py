"""
tab_screener.py - the Screener page: find companies by plain figures.

Everything here comes straight from our company database
(data/current/companies.csv, loaded with ui.data.load_companies). There is
no model and no score: the page only filters the figures we already have.

    1. short explanation
    2. "Which companies?": search by name, region, sector, industry
    3. the criteria: one card per criterion with a switch (st.toggle).
       A criterion that is switched off is ignored. A criterion that is
       switched on gets an "at least" and an "at most" box, filled with a
       sensible starting value (e.g. EV/EBITDA at most 12x).
    4. the result: "N of M companies match", a table with the active
       criteria as columns, and a button to value one of the companies.

Banks and insurers: enterprise value (EV) and EBITDA mean little for them
(their debt is their raw material, not financing). So the four EV / EBITDA
criteria are empty for banks and insurers, and switching one of them on
leaves them out. All other criteria (P/E, P/B, ROE, ...) work for them.
"""

import pandas as pd
import streamlit as st

from ui.data import load_companies
from ui.style import group_title, hint, source_tag

# ---------------------------------------------------------------------------
# The criteria
# ---------------------------------------------------------------------------
# One entry per criterion:
#   key      name of the column in the screening table (see screening_table below)
#   group    the group it is shown in
#   label    what the user sees, with the unit in brackets
#   unit     "bn" (USD billions), "x" (a multiple), "pct" (typed in percent: 15 = 15%)
#            or "beta" (a plain number)
#   lowest   starting value of the "at least" box when switched on (None = no limit)
#   highest  starting value of the "at most" box (None = no limit)
#   step     the step of the - and + of the boxes
#   help     explanation shown at the (?) of the switch
CRITERIA = [
    # --- Size and valuation ---
    {"key": "market_cap_bn", "group": "Size and valuation", "label": "Market cap (USD bn)",
     "unit": "bn", "lowest": 10.0, "highest": None, "step": 1.0,
     "help": "Market value of all shares, converted to US dollars so that all companies can be compared."},
    {"key": "pe", "group": "Size and valuation", "label": "P/E (x)",
     "unit": "x", "lowest": None, "highest": 20.0, "step": 1.0,
     "help": "Market cap / net income of the last 12 months. Only for companies with a profit."},
    {"key": "pb", "group": "Size and valuation", "label": "P/B (x)",
     "unit": "x", "lowest": None, "highest": 3.0, "step": 0.5,
     "help": "Market cap / book equity. Only for companies with a positive book equity. "
             "The usual multiple for banks and insurers."},
    {"key": "ev_ebitda", "group": "Size and valuation", "label": "EV/EBITDA (x)",
     "unit": "x", "lowest": None, "highest": 12.0, "step": 1.0,
     "help": "Enterprise value / EBITDA of the last 12 months. Only for a positive EBITDA. "
             "Empty for banks and insurers."},
    {"key": "ev_revenue", "group": "Size and valuation", "label": "EV/Revenue (x)",
     "unit": "x", "lowest": None, "highest": 3.0, "step": 0.5,
     "help": "Enterprise value / revenue of the last 12 months. Empty for banks and insurers."},
    # --- Growth and profitability ---
    {"key": "growth_1y", "group": "Growth and profitability", "label": "Revenue growth, last year (%)",
     "unit": "pct", "lowest": 5.0, "highest": None, "step": 1.0,
     "help": "Revenue of the last fiscal year compared with the year before."},
    {"key": "growth_3y", "group": "Growth and profitability", "label": "Revenue growth, 3-year average (%)",
     "unit": "pct", "lowest": 5.0, "highest": None, "step": 1.0,
     "help": "Average yearly revenue growth over the last 3 fiscal years (CAGR)."},
    {"key": "ebitda_margin", "group": "Growth and profitability", "label": "EBITDA margin (%)",
     "unit": "pct", "lowest": 15.0, "highest": None, "step": 1.0,
     "help": "EBITDA / revenue. Empty for banks and insurers."},
    {"key": "net_margin", "group": "Growth and profitability", "label": "Net margin (%)",
     "unit": "pct", "lowest": 10.0, "highest": None, "step": 1.0,
     "help": "Net income / revenue of the last 12 months."},
    {"key": "roe", "group": "Growth and profitability", "label": "Return on equity, ROE (%)",
     "unit": "pct", "lowest": 15.0, "highest": None, "step": 1.0,
     "help": "Net income / book equity."},
    {"key": "roa", "group": "Growth and profitability", "label": "Return on assets, ROA (%)",
     "unit": "pct", "lowest": 5.0, "highest": None, "step": 1.0,
     "help": "Net income / total assets."},
    # --- Debt, risk and share price ---
    {"key": "net_debt_ebitda", "group": "Debt, risk and share price", "label": "Net debt / EBITDA (x)",
     "unit": "x", "lowest": None, "highest": 3.0, "step": 0.5,
     "help": "(Debt - cash) / EBITDA. Below 0 means more cash than debt. Only for a positive EBITDA. "
             "Empty for banks and insurers."},
    {"key": "debt_equity", "group": "Debt, risk and share price", "label": "Debt / equity, book (x)",
     "unit": "x", "lowest": None, "highest": 1.5, "step": 0.5,
     "help": "Total debt / book equity."},
    {"key": "beta", "group": "Debt, risk and share price", "label": "Beta",
     "unit": "beta", "lowest": None, "highest": 1.0, "step": 0.1,
     "help": "How strongly the share moves with the market of its region (1 = like the market). "
             "Our own calculation from the last 5 years of monthly returns."},
    {"key": "below_high", "group": "Debt, risk and share price", "label": "Below 52-week high (%)",
     "unit": "pct", "lowest": 20.0, "highest": None, "step": 5.0,
     "help": "How far the share price is below its highest price of the last 52 weeks. "
             "0 = at the high, 30 = 30% below it."},
]
GROUPS = ["Size and valuation", "Growth and profitability", "Debt, risk and share price"]


# ---------------------------------------------------------------------------
# The numbers (plain calculations, no boxes on the page, so they are easy to test)
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def screening_table():
    """One row per company: the name filters and every criterion, in the unit the user sees.

    A figure that makes no sense (e.g. a P/E for a loss, an EV multiple for a
    bank) is left empty (NaN). A company with an empty value never passes a
    criterion that is switched on.
    """
    companies = load_companies()
    # Second share classes (e.g. GOOG next to GOOGL) would show the same company twice.
    companies = companies[companies["is_primary_listing"] == True].reset_index(drop=True)
    is_bank = companies["is_bank_or_insurance"] == True

    table = companies[["ticker", "name", "region", "sector", "industry"]].copy()
    table["is_bank"] = is_bank

    # Market cap, price, net income and debt are all in the same currency (the
    # currency of the annual report), so the ratios below need no conversion.
    market_cap = companies["market_cap"]
    net_income = companies["net_income"]
    revenue = companies["revenue_ttm"].where(companies["revenue_ttm"] > 0)
    has_ebitda = companies["ebitda_ttm"] > 0

    table["market_cap_bn"] = companies["market_cap_usd"] / 1e9

    # P/E only for a profit.
    table["pe"] = market_cap / net_income.where(net_income > 0)

    # P/B: the database has no book equity column, but ROE = net income / book equity,
    # so book equity = net income / ROE (the same two numbers the ROE was made of).
    book_equity = net_income / companies["roe"].where(companies["roe"] != 0)
    table["pb"] = market_cap / book_equity.where(book_equity > 0)

    # EV multiples: not for banks and insurers, not for a negative EV or EBITDA.
    table["ev_ebitda"] = companies["ev_ebitda"].where(has_ebitda & ~is_bank & (companies["ev_ebitda"] > 0))
    table["ev_revenue"] = companies["ev_revenue"].where(~is_bank & (companies["ev_revenue"] > 0))

    # Percent figures are stored as decimals (0.15) and shown in percent (15).
    table["growth_1y"] = companies["revenue_growth_1y"] * 100
    table["growth_3y"] = companies["revenue_cagr_3y"] * 100
    table["ebitda_margin"] = companies["ebitda_margin"].where(~is_bank) * 100
    table["net_margin"] = net_income / revenue * 100
    table["roe"] = companies["roe"] * 100
    table["roa"] = companies["roa"] * 100

    table["net_debt_ebitda"] = companies["net_debt_to_ebitda"].where(has_ebitda & ~is_bank)
    table["debt_equity"] = companies["debt_to_equity"]
    table["beta"] = companies["beta_regression"]

    high = companies["high_52w"].where(companies["high_52w"] > 0)
    table["below_high"] = (1 - companies["price"] / high) * 100
    return table


def name_filter(table, search, regions, sectors, industries, without_banks):
    """True/False per company: does it fit the name search, region, sector and industry?

    An empty search or list means "no filter".
    """
    keep = table["ticker"].notna()                  # start: every company passes
    if search.strip():
        text = search.strip().lower()
        keep &= (table["name"].str.lower().str.contains(text, regex=False, na=False)
                 | table["ticker"].str.lower().str.contains(text, regex=False, na=False))
    if regions:
        keep &= table["region"].isin(regions)
    if sectors:
        keep &= table["sector"].isin(sectors)
    if industries:
        keep &= table["industry"].isin(industries)
    if without_banks:
        keep &= ~table["is_bank"]
    return keep


def criterion_filter(values, lowest, highest):
    """True/False per company for one switched-on criterion. None = no limit on that side.

    A company without a value does not pass (we cannot say if it fits).
    """
    keep = values.notna()
    if lowest is not None:
        keep &= values >= lowest
    if highest is not None:
        keep &= values <= highest
    return keep


# ---------------------------------------------------------------------------
# The boxes on the page
# ---------------------------------------------------------------------------

def number_format(criterion):
    """How a number is shown in the table: '12.0x', '15.0%', '0.85', '10.0'."""
    if criterion["unit"] == "x":
        return "%.1fx"
    if criterion["unit"] == "pct":
        return "%.1f%%"
    if criterion["unit"] == "beta":
        return "%.2f"
    return "%.1f"


def name_boxes(table):
    """Search, region, sector, industry and banks; returns True/False per company."""
    col_search, col_region, col_sector, col_industry = st.columns(4)
    search = col_search.text_input("Search by name or ticker", "", placeholder="e.g. Nestle or NESN")
    regions = col_region.multiselect("Region", sorted(table["region"].dropna().unique()),
                                     placeholder="All regions")
    sectors = col_sector.multiselect("Sector", sorted(table["sector"].dropna().unique()),
                                     placeholder="All sectors")
    # Only the industries of the chosen sectors, so the list stays short.
    industries_to_choose = table["industry"]
    if sectors:
        industries_to_choose = table.loc[table["sector"].isin(sectors), "industry"]
    industries = col_industry.multiselect("Industry", sorted(industries_to_choose.dropna().unique()),
                                          placeholder="All industries")
    without_banks = st.toggle("Leave out banks and insurers", value=False,
                              help="EV/EBITDA, EV/Revenue, EBITDA margin and net debt / EBITDA are empty for "
                                   "banks and insurers, so switching one of them on leaves them out anyway.")
    return name_filter(table, search, regions, sectors, industries, without_banks)


def criterion_card(table, criterion):
    """One criterion: a switch, and when it is on, an "at least" and an "at most" box.

    Returns True/False per company, or None if the criterion is switched off.
    """
    key = criterion["key"]
    is_on = st.session_state.get(f"screen_on_{key}", False)
    filled = table[key].notna().sum()
    coverage = f"Data for {filled / len(table):.0%} of companies"

    # A switched-on card gets the indigo frame of a changed assumption
    # (the CSS for "st-key-changed_" is in ui/style.py).
    frame_key = f"changed_screen_{key}" if is_on else f"screen_{key}"
    with st.container(border=True, key=frame_key):
        st.toggle(criterion["label"], key=f"screen_on_{key}", help=criterion["help"])
        if not is_on:
            source_tag(coverage)
            return None
        # When a card is switched off, Streamlit forgets its boxes; switching it on
        # again starts from the starting values below.
        # The boxes show plain numbers; the unit is in the label of the switch.
        box_format = "%.2f" if criterion["unit"] == "beta" else "%.1f"
        col_low, col_high = st.columns(2, gap="small")
        lowest = col_low.number_input("at least", value=criterion["lowest"], step=criterion["step"],
                                      format=box_format, key=f"screen_low_{key}",
                                      placeholder="no limit")
        highest = col_high.number_input("at most", value=criterion["highest"], step=criterion["step"],
                                        format=box_format, key=f"screen_high_{key}",
                                        placeholder="no limit")
        source_tag(coverage)
    return criterion_filter(table[key], lowest, highest)


def switch_all_off():
    """Button "Switch all off": every criterion is ignored again."""
    for criterion in CRITERIA:
        st.session_state[f"screen_on_{criterion['key']}"] = False


def open_company(ticker):
    """Called when the button is pressed: switch to the valuation of this company.

    st.session_state remembers values between two runs of the app; the
    app (app.py) then shows the "listed company" flow with this company chosen.
    """
    st.session_state["screen"] = "listed"
    st.session_state["company_ticker"] = ticker
    st.session_state["listed_step"] = 2             # straight to the assumptions of this company


# ---------------------------------------------------------------------------
# The page
# ---------------------------------------------------------------------------

def render():
    """Fill the Screener page."""
    st.title("Stock screener")
    table = screening_table()

    # --- 1. Explanation -------------------------------------------------------------
    st.markdown(
        f"Since we already had a database of {len(table):,} listed companies, we added a simple screener "
        "on top of it. Switch on the criteria you care about and set the limits, for example EV/EBITDA at "
        "most 12x and a net margin of at least 10%. The list below updates at once, and any company in it "
        "can be valued with one click. The screener only uses the reported figures and market data from our "
        "database: there is no model and no score behind it."
    )
    hint("Percent figures are typed in percent (15 means 15%), multiples as x, the market cap in billions of "
         "US dollars. A company without data for a criterion you switched on is left out. Banks and insurers "
         "have no EV/EBITDA, EV/Revenue, EBITDA margin or net debt / EBITDA, because enterprise value methods "
         "don't fit them; use P/E, P/B and ROE for them.")

    # --- 2. Which companies? ------------------------------------------------------------
    group_title("Which companies? (optional, leave empty for all)")
    keep = name_boxes(table)

    # --- 3. The criteria ----------------------------------------------------------------
    active = []                                     # the criteria that are switched on
    with st.container(border=True):
        for group in GROUPS:
            group_title(group)
            columns = st.columns(3, gap="small")
            position = 0
            for criterion in CRITERIA:
                if criterion["group"] != group:
                    continue
                with columns[position % 3]:
                    passes = criterion_card(table, criterion)
                position += 1
                if passes is not None:
                    keep &= passes
                    active.append(criterion)
        st.button("Switch all off", on_click=switch_all_off, disabled=not active)

    # --- 4. The result ------------------------------------------------------------------
    found = table[keep].sort_values("market_cap_bn", ascending=False)
    group_title("Result")
    st.markdown(f"**{len(found):,} of {len(table):,} companies match.**")
    if not active:
        hint("No criterion is switched on yet, so every company that fits the name filters is listed.")
    if found.empty:
        st.warning("No company matches. Try wider limits, or switch a criterion off.")
        return
    show_results(found, active)


def show_results(found, active):
    """The table of the matching companies and the button to value one of them."""
    shown = found[["ticker", "name", "region", "sector", "industry", "market_cap_bn"]].copy()
    column_config = {
        "ticker": "Ticker", "name": "Company", "region": "Region", "sector": "Sector", "industry": "Industry",
        "market_cap_bn": st.column_config.NumberColumn("Market cap (USD bn)", format="%.1f"),
    }
    for criterion in active:
        key = criterion["key"]
        if key == "market_cap_bn":
            continue                                # always shown already
        shown[key] = found[key]
        column_config[key] = st.column_config.NumberColumn(criterion["label"], format=number_format(criterion))
    st.dataframe(shown, hide_index=True, width="stretch", height=460, column_config=column_config)
    st.caption("Sorted by market cap. Click a column title to sort by it. Figures of the last 12 months or "
               "the last fiscal year, prices of the last update of our database.")

    # --- Open one company in the valuation -------------------------------------------------
    labels = {}
    for _, row in found.iterrows():
        labels[row["ticker"]] = f"{row['name']} ({row['ticker']})"
    col_choice, col_button = st.columns([3, 1], vertical_alignment="bottom")
    chosen = col_choice.selectbox("Want to see one of them in detail?", list(labels), format_func=labels.get)
    col_button.button("Value this company", type="primary", on_click=open_company, args=(chosen,))
