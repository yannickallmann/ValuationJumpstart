# AI notice: Created with the assistance of Claude Code (Anthropic).
# Reviewed and adapted by the project team.
"""
pick_company.py - step 1 of the "listed company" screen: which company should be valued?

    company = pick_company()     # one row of companies.csv as a dict, or None
    company = company_of(ticker) # the same dict for a ticker we already know

The box starts EMPTY: nothing is valued before the user has chosen a company.
Typing in the box searches the list by name or ticker. The dict is handed to
every tab, so all tabs show the same company.

Each company is in the list once: a second share class (GOOG next to GOOGL)
or a second listing on another exchange (AMRZ in New York next to AMRZ.SW in
Zurich) is left out, see is_primary_listing in data_pipeline/process.py and
data_pipeline/load_data.py. company_of() still finds every ticker.
"""

import streamlit as st

from ui.data import company_label, load_companies

# Choices of the region filter ("All" = no filter).
REGIONS = ["All", "US", "Europe", "Switzerland"]


def company_of(ticker):
    """The row of companies.csv of a ticker, as a dict."""
    companies = load_companies()
    return companies[companies["ticker"] == ticker].iloc[0].to_dict()


def pick_company():
    """Show the region filter and the company list; return the chosen company (dict) or None."""
    companies = load_companies()
    # Each company once: only its primary listing (see the top of this file).
    companies = companies[companies["is_primary_listing"] == True]
    col_region, col_company = st.columns([1, 3])

    # 1. Optional region filter: makes the long list of companies shorter.
    #    key=...: Streamlit keeps the choice in st.session_state under this
    #    name, and the screener can set it ("Open the valuation" button).
    region = col_region.selectbox("Region", REGIONS, key="region_filter",
                                  help="If you want a shorter list, show only the companies of one region.")
    if region != "All":
        companies = companies[companies["region"] == region]

    # 2. The company list. The options are the tickers (unique), the text the
    #    user sees is "Name (TICKER)".
    tickers = companies["ticker"].tolist()
    labels = {}
    for _, row in companies.iterrows():
        labels[row["ticker"]] = company_label(row)
    # A remembered company that is not in the (filtered) list any more: forget it.
    if "listed_ticker" in st.session_state and st.session_state["listed_ticker"] not in tickers:
        del st.session_state["listed_ticker"]
    # Coming back to this step: show the company that was chosen before.
    if "listed_ticker" not in st.session_state and st.session_state.get("company_ticker") in tickers:
        st.session_state["listed_ticker"] = st.session_state["company_ticker"]
    # index=None: the box starts empty and shows the placeholder text.
    ticker = col_company.selectbox(
        f"Company ({len(tickers):,} in the list)", tickers, index=None, key="listed_ticker",
        format_func=labels.get, placeholder="Type a name or ticker, e.g. Nestlé or AAPL",
    )
    if ticker is None:
        return None
    company = companies[companies["ticker"] == ticker].iloc[0].to_dict()

    # 3. Banks and insurers stay in the list, but the valuation methods of
    #    this app (EV/EBITDA, DCF of free cash flows) do not fit them.
    if company.get("is_bank_or_insurance"):
        st.warning(
            "This is a financial company (a bank, insurer, lender or investment holding). Our "
            "enterprise value multiples and our cash flow DCF don't really fit such companies, and "
            "we trained our ML models without them, so please don't rely on the results for it."
        )
    return company
