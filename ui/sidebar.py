# AI notice: Created with the assistance of Claude Code (Anthropic, Claude Opus 5.5).
# Reviewed and adapted by the project team.
"""
sidebar.py - the input in the sidebar: which company should be valued?

The user picks a listed company from the database. (The form for a private
company is in ui/private_company.py.)

    company = select_company()     # one row of companies.csv as a dict
    company["ticker"], company["name"], company["sector"], ...

The dict is handed to every tab, so all tabs show the same company.
"""

import streamlit as st

from ui.data import company_label, load_companies

# The company that is selected when the app opens, so the user sees a
# result right away. Apple is also the example used in the model docs.
DEFAULT_TICKER = "AAPL"

# Choices of the region filter ("All" = no filter).
REGIONS = ["All", "US", "Europe", "Switzerland"]


def select_company():
    """Show the region filter and the company list; return the chosen company as a dict."""
    companies = load_companies()

    st.header("Company")

    # 1. Optional region filter: makes the list of about 2,250 companies shorter.
    region = st.selectbox("Region", REGIONS, key="region_filter",
                          help="Show only the companies of one region.")
    if region != "All":
        companies = companies[companies["region"] == region]

    # 2. The company list. The options are the tickers (unique), the text the
    #    user sees is "Name (TICKER)". Typing in the box searches the list.
    tickers = companies["ticker"].tolist()
    labels = {row["ticker"]: company_label(row) for _, row in companies.iterrows()}
    # st.session_state remembers the chosen company between two runs of the
    # app. The screener can set it too ("Open the valuation" button). If the
    # remembered company is not in the list (first run, or the region filter
    # removed it), we start with Apple or the first company.
    if st.session_state.get("listed_ticker") not in tickers:
        st.session_state["listed_ticker"] = DEFAULT_TICKER if DEFAULT_TICKER in tickers else tickers[0]
    ticker = st.selectbox(
        "Listed company",
        tickers,
        key="listed_ticker",
        format_func=labels.get,
        help="Type to search by name or ticker.",
    )

    company = companies[companies["ticker"] == ticker].iloc[0].to_dict()
    st.caption(f"{len(tickers):,} companies in the list.")

    # 3. Banks and insurers stay in the list, but the valuation methods of
    #    this app (EV/EBITDA, DCF of free cash flows) do not fit them.
    if company.get("is_bank_or_insurance"):
        st.warning(
            "This is a bank or insurer. Enterprise value multiples and a cash flow "
            "DCF are not meaningful for them, and the ML models were trained without "
            "them, so the results are not reliable."
        )
    return company
