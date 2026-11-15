# AI notice: Created with the assistance of Claude Code (Anthropic, Claude Opus 5.5).
# Reviewed and adapted by the project team.
"""
tab_overview.py - the "Overview" tab: key figures of the chosen company.

For now it shows who the company is (name, ticker, sector, region). The
financial key figures (revenue, EBITDA, margin, net debt, market value,
enterprise value) are added in a later step, so the user can check the
inputs before looking at the valuation.
"""

import streamlit as st


def render(company):
    """Fill the Overview tab. company: one row of companies.csv as a dict (see ui/sidebar.py)."""
    st.subheader(company["name"])
    st.caption(f"Ticker {company['ticker']} · {company['country']} · listed on {company['exchange']}")

    # Three small "cards" next to each other.
    col_sector, col_industry, col_region = st.columns(3)
    col_sector.metric("Sector", company["sector"])
    col_industry.metric("Industry", company["industry"])
    col_region.metric("Region", company["region"])

    st.info("Under construction: the financial key figures will appear here.")
