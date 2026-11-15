# AI notice: Created with the assistance of Claude Code (Anthropic, Claude Opus 5.5).
# Reviewed and adapted by the project team.
"""
tab_dcf.py - the "DCF" tab: discounted cash flow valuation.

The DCF module itself is not built yet. When it exists, this tab will show
the cash flow projection (using the growth path of the ML growth model), the
WACC (using the adjusted beta of the peer model) and the WACC / terminal
growth sensitivity table that gives the low and high value of the DCF bar.
"""

import streamlit as st


def render(company):
    """Fill the DCF tab (placeholder: the DCF module does not exist yet).

    company: the chosen company (dict, see ui/sidebar.py); not used yet.
    """
    st.subheader("Discounted cash flow (DCF)")
    st.caption("Value of the future free cash flows, discounted to today.")
    st.info("Coming soon: the DCF module is not built yet.")
