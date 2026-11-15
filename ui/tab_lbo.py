# AI notice: Created with the assistance of Claude Code (Anthropic, Claude Opus 5.5).
# Reviewed and adapted by the project team.
"""
tab_lbo.py - the "LBO" tab: leveraged buyout valuation.

The LBO module itself is not built yet. When it exists, this tab will show
the maximum price a private equity investor can pay to reach an IRR of 20%
and 25% (the low and high value of the LBO bar), with the debt schedule,
IRR and MOIC.
"""

import streamlit as st


def render(company):
    """Fill the LBO tab (placeholder: the LBO module does not exist yet).

    company: the chosen company (dict, see ui/sidebar.py); not used yet.
    """
    st.subheader("Leveraged buyout (LBO)")
    st.caption("Maximum price a private equity investor can pay for a 20-25% return.")
    st.info("Coming soon: the LBO module is not built yet.")
