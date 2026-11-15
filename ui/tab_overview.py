# AI notice: Created with the assistance of Claude Code (Anthropic, Claude Opus 5.5).
# Reviewed and adapted by Neil Ertl.
"""
tab_overview.py - the "Overview" tab: key figures of the chosen company.

Planned content: name, sector, region, revenue, EBITDA, margin, net debt,
market value and enterprise value (listed companies), so the user can check
the inputs before looking at the valuation.
"""

import streamlit as st


def render():
    """Fill the Overview tab (placeholder until the company input exists)."""
    st.subheader("Overview")
    st.caption("Key figures of the chosen company.")
    st.info("Under construction: the key figures will appear here.")
