# AI notice: Created with the assistance of Claude Code (Anthropic, Claude Opus 5.5).
# Reviewed and adapted by the project team.
"""
tab_football_field.py - the "Football Field" tab, the main result of the app.

A football field shows the value of the company according to several methods
as horizontal bars next to each other (all as Enterprise Value). Where many
bars overlap, the "fair" value probably lies.

Planned bars: 52-week range, industry multiple, ML-adjusted multiple, DCF,
LBO, plus the current Enterprise Value as a vertical line (listed companies).
Each valuation module delivers a low and a high value for its bar.
"""

import streamlit as st


def render(company):
    """Fill the Football Field tab (placeholder until the chart is built).

    company: the chosen company (dict, see ui/sidebar.py); not used yet.
    """
    st.subheader("Football Field")
    st.caption("The value of the company according to each method, as Enterprise Value.")
    st.info("Under construction: the football field chart will appear here.")
