# AI notice: Created with the assistance of Claude Code (Anthropic, Claude Opus 5.5).
# Reviewed and adapted by the project team.
"""
tab_growth.py - the "Growth (ML)" tab: the revenue growth forecast.

Uses the growth model of the project (ml/predict_growth.py, explained in
docs/ml_growth_model.md). It forecasts the average yearly revenue growth of
the next 3 years with a 10%-90% range, and a 5-year growth path for the DCF.
"""

import streamlit as st


def render(company):
    """Fill the Growth tab (placeholder until the company input exists).

    company: the chosen company (dict, see ui/sidebar.py); not used yet.
    """
    st.subheader("Revenue growth forecast (machine learning)")
    st.caption("Average yearly revenue growth over the next 3 years, with a range.")
    st.info("Under construction: the growth forecast will appear here.")
