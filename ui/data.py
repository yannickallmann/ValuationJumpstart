# AI notice: Created with the assistance of Claude Code (Anthropic, Claude Opus 5.5).
# Reviewed and adapted by the project team.
"""
data.py - loads the data the app needs, with caching.

Streamlit runs the whole app script again after every click (see app.py).
Without caching, the database would be read from disk again each time, which
makes the app slow. The decorator @st.cache_data remembers the result of a
function: the first call reads the file, every later call gets the saved
copy instantly.
"""

import streamlit as st

from data_pipeline import load_data


@st.cache_data(show_spinner="Loading the company database ...")
def load_companies():
    """All companies of the database (companies.csv), one row per company, sorted by name."""
    companies = load_data.load_companies()
    return companies.sort_values("name").reset_index(drop=True)


def company_label(company):
    """Text shown in the company list, e.g. "Apple Inc. (AAPL)"."""
    return f"{company['name']} ({company['ticker']})"
