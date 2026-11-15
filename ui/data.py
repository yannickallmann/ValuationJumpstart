# AI notice: Created with the assistance of Claude Code (Anthropic, Claude Opus 5.5).
# Reviewed and adapted by the project team.
"""
data.py - loads the data and the model results the app needs, with caching.

Streamlit runs the whole app script again after every click (see app.py).
Without caching, the database would be read from disk again each time, which
makes the app slow. The decorator @st.cache_data remembers the result of a
function for each input: the first call (e.g. for "AAPL") computes it, every
later call with the same input gets the saved copy instantly.
"""

import json

import streamlit as st

import config
from data_pipeline import load_data
from ml.predict_growth import inputs_from_database, predict_growth

# Report of the last training run of the growth model (test errors etc.).
GROWTH_REPORT_FILE = config.PROJECT_ROOT / "models" / "growth_model_report.json"


@st.cache_data(show_spinner="Loading the company database ...")
def load_companies():
    """All companies of the database (companies.csv), one row per company, sorted by name."""
    companies = load_data.load_companies()
    return companies.sort_values("name").reset_index(drop=True)


def company_label(company):
    """Text shown in the company list, e.g. "Apple Inc. (AAPL)"."""
    return f"{company['name']} ({company['ticker']})"


@st.cache_data(show_spinner="Forecasting revenue growth ...")
def growth_forecast(ticker):
    """Growth forecast of the ML growth model for a listed company.

    Returns (inputs, result):
        inputs: what the model gets (revenue_history oldest -> newest,
                base_fiscal_year, currency, ...), see ml/growth_features.py
        result: growth_3y, growth_low, growth_high, path, warning, ...,
                see ml/predict_growth.py
    Raises ValueError if the company has no usable revenue in the database.
    """
    inputs = inputs_from_database(ticker)
    return inputs, predict_growth(inputs)


@st.cache_data
def load_growth_report():
    """The report of the last training run of the growth model (a dict)."""
    with open(GROWTH_REPORT_FILE, encoding="utf-8") as file:
        return json.load(file)
