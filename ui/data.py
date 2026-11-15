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

import pandas as pd
import streamlit as st

import config
from data_pipeline import load_data
from ml.peer_groups import fiscal_year_multiples
from ml.predict_growth import inputs_from_database, predict_growth
from ml.predict_peer import adjusted_multiple

# Reports of the last training runs (test errors etc.) of the two ML models.
GROWTH_REPORT_FILE = config.PROJECT_ROOT / "models" / "growth_model_report.json"
PEER_REPORT_FILE = config.PROJECT_ROOT / "models" / "peer_models_report.json"


@st.cache_data(show_spinner="Loading the company database ...")
def load_companies():
    """All companies of the database (companies.csv), one row per company, sorted by name."""
    companies = load_data.load_companies()
    return companies.sort_values("name").reset_index(drop=True)


@st.cache_data(show_spinner="Loading the fiscal-year figures ...")
def load_fiscal_year_figures():
    """Revenue and EBITDA of the LAST FISCAL YEAR of every company, indexed by ticker.

    Uses fiscal_year_multiples of the peer model (ml/peer_groups.py), so the
    app shows exactly the figures the models work with: columns "revenue",
    "ebitda" (in the reporting currency of the company, the currency of
    enterprise_value) and "multiples_fiscal_year" (the year).
    """
    table = fiscal_year_multiples(
        load_data.load_companies(), load_data.load_multiples_history(), load_data.load_fx()
    )
    return table.set_index("ticker")


def fiscal_year_figures(ticker):
    """(fiscal year, revenue, EBITDA) of the last fiscal year of one company; None if missing."""
    table = load_fiscal_year_figures()
    if ticker not in table.index:
        return None, None, None
    row = table.loc[ticker]
    year = row["multiples_fiscal_year"]
    year = int(year) if pd.notna(year) else None        # NaN (missing) -> None
    return year, row["revenue"], row["ebitda"]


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


@st.cache_data(show_spinner="Finding peers and adjusting the multiple ...")
def peer_multiple(ticker, metric, peer_method):
    """Peer median + ML-adjusted multiple for a listed company (ml/predict_peer.py).

    metric: "ev_ebitda" or "ev_revenue".
    peer_method: "similarity" (companies with a similar business description
    and financial profile) or "industry" (same industry, else same sector).
    Returns the result dict of adjusted_multiple: peer_median, adjusted,
    low, high, actual_multiple, peers, contributions, warnings, ...
    The first call takes a few seconds (the text model is loaded), later
    calls for the same inputs are instant.
    """
    return adjusted_multiple(ticker, metric=metric, peer_method=peer_method)


@st.cache_data
def load_peer_report():
    """The report of the last training run of the peer models (a dict)."""
    with open(PEER_REPORT_FILE, encoding="utf-8") as file:
        return json.load(file)
