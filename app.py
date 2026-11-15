# AI notice: Created with the assistance of Claude Code (Anthropic, Claude Opus 5.5).
# Reviewed and adapted by the project team.
"""
app.py - the Streamlit web app (start page of the project).

Start it from the project folder with:

    streamlit run app.py

Streamlit then opens the app in the browser. Every time the user changes
something (e.g. picks another company), Streamlit runs this whole file again
from top to bottom and redraws the page. That is how Streamlit works: there
is no "event loop" to program, the page is simply rebuilt.

What this file does:
    1. page settings and the title with the problem the app solves,
    2. the SIDEBAR (left): where the user chooses or types in a company,
    3. the TABS (main area): one tab per result. The Football Field (the
       main result) comes first, then the details of each method.

This file only builds the frame. The content of each tab lives in its own
small file in the folder ui/ (e.g. ui/tab_growth.py), so every file stays
short, and a new method (DCF, LBO) only needs its own tab file.
See docs/streamlit_app.md for the structure and docs/app_development_log.md
for how the app was built step by step.
"""

import streamlit as st

from ui import (
    tab_dcf,
    tab_football_field,
    tab_growth,
    tab_lbo,
    tab_multiples,
    tab_overview,
)
from ui.sidebar import select_company

# ---------------------------------------------------------------------------
# Page settings
# ---------------------------------------------------------------------------

# Must be the first Streamlit command. "wide" uses the full browser width,
# which the football field chart and the tables need.
st.set_page_config(page_title="Automatic Business Valuation", layout="wide")

# ---------------------------------------------------------------------------
# Title and problem statement (course requirement 1: the problem is stated)
# ---------------------------------------------------------------------------

st.title("Automatic Business Valuation")
st.markdown(
    "**What is this company worth?** In investment banking and private equity, "
    "a company is valued with several methods, shown side by side as a "
    "*football field*. Doing this in Excel takes hours. This app builds it in "
    "seconds for a listed company (from our database of about 2,250 US, "
    "European and Swiss companies) or for a private company whose numbers you "
    "type in. Machine learning forecasts the revenue growth and adjusts the "
    "peer multiple to the company."
)

# ---------------------------------------------------------------------------
# Sidebar: the input (which company?)
# ---------------------------------------------------------------------------

# The chosen company (one row of the database as a dict) is handed to every
# tab, so all tabs show the same company. The manual input for a private
# company is added later.
with st.sidebar:
    company = select_company()

# ---------------------------------------------------------------------------
# Main area: one tab per result
# ---------------------------------------------------------------------------

# The order follows the logic of the valuation: the main result first, then
# the details in the order they build on each other (growth feeds the
# multiples and the DCF; the multiple can later be the exit multiple of the LBO).
tabs = st.tabs(["Football Field", "Overview", "Growth (ML)", "Multiples (ML)", "DCF", "LBO"])

with tabs[0]:
    tab_football_field.render(company)
with tabs[1]:
    tab_overview.render(company)
with tabs[2]:
    tab_growth.render(company)
with tabs[3]:
    tab_multiples.render(company)
with tabs[4]:
    tab_dcf.render(company)
with tabs[5]:
    tab_lbo.render(company)
