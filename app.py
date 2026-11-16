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
    2. the SIDEBAR (left): the user chooses what to do (three modes),
    3. mode 1, a LISTED company: choose it, change assumptions, then all bars
       of the football field are computed once (valuation/, through
       ui/data.valuation_bars) and shown in one tab per result,
    4. mode 2, a PRIVATE company: the same with numbers typed into a form,
    5. mode 3, the SCREENER: a table of all companies to find cheap, good ones.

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
    tab_screener,
)
from ui.assumptions import edit_assumptions
from ui.data import private_valuation_bars, valuation_bars
from ui.private_company import private_company_form, show_inputs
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
    "seconds for a listed company from our database of about 2,250 US, "
    "European and Swiss companies, or for a private company whose numbers you type in. "
    "Machine learning forecasts the revenue growth and adjusts the peer multiple to the "
    "company. The screener searches the whole database for companies that look cheap and good."
)

# ---------------------------------------------------------------------------
# Sidebar: what does the user want to do?
# ---------------------------------------------------------------------------

MODE_LISTED = "Value a listed company"
MODE_PRIVATE = "Value a private company"
MODE_SCREENER = "Find undervalued companies"

with st.sidebar:
    # key="mode": Streamlit remembers the choice, and the screener can change
    # it (its "Open the valuation" button, see ui/tab_screener.py).
    mode = st.radio("What do you want to do?", [MODE_LISTED, MODE_PRIVATE, MODE_SCREENER], key="mode")

# ---------------------------------------------------------------------------
# Mode 1: a listed company from the database
# ---------------------------------------------------------------------------

if mode == MODE_LISTED:
    # The chosen company (one row of the database as a dict) is handed to
    # every tab, so all tabs show the same company. Below it, the valuation
    # assumptions (only the values the user changed).
    with st.sidebar:
        company = select_company()
        assumptions = edit_assumptions(company)

    # All bars of the football field, computed once. The Football Field, DCF
    # and LBO tabs all show these bars (and their details), so the chart and
    # the detail tabs always agree.
    bars, error = valuation_bars(company["ticker"], assumptions)

    # The order follows the logic of the valuation: the main result first,
    # then the details in the order they build on each other.
    tabs = st.tabs(["Football Field", "Overview", "Growth (ML)", "Multiples (ML)", "DCF", "LBO"])
    with tabs[0]:
        tab_football_field.render(company, bars, error)
    with tabs[1]:
        tab_overview.render(company)
    with tabs[2]:
        tab_growth.render(company, bars)
    with tabs[3]:
        tab_multiples.render(company)
    with tabs[4]:
        tab_dcf.render(company, bars, error)
    with tabs[5]:
        tab_lbo.render(company, bars, error)

# ---------------------------------------------------------------------------
# Mode 2: a private company typed in by the user
# ---------------------------------------------------------------------------

elif mode == MODE_PRIVATE:
    # The same valuation and the same tabs, fed with the numbers of the form.
    # (The Overview, Growth and Multiples tabs read the database, so they are
    # not shown; the Inputs tab shows what the valuation uses instead.)
    with st.sidebar:
        company, private_inputs = private_company_form()
        assumptions = edit_assumptions(company)
    bars, error = private_valuation_bars(private_inputs, assumptions)

    tabs = st.tabs(["Football Field", "Inputs", "DCF", "LBO"])
    with tabs[0]:
        tab_football_field.render(company, bars, error)
    with tabs[1]:
        show_inputs(private_inputs)
    with tabs[2]:
        tab_dcf.render(company, bars, error)
    with tabs[3]:
        tab_lbo.render(company, bars, error)

# ---------------------------------------------------------------------------
# Mode 3: the screener
# ---------------------------------------------------------------------------

else:
    tab_screener.render()
