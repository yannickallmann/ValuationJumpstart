# AI notice: Created with the assistance of Claude Code (Anthropic).
# Reviewed and adapted by the project team.
"""
app.py - the Streamlit web app (start page of the project).

Start it from the project folder with:

    streamlit run app.py

Streamlit then opens the app in the browser. Every time the user changes
something (e.g. presses a button), Streamlit runs this whole file again from
top to bottom and redraws the page. That is how Streamlit works: there is no
"event loop" to program, the page is simply rebuilt.

Because of that, the app must REMEMBER where the user is between two runs.
st.session_state is a dict that survives the reruns. We keep in it:
    screen        which screen is shown: "home", "listed", "private" or "screener"
    assumptions   the valuation assumptions the user changed, per company

THE FLOW (one screen after the other, no sidebar)
    home       "What do you want to do?": three choices
    listed     1. choose a company  ->  2. the valuation in tabs
    private    1. type in the numbers  ->  2. the valuation in tabs
    screener   1. say what you look for  ->  2. the companies that fit
On every result screen the user can go back, change the inputs, or open the
window with the valuation assumptions.

This file only builds the frame. The content of each screen and tab lives in
its own small file in the folder ui/. See docs/streamlit_app.md.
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
from ui.assumptions import assumptions_button
from ui.data import private_valuation_bars, valuation_bars
from ui.pick_company import pick_company
from ui.private_company import private_company_form, show_inputs
from ui.style import apply_style, brand_line, muted, section_label

# Must be the first Streamlit command. "wide" uses the full browser width,
# which the football field chart and the tables need.
st.set_page_config(page_title="Automatic Business Valuation", layout="wide",
                   initial_sidebar_state="collapsed")
apply_style()

# What the app remembers between two runs (see the top of the file).
if "screen" not in st.session_state:
    st.session_state["screen"] = "home"
if "assumptions" not in st.session_state:
    st.session_state["assumptions"] = {}


def go_to(screen):
    """Called by the navigation buttons: show another screen on the next run."""
    st.session_state["screen"] = screen


def show_valuation_tabs(company, bars, error, private_inputs=None):
    """The result of a valuation: one tab per method (the same for both kinds of company).

    A private company has no database row, so the Overview, Growth and
    Multiples tabs (which read the database) are replaced by an Inputs tab.
    """
    if private_inputs is None:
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
    else:
        tabs = st.tabs(["Football Field", "Inputs", "DCF", "LBO"])
        with tabs[0]:
            tab_football_field.render(company, bars, error)
        with tabs[1]:
            show_inputs(private_inputs)
        with tabs[2]:
            tab_dcf.render(company, bars, error)
        with tabs[3]:
            tab_lbo.render(company, bars, error)


screen = st.session_state["screen"]

# ---------------------------------------------------------------------------
# Screen "home": what do you want to do?
# ---------------------------------------------------------------------------

if screen == "home":
    brand_line("Automatic Business Valuation")
    st.title("What is a company worth?")
    # The problem the app solves (course requirement 1: the problem is stated).
    st.markdown(
        "In investment banking and private equity, a company is valued with several methods, "
        "shown side by side as a *football field*. Doing this in Excel takes hours. This app "
        "builds it in seconds: machine learning forecasts the revenue growth and adjusts the "
        "peer multiple to the company, and a DCF and an LBO turn the forecast into a value."
    )
    st.write("")
    section_label("What do you want to do?")

    # The three choices: (screen to open, small label, title, description, button text).
    choices = [
        ("listed", "01 / Listed company", "Value a listed company",
         "Choose one of about 2,250 US, European and Swiss companies from our database. "
         "You get the football field, the growth forecast, the peers, a DCF and an LBO.",
         "Choose a company"),
        ("private", "02 / Private company", "Value a private company",
         "Type in revenue, EBITDA and net debt of the last three years. Everything else is "
         "estimated from listed companies of the same industry.",
         "Enter the numbers"),
        ("screener", "03 / Screener", "Find undervalued stocks",
         "Search the whole database for companies that look cheap and good: classic ratios, "
         "our DCF and our ML multiple, ranked inside each sector.",
         "Set up a search"),
    ]
    for column, (target, label, title, description, button_text) in zip(st.columns(3), choices):
        with column.container(border=True):
            section_label(label)
            st.subheader(title)
            muted(description)
            st.button(button_text, key=f"home_{target}", on_click=go_to, args=(target,),
                      type="primary", width="stretch")

    st.write("")
    muted("Data: Yahoo Finance, SEC EDGAR and FRED, stored in the project (no live download). "
          "The results are estimates for learning purposes, not investment advice.")

# ---------------------------------------------------------------------------
# Screen "listed": choose a company, then its valuation
# ---------------------------------------------------------------------------

elif screen == "listed":
    brand_line("Listed company")
    st.button("← Start", on_click=go_to, args=("home",))

    # Step 1: which company? Nothing is valued before the user has chosen one.
    section_label("01 / Choose a company")
    company = pick_company()
    if company is None:
        muted("Type a name or a ticker into the box, or pick a company from the list.")
        st.stop()                       # nothing more to show on this run

    # Step 2: the valuation. The assumptions the user changed for THIS company
    # (empty dict = the defaults) are kept in st.session_state["assumptions"].
    st.write("")
    section_label("02 / Valuation")
    col_title, col_button = st.columns([4, 1])
    col_title.subheader(f"{company['name']}  ·  {company['ticker']}")
    assumptions = st.session_state["assumptions"].get(company["ticker"], {})

    # All bars of the football field are computed once. While this runs, the
    # status box lists the steps, so the user sees what takes the time. (A
    # valuation the app has already computed is shown at once.)
    loading = st.empty()
    with loading.status(f"Valuing {company['name']} ...", expanded=True):
        bars, error = valuation_bars(company["ticker"], assumptions, _progress=st.write)
    loading.empty()
    with col_button:
        assumptions_button(company)
    show_valuation_tabs(company, bars, error)

# ---------------------------------------------------------------------------
# Screen "private": type in the numbers, then the valuation
# ---------------------------------------------------------------------------

elif screen == "private":
    brand_line("Private company")
    st.button("← Start", on_click=go_to, args=("home",))

    # Step 1: the form. It stays on the page (folded) so the numbers can be
    # changed at any time; a new valuation starts when the button is pressed.
    section_label("01 / The company")
    company, private_inputs = private_company_form()
    if private_inputs is None:
        muted("Fill in the form and press the button. The example numbers can be used as they are.")
        st.stop()

    st.write("")
    section_label("02 / Valuation")
    col_title, col_button = st.columns([4, 1])
    col_title.subheader(company["name"])
    assumptions = st.session_state["assumptions"].get(company["ticker"], {})

    loading = st.empty()
    with loading.status(f"Valuing {company['name']} ...", expanded=True):
        bars, error = private_valuation_bars(private_inputs, assumptions, _progress=st.write)
    loading.empty()
    with col_button:
        assumptions_button(company)
    show_valuation_tabs(company, bars, error, private_inputs)

# ---------------------------------------------------------------------------
# Screen "screener": say what you look for, then the companies that fit
# ---------------------------------------------------------------------------

else:
    brand_line("Screener")
    st.button("← Start", on_click=go_to, args=("home",))
    tab_screener.render()
