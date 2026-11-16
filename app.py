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
    screen           which part of the app: "home", "listed", "private", "screener"
    listed_step      the step inside "listed" (1, 2 or 3), private_step the same
    company_ticker   the listed company the user chose
    private_form     the numbers the user typed in for a private company
    assumptions      the user's own assumption values, per company

THE FLOW (one step after the other, no sidebar)
    home       "What do you want to do?"
    listed     1. choose a company   2. check the assumptions   3. the valuation
    private    1. type in the numbers   2. check the assumptions   3. the valuation
    screener   1. say what you look for   2. the companies that fit
The valuation (step 3) shows one tab per method and, last, the football field
that puts all methods together. Each method tab has sliders for its most
important assumptions, so the user sees at once how the value reacts.

This file only builds the frame. The content of each step and tab lives in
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
from ui.assumptions import assumptions_page
from ui.data import private_valuation_bars, valuation_bars
from ui.pick_company import company_of, pick_company
from ui.private_company import private_company_form, show_inputs, stored_private_company
from ui.style import apply_style, hint, step_line, top_line

# Must be the first Streamlit command.
st.set_page_config(page_title="Automatic Business Valuation", layout="wide",
                   initial_sidebar_state="collapsed")
apply_style()

# What the app remembers between two runs (see the top of the file).
STARTING_VALUES = {"screen": "home", "listed_step": 1, "private_step": 1, "company_ticker": None,
                   "assumptions": {}}
for name, value in STARTING_VALUES.items():
    if name not in st.session_state:
        st.session_state[name] = value

STEPS_LISTED = ["Company", "Assumptions", "Valuation"]
STEPS_PRIVATE = ["Company figures", "Assumptions", "Valuation"]


# ---------------------------------------------------------------------------
# Navigation: small functions the buttons call (they only change what is remembered)
# ---------------------------------------------------------------------------

def go_to(screen):
    """Show another part of the app on the next run."""
    st.session_state["screen"] = screen


def set_step(name, step):
    """Go to a step: set_step("listed_step", 2)."""
    st.session_state[name] = step


def choose_company(ticker):
    """Step 1 of "listed" is done: remember the company and go to the assumptions."""
    st.session_state["company_ticker"] = ticker
    st.session_state["listed_step"] = 2


# ---------------------------------------------------------------------------
# Step 3 of both flows: the valuation
# ---------------------------------------------------------------------------

def show_valuation(company, bars, error, private_inputs=None):
    """One tab per method; the football field, which combines them, comes last.

    A private company has no database row, so the Overview, Growth and
    Multiples tabs (which read the database) are replaced by an Inputs tab.
    """
    if private_inputs is None:
        tabs = st.tabs(["Overview", "Growth", "Multiples", "DCF", "LBO", "Football field"])
        with tabs[0]:
            tab_overview.render(company)
        with tabs[1]:
            tab_growth.render(company, bars)
        with tabs[2]:
            tab_multiples.render(company)
        with tabs[3]:
            tab_dcf.render(company, bars, error)
        with tabs[4]:
            tab_lbo.render(company, bars, error)
        with tabs[5]:
            tab_football_field.render(company, bars, error)
    else:
        tabs = st.tabs(["Inputs", "DCF", "LBO", "Football field"])
        with tabs[0]:
            show_inputs(private_inputs)
        with tabs[1]:
            tab_dcf.render(company, bars, error)
        with tabs[2]:
            tab_lbo.render(company, bars, error)
        with tabs[3]:
            tab_football_field.render(company, bars, error)


screen = st.session_state["screen"]

# ---------------------------------------------------------------------------
# Screen "home": what do you want to do?
# ---------------------------------------------------------------------------

if screen == "home":
    top_line("Automatic Business Valuation")
    st.title("What is a company worth?")
    # The problem the app solves (course requirement 1: the problem is stated).
    hint("In investment banking and private equity, a company is valued with several methods, shown side "
         "by side as a football field. Doing this in Excel takes hours. This app builds it in seconds: "
         "machine learning forecasts the revenue growth and adjusts the peer multiple to the company, and a "
         "DCF and an LBO turn the forecast into a value.")
    st.write("")
    st.write("")

    # The three choices: (screen to open, title, description, button text).
    choices = [
        ("listed", "Value a listed company",
         "Pick one of about 2,250 US, European and Swiss companies, check the assumptions "
         "and get its valuation.",
         "Choose a company"),
        ("private", "Value a private company",
         "Type in revenue, EBITDA and net debt. The rest is estimated from listed "
         "companies of the same industry.",
         "Enter the figures"),
        ("screener", "Find undervalued stocks",
         "Search all companies for the ones that look cheap and good, ranked inside "
         "their sector.",
         "Set up a search"),
    ]
    # Each choice is a block of the same height with its button below it, so
    # the three buttons are always on one line.
    columns = st.columns(3, gap="medium")
    for column, (target, title, description, button_text) in zip(columns, choices):
        with column:
            with st.container(border=True, height=150):
                st.subheader(title)
                hint(description)
            st.button(button_text, key=f"home_{target}", on_click=go_to, args=(target,),
                      type="primary", width="stretch")

    st.write("")
    st.write("")
    hint("Data: Yahoo Finance, SEC EDGAR and FRED, stored in the project (no live download). "
         "The results are estimates for learning purposes, not investment advice.")

# ---------------------------------------------------------------------------
# Screen "listed": company -> assumptions -> valuation
# ---------------------------------------------------------------------------

elif screen == "listed":
    top_line("Listed company")
    step = st.session_state["listed_step"]
    if st.session_state["company_ticker"] is None:
        step = 1                                # no company yet: always start with step 1
    step_line(STEPS_LISTED, step)

    # --- Step 1: which company? ------------------------------------------------------
    if step == 1:
        st.title("Which company do you want to value?")
        company = pick_company()
        st.write("")
        col_back, col_next, _ = st.columns([1, 1, 4])
        col_back.button("Back", on_click=go_to, args=("home",), width="stretch")
        if company is not None:
            col_next.button("Continue", type="primary", on_click=choose_company, args=(company["ticker"],),
                            width="stretch")

    # --- Step 2: the assumptions ---------------------------------------------------------
    elif step == 2:
        company = company_of(st.session_state["company_ticker"])
        st.title(f"Assumptions for {company['name']}")
        assumptions_page(company)
        st.write("")
        col_back, col_next, _ = st.columns([1, 1, 4])
        col_back.button("Back", on_click=set_step, args=("listed_step", 1), width="stretch")
        col_next.button("Show the valuation", type="primary", on_click=set_step, args=("listed_step", 3),
                        width="stretch")

    # --- Step 3: the valuation -----------------------------------------------------------
    else:
        company = company_of(st.session_state["company_ticker"])
        col_title, col_company, col_assumptions = st.columns([4, 1, 1])
        col_title.title(company["name"])
        col_company.button("Other company", on_click=set_step, args=("listed_step", 1), width="stretch")
        col_assumptions.button("All assumptions", on_click=set_step, args=("listed_step", 2), width="stretch")

        # The user's own values for THIS company (empty dict = all baselines).
        assumptions = st.session_state["assumptions"].get(company["ticker"], {})
        # All bars are computed once. While this runs, the status box lists the
        # steps, so the user sees what takes the time. (A valuation the app has
        # already computed is shown at once.)
        loading = st.empty()
        with loading.status(f"Valuing {company['name']} ...", expanded=True):
            bars, error = valuation_bars(company["ticker"], assumptions, _progress=st.write)
        loading.empty()
        show_valuation(company, bars, error)

# ---------------------------------------------------------------------------
# Screen "private": figures -> assumptions -> valuation
# ---------------------------------------------------------------------------

elif screen == "private":
    top_line("Private company")
    step = st.session_state["private_step"]
    if "private_form" not in st.session_state:
        step = 1                                # no figures yet: always start with step 1
    step_line(STEPS_PRIVATE, step)

    # --- Step 1: the figures -----------------------------------------------------------
    if step == 1:
        st.title("The company")
        hint("The example numbers can be used as they are.")
        st.write("")
        private_company_form()                  # its "Continue" button stores the figures and goes to step 2
        st.button("Back", on_click=go_to, args=("home",))

    # --- Step 2: the assumptions ---------------------------------------------------------
    elif step == 2:
        company, private_inputs = stored_private_company()
        st.title(f"Assumptions for {company['name']}")
        assumptions_page(company)
        st.write("")
        col_back, col_next, _ = st.columns([1, 1, 4])
        col_back.button("Back", on_click=set_step, args=("private_step", 1), width="stretch")
        col_next.button("Show the valuation", type="primary", on_click=set_step, args=("private_step", 3),
                        width="stretch")

    # --- Step 3: the valuation -----------------------------------------------------------
    else:
        company, private_inputs = stored_private_company()
        col_title, col_company, col_assumptions = st.columns([4, 1, 1])
        col_title.title(company["name"])
        col_company.button("Change figures", on_click=set_step, args=("private_step", 1), width="stretch")
        col_assumptions.button("All assumptions", on_click=set_step, args=("private_step", 2), width="stretch")

        assumptions = st.session_state["assumptions"].get(company["ticker"], {})
        loading = st.empty()
        with loading.status(f"Valuing {company['name']} ...", expanded=True):
            bars, error = private_valuation_bars(private_inputs, assumptions, _progress=st.write)
        loading.empty()
        show_valuation(company, bars, error, private_inputs)

# ---------------------------------------------------------------------------
# Screen "screener": say what you look for, then the companies that fit
# ---------------------------------------------------------------------------

else:
    top_line("Screener")
    st.button("Back", on_click=go_to, args=("home",))
    tab_screener.render()
