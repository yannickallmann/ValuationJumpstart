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
    screen           which part of the app: "home" or "listed"
    listed_step      the step inside "listed" (1, 2 or 3)
    company_ticker   the listed company the user chose
    assumptions      the user's own assumption values, per company

THE FLOW (one step after the other)
    home       the start page
    listed     1. choose a company   2. check the assumptions   3. the valuation
The valuation (step 3) shows one tab per method and, last, the football field
that puts all methods together. Each method tab has sliders for its most
important assumptions, so the user sees at once how the value reacts.
The sidebar on the left (it can be folded away) is a map of all of this: the
user can jump to any step that is already possible.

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
)
from ui.assumptions import assumptions_page
from ui.data import valuation_bars
from ui.pick_company import company_of, pick_company
from ui.style import apply_style, group_title, hint, step_line, top_line

# Must be the first Streamlit command.
st.set_page_config(page_title="Automatic Business Valuation", layout="wide",
                   initial_sidebar_state="expanded")
apply_style()

# What the app remembers between two runs (see the top of the file).
STARTING_VALUES = {"screen": "home", "listed_step": 1, "company_ticker": None, "assumptions": {}}
for name, value in STARTING_VALUES.items():
    if name not in st.session_state:
        st.session_state[name] = value

STEPS_LISTED = ["Company", "Assumptions", "Valuation"]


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


def open_step(screen, step_name=None, step=None):
    """A link in the sidebar: show this screen (and this step of it)."""
    st.session_state["screen"] = screen
    if step_name is not None:
        st.session_state[step_name] = step


# ---------------------------------------------------------------------------
# The sidebar: a map of the app
# ---------------------------------------------------------------------------

def sidebar_link(label, screen, step_name=None, step=None, possible=True):
    """One link. The page the user is on is highlighted; steps that are not possible yet are grey."""
    here = st.session_state["screen"] == screen
    if step_name is not None:
        here = here and st.session_state[step_name] == step
    st.button(label, key=f"nav_{screen}_{step}", on_click=open_step, args=(screen, step_name, step),
              type="secondary" if here else "tertiary", disabled=not possible, width="stretch")


def show_sidebar():
    """Start and the three steps of a valuation. A step can only be opened once
    the step before it is done (no valuation without a company)."""
    company_chosen = st.session_state["company_ticker"] is not None
    with st.sidebar:
        st.markdown("**Automatic Business Valuation**")
        sidebar_link("Start", "home")

        group_title("Listed company")
        if company_chosen:
            hint(company_of(st.session_state["company_ticker"])["name"])
        sidebar_link("1. Company", "listed", "listed_step", 1)
        sidebar_link("2. Assumptions", "listed", "listed_step", 2, possible=company_chosen)
        sidebar_link("3. Valuation", "listed", "listed_step", 3, possible=company_chosen)


# ---------------------------------------------------------------------------
# Step 3: the valuation
# ---------------------------------------------------------------------------

def show_valuation(company, bars, error):
    """One tab per method; the football field, which combines them, comes last."""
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


show_sidebar()
screen = st.session_state["screen"]

# ---------------------------------------------------------------------------
# Screen "home": what do you want to do?
# ---------------------------------------------------------------------------

if screen == "home":
    top_line("Automatic Business Valuation")
    st.title("What is a company worth?")
    # The problem the app solves (course requirement 1: the problem is stated).
    hint("In investment banking and private equity, a company is valued with several methods at once and "
         "the results are shown side by side in a football field. In Excel that takes hours, so we built an "
         "app that does it in seconds. Our machine-learning models forecast the revenue growth and adjust "
         "the peer multiple to the company, and a DCF and an LBO turn the forecast into a value. You keep "
         "control: every assumption can be changed along the way.")
    st.write("")
    st.write("")

    # The way into the valuation: a block (as high as its text) with its button below it.
    column, _ = st.columns([1, 2])
    with column:
        with st.container(border=True):
            st.subheader("Value a listed company")
            hint("Pick one of about 2,250 US, European and Swiss companies from our database "
                 "and we value it.")
        st.button("Choose a company", key="home_listed", on_click=go_to, args=("listed",),
                  type="primary", width="stretch")

    st.write("")
    st.write("")
    hint("We collected the data from Yahoo Finance, SEC EDGAR and FRED and saved it in the project, so "
         "nothing is downloaded while you use the app. This is a university project: the results are "
         "estimates for learning, not investment advice.")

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

        # The user's own values for THIS company (empty dict = all baselines), and the
        # peers if the user picked their own in the Multiples tab.
        assumptions = dict(st.session_state["assumptions"].get(company["ticker"], {}))
        own_peers = st.session_state.get("peers", {}).get(company["ticker"])
        if own_peers:
            assumptions["peer_tickers"] = tuple(own_peers)
        # All bars are computed once. While this runs, the status box lists the
        # steps, so the user sees what takes the time. (A valuation the app has
        # already computed is shown at once.)
        loading = st.empty()
        with loading.status(f"Valuing {company['name']} ...", expanded=True):
            bars, error = valuation_bars(company["ticker"], assumptions, _progress=st.write)
        loading.empty()
        show_valuation(company, bars, error)
