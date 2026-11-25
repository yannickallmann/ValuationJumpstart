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
    assumptions      the user's own assumption values, per company (ticker -> dict)
    peers            the user's own peer list from the Multiples tab, per company
                     (ticker -> list of tickers; set in ui/tab_multiples.py)
    last_page        the (screen, step) of the last run, to notice a page change
A private company has no ticker, so its assumptions and peers are stored under
the stand-in ticker "PRIVATE" (see stored_private_company() in ui/private_company.py).
The files in ui/ keep a few more keys of their own, e.g. "listed_ticker" and
"region_filter" for the company list of ui/pick_company.py.

THE FLOW (one step after the other)
    home       what the app does and three choices (no sidebar on this page)
    listed     choose a company  >  check the assumptions  >  the valuation
    private    type in the numbers  >  check the assumptions  >  the valuation
    screener   say what you look for, then the companies that fit
The valuation (last step) shows one tab per method and, last, the football
field that puts all methods together. Each method tab has sliders for its most
important assumptions, so the user sees at once how the value reacts.

HOW TO READ THIS FILE
    1.-4. at the top: page settings, what is remembered, which page the user is on
    the navigation functions (the buttons only change what is remembered)
    show_sidebar(): the app name, the three parts, the steps of the open part,
                    and the Data box at the bottom (ui/data_update.py).
                    Not on the start page: there ui/style.py draws only the app name,
                    at the same place.
    show_valuation(): the tabs of the last step
    5. at the bottom: the screens "home", "listed", "private" and "screener"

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
from ui.data import forget_old_results, private_valuation_bars, valuation_bars
from ui.data_update import show_data_update
from ui.pick_company import company_of, pick_company
from ui.private_company import private_company_form, show_inputs, stored_private_company
from ui.style import APP_NAME, apply_style, hint, top_line

# 1. Must be the first Streamlit command.
st.set_page_config(page_title=APP_NAME, layout="wide", initial_sidebar_state="expanded")

# 2. What the app remembers between two runs (see the top of the file).
STARTING_VALUES = {"screen": "home", "listed_step": 1, "private_step": 1, "company_ticker": None,
                   "assumptions": {}, "last_page": None}
for name, value in STARTING_VALUES.items():
    if name not in st.session_state:
        st.session_state[name] = value

# 3. Which page is the user on? A step that is not possible yet (no company chosen,
#    no figures typed in) falls back to the first step.
screen = st.session_state["screen"]
step = None
if screen == "listed":
    step = st.session_state["listed_step"]
    if st.session_state["company_ticker"] is None:
        step = 1
if screen == "private":
    step = st.session_state["private_step"]
    if "private_form" not in st.session_state:
        step = 1

# 4. The look. If the page is not the same as in the last run (a link, a button, or
#    "Value this company" in the screener), the old page is hidden at once instead of
#    staying on screen greyed out while the new one loads (see HIDE_OLD_PAGE in ui/style.py).
#    We compare the pages instead of setting a flag in every button, so this also works
#    for the buttons in the other files.
new_page = st.session_state["last_page"] != (screen, step)
st.session_state["last_page"] = (screen, step)
apply_style(new_page, home=screen == "home")
forget_old_results()      # new data or models on disk -> load them again

STEP_NAMES = {1: "Company", 2: "Assumptions", 3: "Valuation"}


# ---------------------------------------------------------------------------
# Navigation: small functions the buttons call (they only change what is remembered)
# ---------------------------------------------------------------------------

def open_page(screen, step=None):
    """Show this screen on the next run, and this step of it: open_page("listed", 2).
    Without a step the screen opens at the step the user was on last time."""
    st.session_state["screen"] = screen
    if step is not None:
        st.session_state[screen + "_step"] = step


def start_new_company():
    """The button "Choose a company" on the start page: the listed flow starts fresh, at step 1
    with an empty box. We also forget the box of ui/pick_company.py (key "listed_ticker"),
    which would otherwise show the old company again, and its region filter.
    (The sidebar link "Listed company" does not do this: it resumes where the user was.)"""
    st.session_state["screen"] = "listed"
    st.session_state["listed_step"] = 1
    st.session_state["company_ticker"] = None
    for key in ["listed_ticker", "region_filter"]:
        if key in st.session_state:
            del st.session_state[key]


def choose_company(ticker):
    """The first step of "listed" is done: remember the company and go to the assumptions."""
    st.session_state["company_ticker"] = ticker
    st.session_state["listed_step"] = 2


# ---------------------------------------------------------------------------
# The sidebar: a map of the app
# ---------------------------------------------------------------------------

def sidebar_link(label, key, screen, step=None, here=False, possible=True):
    """One line of the sidebar. The page the user is on gets a grey background
    (type "secondary"); steps that are not possible yet are dark (disabled)."""
    button_type = "tertiary"
    if here:
        button_type = "secondary"
    st.button(label, key=key, on_click=open_page, args=(screen, step), type=button_type,
              disabled=not possible, width="stretch")


def show_sidebar(screen, step):
    """The app name, the three parts of the app, and the Data box at the bottom.
    Only the part the user is in shows its steps. A step can only be opened once the
    step before it is done (no valuation without a company)."""
    with st.sidebar:
        # gap=None: no extra space between the lines. The CSS (ui/style.py) gives every
        # line of a level the same height (parts 40 px, steps 36 px), so the distance
        # between the lines is the same.
        with st.container(key="nav", gap=None):
            # 1. The app name, big, on the line of the grey line at the top of the page
            #    (the CSS in ui/style.py puts it there). A click opens the start page.
            st.button(APP_NAME, key="nav_logo", on_click=open_page, args=("home",), type="tertiary")

            # 2. Listed company. The part the user is in gets a key that starts with "nav_open_",
            #    so the CSS shows it in white. Once a company is chosen, its name replaces "Company".
            if screen == "listed":
                company_chosen = st.session_state["company_ticker"] is not None
                first_step = "Company"
                if company_chosen:
                    first_step = company_of(st.session_state["company_ticker"])["name"]
                sidebar_link("Listed company", "nav_open_listed", "listed")
                with st.container(key="nav_steps", gap=None):
                    sidebar_link(first_step, "nav_listed_1", "listed", 1, here=step == 1)
                    sidebar_link("Assumptions", "nav_listed_2", "listed", 2, here=step == 2,
                                 possible=company_chosen)
                    sidebar_link("Valuation", "nav_listed_3", "listed", 3, here=step == 3,
                                 possible=company_chosen)
            else:
                sidebar_link("Listed company", "nav_listed", "listed")

            # 3. Private company, the same. Once the figures are stored, its name replaces "Company figures".
            if screen == "private":
                figures_typed = "private_form" in st.session_state
                first_step = "Company figures"
                if figures_typed:
                    company, private_inputs = stored_private_company()
                    first_step = company["name"]
                sidebar_link("Private company", "nav_open_private", "private")
                with st.container(key="nav_steps", gap=None):
                    sidebar_link(first_step, "nav_private_1", "private", 1, here=step == 1)
                    sidebar_link("Assumptions", "nav_private_2", "private", 2, here=step == 2,
                                 possible=figures_typed)
                    sidebar_link("Valuation", "nav_private_3", "private", 3, here=step == 3,
                                 possible=figures_typed)
            else:
                sidebar_link("Private company", "nav_private", "private")

            # 4. The screener has no steps.
            sidebar_link("Screener", "nav_screener", "screener", here=screen == "screener")

        # 5. At the very bottom (the CSS pushes this box down): how old the data is,
        #    and the menu that downloads new data (ui/data_update.py).
        with st.container(key="data_box"):
            show_data_update()


# ---------------------------------------------------------------------------
# The last step of both flows: the valuation
# ---------------------------------------------------------------------------

def show_valuation(company, bars, error, private_inputs=None):
    """One tab per method; the football field, which combines them, comes last.

    A private company has no database row, so the Overview and Growth tabs
    (which read the database) are replaced by an Inputs tab. Its Multiples tab
    finds the peers from the typed-in figures and description.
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
        tabs = st.tabs(["Inputs", "Multiples", "DCF", "LBO", "Football field"])
        with tabs[0]:
            show_inputs(private_inputs)
        with tabs[1]:
            tab_multiples.render(company)
        with tabs[2]:
            tab_dcf.render(company, bars, error)
        with tabs[3]:
            tab_lbo.render(company, bars, error)
        with tabs[4]:
            tab_football_field.render(company, bars, error)


# 5. Draw the sidebar first (it is quick), then the page the user is on.
#    The start page has no sidebar: ui/style.py draws the app name there instead.
if screen != "home":
    show_sidebar(screen, step)

# ---------------------------------------------------------------------------
# Screen "home": what do you want to do?
# ---------------------------------------------------------------------------

if screen == "home":
    # anchor=False: no link icon next to the heading (it would change the address of the page).
    st.title("A first valuation draft in seconds", anchor=False)
    # The problem the app solves (course requirement 1: the problem is stated).
    hint("Valuing a company can be time-consuming, especially when the data has to be processed, "
         "peers have to be found, growth has to be forecast, models have to be built and everything "
         "has to be brought together on one clean page. To solve this, we built " + APP_NAME + ". "
         "In a few seconds it collects the figures, our machine-learning models suggest the revenue "
         "growth and the peer multiple, and a DCF and an LBO turn them into a value, all on one "
         "football field. It is a first draft: you check every assumption and change it where you "
         "know better.")
    st.space(32)

    # The three choices: (screen to open, title, description, button text).
    # "Choose a company" starts a new company (start_new_company); the other two
    # open their part where the user left it.
    choices = [
        ("listed", "Value a listed company",
         "Pick one of about 3,200 US, European and Swiss companies. We prepare a first draft, "
         "you check and adjust the assumptions.",
         "Choose a company"),
        ("private", "Value a private company",
         "Type in the figures you have. We fill the gaps with figures of listed companies "
         "of the same industry, and you can change each of them.",
         "Enter the figures"),
        ("screener", "Screen companies",
         "Look for ideas first: set limits on the figures you care about, then value any "
         "company that fits with one click.",
         "Set up a search"),
    ]
    # Each choice is a block of the same height with its button below it, so
    # the three buttons are always on one line.
    columns = st.columns(3, gap="medium")
    for column, (target, title, description, button_text) in zip(columns, choices):
        with column:
            with st.container(border=True, height=170):
                st.subheader(title, anchor=False)
                hint(description)
            # Not indigo: none of the three is THE next step, so none gets the accent colour.
            if target == "listed":
                st.button(button_text, key=f"home_{target}", on_click=start_new_company,
                          width="stretch")
            else:
                st.button(button_text, key=f"home_{target}", on_click=open_page, args=(target,),
                          width="stretch")

    st.space(32)
    # Where the data comes from: see the tooltip of "Data as of ..." at the bottom of the sidebar.
    hint("The data is saved in the project, so nothing is downloaded while you use the app. This is a "
         "university project: the results are a first draft for learning, not investment advice.")

# ---------------------------------------------------------------------------
# Screen "listed": company -> assumptions -> valuation
# (step was worked out at the top: no company yet means step 1)
# ---------------------------------------------------------------------------

elif screen == "listed":
    top_line("Listed company", STEP_NAMES[step])

    # --- Step 1: which company? ------------------------------------------------------
    if step == 1:
        st.title("Which company do you want to value?", anchor=False)
        company = pick_company()
        st.space(16)
        # "Continue" is always there, so the user sees what comes next. It stays grey
        # (disabled) until a company is chosen, then it turns into the indigo main button.
        chosen_ticker = None
        if company is not None:
            chosen_ticker = company["ticker"]
        col_back, col_next, _ = st.columns([1, 1, 4])
        col_back.button("Back", on_click=open_page, args=("home",), width="stretch")
        col_next.button("Continue", type="primary", on_click=choose_company, args=(chosen_ticker,),
                        disabled=company is None, width="stretch")

    # --- Step 2: the assumptions ---------------------------------------------------------
    elif step == 2:
        company = company_of(st.session_state["company_ticker"])
        st.title(f"Assumptions for {company['name']}", anchor=False)
        assumptions_page(company)
        st.space(16)
        col_back, col_next, _ = st.columns([1, 1, 4])
        col_back.button("Back", on_click=open_page, args=("listed", 1), width="stretch")
        col_next.button("Show the valuation", type="primary", on_click=open_page, args=("listed", 3),
                        width="stretch")

    # --- Step 3: the valuation -----------------------------------------------------------
    else:
        company = company_of(st.session_state["company_ticker"])
        # The title on the left, the two buttons on the right, each as wide as its text.
        header = st.container(horizontal=True, vertical_alignment="center")
        header.title(company["name"], anchor=False, width="stretch")
        header.button("Other company", on_click=open_page, args=("listed", 1))
        header.button("All assumptions", on_click=open_page, args=("listed", 2))

        # The user's own values for THIS company (empty dict = all baselines), and the
        # peers if the user picked their own in the Multiples tab.
        assumptions = dict(st.session_state["assumptions"].get(company["ticker"], {}))
        own_peers = st.session_state.get("peers", {}).get(company["ticker"])
        if own_peers:
            assumptions["peer_tickers"] = tuple(own_peers)
        # All bars are computed once. While this runs, the status box lists the
        # steps, so the user sees what takes the time. (A valuation the app has
        # already computed is shown at once.)
        # - st.empty() is a placeholder: loading.empty() afterwards removes the
        #   status box again, so it does not stay above the tabs.
        # - _progress=st.write prints each step into the status box. The leading
        #   underscore tells st.cache_data not to use this argument for the cache
        #   (a function cannot be compared); only ticker and assumptions decide
        #   whether a stored result can be reused (see valuation_bars in ui/data.py).
        loading = st.empty()
        with loading.status(f"Valuing {company['name']} ...", expanded=True):
            bars, error = valuation_bars(company["ticker"], assumptions, _progress=st.write)
        loading.empty()
        show_valuation(company, bars, error)

# ---------------------------------------------------------------------------
# Screen "private": figures -> assumptions -> valuation
# ---------------------------------------------------------------------------

elif screen == "private":
    step_name = STEP_NAMES[step]
    if step == 1:
        step_name = "Company figures"
    top_line("Private company", step_name)

    # --- Step 1: the figures -----------------------------------------------------------
    if step == 1:
        private_company_form()                  # with "Back" and "Continue"; "Continue" stores the figures, goes to step 2

    # --- Step 2: the assumptions ---------------------------------------------------------
    elif step == 2:
        company, private_inputs = stored_private_company()
        st.title(f"Assumptions for {company['name']}", anchor=False)
        assumptions_page(company)
        st.space(16)
        col_back, col_next, _ = st.columns([1, 1, 4])
        col_back.button("Back", on_click=open_page, args=("private", 1), width="stretch")
        col_next.button("Show the valuation", type="primary", on_click=open_page, args=("private", 3),
                        width="stretch")

    # --- Step 3: the valuation -----------------------------------------------------------
    else:
        company, private_inputs = stored_private_company()
        # The title on the left, the two buttons on the right, each as wide as its text.
        header = st.container(horizontal=True, vertical_alignment="center")
        header.title(company["name"], anchor=False, width="stretch")
        header.button("Change figures", on_click=open_page, args=("private", 1))
        header.button("All assumptions", on_click=open_page, args=("private", 2))

        # As for a listed company: the user's own values and own peers (Multiples tab).
        assumptions = dict(st.session_state["assumptions"].get(company["ticker"], {}))
        own_peers = st.session_state.get("peers", {}).get(company["ticker"])
        if own_peers:
            assumptions["peer_tickers"] = tuple(own_peers)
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
    tab_screener.render()                       # the sidebar leads back, so no "Back" button here
