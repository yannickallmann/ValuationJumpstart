"""
style.py - the look of the app: colours, a little CSS, and small layout helpers.

The base colours come from .streamlit/config.toml (dark background, one accent
colour). This file adds:

    1. the colours of the charts (the same family as the theme),
    2. apply_style(): CSS that Streamlit has no setting for (no sidebar, panels
       with thin borders, numbers in a monospace font),
    3. section_label(), page_header(): small text helpers used on every screen,
    4. style_chart(): the same quiet look for every Plotly chart.

CSS = "cascading style sheets", the language that tells a browser how a web
page should look. Streamlit builds the page; with st.markdown(...,
unsafe_allow_html=True) we can hand the browser a few extra rules.
"""

import streamlit as st

# ---------------------------------------------------------------------------
# 1. Colours
# ---------------------------------------------------------------------------

ACCENT = "#3DD6C6"          # teal: the main result, the base case, active elements
BLUE = "#5B8DEF"            # second colour of the charts
BLUE_LIGHT = "#8FB1F5"
GREEN = "#4CC38A"           # raises the value / above the base case
RED = "#F0616D"             # lowers the value / below the base case
AMBER = "#F2B84B"           # the market value of today
GREY = "#7C8A9E"            # secondary text, reference data
PANEL = "#111823"
BORDER = "#1F2A3A"

# A monospace font makes numbers line up and gives the technical look.
MONO = "'JetBrains Mono', 'IBM Plex Mono', 'Cascadia Mono', Consolas, ui-monospace, monospace"


# ---------------------------------------------------------------------------
# 2. CSS
# ---------------------------------------------------------------------------

CSS = f"""
<style>
/* No sidebar: the app guides the user through screens instead. */
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"] {{ display: none; }}

/* Less empty space at the top, and a comfortable reading width. */
.block-container {{ padding-top: 2.2rem; max-width: 1280px; }}

/* Headings: light weight, a little letter spacing. */
h1, h2, h3 {{ font-weight: 600; letter-spacing: -0.01em; }}

/* Key figures (st.metric) as panels with a thin border; numbers in monospace. */
[data-testid="stMetric"] {{
    background: {PANEL}; border: 1px solid {BORDER}; border-radius: 6px; padding: 14px 16px;
}}
[data-testid="stMetricLabel"] p {{
    font-family: {MONO}; font-size: 0.72rem; letter-spacing: 0.08em; text-transform: uppercase; color: {GREY};
}}
[data-testid="stMetricValue"] {{ font-family: {MONO}; font-size: 1.45rem; }}

/* Tabs: small capitals, the active tab underlined in the accent colour. */
[data-baseweb="tab-list"] {{ gap: 1.6rem; border-bottom: 1px solid {BORDER}; }}
[data-baseweb="tab"] p {{
    font-family: {MONO}; font-size: 0.8rem; letter-spacing: 0.06em; text-transform: uppercase;
}}

/* Buttons and boxes with small corners and thin borders. */
.stButton button, .stDownloadButton button {{ border-radius: 4px; border: 1px solid {BORDER}; }}
[data-testid="stExpander"] details {{ border: 1px solid {BORDER}; border-radius: 6px; background: {PANEL}; }}
[data-testid="stVerticalBlockBorderWrapper"] {{ border-color: {BORDER} !important; border-radius: 6px; }}

/* Our own small text elements (see the helpers below). */
.abv-label {{
    font-family: {MONO}; font-size: 0.72rem; letter-spacing: 0.14em; text-transform: uppercase;
    color: {ACCENT}; margin: 0 0 0.35rem 0;
}}
.abv-muted {{ color: {GREY}; font-size: 0.92rem; }}
.abv-brand {{
    font-family: {MONO}; font-size: 0.78rem; letter-spacing: 0.22em; text-transform: uppercase; color: {GREY};
    border-bottom: 1px solid {BORDER}; padding-bottom: 0.7rem; margin-bottom: 1.4rem;
}}
.abv-brand b {{ color: {ACCENT}; font-weight: 600; }}
</style>
"""


def apply_style():
    """Hand the CSS to the browser. Called once at the top of app.py."""
    st.markdown(CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# 3. Text helpers
# ---------------------------------------------------------------------------

def brand_line(path):
    """The thin line at the very top: the app name and where the user is, e.g.
    'ABV / LISTED COMPANY'."""
    st.markdown(f'<div class="abv-brand"><b>ABV</b> &nbsp;/&nbsp; {path}</div>', unsafe_allow_html=True)


def section_label(text):
    """A small accent-coloured label above a block, e.g. '01 / CHOOSE A COMPANY'."""
    st.markdown(f'<p class="abv-label">{text}</p>', unsafe_allow_html=True)


def muted(text):
    """A line of grey secondary text."""
    st.markdown(f'<p class="abv-muted">{text}</p>', unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# 4. Charts
# ---------------------------------------------------------------------------

def style_chart(figure):
    """The same quiet look for every Plotly chart: no background, thin grid
    lines, monospace numbers on the axes."""
    figure.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#DCE3EC"},
        hoverlabel={"font": {"family": MONO}},
    )
    figure.update_xaxes(gridcolor=BORDER, zerolinecolor=BORDER, tickfont={"family": MONO, "size": 12})
    figure.update_yaxes(gridcolor=BORDER, zerolinecolor=BORDER, tickfont={"family": MONO, "size": 12})
    return figure
