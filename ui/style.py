"""
style.py - the look of the app: colours, a little CSS, and small layout helpers.

The design is modelled on the app "Linear" (linear.app): a dark grey page,
light grey text in one plain sans-serif font (Inter), small sizes, a lot of
empty space, thin almost invisible lines instead of boxes, and one muted
indigo accent that is used only for the thing the user should do next.

The base colours come from .streamlit/config.toml. This file adds:

    1. the colours of the charts (the same family as the theme),
    2. apply_style(): CSS that Streamlit has no setting for,
    3. small text helpers used on every screen (page_title, hint, source_tag),
    4. style_chart(): the same quiet look for every Plotly chart.

CSS = "cascading style sheets", the language that tells a browser how a web
page should look. Streamlit builds the page; with st.markdown(...,
unsafe_allow_html=True) we can hand the browser a few extra rules.
"""

import html

import streamlit as st

# ---------------------------------------------------------------------------
# 1. Colours
# ---------------------------------------------------------------------------

ACCENT = "#5E6AD2"          # indigo: the main action, the base case, the DCF
ACCENT_LIGHT = "#8D95E5"
BLUE = "#4EA7FC"            # the multiples
BLUE_LIGHT = "#8FC4FB"
PINK = "#C084C6"            # the LBO
GREEN = "#4CB782"           # raises the value / above the base case
RED = "#EB5757"             # lowers the value / below the base case
YELLOW = "#F2C94C"          # the market value of today
GREY = "#8A8F98"            # secondary text, reference data
TEXT = "#E6E7E9"
LINE = "rgba(255, 255, 255, 0.08)"      # thin lines and borders
SURFACE = "#16171A"                     # a slightly lighter area on the page


# ---------------------------------------------------------------------------
# 2. CSS
# ---------------------------------------------------------------------------

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&display=swap');

/* One font everywhere, a little smaller than Streamlit's default. */
html, body, [class*="st-"], .stMarkdown, button, input, textarea {{
    font-family: 'Inter', -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif;
}}
html {{ font-size: 15px; }}
/* ...except the small icons (arrows of the folding boxes etc.): they are letters of an icon
   font, and with Inter they would show up as words like "arrow_right". */
[data-testid="stIconMaterial"], [data-testid="stExpanderIcon"], .material-symbols-rounded {{
    font-family: 'Material Symbols Rounded' !important;
}}

/* The sidebar: the map of the app. Its buttons look like plain links, left-aligned. */
[data-testid="stSidebar"] {{ border-right: 1px solid {LINE}; }}
[data-testid="stSidebar"] .stButton button {{
    justify-content: flex-start; border: none; background: transparent; color: {GREY};
    padding: 0.15rem 0.6rem; min-height: 1.8rem;
}}
[data-testid="stSidebar"] .stButton button > div {{ justify-content: flex-start; width: 100%; }}
[data-testid="stSidebar"] .stButton button:hover {{ background: rgba(255, 255, 255, 0.05); color: {TEXT}; }}
[data-testid="stSidebar"] .stButton button[kind="secondary"] {{ background: rgba(255, 255, 255, 0.07); color: {TEXT}; }}
[data-testid="stSidebar"] .stButton button:disabled {{ color: rgba(138, 143, 152, 0.4); background: transparent; }}

/* An assumption the user changed: its box gets an indigo frame. */
[class*="st-key-changed_"] [data-baseweb="input"] {{ border-color: rgba(94, 106, 210, 0.8) !important; }}

/* A narrow, centred page with a lot of air, like a document. */
.block-container {{ padding-top: 2.5rem; padding-bottom: 5rem; max-width: 1080px; }}

/* Headings: medium weight, tight spacing, not large. */
h1 {{ font-size: 1.75rem !important; font-weight: 600 !important; letter-spacing: -0.02em; padding-bottom: 0.2rem; }}
h2 {{ font-size: 1.25rem !important; font-weight: 600 !important; letter-spacing: -0.015em; }}
h3 {{ font-size: 1.05rem !important; font-weight: 600 !important; letter-spacing: -0.01em; }}
p, li {{ line-height: 1.6; }}

/* Key figures: no box, a small grey label above a plain number. */
[data-testid="stMetric"] {{ padding: 0.2rem 0 0.6rem 0; }}
[data-testid="stMetricLabel"] p {{ font-size: 0.8rem; color: {GREY}; }}
[data-testid="stMetricValue"] {{ font-size: 1.5rem; font-weight: 500; letter-spacing: -0.02em; }}

/* Tabs: plain words, the active one in white with a thin line under it. */
[data-baseweb="tab-list"] {{ gap: 1.5rem; border-bottom: 1px solid {LINE}; }}
[data-baseweb="tab"] {{ padding-left: 0; padding-right: 0; }}
[data-baseweb="tab"] p {{ font-size: 0.9rem; font-weight: 500; }}
[data-baseweb="tab-highlight"] {{ background-color: {TEXT}; height: 1px; }}
[data-baseweb="tab"][aria-selected="true"] p {{ color: {TEXT}; }}
[data-baseweb="tab"][aria-selected="false"] p {{ color: {GREY}; }}

/* Buttons: small, flat, slightly rounded. Secondary buttons are almost invisible. */
.stButton button {{
    border-radius: 6px; font-size: 0.87rem; font-weight: 500; padding: 0.3rem 0.85rem; min-height: 2rem;
    border: 1px solid {LINE}; background: {SURFACE};
}}
.stButton button:hover {{ border-color: rgba(255, 255, 255, 0.18); color: {TEXT}; }}
.stButton button[kind="primary"] {{ background: {ACCENT}; border-color: {ACCENT}; color: white; }}
.stButton button[kind="primary"]:hover {{ background: #6C78E0; border-color: #6C78E0; color: white; }}
/* Tertiary buttons (e.g. "Reset" below a box) are only a word. */
.stButton button[kind="tertiary"] {{ border: none; background: transparent; color: {GREY}; padding: 0 0.3rem; }}
.stButton button[kind="tertiary"]:hover {{ color: {TEXT}; background: transparent; }}

/* Input boxes, folding boxes and bordered blocks: thin lines, small corners. */
[data-baseweb="input"], [data-baseweb="select"] > div, [data-baseweb="textarea"] {{
    border-radius: 6px !important; border-color: {LINE} !important;
}}
[data-testid="stExpander"] details {{ border: 1px solid {LINE}; border-radius: 8px; background: transparent; }}
[data-testid="stVerticalBlockBorderWrapper"] {{ border-color: {LINE} !important; border-radius: 8px; }}
label p {{ font-size: 0.85rem !important; color: {TEXT}; }}
hr {{ border-color: {LINE}; margin: 1.6rem 0; }}

/* Our own small text elements (see the helpers below). */
.abv-top {{ font-size: 0.85rem; color: {GREY}; margin-bottom: 2rem; }}
.abv-top b {{ color: {TEXT}; font-weight: 600; }}
.abv-hint {{ color: {GREY}; font-size: 0.9rem; line-height: 1.55; margin: 0; }}
.abv-group {{ font-size: 0.8rem; font-weight: 500; color: {GREY}; margin: 1.4rem 0 0.4rem 0; }}
.abv-source {{
    display: inline-block; font-size: 0.74rem; color: {GREY}; border: 1px solid {LINE}; border-radius: 4px;
    padding: 0.05rem 0.4rem; margin: 0 0 0.9rem 0;
}}
.abv-source.ml {{ color: {ACCENT_LIGHT}; border-color: rgba(94, 106, 210, 0.45); }}
.abv-steps {{ font-size: 0.87rem; color: {GREY}; margin: 0 0 1.6rem 0; }}
.abv-steps .now {{ color: {TEXT}; font-weight: 500; }}
.abv-steps .sep {{ margin: 0 0.6rem; opacity: 0.5; }}
</style>
"""


def apply_style():
    """Hand the CSS to the browser. Called once at the top of app.py."""
    st.markdown(CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# 3. Text helpers
# ---------------------------------------------------------------------------

def top_line(path):
    """The quiet line at the very top: the app name and where the user is."""
    st.markdown(f'<div class="abv-top"><b>Valuation</b> &nbsp;/&nbsp; {path}</div>', unsafe_allow_html=True)


def step_line(steps, current):
    """Shows the steps of a flow in one line, the current one in white:
    'Company  >  Assumptions  >  Valuation'."""
    parts = []
    for number, name in enumerate(steps, start=1):
        if number == current:
            parts.append(f'<span class="now">{number}. {name}</span>')
        else:
            parts.append(f"{number}. {name}")
    st.markdown('<p class="abv-steps">' + '<span class="sep">›</span>'.join(parts) + "</p>",
                unsafe_allow_html=True)


def hint(text):
    """A line of grey secondary text."""
    st.markdown(f'<p class="abv-hint">{text}</p>', unsafe_allow_html=True)


def group_title(text):
    """A small grey title above a group of inputs."""
    st.markdown(f'<p class="abv-group">{text}</p>', unsafe_allow_html=True)


def title_with_logo(container, name, logo):
    """The big page title, with the company logo in front of it if there is one.

    logo: a data URL from company_logo (ui/data.py) or None (then a normal title).
    The logo sits on a small white tile, so dark logos (e.g. Apple's black apple)
    stay visible on the dark background.
    """
    if logo is None:
        container.title(name)
        return
    container.markdown(
        f'<h1 style="display:flex; align-items:center; gap:0.6rem;">'
        f'<img src="{logo}" alt="" style="width:2.6rem; height:2.6rem; object-fit:contain; '
        f'background:#fff; border-radius:0.5rem; padding:0.25rem;">'
        f"{html.escape(name)}</h1>",
        unsafe_allow_html=True,
    )


# Kept for the screener page (same look as a group title).
section_label = group_title


def source_tag(text, from_ml=False):
    """A small tag that says where a number comes from, e.g. 'ML growth model'.
    Numbers that come from our machine-learning models get the accent colour."""
    css_class = "abv-source ml" if from_ml else "abv-source"
    st.markdown(f'<span class="{css_class}">{text}</span>', unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# 4. Charts
# ---------------------------------------------------------------------------

def style_chart(figure):
    """The same quiet look for every Plotly chart: no background, thin grid lines."""
    figure.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font={"color": TEXT, "family": "Inter, 'Segoe UI', sans-serif", "size": 13},
    )
    figure.update_xaxes(gridcolor=LINE, zerolinecolor=LINE)
    figure.update_yaxes(gridcolor=LINE, zerolinecolor=LINE)
    return figure
