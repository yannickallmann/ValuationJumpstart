# AI notice: Created with the assistance of Claude Code (Anthropic).
# Reviewed and adapted by the project team.
"""
style.py - the look of the app: its name, colours, a little CSS, and small layout helpers.

The design is modelled on the app "Linear" (linear.app): a dark grey page,
light grey text in one plain sans-serif font (Inter), small sizes, a lot of
empty space, thin almost invisible lines instead of boxes, and one muted
indigo accent that is used only for the thing the user should do next.

HOW TO READ THIS FILE
The base colours come from .streamlit/config.toml. This file adds:

    1. APP_NAME and the colours of the charts (the same family as the theme),
    2. apply_style(): CSS that Streamlit has no setting for (and, on the start
       page, the app name in place of the sidebar),
    3. small text helpers used on every screen (top_line, hint, group_title).
       source_tag is not used any more: the assumptions page has its own
       clickable tags (info_tag in ui/assumptions.py),
    4. style_chart(): the same quiet look for every Plotly chart.

CSS = "cascading style sheets", the language that tells a browser how a web
page should look. Streamlit builds the page; with st.markdown(...,
unsafe_allow_html=True) we can hand the browser a few extra rules.
"""

import streamlit as st

# ---------------------------------------------------------------------------
# 1. The name of the app and the colours
# ---------------------------------------------------------------------------

# The name in the browser tab, in the sidebar and on the start page.
# To rename the app, change only this line.
APP_NAME = "Valuation Jumpstart"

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

# Three distances that put the app name in the sidebar on the same line as the grey
# line at the top of the page (top_line). Measured in the browser (Streamlit 1.58 and 1.67):
#   page:    its content starts PAGE_TOP below the top of the window,
#   sidebar: its content starts SIDEBAR_HEADER below it (the row with the fold button),
#   both:    then the same 1rem of space before the first line.
# The name is about 15 px higher than the grey line, so it moves up NAME_LIFT more:
# then the middle of the name and the middle of the grey line are on one line.
PAGE_TOP = "40px"
SIDEBAR_HEADER = "3.75rem"
NAME_LIFT = "8px"

# The start page has no sidebar. It draws the app name on its own, at exactly the place
# where the sidebar shows it on all other pages, so the name does not move when the user
# opens a part of the app and the sidebar appears. Measured in the browser: the text of
# the name in the sidebar starts 32 px from the left and 47 px from the top of the window.
LOGO_LEFT = "32px"
LOGO_TOP = "47px"


# ---------------------------------------------------------------------------
# 2. CSS
# ---------------------------------------------------------------------------

# The font Inter is loaded from Google Fonts by the browser when the app opens (the
# @import line below), so it needs an internet connection. Without one, the browser
# uses the next font of the list (e.g. Segoe UI or Helvetica): the app still works,
# it only looks slightly different.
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

/* An assumption the user changed: its box gets an indigo frame. */
[class*="st-key-changed_"] [data-baseweb="input"] {{ border-color: rgba(94, 106, 210, 0.8) !important; }}

/* The page: centred, at most 1400 px wide, with 48 px of air left and right, so it
   uses the screen of a laptop (1440 px) and of a large monitor (1920 px).
   padding-top = PAGE_TOP (see the sidebar title below, which sits on the same line). */
.block-container {{
    padding-top: {PAGE_TOP}; padding-bottom: 5rem; padding-left: 48px; padding-right: 48px;
    max-width: 1400px;
}}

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

/* A main button that cannot be pressed yet (e.g. "Continue" before a company is chosen): grey, not indigo. */
.stButton button[kind="primary"]:disabled {{
    background: {SURFACE}; border-color: {LINE}; color: rgba(138, 143, 152, 0.5);
}}

/* ---- The sidebar: the map of the app. ----
   Sizes in px on a 4 px scale (4, 8, 12, 16, 24, 32, 40, 48). Every line starts at the same
   left edge (12 px inside the sidebar content); the steps are indented by 16 px more. */
[data-testid="stSidebar"] {{ border-right: 1px solid {LINE}; }}
/* The content is one column as high as the window. The Data box gets margin-top: auto,
   which pushes it down to the very bottom. */
[data-testid="stSidebarContent"] {{ display: flex; flex-direction: column; }}
[data-testid="stSidebarUserContent"] {{
    padding-top: 0; padding-bottom: 16px; flex-grow: 1; display: flex; flex-direction: column;
}}
[data-testid="stSidebarUserContent"] > div {{ flex-grow: 1; display: flex; flex-direction: column; }}
[data-testid="stSidebarUserContent"] > div > [data-testid="stVerticalBlock"] {{ flex-grow: 1; }}
.st-key-data_box, [data-testid="stSidebar"] div:has(> .st-key-data_box) {{ margin-top: auto; }}

/* Every link is a button that looks like a line of text. All lines of a level have the same
   height and no gap between them, so the distance between the lines is the same.
   The three parts: 40 px high, 16 px text. */
[data-testid="stSidebar"] .stButton button {{
    justify-content: flex-start; border: none; border-radius: 6px; background: transparent;
    color: {GREY}; padding: 0 12px; min-height: 40px; height: 40px;
}}
[data-testid="stSidebar"] .stButton button > div {{ justify-content: flex-start; width: 100%; min-width: 0; }}
/* A long company name is cut with "..." instead of breaking the line. */
[data-testid="stSidebar"] .stButton button p {{
    font-size: 16px; font-weight: 500; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
}}
/* The steps of the open part: a little smaller (36 px high, 15 px text). */
[data-testid="stSidebar"] .st-key-nav_steps .stButton button {{ min-height: 36px; height: 36px; }}
[data-testid="stSidebar"] .st-key-nav_steps .stButton button p {{ font-size: 15px; }}
/* The states: hover = a faint background; the page the user is on (type "secondary") = a lighter
   background and white text; the part the user is in = white text; not possible yet = dim. */
[data-testid="stSidebar"] .stButton button:hover {{ background: rgba(255, 255, 255, 0.04); color: {TEXT}; }}
[data-testid="stSidebar"] .stButton button[kind="secondary"] {{ background: rgba(255, 255, 255, 0.08); color: {TEXT}; }}
[data-testid="stSidebar"] [class*="st-key-nav_open_"] button {{ color: {TEXT}; }}
[data-testid="stSidebar"] .stButton button:disabled {{ color: {GREY}; opacity: 0.4; background: transparent; }}

/* The steps of the open part: 16 px further in, with a thin guide line that shows they belong to it. */
.st-key-nav_steps {{ margin: 4px 0 8px 12px; padding-left: 4px; border-left: 1px solid {LINE}; }}

/* The app name at the top: big and bold, with 40 px of space below it.
   It sits on the same line as the grey line at the top of the page (top_line), see
   PAGE_TOP, SIDEBAR_HEADER and NAME_LIFT at the top of this file. */
.st-key-nav_logo {{ margin: calc({PAGE_TOP} - {SIDEBAR_HEADER} - {NAME_LIFT}) 0 40px 0; }}
[data-testid="stSidebar"] .st-key-nav_logo button {{ color: {TEXT}; height: auto; min-height: 0; line-height: 1.2; }}
[data-testid="stSidebar"] .st-key-nav_logo button p {{ font-size: 22px; font-weight: 600; letter-spacing: -0.015em; }}
[data-testid="stSidebar"] .st-key-nav_logo button:hover {{ background: transparent; }}

/* The Data box: one grey line and a small "Update" menu, on the same left edge as the links.
   Both are exactly 32 px high and have no margin, so "Update" sits on the line of the date. */
.st-key-data_box {{ padding-left: 12px; }}
.st-key-data_box [data-testid="stHorizontalBlock"] {{ flex-wrap: nowrap; gap: 4px; align-items: center; }}
/* Streamlit pulls every text up by 1rem at its bottom (a negative margin); here that would
   push the date below the middle of the line, so we take it away. */
.st-key-data_box [data-testid="stMarkdownContainer"] {{ margin-bottom: 0; }}
.st-key-data_box p, .st-key-data_box [data-testid="stMarkdownContainer"] p.abv-hint {{
    font-size: 14px; font-weight: 500; line-height: 32px; margin: 0; color: {GREY};
}}
.st-key-data_box [data-testid="stMarkdownContainer"] p.abv-hint[title] {{ cursor: help; }}
.st-key-data_box [data-testid="stPopover"] button {{
    border: none; background: transparent; color: {GREY}; height: 32px; min-height: 32px; padding: 0 8px;
}}
.st-key-data_box [data-testid="stPopover"] button p {{ font-size: 14px; line-height: 32px; margin: 0; }}
.st-key-data_box [data-testid="stPopover"] button:hover {{ color: {TEXT}; }}

/* Input boxes, folding boxes and bordered blocks: thin lines, small corners. */
[data-baseweb="input"], [data-baseweb="select"] > div, [data-baseweb="textarea"] {{
    border-radius: 6px !important; border-color: {LINE} !important;
}}
[data-testid="stExpander"] details {{ border: 1px solid {LINE}; border-radius: 8px; background: transparent; }}
[data-testid="stVerticalBlockBorderWrapper"] {{ border-color: {LINE} !important; border-radius: 8px; }}
label p {{ font-size: 0.85rem !important; color: {TEXT}; }}
hr {{ border-color: {LINE}; margin: 1.6rem 0; }}

/* The chips of a multiselect (e.g. the columns of the screener): quiet grey, because
   the indigo accent is kept for the one main button of a page. */
[data-baseweb="tag"], [data-tag] {{ background: rgba(255, 255, 255, 0.08) !important; color: {TEXT} !important; }}
[data-baseweb="tag"] span, [data-tag] span {{ color: {TEXT} !important; }}

/* No link icons next to the headings (Streamlit adds one that changes the address of the
   page, e.g. to "#value-a-listed-company"). app.py also turns them off with anchor=False. */
[data-testid="stHeaderActionElements"] {{ display: none !important; }}

/* Our own small text elements (see the helpers below). Streamlit gives every text
   paragraph its own size and no margin, so our rules name the text container too
   (a more specific rule wins). Spacing on a 4px scale. */
.abv-top {{ font-size: 0.85rem; color: {GREY}; margin-bottom: 2rem; }}
.abv-top b {{ color: {TEXT}; font-weight: 600; }}
[data-testid="stMarkdownContainer"] p.abv-hint {{ color: {GREY}; font-size: 0.9rem; line-height: 1.55; margin: 0; }}
[data-testid="stMarkdownContainer"] p.abv-group {{
    font-size: 1.05rem; font-weight: 600; color: {TEXT}; margin: 28px 0 8px 0;
}}
/* The text in a popover (e.g. the source tags of the assumptions): the same size as the "?" texts. */
[data-testid="stPopoverBody"] p {{ font-size: 0.875rem; line-height: 1.5; }}
.abv-source {{
    display: inline-block; font-size: 0.74rem; color: {GREY}; border: 1px solid {LINE}; border-radius: 4px;
    padding: 0.05rem 0.4rem; margin: 0 0 0.9rem 0;
}}
.abv-source.ml {{ color: {ACCENT_LIGHT}; border-color: rgba(94, 106, 210, 0.45); }}
</style>
"""


# Extra rule for the first run after the user went to another page. While Streamlit
# builds the new page, it keeps the old page on screen, greyed out ("stale"), until each
# part is replaced. This rule hides those old parts at once, so the old page disappears
# immediately. Only after a page change: on a normal rerun (e.g. a slider moved) the
# charts would otherwise blink.
HIDE_OLD_PAGE = """
<style>
[data-testid="stMain"] [data-stale="true"] { display: none; }
/* Bordered boxes (e.g. the cards of the start page) are not marked as old
   themselves, only their content is ("true" = old, "false" = new): hide a box
   that holds old content and nothing new yet. */
[data-testid="stMain"] [data-testid="stVerticalBlock"]:has([data-stale="true"]):not(:has([data-stale="false"])),
[data-testid="stMain"] [data-testid="stVerticalBlockBorderWrapper"]:has([data-stale="true"]):not(:has([data-stale="false"])) {
    display: none;
}
</style>
"""


# Extra rules for the start page ("home"): no sidebar and no button to open it, the
# content a little narrower and starting below the app name, and the app name itself
# (fixed at LOGO_LEFT / LOGO_TOP, in the same size, weight and colour as in the sidebar).
HOME_PAGE = f"""
<style>
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"],
[data-testid="stExpandSidebarButton"], [data-testid="stSidebarCollapseButton"] {{
    display: none !important;
}}
.block-container {{ max-width: 1100px; padding-top: 136px; }}
.abv-home-logo {{
    position: fixed; left: {LOGO_LEFT}; top: {LOGO_TOP}; z-index: 999991;
    font-size: 22px; font-weight: 600; letter-spacing: -0.015em; line-height: 1.6; color: {TEXT};
}}
</style>
<div class="abv-home-logo">{APP_NAME}</div>
"""


def apply_style(new_page=False, home=False):
    """Hand the CSS to the browser. Called once at the top of app.py.
    new_page=True: the user just went to another page, so hide the old page at once.
    home=True: the start page, without the sidebar (see HOME_PAGE)."""
    css = CSS
    if new_page:
        css = css + HIDE_OLD_PAGE
    if home:
        css = css + HOME_PAGE
    st.markdown(css, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# 3. Text helpers
# ---------------------------------------------------------------------------

def top_line(part, step=None):
    """The quiet line at the very top: where the user is, e.g. 'Listed company / Assumptions'."""
    text = f"<b>{part}</b>"
    if step is not None:
        text = text + f" &nbsp;/&nbsp; {step}"
    st.markdown(f'<div class="abv-top">{text}</div>', unsafe_allow_html=True)


def hint(text):
    """A line of grey secondary text."""
    st.markdown(f'<p class="abv-hint">{text}</p>', unsafe_allow_html=True)


def group_title(text):
    """A title above a group of inputs (a bit bigger than the labels of the inputs)."""
    st.markdown(f'<p class="abv-group">{text}</p>', unsafe_allow_html=True)


# An old name of group_title. Not used any more (the screener calls group_title itself).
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
