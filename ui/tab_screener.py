"""
tab_screener.py - the Screener page: find companies that look cheap AND good.

The numbers come from data/screener.csv, which valuation/screener.py computes
for all companies (see that file for what every number means). This page only
filters, shows and explains them:

    1. short explanation
    2. "How do you want to search?": the user picks ONE of two ways
         a) our two scores: companies that look good on AVERAGE over all
            measures (minimum value score, minimum quality score, debt and
            profit filters)
         b) own criteria: a minimum and / or maximum for single measures
            (e.g. P/E at most 15 and DCF upside at least 20%)
       The choice is remembered in st.session_state["screener_method"].
    3. the settings of that way, plus the filters that apply to both
       (search by name, region, sector, size). Nothing is listed before the
       user presses "Show companies"; afterwards the box is folded but can be
       opened and changed at any time, and the list follows.
    4. a chart: quality score (x) against value score (y)
    5. the table, the cheapest companies first
    6. a button to open one company in the valuation
"""

import plotly.graph_objects as go
import streamlit as st

from ui.data import load_screener
from ui.style import hint, section_label, style_chart

# Columns of the table: (column of screener.csv, title, kind). The kind
# decides how the number is shown: "x" = multiple, "pct" = percent, "score".
TABLE_COLUMNS = [
    ("value_score", "Value score", "score"),
    ("quality_score", "Quality score", "score"),
    ("pe", "P/E", "x"),
    ("ev_ebitda", "EV/EBITDA", "x"),
    ("ev_sales", "EV/Sales", "x"),
    ("pb", "P/B", "x"),
    ("fcf_yield", "FCF yield (%)", "pct"),
    ("dcf_upside", "DCF upside (%)", "pct"),
    ("ml_upside", "ML multiple upside (%)", "pct"),
    ("growth_forecast", "Growth forecast (%)", "pct"),
    ("roa", "Return on assets (%)", "pct"),
    ("ebitda_margin", "EBITDA margin (%)", "pct"),
    ("net_debt_to_ebitda", "Net debt / EBITDA", "x"),
]

# The two ways to search: (value stored in st.session_state, text on the button).
METHODS = {
    "scores": "Use our value and quality scores",
    "own": "Use your own criteria",
}


# ---------------------------------------------------------------------------
# The filters as plain calculations (no boxes on the page, so they are easy to test)
# ---------------------------------------------------------------------------

def common_filter(table, search, regions, sectors, min_size):
    """True/False per company: does it fit the name search, region, sector and size?

    Used by both ways of searching. An empty search or list means "no filter".
    min_size is in USD billions.
    """
    keep = table["market_cap_usd"] >= min_size * 1e9
    if search.strip():
        text = search.strip().lower()
        keep &= (table["name"].str.lower().str.contains(text, regex=False, na=False)
                 | table["ticker"].str.lower().str.contains(text, regex=False, na=False))
    if regions:
        keep &= table["region"].isin(regions)
    if sectors:
        keep &= table["sector"].isin(sectors)
    return keep


def score_filter(table, min_value, min_quality, limit_debt, only_profitable):
    """True/False per company: does it pass the two scores and the debt / profit filters?"""
    keep = table["ticker"].notna()                  # start: every company passes
    # A minimum of 0 means "no limit": then companies without a score pass too.
    if min_value > 0:
        keep &= table["value_score"] >= min_value
    if min_quality > 0:
        keep &= table["quality_score"] >= min_quality
    if limit_debt:
        keep &= table["net_debt_to_ebitda"] <= 4.0
    if only_profitable:
        keep &= table["pe"] > 0
    return keep


# ---------------------------------------------------------------------------
# The boxes on the page
# ---------------------------------------------------------------------------

def common_boxes(table):
    """Search, region, sector and size; returns True/False per company."""
    col_search, col_region, col_sector, col_size = st.columns(4)
    search = col_search.text_input("Search by name or ticker", "", placeholder="e.g. Apple or AAPL")
    regions = col_region.multiselect("Region", sorted(table["region"].dropna().unique()),
                                     placeholder="All regions")
    sectors = col_sector.multiselect("Sector", sorted(table["sector"].dropna().unique()),
                                     placeholder="All sectors")
    min_size = col_size.number_input("Market cap at least (USD bn)", min_value=0.0, value=0.0, step=1.0)
    return common_filter(table, search, regions, sectors, min_size)


def score_boxes(table):
    """The two score sliders and the debt and profit filters; returns True/False per company."""
    col_value, col_quality, col_debt, col_profit = st.columns(4)
    min_value = col_value.slider("Value score at least", 0, 100, 60,
                                 help="100 means the cheapest company of its sector. "
                                      "Put it to 0 if you don't care how cheap a company is.")
    min_quality = col_quality.slider("Quality score at least", 0, 100, 50,
                                     help="100 means the best company of its sector. "
                                          "Put it to 0 if you don't care about quality.")
    limit_debt = col_debt.checkbox("Net debt / EBITDA at most 4", value=True,
                                   help="We added this because companies with a lot of debt are riskier. "
                                        "It also leaves out companies with a negative EBITDA.")
    only_profitable = col_profit.checkbox("Only companies with a profit", value=True,
                                          help="Leaves out companies that made a loss (no positive P/E).")
    return score_filter(table, min_value, min_quality, limit_debt, only_profitable)


def own_criteria_filter(table):
    """The boxes for the user's own criteria; returns True/False per company (passes all of them?).

    The user first picks the measures, then gets a "at least" and a "at most"
    box for each one. An empty box means "no limit". Percent measures are
    typed in percent (20 = 20%). A company without a value for a chosen
    measure does not pass.
    """
    titles = {}
    for column, title, kind in TABLE_COLUMNS:
        titles[title] = (column, kind)
    chosen = st.multiselect(
        "Which measures do you want to set limits for?", list(titles),
        placeholder="Choose one or more measures",
        help="For example: choose P/E and DCF upside, then type 15 as the highest P/E and 20 as the "
             "lowest DCF upside.")
    keep = table["ticker"].notna()                  # start: every company passes
    if not chosen:
        hint("Pick at least one measure above. Until then every company passes.")
    for title in chosen:
        column, kind = titles[title]
        values = table[column]
        if kind == "pct":
            values = values * 100                   # the user thinks in percent
        col_name, col_min, col_max = st.columns([2, 1, 1])
        col_name.markdown(f"**{title}**")
        lowest = col_min.number_input("at least", value=None, key=f"criterion_min_{column}",
                                      placeholder="no limit")
        highest = col_max.number_input("at most", value=None, key=f"criterion_max_{column}",
                                       placeholder="no limit")
        keep &= values.notna()
        if lowest is not None:
            keep &= values >= lowest
        if highest is not None:
            keep &= values <= highest
    return keep


def open_company(ticker):
    """Called when the button is pressed: switch to the valuation of this company.

    st.session_state remembers values between two runs of the app; the
    app (app.py) then shows the "listed company" flow with this company chosen.
    """
    st.session_state["screen"] = "listed"
    st.session_state["company_ticker"] = ticker
    st.session_state["listed_step"] = 2             # straight to the assumptions of this company


# ---------------------------------------------------------------------------
# The page
# ---------------------------------------------------------------------------

def render():
    """Fill the Screener page."""
    st.title("Stock screener")
    table = load_screener()
    if table is None:
        st.info("We haven't built the screener table on this computer yet. You can build it once "
                "from the project folder (it takes about 30 minutes): `python -m valuation.screener`")
        return

    # --- 1. Explanation -------------------------------------------------------------
    st.markdown(
        "Since we already had the data and the valuation models for all the companies in our "
        f"database, we decided to also build a stock screener for them ({len(table):,} companies, "
        "without banks and insurers). It ranks every company against the others of "
        "its sector: how cheap it looks (**value score**) and how good the business is "
        "(**quality score**). The goal is to give you a short list of companies that are worth a "
        "closer look. To use it, you pick how you want to search, set a few limits and press "
        "**Show companies**. Any company in the list can then be valued with one click."
    )
    with st.expander("How we compute the two scores"):
        st.markdown(
            "**Value score.** For every company we look at 7 measures of how cheap it is: P/E, "
            "EV/EBITDA, EV/Sales, P/B, the free cash flow yield, and the upside that our own two "
            "models see, the DCF and the ML-adjusted multiple (upside = value of the shares "
            "according to the model / market value - 1). We rank each measure inside the sector "
            "and take the average, so 100 means the cheapest company of its sector.\n\n"
            "**Quality score.** The same idea with return on assets, EBITDA margin, low net "
            "debt / EBITDA and the revenue growth forecast of our ML model.\n\n"
            "**Why we rank inside the sector.** Raw numbers can't be compared across industries "
            "(software always trades at a higher EV/EBITDA than steel). Our DCF is also "
            "conservative, so for most companies it comes out below the market value. A rank "
            "only asks which companies look best next to similar ones, which avoids both "
            "problems.\n\n"
            "We left out banks and insurers, because enterprise value methods don't fit them. "
            "Please see the list as a starting point for your own research, not as investment advice."
        )

    # --- 2. How do you want to search? ---------------------------------------------------
    section_label("1. How do you want to search?")
    remembered = st.session_state.get("screener_method")
    method = st.segmented_control("How do you want to search?", list(METHODS), format_func=METHODS.get,
                                  default=remembered, label_visibility="collapsed")
    if method != remembered:
        # A new way of searching: remember it, and wait for "Show companies" again.
        st.session_state["screener_method"] = method
        st.session_state["screener_shown"] = False
    if method is None:
        hint("Our scores are the quick way: they combine many measures into two numbers. "
             "Your own criteria are for when you already know what you want, e.g. a P/E below 15.")
        return

    # --- 3. The settings ----------------------------------------------------------------
    # The settings sit in a box that is open until the first search and folded
    # afterwards. "screener_shown" remembers that the user has searched.
    shown = st.session_state.get("screener_shown", False)
    section_label("2. Your settings")
    filters = st.expander("Search settings (click to change)" if shown else "Search settings",
                          expanded=not shown)
    with filters:
        if method == "scores":
            st.markdown("**Our scores**")
            keep = score_boxes(table)
        else:
            st.markdown("**Your own criteria**")
            keep = own_criteria_filter(table)
        st.markdown("**Which companies?** (optional, leave empty for all)")
        keep &= common_boxes(table)
        st.caption(f"{int(keep.sum())} of {len(table)} companies pass these settings.")
        if st.button("Show companies", type="primary"):
            st.session_state["screener_shown"] = True
            st.rerun()
    if not shown:
        return                          # no list before the first search

    section_label("3. Companies that fit")
    found = table[keep].sort_values("value_score", ascending=False)
    show_results(table, found)


def show_results(table, found):
    """The chart, the table and the button to open one company."""
    st.markdown(f"**{len(found)} of {len(table)} companies** pass your settings.")
    if found.empty:
        st.warning("No company passes your settings. Try lower limits, or remove a filter or a criterion.")
        return

    # --- 4. Chart: quality against value ----------------------------------------------
    figure = go.Figure()
    figure.add_trace(go.Scatter(
        x=table["quality_score"], y=table["value_score"], mode="markers", name="All companies",
        marker={"color": "rgba(255, 255, 255, 0.14)", "size": 5}, hoverinfo="skip",
    ))
    figure.add_trace(go.Scatter(
        x=found["quality_score"], y=found["value_score"], mode="markers", name="Pass your settings",
        marker={"color": "#5E6AD2", "size": 8, "line": {"color": "#0F1011", "width": 1}},
        text=found["name"] + " (" + found["ticker"] + ")",
        hovertemplate="%{text}<br>quality %{x:.0f}, value %{y:.0f}<extra></extra>",
    ))
    figure.update_layout(xaxis_title="Quality score (100 = best of its sector)",
                         yaxis_title="Value score (100 = cheapest of its sector)",
                         height=420, margin={"t": 20}, legend={"orientation": "h", "y": -0.25})
    hint("The companies we find most interesting are in the top right: cheap and good at the same time.")
    st.plotly_chart(style_chart(figure), width="stretch")

    # --- 5. Table -----------------------------------------------------------------------
    shown = found[["ticker", "name", "region", "sector"]].copy()
    shown["Market cap (USD bn)"] = (found["market_cap_usd"] / 1e9).round(1)
    for column, title, kind in TABLE_COLUMNS:
        if kind == "pct":
            shown[title] = (found[column] * 100).round(1)
        elif kind == "score":
            shown[title] = found[column].round(0)
        else:
            shown[title] = found[column].round(1)
    st.dataframe(shown, hide_index=True, width="stretch", height=460)
    st.caption("You can sort by clicking a column title. Upside = value of the shares according to "
               "our model / market value - 1 (we cut it off at -100% and +300%). P/E, P/B and FCF "
               "yield use the last reported figures, EV/EBITDA and EV/Sales the last fiscal year.")

    # --- 6. Open one company in the valuation ---------------------------------------------
    labels = {}
    for _, row in found.iterrows():
        labels[row["ticker"]] = f"{row['name']} ({row['ticker']})"
    col_choice, col_button = st.columns([3, 1])
    chosen = col_choice.selectbox("Want to see one of them in detail?", list(labels), format_func=labels.get)
    col_button.write("")            # moves the button down to the height of the box
    col_button.button("Value this company", type="primary", on_click=open_company, args=(chosen,))
