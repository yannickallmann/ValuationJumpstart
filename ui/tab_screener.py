"""
tab_screener.py - the Screener page: find companies that look cheap AND good.

The numbers come from data/screener.csv, which valuation/screener.py computes
for all companies (see that file for what every number means). This page only
filters, shows and explains them:

    1. short explanation
    2. "What are you looking for?": the filters, in three groups that are combined
       (a company must pass all). Nothing is listed before the user presses
       "Show companies"; afterwards the box is folded but can be opened and
       changed at any time, and the list follows.
         a) which companies: search by name, region, sector, size
         b) the scores: companies that look good on AVERAGE over all measures
         c) your own criteria: a minimum and / or maximum for single measures
            (e.g. P/E at most 15 and DCF upside at least 20%)
    3. a chart: quality score (x) against value score (y)
    4. the table, the cheapest companies first
    5. a button to open one company in the valuation
"""

import plotly.graph_objects as go
import streamlit as st

from ui.data import load_screener
from ui.style import section_label, style_chart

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
        "Your own criteria (choose one or more measures, then set the limits)", list(titles),
        help="Example: choose P/E and DCF upside, then type 15 as the highest P/E and 20 as the "
             "lowest DCF upside.")
    keep = table["ticker"].notna()                  # start: every company passes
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


def render():
    """Fill the Screener page."""
    st.title("Which companies look cheap and good?")
    table = load_screener()
    if table is None:
        st.info("The screener table does not exist yet. Build it once from the project folder "
                "(about 30 minutes): `python -m valuation.screener`")
        return

    # --- 1. Explanation -------------------------------------------------------------
    st.markdown(
        "Value investing means buying a good company for less than it is worth. "
        "The **value score** says how cheap a company is compared with the other companies "
        "of its sector (100 = the cheapest), the **quality score** how good it is "
        "(profitability, low debt, growth). Interesting companies are in the top right of the chart."
    )
    with st.expander("How are the scores computed?"):
        st.markdown(
            "**Value score** = average rank inside the sector of 7 measures of cheapness: "
            "earnings / price (P/E), EBITDA / enterprise value (EV/EBITDA), revenue / enterprise "
            "value (EV/Sales), book value / price (P/B), free cash flow yield, and the upside "
            "according to our two models: the DCF and the ML-adjusted multiple "
            "(upside = model value of the shares / market value - 1).\n\n"
            "**Quality score** = average rank inside the sector of return on assets, EBITDA "
            "margin, low net debt / EBITDA and the ML revenue growth forecast.\n\n"
            "**Why ranks inside the sector?** Raw numbers cannot be compared across "
            "industries (software always has a higher EV/EBITDA than steel), and our DCF is "
            "conservative: for most companies it is below the market value. A rank only asks "
            "which companies look best compared with similar ones.\n\n"
            "Banks and insurers are not included (enterprise value methods do not fit them). "
            "This is a starting point for research, not investment advice."
        )

    # --- 2. What are you looking for? ----------------------------------------------------
    # The filters sit in a box that is open until the first search and folded
    # afterwards. "screener_shown" remembers that the user has searched.
    shown = st.session_state.get("screener_shown", False)
    section_label("What are you looking for?")
    filters = st.expander("Search settings (click to change)" if shown else "Search settings",
                          expanded=not shown)
    with filters:
        keep = filter_boxes(table)
        if st.button("Show companies", type="primary"):
            st.session_state["screener_shown"] = True
            st.rerun()
    if not shown:
        st.stop()                       # no list before the first search

    section_label("Companies that fit")
    found = table[keep].sort_values("value_score", ascending=False)
    show_results(table, found)


def filter_boxes(table):
    """The three groups of filters; returns True/False per company (passes all filters?)."""
    # --- a) Which companies? ---------------------------------------------------------------
    st.markdown("**1. Which companies?**")
    col_search, col_region, col_sector, col_size = st.columns(4)
    search = col_search.text_input("Search by name or ticker", "", placeholder="e.g. Apple or AAPL")
    regions = col_region.multiselect("Region", sorted(table["region"].dropna().unique()))
    sectors = col_sector.multiselect("Sector", sorted(table["sector"].dropna().unique()))
    min_size = col_size.number_input("Market cap at least (USD bn)", min_value=0.0, value=0.0, step=1.0)

    keep = table["market_cap_usd"] >= min_size * 1e9
    if search.strip():
        text = search.strip().lower()
        keep &= (table["name"].str.lower().str.contains(text, regex=False, na=False)
                 | table["ticker"].str.lower().str.contains(text, regex=False, na=False))
    if regions:
        keep &= table["region"].isin(regions)
    if sectors:
        keep &= table["sector"].isin(sectors)

    # --- b) The scores: good on average over all measures --------------------------------
    st.markdown("**2. Companies that look good on average** (the two scores; set both to 0 to switch this off)")
    col_value, col_quality, col_debt, col_profit = st.columns(4)
    min_value = col_value.slider("Value score at least", 0, 100, 60)
    min_quality = col_quality.slider("Quality score at least", 0, 100, 50)
    limit_debt = col_debt.checkbox("Net debt / EBITDA at most 4", value=True,
                                   help="Companies with a lot of debt are riskier. Companies with a "
                                        "negative EBITDA are also left out by this filter.")
    only_profitable = col_profit.checkbox("Only companies with a profit", value=True,
                                          help="Leaves out companies with a loss (no positive P/E).")
    # A score of 0 as the minimum means "no filter": companies without a score pass too.
    if min_value > 0:
        keep &= table["value_score"] >= min_value
    if min_quality > 0:
        keep &= table["quality_score"] >= min_quality
    if limit_debt:
        keep &= table["net_debt_to_ebitda"] <= 4.0
    if only_profitable:
        keep &= table["pe"] > 0

    # --- c) The user's own criteria --------------------------------------------------------
    st.markdown("**3. Your own criteria** (optional)")
    keep &= own_criteria_filter(table)
    st.caption(f"{int(keep.sum())} of {len(table)} companies pass these settings.")
    return keep


def show_results(table, found):
    """The chart, the table and the button to open one company."""
    st.markdown(f"**{len(found)} of {len(table)} companies** pass the filters.")
    if found.empty:
        st.warning("No company passes the filters. Lower the scores, remove a criterion or "
                   "untick a box.")
        return

    # --- 3. Chart: quality against value ----------------------------------------------
    figure = go.Figure()
    figure.add_trace(go.Scatter(
        x=table["quality_score"], y=table["value_score"], mode="markers", name="All companies",
        marker={"color": "rgba(255, 255, 255, 0.14)", "size": 5}, hoverinfo="skip",
    ))
    figure.add_trace(go.Scatter(
        x=found["quality_score"], y=found["value_score"], mode="markers", name="Pass the filters",
        marker={"color": "#5E6AD2", "size": 8, "line": {"color": "#0F1011", "width": 1}},
        text=found["name"] + " (" + found["ticker"] + ")",
        hovertemplate="%{text}<br>quality %{x:.0f}, value %{y:.0f}<extra></extra>",
    ))
    figure.update_layout(xaxis_title="Quality score (100 = best of its sector)",
                         yaxis_title="Value score (100 = cheapest of its sector)",
                         height=420, margin={"t": 20}, legend={"orientation": "h", "y": -0.25})
    st.plotly_chart(style_chart(figure), width="stretch")

    # --- 4. Table -----------------------------------------------------------------------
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
    st.caption("Click a column title to sort. Upside = value of the shares according to the model "
               "/ market value - 1 (cut off at -100% and +300%). P/E, P/B and FCF yield use the "
               "last reported figures; EV/EBITDA and EV/Sales the last fiscal year.")

    # --- 5. Open one company in the valuation ---------------------------------------------
    labels = {}
    for _, row in found.iterrows():
        labels[row["ticker"]] = f"{row['name']} ({row['ticker']})"
    col_choice, col_button = st.columns([3, 1])
    chosen = col_choice.selectbox("Look at one of them in detail", list(labels), format_func=labels.get)
    col_button.write("")            # moves the button down to the height of the box
    col_button.button("Value this company", type="primary", on_click=open_company, args=(chosen,))
