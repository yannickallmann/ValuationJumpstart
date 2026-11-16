"""
tab_screener.py - the Screener page: find companies that look cheap AND good.

The numbers come from data/screener.csv, which valuation/screener.py computes
for all companies (see that file for what every number means). This page only
filters, shows and explains them:

    1. short explanation
    2. the filters (region, sector, size, scores, debt, profit)
    3. a chart: quality score (x) against value score (y)
    4. the table, the cheapest companies first
    5. a button to open one company in the valuation
"""

import plotly.graph_objects as go
import streamlit as st

from ui.data import load_screener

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


def open_company(ticker):
    """Called when the button is pressed: switch to the valuation of this company.

    st.session_state remembers values between two runs of the app; the sidebar
    widgets with these keys (app.py, ui/sidebar.py) then show the new values.
    """
    st.session_state["mode"] = "Value a listed company"
    st.session_state["region_filter"] = "All"
    st.session_state["listed_ticker"] = ticker


def render():
    """Fill the Screener page."""
    st.subheader("Screener: which companies look cheap and good?")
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

    # --- 2. Filters -------------------------------------------------------------------
    col_region, col_sector, col_size = st.columns(3)
    regions = col_region.multiselect("Region", sorted(table["region"].dropna().unique()))
    sectors = col_sector.multiselect("Sector", sorted(table["sector"].dropna().unique()))
    min_size = col_size.number_input("Market cap at least (USD bn)", min_value=0.0, value=0.0, step=1.0)
    col_value, col_quality, col_debt = st.columns(3)
    min_value = col_value.slider("Value score at least", 0, 100, 60)
    min_quality = col_quality.slider("Quality score at least", 0, 100, 50)
    max_debt = col_debt.number_input("Net debt / EBITDA at most", value=4.0, step=0.5,
                                     help="Companies with a lot of debt are riskier. Companies with a "
                                          "negative EBITDA are left out by this filter.")
    only_profitable = st.checkbox("Only companies with a profit (positive P/E)", value=True)

    keep = (table["value_score"] >= min_value) & (table["quality_score"] >= min_quality)
    keep &= table["market_cap_usd"] >= min_size * 1e9
    keep &= table["net_debt_to_ebitda"] <= max_debt
    if regions:
        keep &= table["region"].isin(regions)
    if sectors:
        keep &= table["sector"].isin(sectors)
    if only_profitable:
        keep &= table["pe"] > 0
    found = table[keep].sort_values("value_score", ascending=False)
    st.markdown(f"**{len(found)} of {len(table)} companies** pass the filters.")
    if found.empty:
        st.warning("No company passes the filters. Lower the scores or remove a filter.")
        return

    # --- 3. Chart: quality against value ----------------------------------------------
    figure = go.Figure()
    figure.add_trace(go.Scatter(
        x=table["quality_score"], y=table["value_score"], mode="markers", name="All companies",
        marker={"color": "lightgray", "size": 5}, hoverinfo="skip",
    ))
    figure.add_trace(go.Scatter(
        x=found["quality_score"], y=found["value_score"], mode="markers", name="Pass the filters",
        marker={"color": "#1f77b4", "size": 8},
        text=found["name"] + " (" + found["ticker"] + ")",
        hovertemplate="%{text}<br>quality %{x:.0f}, value %{y:.0f}<extra></extra>",
    ))
    figure.update_layout(xaxis_title="Quality score (100 = best of its sector)",
                         yaxis_title="Value score (100 = cheapest of its sector)",
                         height=420, margin={"t": 20}, legend={"orientation": "h", "y": -0.25})
    st.plotly_chart(figure, width="stretch")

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
    col_button.button("Open the valuation", on_click=open_company, args=(chosen,))
