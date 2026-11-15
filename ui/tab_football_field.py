# AI notice: Created with the assistance of Claude Code (Anthropic, Claude Opus 5.5).
# Reviewed and adapted by the project team.
"""
tab_football_field.py - the "Football Field" tab, the main result of the app.

A football field shows the value of the company according to several methods
as horizontal bars next to each other, all as enterprise value. Where many
bars overlap, the "fair" value probably lies. The dashed line is the
enterprise value the stock market pays today.

This file only DISPLAYS the bars. The bars themselves are computed in
valuation/football_field.py; every method returns a Bar (method, low, high,
explanation, available). A new method (DCF, LBO) therefore only needs to be
added to the list in collect_bars().
"""

import plotly.graph_objects as go
import streamlit as st

from ui.data import fiscal_year_figures, peer_multiple
from ui.formatting import fmt_money, is_number, money_scale
from valuation.football_field import (
    bar_52_week_range,
    bar_industry_multiple,
    bar_ml_multiple,
    choose_metric,
    planned_bar,
)

METRIC_NAMES = {"ev_ebitda": "EV/EBITDA", "ev_revenue": "EV/Revenue"}

# Colour of each kind of bar: market data grey, the classic multiple light
# blue, the ML multiple dark blue (the two multiples are meant to be compared).
COLORS = {"52-week": "#9e9e9e", "Industry": "#8fb8de", "ML-adjusted": "#1f77b4"}


def render(company):
    """Fill the Football Field tab. company: the chosen company (dict, see ui/sidebar.py)."""
    st.subheader("Football Field")
    st.caption("The value of the company according to each method, as enterprise value.")

    bars, metric = collect_bars(company)
    currency = company["financial_currency"]
    current_ev = company.get("enterprise_value")

    show_chart(bars, current_ev, currency)
    show_notes(company, metric, currency, current_ev)


# ---------------------------------------------------------------------------
# Collecting the bars
# ---------------------------------------------------------------------------

def collect_bars(company):
    """All bars of the football field (top to bottom) and the multiple used.

    Returns (bars, metric) with metric "ev_ebitda" or "ev_revenue".

    To add a method (e.g. the DCF), replace its planned_bar(...) by the
    function of the new module that returns a Bar.
    """
    ticker = company["ticker"]
    year, revenue, ebitda = fiscal_year_figures(ticker)

    # The multiple: EV/EBITDA, unless it is not meaningful for this company
    # (fixed rule in valuation/football_field.py, independent of the Multiples tab).
    first_try = safe_peer_multiple(ticker, "ev_ebitda", "similarity")
    metric = choose_metric(ebitda, first_try["warnings"] if first_try else ())
    base_value = ebitda if metric == "ev_ebitda" else revenue
    metric_name = METRIC_NAMES[metric]

    if metric == "ev_ebitda":
        ml_result = first_try                     # already computed above
    else:
        ml_result = safe_peer_multiple(ticker, metric, "similarity")
    industry_result = safe_peer_multiple(ticker, metric, "industry")

    bars = [
        bar_52_week_range(company),
        bar_industry_multiple(industry_result, base_value, metric_name, year),
        bar_ml_multiple(ml_result, base_value, metric_name, year),
        planned_bar("DCF"),
        planned_bar("LBO"),
    ]
    return bars, metric


def safe_peer_multiple(ticker, metric, peer_method):
    """Result of the peer model, or None if it cannot be computed for this company."""
    try:
        return peer_multiple(ticker, metric, peer_method)
    except ValueError:
        return None


# ---------------------------------------------------------------------------
# The chart
# ---------------------------------------------------------------------------

def show_chart(bars, current_ev, currency):
    """Horizontal bars from low to high, values at both ends, current EV as a dashed line."""
    # All values that must fit on the x-axis: both ends of every bar and the current EV.
    values = [value for method_bar in bars if method_bar.available
              for value in (method_bar.low, method_bar.high)]
    if is_number(current_ev):
        values.append(current_ev)
    if not values:
        st.warning("No valuation method can be computed for this company.")
        return
    scale, unit = money_scale(max(abs(v) for v in values))
    left_edge = min(values) / scale

    figure = go.Figure()
    for method_bar in bars:
        if method_bar.available:
            add_bar(figure, method_bar, scale)
        else:
            # Methods that cannot be shown: a grey note at the left edge of the chart.
            figure.add_trace(go.Scatter(
                x=[left_edge], y=[method_bar.method], mode="text", text=[method_bar.explanation],
                textposition="middle right", textfont={"color": "#9e9e9e"},
                hoverinfo="skip", showlegend=False,
            ))

    if is_number(current_ev):
        add_current_ev_line(figure, bars, current_ev / scale)

    figure.update_layout(
        xaxis_title=f"Enterprise value ({currency} {unit})",
        yaxis={"autorange": "reversed", "title": ""},       # first bar at the top
        # The legend (only the current EV line) sits below the chart, so its
        # text can never be hidden by Plotly's toolbar at the top right.
        showlegend=True,
        legend={"orientation": "h", "yanchor": "top", "y": -0.2, "x": 0},
        height=160 + 70 * len(bars),
        margin={"t": 40, "l": 10, "r": 10, "b": 90},
    )
    st.plotly_chart(figure, width="stretch")


def add_current_ev_line(figure, bars, current_ev):
    """Today's enterprise value as a dashed red line over the full height, labelled in the legend.

    Two parts: a vertical line over the full chart height (no text on it, so
    nothing can be hidden by the toolbar), and a line through the rows that
    gives the legend entry and shows the value on mouse-over.
    """
    color = "#d62728"
    figure.add_vline(x=current_ev, line_dash="dash", line_color=color)
    figure.add_trace(go.Scatter(
        x=[current_ev] * len(bars), y=[method_bar.method for method_bar in bars], mode="lines",
        line={"color": color, "dash": "dash"},
        name=f"Current enterprise value: {current_ev:,.1f}",
        hovertemplate=f"Current enterprise value: {current_ev:,.1f}<extra></extra>",
        showlegend=True,
    ))


def add_bar(figure, method_bar, scale):
    """One horizontal bar from method_bar.low to method_bar.high, both values written next to it."""
    low, high = method_bar.low / scale, method_bar.high / scale
    color = next((c for key, c in COLORS.items() if method_bar.method.startswith(key)), "#1f77b4")
    figure.add_trace(go.Bar(
        x=[high - low], y=[method_bar.method], base=[low], orientation="h",
        marker_color=color, width=0.5,
        hovertemplate=f"<b>{method_bar.method}</b><br>{low:,.1f} - {high:,.1f}<br>"
                      f"{wrap(method_bar.explanation)}<extra></extra>",
        showlegend=False,
    ))
    # The two values at the ends of the bar.
    figure.add_trace(go.Scatter(
        x=[low, high], y=[method_bar.method, method_bar.method], mode="text",
        text=[f"{low:,.1f}", f"{high:,.1f}"], textposition=["middle left", "middle right"],
        hoverinfo="skip", showlegend=False,
    ))


# ---------------------------------------------------------------------------
# Notes below the chart
# ---------------------------------------------------------------------------

def show_notes(company, metric, currency, current_ev):
    """How to read the chart, which multiple was used, and a warning for banks and insurers."""
    st.caption(
        f"All values are enterprise values in {currency} (the reporting currency of the "
        f"company). The dashed line is today's enterprise value "
        f"({fmt_money(current_ev, currency)}). "
        f"Move the mouse over a bar to see how it was computed."
    )
    if metric == "ev_revenue":
        st.info("The multiples use **EV/Revenue**, because EV/EBITDA is not meaningful for "
                "this company (EBITDA of the last fiscal year missing or not positive, or "
                "negative in the last twelve months).")
    if company.get("is_bank_or_insurance"):
        st.warning("Banks and insurers are valued with other methods (e.g. price / book "
                   "value). The enterprise value bars are shown for completeness but are "
                   "not meaningful for them.")


def wrap(text, width=70):
    """Break a long text into lines for the mouse-over box (Plotly uses <br> for a new line)."""
    words, lines, line = text.split(), [], ""
    for word in words:
        if len(line) + len(word) + 1 > width and line:
            lines.append(line)
            line = word
        else:
            line = f"{line} {word}".strip()
    lines.append(line)
    return "<br>".join(lines)
