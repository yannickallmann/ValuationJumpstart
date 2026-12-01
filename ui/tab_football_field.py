# AI notice: Created with the assistance of Claude Code (Anthropic, Claude Opus 5.5).
# Reviewed and adapted by the project team.
"""
tab_football_field.py - the "Football Field" tab, the main result of the app.

A football field shows the value of the company according to several methods
as horizontal bars next to each other, all as enterprise value. Where many
bars overlap, the "fair" value probably lies. The dashed line is the
enterprise value the stock market pays today (its name is in the legend
below the chart, next to the title of the x-axis).

HOW TO READ THIS FILE
    render()                 the tab: title, chart, notes, and a short disclaimer
    show_chart()             the chart; it uses add_bar() for every bar and
                             add_current_ev_line() for the dashed line
    show_notes()             how to read the chart and the warnings of the bars

This file only DISPLAYS the bars. They are computed in
valuation/football_field.py (called through ui/data.valuation_bars); every
bar is a dict {"name", "low", "mid", "high", "explanation", "details",
"warning"}. A bar that cannot be computed has low = None and a warning.
"""

import plotly.graph_objects as go
import streamlit as st

from ui.formatting import fmt_money, is_number, money_scale
from ui.style import YELLOW, hint, style_chart

# Colour of each kind of bar: the first entry whose text the bar name starts
# with wins (so "DCF with" must come before "DCF"). Market data grey, the two
# multiples light and dark blue (meant to be compared), DCF green, LBO orange.
COLORS = [
    ("52-week", "#6B6F76"),         # greys: the market and the analysts, for reference
    ("Analyst", "#A3A8B0"),
    ("Industry", "#8FC4FB"),        # blues: the two multiples
    ("Adjusted", "#4EA7FC"),
    ("DCF with", "#8D95E5"),        # indigo: the two DCF bars
    ("DCF", "#5E6AD2"),
    ("LBO", "#C084C6"),             # pink: the financial buyer
]


def render(company, bars, error):
    """Fill the Football Field tab.

    company: the chosen company (dict, see ui/pick_company.py).
    bars, error: from ui/data.valuation_bars.
    """
    st.subheader("Football field")
    hint("All our methods side by side, as enterprise value. Where many bars overlap, the fair value "
         "probably lies.")
    if error:
        st.error(f"Sorry, we can't value this company: {error}")
        return

    currency = company["financial_currency"]
    current_ev = company.get("enterprise_value")
    # The analyst bar is the last one of the list (so the DCF and LBO tabs find
    # their bars at the same place), but in the chart it belongs next to the
    # other market view, the 52-week range.
    bars = [bars[0], bars[-1]] + bars[1:-1]
    show_chart(bars, current_ev, currency)
    show_notes(company, bars, currency, current_ev)
    st.space(24)
    hint("A first draft for analysts, not financial advice. Data and models can contain errors, "
         "so please check the figures before you use them.")


# ---------------------------------------------------------------------------
# The chart
# ---------------------------------------------------------------------------

def show_chart(bars, current_ev, currency):
    """Horizontal bars from low to high, a black tick at the base case, values at
    both ends, and the current EV as a dashed line."""
    # All values that must fit on the x-axis: both ends of every bar and the current EV.
    values = []
    for bar in bars:
        if bar["low"] is not None:
            values.append(bar["low"])
            values.append(bar["high"])
    if not values:
        # No bar at all (e.g. a bank): a chart with only the current EV says nothing.
        st.warning("None of our methods works for this company. The notes below say why.")
        return
    if is_number(current_ev):
        values.append(current_ev)
    largest = 0.0
    for value in values:
        largest = max(largest, abs(value))
    scale, unit = money_scale(largest)
    left_edge = min(values) / scale
    right_edge = max(values) / scale
    # Some room left and right, so the values written at the bar ends are not cut off.
    padding = (right_edge - left_edge) * 0.2

    figure = go.Figure()
    for bar in bars:
        if bar["low"] is not None:
            add_bar(figure, bar, scale)
        else:
            # Methods that cannot be shown: a grey note at the left edge of the chart.
            figure.add_trace(go.Scatter(
                x=[left_edge], y=[bar["name"]], mode="text", text=["not available, see the notes below"],
                textposition="middle right", textfont={"color": "#9e9e9e"},
                hoverinfo="skip", showlegend=False,
            ))

    if is_number(current_ev):
        add_current_ev_line(figure, bars, current_ev / scale)

    figure.update_layout(
        xaxis={"title": f"Enterprise value ({currency} {unit})",
               "range": [left_edge - padding, right_edge + padding]},
        yaxis={"autorange": "reversed", "title": ""},       # first bar at the top
        showlegend=False,
        height=140 + 70 * len(bars),
        margin={"t": 20, "l": 10, "r": 10, "b": 60},
    )
    st.plotly_chart(style_chart(figure), width="stretch")


def add_current_ev_line(figure, bars, current_ev):
    """Today's enterprise value as a dashed yellow line over the full height.

    Three parts: 1. a vertical line over the full chart height, 2. an invisible
    line through the rows that shows the value on mouse-over, 3. a small legend
    below the chart, on the line of the x-axis title, below the bar names: a short
    dashed yellow line and the words "Market today".
    """
    names = []
    for bar in bars:
        names.append(bar["name"])
    # 1. The dashed line.
    figure.add_vline(x=current_ev, line_dash="dash", line_color=YELLOW, line_width=1.5)
    # 2. The value on mouse-over.
    figure.add_trace(go.Scatter(
        x=[current_ev] * len(bars), y=names, mode="lines",
        line={"color": "rgba(0,0,0,0)"},
        hovertemplate=f"Market today: {current_ev:,.1f}<extra></extra>", showlegend=False,
    ))
    # 3. The legend. We draw it ourselves instead of using Plotly's legend, because
    #    Plotly would put its legend below the x-axis title, not next to it.
    #    Positions in px from the bottom left corner of the plot area ("paper" x = 0, y = 0):
    #    the legend sits below the names of the bars, so it never runs into the axis title
    #    in the middle. The middle of the x-axis title is 38 px below the plot area.
    figure.add_shape(type="line", xref="paper", yref="paper",
                     xsizemode="pixel", xanchor=0, x0=-124, x1=-100,
                     ysizemode="pixel", yanchor=0, y0=-38, y1=-38,
                     line={"color": YELLOW, "dash": "dash", "width": 1.5})
    figure.add_annotation(text="Market today", xref="paper", yref="paper", x=0, y=0,
                          xanchor="left", xshift=-94, yanchor="middle", yshift=-38,
                          showarrow=False, font={"size": 12})


def add_bar(figure, bar, scale):
    """One horizontal bar from low to high, a tick at mid, both end values written next to it."""
    low, mid, high = bar["low"] / scale, bar["mid"] / scale, bar["high"] / scale
    name = bar["name"]
    figure.add_trace(go.Bar(
        x=[high - low], y=[name], base=[low], orientation="h",
        marker_color=bar_color(name), width=0.5,
        hovertemplate=f"<b>{name}</b><br>{low:,.1f} to {high:,.1f} (base case {mid:,.1f})<br>"
                      f"{wrap(bar['explanation'])}<extra></extra>",
        showlegend=False,
    ))
    # The base case: a short black vertical tick on the bar.
    figure.add_trace(go.Scatter(
        x=[mid], y=[name], mode="markers",
        marker={"symbol": "line-ns-open", "size": 22, "color": "black", "line": {"width": 3}},
        hovertemplate=f"Base case {mid:,.1f}<extra></extra>", showlegend=False,
    ))
    # The two values at the ends of the bar, 6 px away from it (xshift), so they don't touch it.
    figure.add_annotation(x=low, y=name, text=f"{low:,.1f}", showarrow=False,
                          xanchor="right", xshift=-6)
    figure.add_annotation(x=high, y=name, text=f"{high:,.1f}", showarrow=False,
                          xanchor="left", xshift=6)


def bar_color(name):
    """The colour of a bar, from COLORS (dark blue if no entry fits)."""
    for start, color in COLORS:
        if name.startswith(start):
            return color
    return "#4EA7FC"


# ---------------------------------------------------------------------------
# Notes below the chart
# ---------------------------------------------------------------------------

def show_notes(company, bars, currency, current_ev):
    """How to read the chart, and the warning of every bar that has one."""
    market_text = ""
    if is_number(current_ev):               # a private company has no market value
        market_text = f"The dashed line is what the market pays today ({fmt_money(current_ev, currency)}). "
    hint(f"Enterprise values in {currency}, the reporting currency of the company. {market_text}"
         f"The black tick on each bar is our base case; hover over a bar to see how we computed it.")
    if company.get("is_bank_or_insurance"):
        st.warning("Our enterprise value methods don't make sense for financial companies (banks, "
                   "insurers, lenders, investment holdings). They are usually valued with other "
                   "methods, for example price / book value or the sum of their holdings.")
        return
    # The data had no debt or no cash value for this company, so we assumed 0
    # (column debt_or_cash_missing, see data_pipeline/process.py).
    if str(company.get("debt_or_cash_missing")) == "True":
        st.info("We found no debt or no cash value for this company and assume 0. If it does have "
                "debt, the market value (dashed line) is too low and our value per share too high.")
    # The warnings. Several bars can have the same warning (e.g. the two DCF bars):
    # it is shown once, with the names of all bars it belongs to.
    warnings = {}                                   # warning text -> names of the bars
    for bar in bars:
        if not bar["warning"]:
            continue
        if bar["warning"] not in warnings:
            warnings[bar["warning"]] = []
        warnings[bar["warning"]].append(bar["name"])
    for text, names in warnings.items():
        st.info(f"**{', '.join(names)}**: {text}")


def wrap(text, width=70):
    """Break a long text into lines for the mouse-over box (Plotly uses <br> for a new line)."""
    lines = []
    line = ""
    for word in str(text).split():
        if len(line) + len(word) + 1 > width and line:
            lines.append(line)
            line = word
        else:
            line = f"{line} {word}".strip()
    lines.append(line)
    return "<br>".join(lines)
