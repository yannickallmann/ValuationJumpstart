# AI notice: Created with the assistance of Claude Code (Anthropic, Claude Opus 5.5).
# Reviewed and adapted by the project team.
"""
tab_football_field.py - the "Football Field" tab, the main result of the app.

A football field shows the value of the company according to several methods
as horizontal bars next to each other, all as enterprise value. Where many
bars overlap, the "fair" value probably lies. The dashed line is the
enterprise value the stock market pays today.

This file only DISPLAYS the bars. They are computed in
valuation/football_field.py (called through ui/data.valuation_bars); every
bar is a dict {"name", "low", "mid", "high", "explanation", "details",
"warning"}. A bar that cannot be computed has low = None and a warning.
"""

import plotly.graph_objects as go
import streamlit as st

from ui.formatting import fmt_money, is_number, money_scale
from ui.assumptions import changed_assumptions
from ui.style import style_chart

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
    st.caption("This is where we put all our methods side by side. Each bar is the value of the company "
               "according to one method, as enterprise value. Where many bars overlap, the fair value "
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
    padding = (right_edge - left_edge) * 0.12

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
        # The legend (only the current EV line) sits below the chart, so its
        # text can never be hidden by Plotly's toolbar at the top right.
        showlegend=True,
        legend={"orientation": "h", "yanchor": "top", "y": -0.2, "x": 0},
        height=160 + 70 * len(bars),
        margin={"t": 40, "l": 10, "r": 10, "b": 90},
    )
    st.plotly_chart(style_chart(figure), width="stretch")


def add_current_ev_line(figure, bars, current_ev):
    """Today's enterprise value as a dashed yellow line over the full height, labelled in the legend.

    Two parts: a vertical line over the full chart height (no text on it, so
    nothing can be hidden by the toolbar), and a line through the rows that
    gives the legend entry and shows the value on mouse-over.
    """
    color = "#F2C94C"                   # yellow: today's market value
    names = []
    for bar in bars:
        names.append(bar["name"])
    figure.add_vline(x=current_ev, line_dash="dash", line_color=color)
    figure.add_trace(go.Scatter(
        x=[current_ev] * len(bars), y=names, mode="lines",
        line={"color": color, "dash": "dash"},
        name=f"Current enterprise value: {current_ev:,.1f}",
        hovertemplate=f"Current enterprise value: {current_ev:,.1f}<extra></extra>",
        showlegend=True,
    ))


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
    # The two values at the ends of the bar.
    figure.add_trace(go.Scatter(
        x=[low, high], y=[name, name], mode="text",
        text=[f"{low:,.1f}", f"{high:,.1f}"], textposition=["middle left", "middle right"],
        hoverinfo="skip", showlegend=False,
    ))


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
        market_text = (f"The dashed line is what the market pays for the company today "
                       f"({fmt_money(current_ev, currency)}). ")
    st.caption(
        f"All values are enterprise values in {currency}, the reporting currency of the "
        f"company. {market_text}The black tick on each bar is our base case. "
        f"Move the mouse over a bar to see how we computed it. You can change the assumptions "
        f"with the sliders on the tabs of the methods, or all at once under 'All assumptions'."
    )
    if company.get("is_bank_or_insurance"):
        st.warning("Our enterprise value methods don't make sense for banks and insurers. They are "
                   "usually valued with other methods, for example price / book value.")
        return
    # The warnings. Several bars can have the same warning (e.g. the two DCF bars):
    # it is shown once, with the names of all bars it belongs to.
    warnings = {}                                   # warning text -> names of the bars
    for bar in bars:
        if bar["warning"]:
            warnings.setdefault(bar["warning"], []).append(bar["name"])
    for text, names in warnings.items():
        st.info(f"**{', '.join(names)}**: {text}")

    # Which assumptions did the user change? Everything else is at its baseline.
    changed = changed_assumptions(company)
    if changed:
        st.markdown("**The assumptions you changed**")
        for line in changed:
            st.markdown(f"- {line}")
    else:
        st.caption("You haven't changed any assumption, so everything is at our baseline "
                   "(ML models, company figures, market standards).")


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
