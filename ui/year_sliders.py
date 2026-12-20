"""
year_sliders.py - vertical sliders to set an assumption year by year.

One block looks like this:

    title
    chart: years 0, 1, 2, ... from left to right; the dashed grey line is our
           model, the indigo line is the path the valuation uses now
    Year 0     Year 1     Year 2     Year 3     ...
    (actual)   |          |          |
               o          |          o          <- one vertical slider per year
               |          o          |
    [Reset to model]

Three blocks use it (see YEARLY_PATHS):
    growth_path    revenue growth of every year       DCF tab and LBO tab
    margin_path    EBITDA margin of every year        DCF tab and LBO tab
    sweep_path     share of the free cash flow that   LBO tab only
                   repays debt in every year

The path the user sets is stored like every other own value of an assumption,
in st.session_state["assumptions"][ticker] (see ui/assumptions.py), e.g.
"growth_path": [0.05, 0.06, 0.04, 0.03, 0.02]. The valuation reads it there
(valuation/dcf.py operating_forecast, valuation/lbo.py). Without an own path
the valuation uses the model path (e.g. the ML growth forecast with its fade).

The vertical sliders come from the add-on package streamlit-vertical-slider.
We call its inner component function directly (_component_func) for two
reasons: its own wrapper returns the default value when a slider is at 0
(0 counts as "no value" there), and the inner function accepts on_change, so a
moved slider changes the valuation in the same run, like every other slider.

HOW TO READ THIS FILE
    1. YEARLY_PATHS                  the settings of the three blocks
    2. path_now(...)                 the path the valuation uses now (own or model)
    3. slider_moved(...)             stores a moved slider
    4. yearly_sliders(...)           draws one block: chart, sliders, button
"""

import functools

import plotly.graph_objects as go
import streamlit as st
from streamlit_vertical_slider import _component_func as vertical_slider_component

from ui.assumptions import overrides_of
from ui.formatting import is_number
from valuation import dcf
from ui.style import ACCENT, GREY, style_chart

# ---------------------------------------------------------------------------
# 1. The three blocks
# ---------------------------------------------------------------------------

# span: how far the sliders reach above and below our model value, in
# percentage points (a narrow range makes small changes easy). low / high: the
# outer limits of that range. step: the smallest move, in percentage points.
YEARLY_PATHS = {
    "growth_path": {
        "title": "Revenue growth",
        "axis": "Revenue growth, %",
        "span": 15.0, "low": -50.0, "high": 100.0, "step": 0.5,
        "help": "Drag a slider to set the revenue growth of that year. The dashed line is our model "
                "(the ML growth forecast, then a fade to the terminal growth). Used by the DCF and the LBO.",
    },
    "margin_path": {
        "title": "EBITDA margin",
        "axis": "EBITDA margin, %",
        "span": 15.0, "low": 0.0, "high": 90.0, "step": 0.5,
        "help": "Drag a slider to set the EBITDA margin of that year, e.g. a margin that improves "
                "step by step. The dashed line is our baseline (the average of the last 3 years). "
                "The margin of the last year also holds for all later years (terminal value). "
                "Used by the DCF and the LBO.",
    },
    "sweep_path": {
        "title": "Debt repayment (cash sweep)",
        "axis": "Share of free cash flow repaying debt, %",
        "span": 100.0, "low": 0.0, "high": 100.0, "step": 5.0,
        "help": "Drag a slider to set how much of that year's free cash flow repays debt. What is not "
                "used stays in the company as cash (it counts at the exit, but earns no interest). "
                "The chart shows the result: debt / EBITDA at the end of each year.",
    },
}

# Height of a vertical slider in pixels.
SLIDER_HEIGHT = 170


# ---------------------------------------------------------------------------
# 2. The path the valuation uses now
# ---------------------------------------------------------------------------

def path_now(company, path_key, model_path):
    """The path the valuation uses now (as decimals, e.g. 0.05 for 5%): the
    user's own path if there is one, else the model path. As long as the model path."""
    overrides = overrides_of(company)
    if path_key in overrides:
        return dcf.fit_path(overrides[path_key], len(model_path))
    return list(model_path)


def to_percent(values):
    """[0.05, 0.061] -> [5.0, 6.1] (what the sliders show)."""
    shown = []
    for value in values:
        shown.append(round(value * 100, 1))
    return shown


# ---------------------------------------------------------------------------
# 3. A moved slider
# ---------------------------------------------------------------------------

def slider_moved(company, path_key, year, model_path, slider_key):
    """Called when the slider of one year was moved: store the new path.
    If the path is the model path again, the own value is forgotten."""
    value = st.session_state[slider_key]
    if value is None:
        return
    path = path_now(company, path_key, model_path)
    path[year - 1] = value / 100
    same_as_model = True
    for own, model in zip(to_percent(path), to_percent(model_path)):
        if abs(own - model) > 1e-9:
            same_as_model = False
    overrides = overrides_of(company)
    if same_as_model:
        overrides.pop(path_key, None)
    else:
        overrides[path_key] = path


def back_to_model(company, path_key):
    """Button "Reset to model": forget the own path, back to our model."""
    overrides_of(company).pop(path_key, None)


# ---------------------------------------------------------------------------
# 4. One block
# ---------------------------------------------------------------------------

def yearly_sliders(company, path_key, model_path, place, year_zero=None, result_line=None):
    """Draw one block: a chart and one vertical slider per year.

    model_path: our value of every year (decimals), e.g. the ML growth path.
    place: a short name of the tab ("dcf", "lbo"), to keep the widget names apart.
    year_zero: the actual value of the last fiscal year (decimal), shown as year 0; None if
               there is none (the cash sweep).
    result_line: optional (name, [values of year 0, 1, 2, ...]) drawn in the chart instead of
                 the sliders' path, e.g. debt / EBITDA for the cash sweep.
    """
    settings = YEARLY_PATHS[path_key]
    if year_zero is not None and not is_number(year_zero):
        year_zero = None                       # no actual value for the last fiscal year
    years = len(model_path)
    path = path_now(company, path_key, model_path)
    shown_path = to_percent(path)
    shown_model = to_percent(model_path)
    has_own_path = path_key in overrides_of(company)

    # The heading with the explanation behind the "?".
    st.markdown(f"**{settings['title']}**", help=settings["help"])

    # The chart. Every year sits in the middle of its own column, like the sliders below it.
    year_labels = []
    for year in range(years + 1):
        year_labels.append(f"Year {year}")
    figure = go.Figure()
    if result_line is None:
        start = []
        if year_zero is not None:
            start = [round(year_zero * 100, 1)]
        else:
            start = [None]
        figure.add_trace(go.Scatter(x=year_labels, y=start + shown_model, name="Our model",
                                    mode="lines+markers", line={"color": GREY, "dash": "dash"}))
        figure.add_trace(go.Scatter(x=year_labels, y=start + shown_path, name="Used now",
                                    mode="lines+markers", line={"color": ACCENT, "width": 3},
                                    hovertemplate="%{x}: %{y:.1f}%<extra></extra>"))
    else:
        name, values = result_line
        labels = []
        for value in values:
            labels.append(f"{value:.1f}x")
        figure.add_trace(go.Bar(x=year_labels, y=values, name=name, marker_color=ACCENT,
                                text=labels, textposition="inside", textangle=0))
    style_chart(figure)
    figure.update_layout(height=220, margin={"l": 0, "r": 0, "t": 24, "b": 0}, showlegend=False,
                         yaxis={"title": settings["axis"] if result_line is None else result_line[0],
                                "ticklabelposition": "inside"})
    st.plotly_chart(figure, width="stretch", config={"displayModeBar": False},
                    key=f"chart_{place}_{company['ticker']}_{path_key}")

    # The sliders: year 0 is the actual value (fixed), then one slider per forecast year.
    # Their range: our model value +/- span, within the outer limits, and always wide
    # enough for the values used now.
    low = max(min(shown_model) - settings["span"], settings["low"])
    high = min(max(shown_model) + settings["span"], settings["high"])
    low = round(min(low, min(shown_path)))
    high = round(max(high, max(shown_path)))
    columns = st.columns(years + 1)
    with columns[0]:
        st.caption("Y0")
        if year_zero is not None:
            st.caption(f"{year_zero * 100:.1f}%")
        else:
            st.caption("–")
    for year in range(1, years + 1):
        current = shown_path[year - 1]
        # The value is part of the name: when the path changes somewhere else (the other tab,
        # "Reset to model"), the slider is drawn new at the right place.
        slider_key = f"vslider_{place}_{company['ticker']}_{path_key}_{year}_{current}"
        with columns[year]:
            vertical_slider_component(
                label=f"Y{year}", key=slider_key, default=current, height=SLIDER_HEIGHT,
                default_value=current, thumb_shape="circle", step=settings["step"],
                min_value=low, max_value=high, track_color="#2A2C31", thumb_color=ACCENT,
                thumb_height="0.75rem", thumb_style="inherit", slider_color=ACCENT, opacity=100,
                value_always_visible=True,
                on_change=functools.partial(slider_moved, company, path_key, year, model_path, slider_key),
            )

    # Below the sliders: back to our model (grey while nothing is changed).
    st.button("Reset to model", key=f"back_{place}_{company['ticker']}_{path_key}", icon=":material/undo:",
              on_click=back_to_model, args=(company, path_key), disabled=not has_own_path,
              help="Back to our model for every year.")
