# AI notice: Created with the assistance of Claude Code (Anthropic, Claude Opus 5.5).
# Reviewed and adapted by the project team.
"""
tab_growth.py - the "Growth (ML)" tab: the revenue growth forecast.

Uses the growth model of the project (ml/predict_growth.py, explained in
docs/ml_growth_model.md). The model forecasts the AVERAGE yearly revenue
growth of the next 3 years, with a 10%-90% range. From this, predict_growth
builds a 5-year growth path for the DCF: years 1-3 = the forecast, years 4-5
fade towards the long-term growth rate (2%).

The tab shows:
    1. the forecast and its range as three key figures (in % per year),
    2. a chart of the revenue in money: the past years as a solid line, the
       next 5 years as a dashed line, the range as a shaded band,
    3. the growth rate of each forecast year,
    4. a short explanation of the model (folded away).
"""

import plotly.graph_objects as go
import streamlit as st

from ml.predict_growth import growth_path
from ui.data import growth_forecast, load_growth_report

# How many years the chart projects (= length of the growth path of the model).
FORECAST_YEARS = 5


def render(company):
    """Fill the Growth tab. company: the chosen company (dict, see ui/sidebar.py)."""
    st.subheader("Revenue growth forecast (machine learning)")
    st.caption("Average yearly revenue growth over the next 3 years, with a range.")

    try:
        inputs, result = growth_forecast(company["ticker"])
    except ValueError as error:
        # E.g. no revenue in the database: no forecast is possible.
        st.warning(f"No growth forecast possible: {error}")
        return

    # Warnings of the model (e.g. bank or insurer, too little history).
    if result["warning"]:
        st.warning(result["warning"])

    show_key_figures(result)
    show_revenue_chart(inputs, result)
    show_growth_path(inputs, result)
    show_explanation(result)


# ---------------------------------------------------------------------------
# The parts of the tab
# ---------------------------------------------------------------------------

def show_key_figures(result):
    """Forecast, low and high end of the range, side by side (in % per year)."""
    col_forecast, col_low, col_high = st.columns(3)
    col_forecast.metric("Forecast (next 3 years)", f"{result['growth_3y']:.1%} / year")
    col_low.metric("Low end (10% quantile)", f"{result['growth_low']:.1%} / year")
    col_high.metric("High end (90% quantile)", f"{result['growth_high']:.1%} / year")
    st.caption("The real growth should lie between the low and the high end in about 8 of 10 cases.")


def show_revenue_chart(inputs, result):
    """Line chart: past revenue (solid) and projected revenue (dashed) with the range (shaded)."""
    history = inputs["revenue_history"]                 # oldest -> newest, the last one is year t
    base_year = int(inputs["base_fiscal_year"])
    past_years = list(range(base_year - len(history) + 1, base_year + 1))
    future_years = list(range(base_year, base_year + FORECAST_YEARS + 1))   # starts at year t

    # Project the revenue of year t forward with the growth path (forecast,
    # low and high). Each path has 5 yearly growth rates.
    middle = project_revenue(history[-1], result["path"])
    low = project_revenue(history[-1], growth_path_for(result["growth_low"], result))
    high = project_revenue(history[-1], growth_path_for(result["growth_high"], result))

    # Show big numbers in billions or millions, so the axis stays readable.
    scale, unit = money_scale(max(high + history))
    currency = inputs.get("currency") or ""
    growth_texts = [""] + [f"{rate:+.1%}" for rate in result["path"]]

    figure = go.Figure()
    # The range: first the high line (invisible), then the low line filled up to it.
    figure.add_trace(go.Scatter(x=future_years, y=[v / scale for v in high], mode="lines",
                                line={"width": 0}, hoverinfo="skip", showlegend=False))
    figure.add_trace(go.Scatter(x=future_years, y=[v / scale for v in low], mode="lines",
                                line={"width": 0}, fill="tonexty", fillcolor="rgba(31, 119, 180, 0.15)",
                                name="Range (10%-90%)", hoverinfo="skip"))
    figure.add_trace(go.Scatter(x=past_years, y=[v / scale for v in history], mode="lines+markers",
                                name="Reported revenue", line={"color": "#1f77b4"},
                                hovertemplate="%{x}: %{y:,.1f}<extra>reported</extra>"))
    figure.add_trace(go.Scatter(x=future_years, y=[v / scale for v in middle], mode="lines+markers",
                                name="Forecast", line={"color": "#1f77b4", "dash": "dash"},
                                customdata=growth_texts,
                                hovertemplate="%{x}: %{y:,.1f} (%{customdata})<extra>forecast</extra>"))
    figure.update_layout(
        yaxis_title=f"Revenue ({currency} {unit})",
        xaxis={"dtick": 1, "title": "Fiscal year"},
        legend={"orientation": "h", "y": -0.25},
        margin={"t": 20},
        height=420,
    )
    st.plotly_chart(figure, width="stretch")
    if inputs.get("source"):
        st.caption(f"Reported revenue: {inputs['source']} data, fiscal years {past_years[0]}-{base_year}.")


def show_growth_path(inputs, result):
    """The growth rate of each of the next 5 years (the input for the DCF)."""
    base_year = int(inputs["base_fiscal_year"])
    columns = st.columns(FORECAST_YEARS)
    for number, (column, rate) in enumerate(zip(columns, result["path"]), start=1):
        column.metric(f"Year {number} ({base_year + number})", f"{rate:.1%}")
    st.caption("Years 1-3: the forecast of the model. Years 4-5: the growth fades towards "
               "2% per year, because very high (or negative) growth rarely lasts.")


def show_explanation(result):
    """Short explanation of the model with its test results (folded away)."""
    report = load_growth_report()
    strict = report.get("company_time_split", {}).get("results", {})
    model_error = strict.get(report.get("chosen_model"), {}).get("overall", {}).get("mae_pp")
    baseline_error = strict.get("Baseline: sector median", {}).get("overall", {}).get("mae_pp")
    companies = report.get("data", {}).get("all", {}).get("overall", {}).get("companies")
    companies_text = f"{companies:,}" if companies else "about 1,900"

    with st.expander("How does the model work?"):
        st.markdown(
            f"""
**What it predicts.** The average yearly revenue growth of the next 3 years
(compound annual growth rate).

**What it looks at.** Only numbers that a private company also has: past
revenue growth, size (revenue), EBITDA margin, investment (capex), debt,
sector and the interest rate level. No share price.

**How it was trained.** A gradient boosting model (many small decision trees)
learned from the history of {companies_text} listed companies (mainly US companies
with 10-15 years of SEC data).

**How good it is.** Tested on companies the model had never seen, in years
after its training period, the average error is **{fmt_pp(model_error)}**. The
simple rule "growth = median of the sector" has **{fmt_pp(baseline_error)}**. So the
model is better, but revenue growth stays hard to predict, which is why the
range is shown.

**Model used for this company:** {result['model_name']}.

Details: `docs/ml_growth_model.md`.
"""
        )


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def growth_path_for(cagr, result):
    """Growth path (5 yearly rates) for another 3-year growth rate, with the same fade as the forecast.

    The forecast path is: 3 years at the forecast, then a linear fade towards
    the terminal growth. The same rule is applied to the low and high end, so
    the range in the chart is consistent with the forecast line.
    """
    return growth_path(cagr, years=len(result["path"]))


def project_revenue(start_revenue, growth_rates):
    """Revenue of year t followed by the projected revenue of each future year."""
    values = [start_revenue]
    for rate in growth_rates:
        values.append(values[-1] * (1 + rate))
    return values


def money_scale(largest_value):
    """Divisor and unit name so that numbers are shown in billions ('bn') or millions ('m')."""
    if largest_value >= 1e9:
        return 1e9, "bn"
    return 1e6, "m"


def fmt_pp(value):
    """A test error in percentage points as text, e.g. '9.43 pp' ('n/a' if missing)."""
    return f"{value:.2f} pp" if value is not None else "n/a"
