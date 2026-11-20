# AI notice: Created with the assistance of Claude Code (Anthropic, Claude Opus 5.5).
# Reviewed and adapted by the project team.
"""
tab_growth.py - the "Growth (ML)" tab: the revenue growth forecast.

Uses the growth model of the project (ml/predict_growth.py, explained in
docs/ml_growth_model.md). The model forecasts the AVERAGE yearly revenue
growth of the next 3 years, with a 10%-90% range. From this, predict_growth
builds a 5-year growth path for the DCF: years 1-3 = the forecast, years 4-5
fade towards the terminal growth of the DCF (2%, less for low-interest currencies).

The tab shows:
    1. the forecast and its range as three key figures (in % per year),
    2. a chart of the revenue in money: the past years as a solid line, the
       next 5 years as a dashed line, the range as a shaded band,
    3. the growth rate of each forecast year,
    4. two folded boxes: what the ML did for this company (its inputs, the
       forecast, the range, the test result) and how the model works in general.
"""

import plotly.graph_objects as go
import streamlit as st

from data_pipeline.analysts import analyst_data
from ml.predict_growth import DEFAULT_TERMINAL_GROWTH
from ui.data import growth_forecast, load_gdp_growth, load_growth_report, sector_growth
from ui.formatting import fmt_pct, is_number, money_scale
from ui.assumptions import assumption_sliders
from ui.style import hint, style_chart
from valuation import dcf

# The strictest test of the growth model (split by company AND time: trained on
# years up to 2016 of some companies, tested from 2019 on OTHER companies). Its
# numbers are no longer in models/growth_model_report.json (that code was removed
# when we simplified the training, see docs/ml_growth_model.md), so we copy them
# from there: average error in percentage points.
STRICT_TEST_MAE_PP = {"model": 9.43, "sector median": 10.18}

# Plain names of the inputs of the growth model (ml/growth_features.py) and how
# to show their values: "pct" = percent, "pp" = change in percentage points,
# "x" = times EBITDA, "usd" = money.
GROWTH_INPUTS = [
    ("growth_1y", "Revenue growth last year", "pct"),
    ("growth_prev", "Revenue growth the year before", "pct"),
    ("cagr_3y_past", "Average growth of the last 3 years", "pct"),
    ("log_revenue_usd", "Size (revenue in USD)", "usd"),
    ("ebitda_margin", "EBITDA margin", "pct"),
    ("margin_change", "Change of the EBITDA margin", "pp"),
    ("capex_pct_revenue", "Capex in % of revenue", "pct"),
    ("da_pct_revenue", "D&A in % of revenue", "pct"),
    ("net_debt_to_ebitda", "Net debt / EBITDA", "x"),
    ("risk_free_rate", "Interest rate level (risk-free rate)", "pct"),
]

# The economy we compare a company with (its region in our database, see data_pipeline/gdp.py).
ECONOMY_NAMES = {"US": "the US", "Switzerland": "Switzerland", "Europe": "the EU"}


def render(company, bars):
    """Fill the Growth tab. company: the chosen company (dict, see ui/pick_company.py),
    bars: the football-field bars (to use the same terminal growth as the DCF)."""
    st.subheader("Revenue growth forecast (machine learning)")
    hint("Our growth model forecasts how fast the revenue will grow on average over the next 3 years, "
         "and gives a range around it, because nobody knows the future exactly.")

    try:
        inputs, result = growth_forecast(company["ticker"])
    except ValueError as error:
        # E.g. no revenue in the database: no forecast is possible.
        st.warning(f"We cannot make a growth forecast for this company: {error}")
        return

    # Warnings of the model (e.g. bank or insurer, too little history).
    if result["warning"]:
        st.warning(result["warning"])

    # The growth path is the one the DCF uses (number of forecast years, years
    # at the first-years growth, terminal growth: the defaults or the values
    # set with the Assumptions button), so this tab and the DCF tab always show the same numbers.
    result["terminal_growth"] = DEFAULT_TERMINAL_GROWTH
    result["growth_years"] = dcf.GROWTH_YEARS
    result["path"] = dcf.fade_growth_path(result["growth_3y"], DEFAULT_TERMINAL_GROWTH)
    for bar in bars or []:
        if bar["name"].startswith("DCF (") and "forecast" in bar["details"]:
            forecast = bar["details"]["forecast"]
            result["terminal_growth"] = forecast["terminal_growth"]
            result["growth_years"] = forecast["growth_years"]
            result["path"] = forecast["growth_path"]

    show_key_figures(result)
    # The growth path of the valuation: the user can move away from the ML forecast.
    st.markdown("**The growth path used in the valuation**")
    assumption_sliders(company, ["start_growth", "growth_years", "forecast_years"])
    show_revenue_chart(inputs, result)
    show_growth_path(inputs, result)
    show_analyst_comparison(company, result)
    show_economy_comparison(company, inputs, result)
    show_ml_story(company, inputs, result)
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
    hint("In about 8 out of 10 cases, the real growth should end up between the low and the high end.")


def show_revenue_chart(inputs, result):
    """Line chart: past revenue (solid) and projected revenue (dashed) with the range (shaded)."""
    history = inputs["revenue_history"]                 # oldest -> newest, the last one is year t
    base_year = int(inputs["base_fiscal_year"])
    past_years = list(range(base_year - len(history) + 1, base_year + 1))
    future_years = list(range(base_year, base_year + len(result["path"]) + 1))   # starts at year t

    # Project the revenue of year t forward with the growth path (forecast,
    # low and high). Each path has one growth rate per forecast year.
    middle = project_revenue(history[-1], result["path"])
    low = project_revenue(history[-1], growth_path_for(result["growth_low"], result))
    high = project_revenue(history[-1], growth_path_for(result["growth_high"], result))

    # Show big numbers in billions or millions, so the axis stays readable.
    scale, unit = money_scale(max(high + history))
    currency = inputs.get("currency") or ""
    growth_texts = [""] + [f"{rate:+.1%}" for rate in result["path"]]

    figure = go.Figure()
    # The range: first the high line (invisible), then the low line filled up to it.
    figure.add_trace(go.Scatter(
        x=future_years, y=[v / scale for v in high], mode="lines",
        line={"width": 0}, hoverinfo="skip", showlegend=False,
    ))
    figure.add_trace(go.Scatter(
        x=future_years, y=[v / scale for v in low], mode="lines",
        line={"width": 0}, fill="tonexty", fillcolor="rgba(94, 106, 210, 0.16)",
        name="Range (10%-90%)", hoverinfo="skip",
    ))
    figure.add_trace(go.Scatter(
        x=past_years, y=[v / scale for v in history], mode="lines+markers",
        name="Reported revenue", line={"color": "#5E6AD2"},
        hovertemplate="%{x}: %{y:,.1f}<extra>reported</extra>",
    ))
    figure.add_trace(go.Scatter(
        x=future_years, y=[v / scale for v in middle], mode="lines+markers",
        name="Forecast", line={"color": "#5E6AD2", "dash": "dash"},
        customdata=growth_texts,
        hovertemplate="%{x}: %{y:,.1f} (%{customdata})<extra>forecast</extra>",
    ))
    figure.update_layout(
        yaxis_title=f"Revenue ({currency} {unit})",
        xaxis={"dtick": 1, "title": "Fiscal year"},
        legend={"orientation": "h", "y": -0.25},
        margin={"t": 20},
        height=420,
    )
    st.plotly_chart(style_chart(figure), width="stretch")
    if inputs.get("source"):
        hint(f"The reported revenue comes from {inputs['source']}, fiscal years {past_years[0]} to {base_year}.")


def show_growth_path(inputs, result):
    """The growth rate of each forecast year (the input for the DCF)."""
    base_year = int(inputs["base_fiscal_year"])
    path = result["path"]
    # At most 5 numbers per line, so they stay readable with a long forecast.
    for first in range(0, len(path), 5):
        columns = st.columns(5)
        for offset, rate in enumerate(path[first:first + 5]):
            number = first + offset + 1
            columns[offset].metric(f"Year {number} ({base_year + number})", f"{rate:.1%}")
    hint(f"In years 1 to {result['growth_years']} we use the growth of the first years (by default the "
         f"forecast of our model). After that the growth fades in equal steps towards "
         f"{result['terminal_growth']:.1%} per year, the terminal growth of the DCF, because very high (or "
         f"negative) growth rarely lasts. You can change this with the sliders above.")


def show_analyst_comparison(company, result):
    """Our ML forecast next to the revenue growth the bank analysts expect (Yahoo
    consensus, data_pipeline/analysts.py). Shown only if there are estimates."""
    data = analyst_data(company["ticker"])
    this_year = data.get("revenue_growth_this_year", float("nan"))
    next_year = data.get("revenue_growth_next_year", float("nan"))
    if not is_number(this_year) or not is_number(next_year):
        return
    # The analysts' average growth per year over their two years, to compare with our per-year forecast.
    analysts_average = ((1 + this_year) * (1 + next_year)) ** 0.5 - 1
    count_this = int(data.get("revenue_analysts_this_year") or 0)
    count_next = int(data.get("revenue_analysts_next_year") or 0)

    st.markdown("**Compared with the analysts**")
    col_this, col_next, col_difference = st.columns(3)
    col_this.metric("Analysts, this fiscal year", f"{this_year:.1%}", help=f"Average of {count_this} analysts.")
    col_next.metric("Analysts, next fiscal year", f"{next_year:.1%}", help=f"Average of {count_next} analysts.")
    difference = result["growth_3y"] - analysts_average
    col_difference.metric("Our ML minus the analysts", f"{difference * 100:+.1f} pp / year",
                          help="Our forecast per year (next 3 years) minus the analysts' average per year "
                               "over their two years, in percentage points.")
    if abs(difference) < 0.01:
        verdict = "Our model and the analysts agree within 1 percentage point per year."
    elif difference > 0:
        verdict = "Our model is more optimistic than the analysts."
    else:
        verdict = "Our model is more careful than the analysts."
    hint(f"{verdict} The analysts of the banks know things our model can't see: what management "
         f"announced, new products, acquisitions. Our model only sees the past figures, but it is not "
         f"influenced by the company's own story. If the two differ a lot, it is worth checking the growth "
         f"assumption with the slider above. Source: Yahoo Finance analyst consensus, "
         f"{data.get('estimates_date')}.")


def show_economy_comparison(company, inputs, result):
    """The company's revenue growth next to the growth of the economy (nominal GDP, IMF).

    Revenue includes price increases, so the fair yardstick is NOMINAL GDP growth
    (real growth plus inflation). An analyst asks: does the company grow faster or
    slower than the economy, and is that believable for the coming years?
    """
    gdp = load_gdp_growth()
    region = inputs.get("region") or company.get("region")
    if gdp is None or region not in set(gdp["region"]):
        return
    gdp = gdp[gdp["region"] == region].set_index("year")
    economy_name = ECONOMY_NAMES.get(region, region)
    name = company["name"]

    # The years of the chart: the reported years (growth needs the year before) and the forecast.
    history = inputs["revenue_history"]
    base_year = int(inputs["base_fiscal_year"])
    past_years = list(range(base_year - len(history) + 2, base_year + 1))
    past_growth = [history[i] / history[i - 1] - 1 for i in range(1, len(history))]
    future_years = list(range(base_year + 1, base_year + len(result["path"]) + 1))
    all_years = [year for year in past_years + future_years if year in gdp.index]
    if not all_years:
        return

    # Key figures: our forecast for the next 3 years vs the economy in the same years.
    next_years = [year for year in future_years[:3] if year in gdp.index]
    if not next_years:
        next_years = list(gdp.index[-3:])           # the IMF stops in 2030: take its last years
    economy_next = gdp.loc[next_years, "nominal_gdp_growth"].mean()
    long_term = gdp["nominal_gdp_growth"].iloc[-1]   # the IMF's last forecast year

    difference = result["growth_3y"] - economy_next        # e.g. 0.032 = 3.2 percentage points
    st.markdown(f"**Compared with the economy of {economy_name}**")
    col_economy, col_long, col_difference = st.columns(3)
    col_economy.metric("Economy, same 3 years", f"{economy_next:.1%} / year",
                       help="Nominal GDP growth = real growth plus inflation, forecast of the IMF.")
    col_long.metric("Economy, long term", f"{long_term:.1%} / year",
                    help=f"Nominal GDP growth in {int(gdp.index[-1])}, the last year the IMF forecasts.")
    col_difference.metric("Company minus economy", f"{difference * 100:+.1f} pp / year",
                          help="Our 3-year forecast minus the growth of the economy in the same years, "
                               "in percentage points.")

    # Chart: the company's growth per year (reported, then forecast) and the economy's.
    figure = go.Figure()
    figure.add_trace(go.Scatter(
        x=past_years, y=[rate * 100 for rate in past_growth], mode="lines+markers",
        name=f"{name}, reported", line={"color": "#5E6AD2"},
        hovertemplate="%{x}: %{y:.1f}%<extra>reported</extra>",
    ))
    figure.add_trace(go.Scatter(
        x=future_years, y=[rate * 100 for rate in result["path"]], mode="lines+markers",
        name=f"{name}, our forecast", line={"color": "#5E6AD2", "dash": "dash"},
        hovertemplate="%{x}: %{y:.1f}%<extra>forecast</extra>",
    ))
    economy_texts = []
    for year in all_years:
        if gdp.loc[year, "is_forecast"]:
            economy_texts.append("IMF forecast")
        else:
            economy_texts.append("reported")
    figure.add_trace(go.Scatter(
        x=all_years, y=[gdp.loc[year, "nominal_gdp_growth"] * 100 for year in all_years],
        mode="lines+markers", name=f"Economy of {economy_name} (nominal GDP)",
        line={"color": "#8A8F98"}, customdata=economy_texts,
        hovertemplate="%{x}: %{y:.1f}%<extra>%{customdata}</extra>",
    ))
    figure.update_layout(yaxis_title="Growth per year (%)", xaxis={"dtick": 1, "title": "Fiscal year"},
                         legend={"orientation": "h", "y": -0.25}, margin={"t": 20}, height=360)
    st.plotly_chart(style_chart(figure), width="stretch")

    # What it means, in words.
    if difference > 0.005:
        verdict = (f"Our forecast has {name} growing {difference * 100:.1f} percentage points per year faster than the economy "
                   f"of {economy_name}. That is believable if the company wins market share, sells in a "
                   f"market that grows faster than the economy (or abroad), or buys other companies.")
    elif difference < -0.005:
        verdict = (f"Our forecast has {name} growing {-difference * 100:.1f} percentage points per year slower than the economy "
                   f"of {economy_name}, so it would lose weight in the economy: typical for a mature "
                   f"company or a shrinking market.")
    else:
        verdict = f"Our forecast has {name} growing about as fast as the economy of {economy_name}."
    hint(f"{verdict} No company can grow faster than the economy forever, it would become bigger than "
         f"the economy. That is why the growth in the DCF fades to the terminal growth of "
         f"{result['terminal_growth']:.1%}, compared with {long_term:.1%} long-term growth of the economy. "
         f"We compare with the economy where the company is listed; a company that sells worldwide also "
         f"depends on other economies. Source: {gdp['source'].iloc[0]}.")


def show_ml_story(company, inputs, result):
    """Folded box: what the growth model did for THIS company, with its real inputs."""
    name = company["name"]
    features = result.get("features") or {}
    report = load_growth_report()

    with st.expander(f"What did the ML do for {name}?"):
        lines = []
        # 1. What went in.
        history = inputs.get("revenue_history") or []
        years_text = "1 year" if len(history) == 1 else f"{len(history)} years"
        lines.append(f"Our growth model got {years_text} of reported revenue of {name} (the newest is "
                     f"fiscal year {inputs.get('base_fiscal_year')}) and the other figures of that year, and "
                     f"turned them into these inputs:")
        lines.append("")
        for key, label, kind in GROWTH_INPUTS:
            lines.append(f"- {label}: **{input_value_text(features.get(key), kind)}**")
        lines.append(f"- Sector: **{features.get('sector')}**")
        lines.append("")
        lines.append("\"n/a\" means we do not have this number for the company. The model can deal with "
                     "gaps: it then decides with the other inputs.")
        lines.append("")

        # 2. What came out.
        if result["model_name"].startswith("Sector median"):
            lines.append(f"With so little history the model cannot say much, so we use what companies of "
                         f"the sector really grew instead: **{fmt_pct(result['growth_3y'])}** per year.")
        else:
            lines.append(f"From these inputs the model ({result['model_name'].lower()}, many small "
                         f"decision trees) predicts **{fmt_pct(result['growth_3y'])}** revenue growth per "
                         f"year for the next 3 years.")
        lines.append(f"Two more models give the range: **{fmt_pct(result['growth_low'])}** (10% quantile) "
                     f"to **{fmt_pct(result['growth_high'])}** (90% quantile). In our test, "
                     f"{fmt_pct(report.get('range', {}).get('coverage'))} of the real values were inside "
                     f"such a range.")
        typical = sector_growth(features.get("sector"))
        if typical is not None:
            lines.append(f"For comparison: the typical company of the sector {features.get('sector')} grew "
                         f"{fmt_pct(typical[1])} per year in our training data.")
        lines.append("")

        # 3. What matters most for the model (in general, over all companies).
        importance = report.get("feature_importance_pp") or {}
        top = list(importance.items())[:3]
        if top:
            names = "; ".join(f"{input_label(key)}: {value:.2f} pp" for key, value in top)
            lines.append(f"The inputs that matter most for the model in general: {names}. The number says "
                         f"how much worse the forecast gets if we shuffle that input.")
            lines.append("")

        # 4. How good it is.
        lines.append(growth_test_text(report, inputs.get("region")))
        st.markdown("\n".join(lines))


def show_explanation(result):
    """Short explanation of the model in general (folded away)."""
    report = load_growth_report()
    companies = report.get("data", {}).get("all", {}).get("overall", {}).get("companies")
    companies_text = f"{companies:,}" if companies else "about 1,900"

    with st.expander("How does the model work in general?"):
        st.markdown(
            f"""
**What it predicts.** The average yearly revenue growth of the next 3 years
(the compound annual growth rate).

**What it looks at.** We only use numbers that a private company also has:
past revenue growth, size (revenue), EBITDA margin, investment (capex), debt,
sector and the interest rate level. No share price.

**How we trained it.** A gradient boosting model (many small decision trees)
learned from the history of {companies_text} listed companies (mostly US
companies with 10 to 15 years of SEC data).

**How good it is.** {growth_test_text(report, None)} So the model is better
than the simple rule, but revenue growth stays hard to predict, and that is
why we always show the range.

**Model used for this company:** {result['model_name']}.

Details: `docs/ml_growth_model.md`.
"""
        )


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def growth_path_for(cagr, result):
    """Growth path (5 yearly rates) for another 3-year growth rate, same fade as the forecast.

    The forecast path is: 3 years at the forecast, then a linear fade towards
    the terminal growth. The same rule is applied to the low and high end, so
    the range in the chart is consistent with the forecast line.
    """
    return dcf.fade_growth_path(cagr, result["terminal_growth"], len(result["path"]), result["growth_years"])


def project_revenue(start_revenue, growth_rates):
    """Revenue of year t followed by the projected revenue of each future year."""
    values = [start_revenue]
    for rate in growth_rates:
        values.append(values[-1] * (1 + rate))
    return values


def fmt_pp(value):
    """A test error in percentage points as text, e.g. '9.43 pp' ('n/a' if missing)."""
    return f"{value:.2f} pp" if is_number(value) else "n/a"


def input_value_text(value, kind):
    """One input of the growth model as text, e.g. 0.18 -> '18.0%', 3.3 -> '3.3x'."""
    if not is_number(value):
        return "n/a"
    if kind == "pct":
        return fmt_pct(value)
    if kind == "pp":
        return f"{value * 100:+.1f} pp"
    if kind == "x":
        return f"{value:.1f}x"
    # "usd": the model gets log10 of the revenue in USD (11.0 = USD 100 bn).
    revenue = 10 ** value
    if revenue >= 1e9:
        return f"USD {revenue / 1e9:,.1f} bn"
    return f"USD {revenue / 1e6:,.0f} m"


def input_label(key):
    """Plain name of an input of the growth model, e.g. 'growth_1y' -> 'Revenue growth last year'."""
    for name, label, _ in GROWTH_INPUTS:
        if name == key:
            return label
    if key == "sector":
        return "Sector"
    if key == "ebitda_negative":
        return "Negative EBITDA (yes / no)"
    return key


def growth_test_text(report, region):
    """How good the growth model is: the strictest test and the test on new companies,
    each compared with the simple rule "growth = median of the sector"."""
    model_name = report.get("chosen_model")
    new_companies = report.get("results_company_split", {})
    model = new_companies.get(model_name, {})
    baseline = new_companies.get("Baseline: sector median", {})
    text = (f"In our strictest test (trained on older years of some companies, tested on later years of "
            f"OTHER companies) the forecast was off by **{fmt_pp(STRICT_TEST_MAE_PP['model'])}** on average, "
            f"the simple rule \"growth = median of the sector\" by {fmt_pp(STRICT_TEST_MAE_PP['sector median'])}. "
            f"On companies the model had never seen (same years) it was {fmt_pp(model.get('overall'))} "
            f"against {fmt_pp(baseline.get('overall'))}.")
    if region and region in model and region in baseline:
        text += (f" For companies of the region {region}: {fmt_pp(model[region])} against "
                 f"{fmt_pp(baseline[region])}.")
    return text
