"""
tab_growth.py - the "Growth (ML)" tab: the revenue growth forecast.

Uses the growth model of the project (ml/predict_growth.py, explained in
docs/ml_growth_model.md). The model forecasts the AVERAGE yearly revenue
growth of the next 3 years, with an 80% prediction interval (10% to 90%
quantile). From this we build the growth path of the DCF: the first years at
the forecast, then a fade towards the terminal growth of the DCF.

HOW TO READ THIS FILE
    render() draws the tab from top to bottom:
    1. warnings (no revenue, bank or insurer, too little history),
    2. the sliders of the growth path (the same as in the DCF tab),
    3. ONE chart, indexed to 100 in the latest reported fiscal year
       (show_revenue_chart):
         - reported revenue (solid line),
         - our forecast (dashed) with the 80% prediction interval (band),
         - the analysts' consensus for this and next fiscal year (analyst_line),
         - the nominal GDP of the company's region (gdp_line),
       with "x.x% p.a." labels at the right end of the forecast and its band.
       The forecast follows the sliders at once; the band stays the 80% interval
       of the ML forecast (it only follows the years sliders), so the user sees
       whether an own growth is inside what the model expects. The mouse shows
       one point at a time (hovermode "closest") with the revenue in money,
    4. two folded boxes: what the ML did for this company (inputs, forecast,
       interval, comparison with analysts and economy, test result) and how
       the model works in general.

WHY AN INDEX? 100 = the revenue of the latest reported fiscal year. A value
of 120 means 20% more revenue than in that year. So revenue, analysts and the
economy can share one axis, and the hover still shows the revenue in money.
"""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from data_pipeline.analysts import analyst_data
from ml.predict_growth import DEFAULT_TERMINAL_GROWTH
from ui.data import growth_forecast, latest_fiscal_year_end, load_gdp_growth, load_growth_report, sector_growth
from ui.formatting import fmt_money, fmt_pct, is_number
from ui.assumptions import assumption_sliders, current_value
from ui.style import ACCENT, ACCENT_LIGHT, GREY, SURFACE, TEXT, YELLOW, style_chart
from valuation import dcf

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

# The economy we compare a company with (its region in our database, see data_pipeline/gdp.py):
# the name in the chart and the name in sentences.
ECONOMY_NAMES = {"US": ("US", "the US"), "Switzerland": ("Switzerland", "Switzerland"),
                 "Europe": ("EU", "the EU")}

# The analysts' "this fiscal year" is the first fiscal year the company has not
# reported yet. Normally that is the year after our latest reported year. If
# that next year ended more than this many days before the analysts' estimates
# were downloaded, the company has most likely reported it already (our data is
# behind), so the estimates belong to later years and we do not draw them.
REPORTING_DAYS = 90

# Colours of the chart.
BAND_FILL = "rgba(94, 106, 210, 0.16)"          # ACCENT, light
BAND_EDGE = "rgba(141, 149, 229, 0.45)"         # ACCENT_LIGHT, half transparent
GDP_LINE = "rgba(76, 183, 130, 0.75)"           # GREEN of ui/style.py, a little muted
REFERENCE_LINE = "rgba(255, 255, 255, 0.14)"    # the line at 100: only a little brighter than the grid


def render(company, bars=None):
    """Fill the Growth tab. company: the chosen company (dict, see ui/pick_company.py).
    bars: the football-field bars; not needed here (the growth path is built from the
    assumptions, see step 2), kept so that app.py can call every tab the same way."""
    st.subheader("Revenue growth forecast (machine learning)")

    # 1. The forecast of the model, or a warning if there is none.
    try:
        inputs, result = growth_forecast(company["ticker"])
    except ValueError as error:
        # E.g. no revenue in the database: no forecast is possible.
        st.warning(f"We cannot make a growth forecast for this company: {error}")
        return
    if result["warning"]:
        # Warnings of the model (e.g. bank or insurer, too little history).
        st.warning(result["warning"])

    # 2. The sliders, then the growth path. The path is built with the same rule as in
    #    the DCF (valuation/dcf.py: the first years at the start growth, then a fade to
    #    the terminal growth) and from the same values: the user's own (from these
    #    sliders, the DCF or LBO tab or the assumptions page) or else our baselines.
    #    So the chart follows the sliders at once, and this tab and the DCF always agree
    #    (even when the DCF itself cannot be computed, e.g. with a negative margin).
    st.markdown("**The growth path used in the valuation**",
                help=f"Our ML model forecasts {result['growth_3y']:.1%} per year for the next 3 years. "
                     f"Move the sliders to use your own growth instead; the DCF tab uses the same path.")
    assumption_sliders(company, ["start_growth", "growth_years", "forecast_years"], "growth")
    path_values = growth_path_values(company, result)
    result["terminal_growth"] = path_values["terminal_growth"]
    result["growth_years"] = path_values["growth_years"]
    result["path"] = dcf.fade_growth_path(path_values["start_growth"], path_values["terminal_growth"],
                                          path_values["forecast_years"], path_values["growth_years"])
    # The growth of every single year, if the user set it with the vertical sliders
    # on the DCF or LBO tab (the same path the valuation uses).
    own_path = current_value(company, "growth_path")
    if own_path is not None:
        result["path"] = dcf.fit_path(own_path, path_values["forecast_years"])

    # 3. The chart, then 4. the two folded boxes.
    analysts = analyst_line(company["ticker"], inputs)
    gdp = gdp_line(inputs.get("region") or company.get("region"), inputs, len(result["path"]))
    show_revenue_chart(inputs, result, analysts, gdp)
    show_ml_story(company, inputs, result, analysts, gdp)
    show_explanation(result)


# ---------------------------------------------------------------------------
# The chart
# ---------------------------------------------------------------------------

def show_revenue_chart(inputs, result, analysts, gdp):
    """One chart, indexed to 100 in the latest reported fiscal year (see the top of the file)."""
    # 1. The years and the revenue in money (oldest -> newest; the last reported year is year t).
    history = inputs["revenue_history"]
    base_year = int(inputs["base_fiscal_year"])
    base_revenue = history[-1]
    currency = inputs.get("currency") or ""
    past_years = list(range(base_year - len(history) + 1, base_year + 1))
    future_years = list(range(base_year, base_year + len(result["path"]) + 1))   # starts at year t
    forecast_years = len(result["path"])

    # The revenue of year t projected forward with the growth path (forecast,
    # low and high end). Each path has one growth rate per forecast year.
    middle = project_revenue(base_revenue, result["path"])
    low_path = growth_path_for(result["growth_low"], result)
    high_path = growth_path_for(result["growth_high"], result)
    low = project_revenue(base_revenue, low_path)
    high = project_revenue(base_revenue, high_path)

    # 2. The texts shown when the mouse is over a point: the revenue in money (and the growth).
    reported_texts = []
    for position, revenue in enumerate(history):
        text = fmt_money(revenue, currency)
        if position > 0 and history[position - 1] > 0:
            text += f", {revenue / history[position - 1] - 1:+.1%}"
        reported_texts.append(text)
    forecast_name = "Forecast (ML model)"
    if abs(result["path"][0] - result["growth_3y"]) > 1e-9:
        forecast_name = "Forecast (your growth)"      # the user moved the start growth slider

    # 3. The lines. legendrank sets the order in the legend (the drawing order is
    #    different: the band first, so the lines lie on top of it). Every point has
    #    its own hover text (the fiscal year, the revenue in money and the index).
    figure = go.Figure()
    # The band: first the high end, then the low end filled up to it. It is the 80%
    # interval of our ML forecast, so it stays where it is when the user types an own
    # growth (the user then sees whether that growth is inside what the model expects).
    # It follows the years sliders and the terminal growth, like the forecast line.
    figure.add_trace(go.Scatter(
        x=future_years, y=index_of(high, base_revenue), mode="lines", name="High end (90%)",
        line={"color": BAND_EDGE, "width": 1}, legendgroup="band", showlegend=False, hoveron="points",
        customdata=money_texts(high, currency, high_path),
        hovertemplate=hover_template("High end of the 80% interval (90% quantile)"),
    ))
    figure.add_trace(go.Scatter(
        x=future_years, y=index_of(low, base_revenue), mode="lines", name="80% prediction interval (ML)",
        line={"color": BAND_EDGE, "width": 1}, fill="tonexty", fillcolor=BAND_FILL, hoveron="points",
        legendgroup="band", legendrank=3,
        customdata=money_texts(low, currency, low_path),
        hovertemplate=hover_template("Low end of the 80% interval (10% quantile)"),
    ))
    if gdp is not None:
        figure.add_trace(go.Scatter(
            x=gdp["years"], y=gdp["index"], mode="lines+markers", legendrank=5,
            name=f"Nominal GDP {gdp['short_name']}{pa_suffix(gdp['per_year'])}",
            line={"color": GDP_LINE, "width": 2}, marker={"size": 4, "color": GDP_LINE},
            customdata=gdp["texts"],
            hovertemplate=hover_template(f"Nominal GDP {gdp['short_name']}"),
        ))
    if analysts is not None:
        figure.add_trace(go.Scatter(
            x=analysts["years"], y=index_of(analysts["revenue"], base_revenue), mode="lines+markers",
            legendrank=4, name=f"Analyst consensus{pa_suffix(analysts['per_year'])}",
            line={"color": YELLOW, "dash": "dashdot", "width": 2}, marker={"size": 6},
            customdata=analysts["texts"],
            hovertemplate=hover_template("Analyst consensus"),
        ))
    figure.add_trace(go.Scatter(
        x=past_years, y=index_of(history, base_revenue), mode="lines+markers", name="Reported revenue",
        line={"color": ACCENT, "width": 3}, legendrank=1, customdata=reported_texts,
        hovertemplate=hover_template("Reported revenue"),
    ))
    figure.add_trace(go.Scatter(
        x=future_years, y=index_of(middle, base_revenue), mode="lines+markers", name=forecast_name,
        line={"color": ACCENT, "dash": "dash", "width": 3}, legendrank=2,
        customdata=money_texts(middle, currency, result["path"]),
        hovertemplate=hover_template(forecast_name),
    ))

    # 4. The labels "x.x% p.a." at the right end of the low end, the forecast and the
    #    high end: the average growth per year from year t to the last forecast year.
    #    Each label is [height, growth per year, font size, colour]. The forecast label is
    #    bigger and indigo. Own growth can lie outside the band, so we sort the labels by
    #    height first, then push apart those that would overlap (each at least min_gap
    #    above the one below).
    labels = [
        [index_of(low, base_revenue)[-1], per_year(low[-1] / base_revenue, forecast_years), 11, GREY],
        [index_of(middle, base_revenue)[-1], per_year(middle[-1] / base_revenue, forecast_years), 13,
         ACCENT_LIGHT],
        [index_of(high, base_revenue)[-1], per_year(high[-1] / base_revenue, forecast_years), 11, GREY],
    ]
    labels.sort(key=label_height)
    all_values = index_of(history + low + middle + high, base_revenue)
    if gdp is not None:
        all_values = all_values + gdp["index"]
    min_gap = 0.07 * (max(all_values) - min(all_values) + 1)
    for number in [1, 2]:
        if labels[number][0] - labels[number - 1][0] < min_gap:
            labels[number][0] = labels[number - 1][0] + min_gap
    for height, rate, size, colour in labels:
        if rate is None:
            continue
        figure.add_annotation(
            x=future_years[-1], y=height, text=f"{rate:.1%} p.a.",
            showarrow=False, xanchor="left", xshift=10, font={"color": colour, "size": size},
        )

    # 5. The look: a very faint line at 100 (so it is not mistaken for a data line), one
    #    tick per fiscal year, room for the labels on the right. hovermode "closest": the
    #    mouse shows the one point under it, in a large, dark hover box.
    figure.add_hline(y=100, line_width=1, line_color=REFERENCE_LINE)
    all_years = past_years + future_years[1:]
    figure.update_layout(
        yaxis_title=f"Revenue index ({base_year} = 100)",
        xaxis={"tickvals": all_years, "range": [all_years[0] - 0.4, all_years[-1] + 1.1],
               "title": "Fiscal year"},
        hovermode="closest",
        hoverlabel={"font": {"size": 14, "color": TEXT}, "bgcolor": SURFACE, "align": "left"},
        legend={"orientation": "h", "y": -0.25},
        margin={"t": 20, "r": 40},
        height=460,
    )
    st.markdown(f"**Revenue: reported and forecast** (index, fiscal year {base_year} = 100)",
                help=chart_help(inputs, result))
    st.plotly_chart(style_chart(figure), width="stretch")

    # 6. Short explanations of the parts of the chart, folded away.
    with st.expander("How to read the chart"):
        st.markdown("**Forecast and fade.** " + fade_help(base_year, result))
        st.markdown("**80% prediction interval.** " + interval_help())
        st.markdown("**Analysts and GDP.** " + others_help(analysts, gdp))


def analyst_line(ticker, inputs):
    """The analysts' consensus as revenue: year t, then this and next fiscal year.

    Returns a dict (years, revenue, texts, rates, counts, per_year, date) or
    None if there are no estimates, or if they do not line up with our latest
    reported year (see REPORTING_DAYS at the top).
    """
    # 1. The estimates: revenue growth of this and next fiscal year (data_pipeline/analysts.py).
    data = analyst_data(ticker)
    this_year = data.get("revenue_growth_this_year")
    next_year = data.get("revenue_growth_next_year")
    if not is_number(this_year):
        return None
    rates = [float(this_year)]
    counts = [data.get("revenue_analysts_this_year")]
    if is_number(next_year):
        rates.append(float(next_year))
        counts.append(data.get("revenue_analysts_next_year"))

    # 2. Does "this fiscal year" of the analysts follow our latest reported year?
    base_end = latest_fiscal_year_end(ticker)
    estimates_date = pd.to_datetime(data.get("estimates_date"), errors="coerce")
    if base_end is None or pd.isna(base_end) or pd.isna(estimates_date):
        return None
    next_end = pd.Timestamp(base_end) + pd.DateOffset(years=1)
    if (estimates_date - next_end).days > REPORTING_DAYS:
        return None

    # 3. The revenue of year t grown with the analysts' rates.
    base_year = int(inputs["base_fiscal_year"])
    base_revenue = inputs["revenue_history"][-1]
    currency = inputs.get("currency") or ""
    revenue = project_revenue(base_revenue, rates)
    texts = [fmt_money(base_revenue, currency) + ", reported"]
    for number, rate in enumerate(rates):
        count = counts[number]
        count_text = ""
        if is_number(count):
            count_text = f", {int(count)} analysts"
        texts.append(f"{fmt_money(revenue[number + 1], currency)}, {rate:+.1%}{count_text}")
    return {
        "years": list(range(base_year, base_year + len(rates) + 1)),
        "revenue": revenue,
        "texts": texts,
        "rates": rates,
        "counts": counts,
        "per_year": per_year(revenue[-1] / base_revenue, len(rates)),
        "date": str(data.get("estimates_date")),
    }


def gdp_line(region, inputs, forecast_years):
    """Nominal GDP of the company's region, indexed to 100 in fiscal year t: back over the
    reported years and forward over the forecast years (as far as the GDP data goes).

    Fiscal years are matched with calendar years (fiscal year 2026 = calendar year 2026).
    Returns a dict (years, index, texts, short_name, name, per_year, rates) or None.
    """
    # 1. The yearly growth of the region (data/gdp_growth.csv).
    gdp = load_gdp_growth()
    if gdp is None or region not in set(gdp["region"]):
        return None
    rows = gdp[gdp["region"] == region]
    rates = dict(zip(rows["year"].astype(int), rows["nominal_gdp_growth"]))
    is_forecast = dict(zip(rows["year"].astype(int), rows["is_forecast"]))

    # 2. The index: 100 in year t, forward with the growth of each year, backward by
    #    taking the growth of each year out again.
    base_year = int(inputs["base_fiscal_year"])
    first_year = base_year - len(inputs["revenue_history"]) + 1
    last_year = base_year + forecast_years
    index = {base_year: 100.0}
    year = base_year
    while year < last_year and (year + 1) in rates:
        index[year + 1] = index[year] * (1 + rates[year + 1])
        year = year + 1
    year = base_year
    while year > first_year and year in rates:
        index[year - 1] = index[year] / (1 + rates[year])
        year = year - 1
    if len(index) < 2:
        return None

    # 3. The hover texts and the growth per year from year t to the end of the line.
    years = sorted(index)
    texts = []
    for year in years:
        if year in rates:
            kind = "reported"
            if is_forecast[year]:
                kind = "forecast"
            texts.append(f"growth {rates[year]:+.1%} ({kind})")
        else:
            texts.append("start of the line")
    later_years = years[-1] - base_year
    growth_per_year = None
    if later_years > 0:
        growth_per_year = per_year(index[years[-1]] / 100, later_years)
    short_name, name = ECONOMY_NAMES.get(region, (region, region))
    return {
        "years": years,
        "index": [index[year] for year in years],
        "texts": texts,
        "short_name": short_name,
        "name": name,
        "per_year": growth_per_year,
        "rates": rates,
    }


# ---------------------------------------------------------------------------
# The help texts of the chart
# ---------------------------------------------------------------------------

def chart_help(inputs, result):
    """The "?" of the chart title: how to read the index."""
    base_year = int(inputs["base_fiscal_year"])
    base_end = latest_fiscal_year_end(inputs.get("ticker"))
    ended = ""
    if base_end is not None and not pd.isna(base_end):
        date = pd.Timestamp(base_end)
        ended = f", which ended on {date.day} {date.strftime('%B %Y')}"
    first_year = base_year - len(inputs["revenue_history"]) + 1
    return (f"Every line starts at 100 in fiscal year {base_year}, the latest year the company has "
            f"reported{ended}. 120 means 20% more revenue than in {base_year}. Hover over a point to see "
            f"the revenue in money. The numbers at the right end are the average growth per year from "
            f"{base_year} to {base_year + len(result['path'])}. A fiscal year is named after the calendar "
            f"year in which it ends. Reported revenue: fiscal years {first_year} to {base_year}.")


def fade_help(base_year, result):
    """The "?" of the forecast line: the growth of each forecast year and why it fades."""
    years_text = []
    for number, rate in enumerate(result["path"], start=1):
        years_text.append(f"{base_year + number}: {rate:.1%}")
    return (f"Our model forecasts {result['growth_3y']:.1%} per year for the next 3 years. In years 1 to "
            f"{result['growth_years']} we use the growth of the first years (by default this forecast). "
            f"After that the growth fades in equal steps towards {result['terminal_growth']:.1%} per year, "
            f"the terminal growth of the DCF, because very high (or negative) growth rarely lasts. You can "
            f"change this with the sliders above. Growth per forecast year: {'; '.join(years_text)}.")


def interval_help():
    """The "?" of the band: what an 80% prediction interval is."""
    coverage = load_growth_report().get("range", {}).get("coverage")
    coverage_text = ""
    if is_number(coverage):
        coverage_text = f" (in our test: {coverage:.0%})"
    return ("The shaded band runs from the 10% to the 90% quantile of the growth: two extra models "
            "forecast a low and a high end. We calibrated them so that about 8 out of 10 real values fall "
            f"inside the band{coverage_text}. It is a prediction interval: it says where the revenue of "
            "this one company will probably end up. A confidence interval would only say how exact an "
            "average is, and would be much narrower. The low and high ends fade towards the terminal "
            "growth like the forecast. The band belongs to our model's forecast: if you set your own "
            "growth, it stays, so you see whether your growth is inside what the model expects.")


def others_help(analysts, gdp):
    """The "?" of the analysts' and the GDP line."""
    if analysts is not None:
        analysts_text = (f"Analyst consensus (estimates of {analysts['date']}): the revenue growth the "
                         f"analysts of the banks expect for this and next fiscal year, added up from 100. ")
    else:
        analysts_text = ("Analyst consensus: not shown, because we have no analysts' estimates for this "
                         "company or they belong to fiscal years after a year we do not have yet. ")
    if gdp is not None:
        gdp_text = (f"Nominal GDP of {gdp['name']}: the growth of the economy, real growth plus inflation "
                    f"(revenue also includes price increases), indexed to 100 in the same year. Fiscal years "
                    f"are matched with calendar years. ")
    else:
        gdp_text = "Nominal GDP: we have no GDP data for the region of this company. "
    return (analysts_text + "The analysts know things our model can't see (what management announced, new "
            "products, acquisitions); our model only sees the past figures, but it is not influenced by "
            "the company's own story. " + gdp_text + "No company can grow faster than the economy forever, "
            "that is why the growth in the DCF fades to the terminal growth. The numbers in the legend are "
            "the average growth per year of each line after the latest reported year.")


# ---------------------------------------------------------------------------
# The folded boxes
# ---------------------------------------------------------------------------

def show_ml_story(company, inputs, result, analysts, gdp):
    """Folded box: what the growth model did for THIS company, with its real inputs,
    and how its forecast compares with the analysts and with the economy."""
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
        lines.append(f"Two more models give the 80% prediction interval: **{fmt_pct(result['growth_low'])}** "
                     f"(10% quantile) to **{fmt_pct(result['growth_high'])}** (90% quantile) per year. In our "
                     f"test, {fmt_pct(report.get('range', {}).get('coverage'))} of the real values were inside "
                     f"such an interval.")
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

        # 4. Compared with the analysts and with the economy (the same years as the chart).
        lines = lines + comparison_lines(company["name"], inputs, result, analysts, gdp)

        # 5. How good it is.
        lines.append(growth_test_text(report, inputs.get("region")))
        st.markdown("\n".join(lines))


def show_explanation(result):
    """Short explanation of the model in general (folded away)."""
    report = load_growth_report()
    companies = report.get("data", {}).get("all", {}).get("overall", {}).get("companies")
    companies_text = f"{companies:,}" if companies else "many"

    with st.expander("How does the model work in general?"):
        st.markdown(
            f"""
**What it predicts.** The average yearly revenue growth of the next 3 years
(the compound annual growth rate).

**What it looks at.** We only use numbers that a private company also has:
past revenue growth, size (revenue), EBITDA margin, investment (capex), debt,
sector and the interest rate level. No share price.

**How we trained it.** A gradient boosting model (many small decision trees)
learned from the history of {companies_text} listed companies (most
company-years are from US companies with 10 to 15 years of SEC data).

**How good it is.** {growth_test_text(report, None)} So the model is better
than the simple rule, but revenue growth stays hard to predict, and that is
why we always show the 80% prediction interval.

**Model used for this company:** {result['model_name']}.

Details: `docs/ml_growth_model.md`.
"""
        )


def comparison_lines(name, inputs, result, analysts, gdp):
    """Lines of text for the folded box: our forecast next to the analysts and the economy."""
    lines = []
    base_year = int(inputs["base_fiscal_year"])

    # 1. The analysts: their average growth per year over their (one or two) years.
    if analysts is not None:
        parts = []
        for number, rate in enumerate(analysts["rates"], start=1):
            parts.append(f"{rate:.1%} in {base_year + number}")
        years_text = " and ".join(parts)
        if result["growth_3y"] > analysts["per_year"] + 0.01:
            verdict = "Our model is more optimistic than the analysts."
        elif result["growth_3y"] < analysts["per_year"] - 0.01:
            verdict = "Our model is more careful than the analysts."
        else:
            verdict = "Our model and the analysts agree within 1 percentage point per year."
        lines.append(f"**Compared with the analysts.** The analysts expect revenue growth of {years_text} "
                     f"(consensus of {analysts['date']}), so {analysts['per_year']:.1%} per year. Our model: "
                     f"{result['growth_3y']:.1%} per year. {verdict} If the two differ a lot, it is worth "
                     f"checking the growth with the sliders above.")
        lines.append("")

    # 2. The economy: nominal GDP growth in the first 3 forecast years.
    if gdp is not None:
        next_years = []
        for year in range(base_year + 1, base_year + 4):
            if year in gdp["rates"]:
                next_years.append(year)
        if next_years:
            economy = sum(gdp["rates"][year] for year in next_years) / len(next_years)
            difference = result["growth_3y"] - economy
            if difference > 0.005:
                verdict = (f"Our forecast has {name} growing {difference * 100:.1f} percentage points per year "
                           f"faster than the economy. That is believable if it wins market share, sells in "
                           f"faster-growing markets or buys other companies.")
            elif difference < -0.005:
                verdict = (f"Our forecast has {name} growing {-difference * 100:.1f} percentage points per "
                           f"year slower than the economy: typical for a mature company or a shrinking market.")
            else:
                verdict = f"Our forecast has {name} growing about as fast as the economy."
            lines.append(f"**Compared with the economy.** Nominal GDP of {gdp['name']} grows {economy:.1%} per "
                         f"year in {next_years[0]} to {next_years[-1]} (forecast). {verdict} We compare with "
                         f"the economy where the company is listed; a company that sells worldwide also "
                         f"depends on other economies.")
            lines.append("")
    return lines


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def index_of(values, base_value):
    """Values as an index: base_value = 100, e.g. 110 for 10% more."""
    result = []
    for value in values:
        result.append(100 * value / base_value)
    return result


def money_texts(revenue, currency, growth_rates):
    """Hover texts of a forecast line: the revenue in money and the growth of that year,
    e.g. 'USD 517.6 bn, +8.1%' (the first point, year t, has no growth)."""
    texts = [fmt_money(revenue[0], currency) + ", reported"]
    for number, rate in enumerate(growth_rates, start=1):
        texts.append(f"{fmt_money(revenue[number], currency)}, {rate:+.1%}")
    return texts


def hover_template(name):
    """The hover box of one point: the name of the line in bold, then the fiscal year with
    its text (customdata, e.g. the revenue in money), then the index value."""
    return f"<b>{name}</b><br>Fiscal year %{{x}}: %{{customdata}}<br>Index %{{y:.1f}}<extra></extra>"


def label_height(label):
    """The height of a "% p.a." label in the chart (to sort the labels from bottom to top)."""
    return label[0]


def per_year(total_factor, years):
    """Average growth per year that turns 1 into total_factor in this many years,
    e.g. per_year(1.21, 2) = 0.10 (10% per year). None if it cannot be computed."""
    if years <= 0 or not total_factor > 0:
        return None
    return total_factor ** (1 / years) - 1


def pa_suffix(rate):
    """The growth per year for a legend entry, e.g. ' (4.2% p.a.)', or '' if unknown."""
    if rate is None:
        return ""
    return f" ({rate:.1%} p.a.)"


def growth_path_for(cagr, result):
    """Growth path (one rate per forecast year) for another 3-year growth rate, same fade as the forecast.

    The forecast path is: 3 years at the forecast, then a linear fade towards
    the terminal growth. The same rule is applied to the low and high end, so
    the range in the chart is consistent with the forecast line.
    """
    return dcf.fade_growth_path(cagr, result["terminal_growth"], len(result["path"]), result["growth_years"])


def growth_path_values(company, result):
    """The four values of the growth path used now: {"start_growth", "growth_years",
    "forecast_years", "terminal_growth"}. Each is the user's own value, else our baseline
    (ui/assumptions.py), else the default of the DCF (e.g. for a bank, which has no baselines)."""
    values = {"start_growth": result["growth_3y"], "growth_years": dcf.GROWTH_YEARS,
              "forecast_years": dcf.FORECAST_YEARS, "terminal_growth": DEFAULT_TERMINAL_GROWTH}
    for key in ["start_growth", "growth_years", "forecast_years", "terminal_growth"]:
        value = current_value(company, key)
        if value is not None:
            values[key] = value
    values["forecast_years"] = int(values["forecast_years"])
    # Not more years at the first growth than there are forecast years (the same rule as the DCF).
    values["growth_years"] = min(int(values["growth_years"]), values["forecast_years"])
    return values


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
    # 1. The results of the strictest test and of the test on new companies,
    #    both from models/growth_model_report.json (written by the training).
    model_name = report.get("chosen_model")
    strict = report.get("strict_split", {}).get("results", {})
    strict_model = strict.get(model_name, {}).get("overall")
    strict_baseline = strict.get("Baseline: sector median", {}).get("overall")
    new_companies = report.get("results_company_split", {})
    model = new_companies.get(model_name, {})
    baseline = new_companies.get("Baseline: sector median", {})

    # 2. The text. A report from an older training has no strictest test:
    #    then we leave that sentence out instead of showing old numbers.
    text = ""
    if is_number(strict_model) and is_number(strict_baseline):
        text = (f"In our strictest test (trained on older years of some companies, tested on later years "
                f"of OTHER companies) the forecast was off by **{fmt_pp(strict_model)}** on average, "
                f"the simple rule \"growth = median of the sector\" by {fmt_pp(strict_baseline)}. ")
    text += (f"On companies the model had never seen (same years) it was {fmt_pp(model.get('overall'))} "
             f"against {fmt_pp(baseline.get('overall'))}.")
    if region and region in model and region in baseline:
        text += (f" For companies of the region {region}: {fmt_pp(model[region])} against "
                 f"{fmt_pp(baseline[region])}.")
    return text
