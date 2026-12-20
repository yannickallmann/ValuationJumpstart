"""
tab_dcf.py - the "DCF" tab: discounted cash flow valuation.

Shows the details behind the two DCF bars of the football field. Nothing is
computed here: everything comes from valuation/dcf.py (the "details" of the
DCF bar), so the tab always shows the same numbers as the chart.

    1. key figures              enterprise value, value per share, WACC, terminal growth
       chart                    how the enterprise value is built (cash flows and their present values)
    2. the forecast             revenue -> EBITDA -> free cash flow, every forecast year
    3. the WACC                 cost of equity (CAPM), cost of debt, weights, and a box
                                for an own WACC (empty = computed from the parts)
    4. from EV to equity        present values, net debt, value per share
    5. sensitivity table        WACC x terminal growth (the range of the DCF bar)
    6. cross-checks             ML growth range, exit-multiple terminal value

Every section starts with section_heading(), so the space above each heading
is the same everywhere on the tab. Explanations sit in the "?" of the headings.
"""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ui.assumptions import assumption_sliders, single_box
from ui.year_sliders import yearly_sliders
from ui.style import ACCENT, GREY, LINE, hint, style_chart
from ui.formatting import fmt_money, fmt_multiple, fmt_pct, is_number, money_scale

# Extra space (in pixels) above every section heading of the tab.
SECTION_GAP = 16


def section_heading(text, help_text=None):
    """A bold heading above a section, always with the same space above it.
    help_text: the explanation behind the "?" next to the heading."""
    st.space(SECTION_GAP)
    st.markdown(text, help=help_text)


def render(company, bars, error):
    """Fill the DCF tab. company: the chosen company; bars, error: from ui/data.valuation_bars."""
    st.subheader("Discounted cash flow (DCF)")
    hint("The free cash flows we expect in the future, discounted to today with the WACC.")
    if error:
        st.error(f"Sorry, we can't value this company: {error}")
        return
    slider_keys = ["terminal_growth", "ebitda_margin", "unlevered_beta", "equity_risk_premium"]
    if company["ticker"] == "PRIVATE":
        # A private company has no Growth tab, so its growth slider is here.
        slider_keys = ["start_growth"] + slider_keys
    assumption_sliders(company, slider_keys, "dcf")
    dcf_bar, growth_bar = bars[3], bars[4]
    if dcf_bar["low"] is None:
        st.warning(dcf_bar["warning"])
        if not company.get("is_bank_or_insurance"):
            hint("To see a DCF anyway, set a positive EBITDA margin with the slider above.")
        return
    if dcf_bar["warning"]:
        st.info(dcf_bar["warning"])

    result = dcf_bar["details"]
    currency = company["financial_currency"]
    show_key_figures(result, currency)
    show_yearly_sliders(result, company)
    show_value_chart(result, currency)
    show_forecast(result, currency)
    show_wacc(result, company)
    show_equity_bridge(result, currency)
    show_sensitivity(result, currency)
    show_cross_checks(result, growth_bar, currency)


# ---------------------------------------------------------------------------
# 1. Key figures
# ---------------------------------------------------------------------------

def show_key_figures(result, currency):
    """Four numbers at the top: EV, value per share (vs price), WACC, terminal growth."""
    bridge = result["equity_bridge"]
    st.space(SECTION_GAP)
    columns = st.columns(4)
    columns[0].metric("Enterprise value (base case)", fmt_money(result["enterprise_value"], currency))
    per_share = bridge["value_per_share"]
    price = bridge["price"]
    if is_number(per_share) and is_number(price) and price > 0:
        columns[1].metric("Value per share", f"{per_share:,.2f}", f"{per_share / price - 1:+.1%} vs price {price:,.2f}")
    else:
        columns[1].metric("Equity value", fmt_money(bridge["equity_value"], currency))
    columns[2].metric("WACC", fmt_pct(result["wacc_parts"]["wacc"]))
    columns[3].metric("Terminal growth", fmt_pct(result["forecast"]["terminal_growth"]))


# ---------------------------------------------------------------------------
# 1a. Growth and margin year by year (vertical sliders)
# ---------------------------------------------------------------------------

def show_yearly_sliders(result, company):
    """Two blocks side by side: the revenue growth and the EBITDA margin of every
    forecast year, each with one vertical slider per year (ui/year_sliders.py)."""
    forecast = result["forecast"]
    years = forecast["forecast_years"]
    model_margins = [forecast["drivers"]["ebitda_margin"]] * years
    section_heading("**Growth and margin year by year**",
                    help_text="Drag the sliders to change single years. The LBO tab uses the same values.")
    left, right = st.columns(2, gap="large")
    with left:
        yearly_sliders(company, "growth_path", forecast["model_growth_path"], "dcf",
                       year_zero=forecast["last_growth"])
    with right:
        yearly_sliders(company, "margin_path", model_margins, "dcf", year_zero=forecast["last_margin"])


# ---------------------------------------------------------------------------
# 1b. Chart: how the enterprise value is built
# ---------------------------------------------------------------------------

def show_value_chart(result, currency):
    """Bar chart: the enterprise value on the left, then each year's free cash
    flow (grey) next to its present value (indigo), and the terminal value on
    the right. The indigo bars add up to the enterprise value."""
    forecast = result["forecast"]
    wacc = result["wacc_parts"]["wacc"]
    last_year = forecast["forecast_years"]
    # The same unit as the forecast table below, so the numbers can be compared.
    scale, unit = money_scale(forecast["base_revenue"])
    money_unit = f"{currency} {unit}"

    # Every bar has a fixed place: grey on the left half of its column, indigo on
    # the right half, and the enterprise value alone in the middle of the first column.
    grey_bar = {"offset": -0.4, "width": 0.4}
    colour_bar = {"offset": 0.0, "width": 0.4}

    # The forecast years and the terminal value: what we expect in the future
    # (grey) and what it is worth today (indigo).
    columns, future_values, today_values, hover_texts = [], [], [], []
    for row in forecast["rows"]:
        # A cash flow in year t is worth cash flow / (1 + WACC)^t today.
        discount_factor = 1 / (1 + wacc) ** row["year"]
        cash_flow = row["free_cash_flow"]
        columns.append(f"Year {row['year']}")
        future_values.append(cash_flow / scale)
        today_values.append(cash_flow * discount_factor / scale)
        hover_texts.append(
            f"<b>Year {row['year']}</b><br>"
            f"Free cash flow: {cash_flow / scale:,.1f} {money_unit}<br>"
            f"Discount factor 1 / (1 + {wacc:.1%})^{row['year']} = {discount_factor:.3f}<br>"
            f"Worth today: {cash_flow * discount_factor / scale:,.1f} {money_unit}"
        )

    # The terminal value is reached at the end of the last forecast year, so it
    # is discounted with the same factor as that year's cash flow.
    terminal_factor = 1 / (1 + wacc) ** last_year
    terminal_note = f"Gordon growth, g = {fmt_pct(forecast['terminal_growth'])}"
    if result["terminal_value_limited"]:
        terminal_note = f"limited to {result['terminal_multiple_limit']:.1f}x EBITDA"
    columns.append("Terminal value")
    future_values.append(result["terminal_value"] / scale)
    today_values.append(result["pv_terminal_value"] / scale)
    hover_texts.append(
        f"<b>Terminal value</b> (all years after year {last_year})<br>"
        f"Terminal value in year {last_year}: {result['terminal_value'] / scale:,.1f} {money_unit} ({terminal_note})<br>"
        f"Discount factor 1 / (1 + {wacc:.1%})^{last_year} = {terminal_factor:.3f}<br>"
        f"Worth today: {result['pv_terminal_value'] / scale:,.1f} {money_unit}"
    )

    figure = go.Figure()
    # Left: the result. It is the sum of all the indigo bars to its right.
    ev_label = "Enterprise value"
    enterprise_value = result["enterprise_value"]
    figure.add_trace(go.Bar(
        x=[ev_label], y=[enterprise_value / scale], offset=-0.3, width=0.6,
        marker={"color": ACCENT}, showlegend=False,
        text=[f"{enterprise_value / scale:,.1f}"], textposition="outside",
        hovertemplate=(f"<b>Enterprise value</b><br>"
                       f"Present value of the cash flows, years 1-{last_year}: "
                       f"{result['pv_cash_flows'] / scale:,.1f} {money_unit}<br>"
                       f"+ present value of the terminal value: {result['pv_terminal_value'] / scale:,.1f} {money_unit}<br>"
                       f"= {enterprise_value / scale:,.1f} {money_unit}<extra></extra>"),
    ))
    figure.add_trace(go.Bar(
        x=columns, y=future_values, name="Cash flow in the future", marker={"color": GREY},
        customdata=hover_texts, hovertemplate="%{customdata}<extra></extra>",
        offset=grey_bar["offset"], width=grey_bar["width"],
    ))
    figure.add_trace(go.Bar(
        x=columns, y=today_values, name="Worth today (discounted with the WACC)", marker={"color": ACCENT},
        customdata=hover_texts, hovertemplate="%{customdata}<extra></extra>",
        offset=colour_bar["offset"], width=colour_bar["width"],
    ))

    # Thin lines that separate the result, the forecast years and the terminal value.
    figure.add_vline(x=0.5, line={"color": LINE, "width": 1, "dash": "dot"})
    figure.add_vline(x=last_year + 0.5, line={"color": LINE, "width": 1, "dash": "dot"})

    figure.update_layout(
        barmode="overlay",          # the places of the bars are set above (offset, width)
        yaxis_title=f"{money_unit}",
        xaxis={"categoryorder": "array", "categoryarray": [ev_label] + columns},
        uniformtext={"minsize": 9, "mode": "hide"},     # hide a number that does not fit
        legend={"orientation": "h", "yanchor": "top", "y": -0.15, "x": 0},
        margin={"t": 30, "b": 40},
        height=400,
    )
    section_heading(f"**How the enterprise value is built** (in {money_unit})",
                    help_text=f"Each grey bar is the free cash flow we expect in a year; the indigo bar next to it is "
                              f"what that cash is worth today, discounted with the WACC of {fmt_pct(wacc)}. The "
                              f"terminal value on the right stands for all years after year {last_year}, which is "
                              f"why it is so large. All indigo bars together give the enterprise value on the "
                              f"left. Hover over a bar for the exact numbers.")
    st.plotly_chart(style_chart(figure), width="stretch")


# ---------------------------------------------------------------------------
# 2. The forecast
# ---------------------------------------------------------------------------

def show_forecast(result, currency):
    """The yearly forecast as a table: one column per year, one row per line item."""
    forecast = result["forecast"]
    rows = forecast["rows"]
    wacc = result["wacc_parts"]["wacc"]
    scale, unit = money_scale(forecast["base_revenue"])

    # Line items: (label, key in the forecast rows, sign shown in the label).
    items = [
        ("Revenue", "revenue"),
        ("EBITDA", "ebitda"),
        ("- D&A", "depreciation_amortization"),
        ("= EBIT", "ebit"),
        ("- Taxes on EBIT", "taxes"),
        ("- Capex", "capex"),
        ("- Increase in working capital", "nwc_increase"),
        ("= Free cash flow", "free_cash_flow"),
    ]
    table = {}
    for row in rows:
        column = {"Revenue growth": fmt_pct(row["growth"])}
        for label, key in items:
            column[f"{label} ({unit})"] = f"{row[key] / scale:,.1f}"
        # Discounting: a cash flow in year t is worth FCF / (1 + WACC)^t today.
        discount_factor = 1 / (1 + wacc) ** row["year"]
        column["Discount factor"] = f"{discount_factor:.3f}"
        column[f"Present value of FCF ({unit})"] = f"{row['free_cash_flow'] * discount_factor / scale:,.1f}"
        table[f"Year {row['year']}"] = column

    # What drives the table, behind the "?" of the heading.
    drivers = forecast["drivers"]
    growth = forecast["growth_forecast"]
    explanation = (f"Revenue grows {fmt_pct(forecast['start_growth'])} per year in years 1 to "
                   f"{forecast['growth_years']} (our ML forecast: {fmt_pct(growth['growth_3y'])}), then the "
                   f"growth fades to the terminal growth of {fmt_pct(forecast['terminal_growth'])}. Constant in "
                   f"every year: EBITDA margin {fmt_pct(drivers['ebitda_margin'])}, D&A "
                   f"{fmt_pct(drivers['da_pct_revenue'])}, capex {fmt_pct(drivers['capex_pct_revenue'])} and "
                   f"increase in working capital {fmt_pct(drivers['nwc_change_pct_revenue'])} of revenue, tax "
                   f"rate {fmt_pct(drivers['tax_rate'])}.")
    section_heading(f"**Forecast** (in {currency} {unit}; last fiscal year revenue "
                    f"{fmt_money(forecast['base_revenue'], currency)})", help_text=explanation)
    st.dataframe(pd.DataFrame(table), width="stretch", height=table_height(len(items) + 3))


# ---------------------------------------------------------------------------
# 3. The WACC
# ---------------------------------------------------------------------------

def show_wacc(result, company):
    """The WACC built up step by step, as a two-column table, and below it a box
    where the user can type in an own WACC instead."""
    parts = result["wacc_parts"]
    lines = [
        ("Risk-free rate (10-year government bond)", fmt_pct(parts["risk_free_rate"])),
        ("Unlevered beta (ML-adjusted peer beta)",
         f"{parts['unlevered_beta']:.2f} (peer median {parts['peer_median_unlevered_beta']:.2f})"),
        ("Debt / equity (market values)", f"{parts['debt_to_equity']:.2f}"),
        ("Relevered beta = unlevered x (1 + (1 - tax) x D/E)", f"{parts['relevered_beta']:.2f}"),
        ("Equity risk premium", fmt_pct(parts["equity_risk_premium"])),
        ("Cost of equity = risk-free + beta x ERP", fmt_pct(parts["cost_of_equity"])),
        (f"Cost of debt ({parts['cost_of_debt_source']})", fmt_pct(parts["cost_of_debt"])),
        ("Tax rate", fmt_pct(parts["tax_rate"])),
        ("Weight of equity / debt", f"{fmt_pct(parts['weight_equity'])} / {fmt_pct(parts['weight_debt'])}"),
    ]
    if parts.get("wacc_from_user"):
        lines.append(("WACC computed from the parts above", fmt_pct(parts["computed_wacc"])))
        lines.append(("WACC we use: your own value", fmt_pct(parts["wacc"])))
    else:
        lines.append(("WACC = E/(D+E) x cost of equity + D/(D+E) x cost of debt x (1 - tax)",
                      fmt_pct(parts["wacc"])))
    if parts.get("market_correlation") is not None:
        # Private company: the unlevered beta above is a TOTAL beta.
        lines.insert(2, ("Total beta: ML-adjusted peer beta / correlation with the market (private company)",
                         f"{parts['ml_adjusted_unlevered_beta']:.2f} / {parts['market_correlation']:.2f}"))
    section_heading("**Discount rate (WACC)**",
                    help_text="The return that lenders and shareholders together expect, weighted by how "
                              "much each provides. We build it up step by step.")
    st.dataframe(pd.DataFrame(lines, columns=["", "Value"]), hide_index=True, width="stretch",
                 height=table_height(len(lines)))

    # The own WACC: an empty box means "computed from the parts" (the same box as
    # on the assumptions page, see ui/assumptions.single_box).
    column, _ = st.columns([1, 2])
    with column:
        single_box(company, "wacc", "dcf_wacc")
    if parts.get("wacc_from_user"):
        hint("You set the WACC yourself, so the beta and risk premium sliders above no longer change the "
             "DCF. Click Reset to use the computed WACC again.")


# ---------------------------------------------------------------------------
# 4. From enterprise value to equity value
# ---------------------------------------------------------------------------

def show_equity_bridge(result, currency):
    """Present values -> EV -> equity value -> value per share."""
    bridge = result["equity_bridge"]
    last_year = result["forecast"]["forecast_years"]
    terminal_label = f"Terminal value (Gordon growth) in year {last_year}"
    if result["terminal_value_limited"]:
        terminal_label = (f"Terminal value in year {last_year}, limited to "
                          f"{result['terminal_multiple_limit']:.1f}x EBITDA (peers' 75% quartile)")
    share_of_terminal = result["pv_terminal_value"] / result["enterprise_value"]
    lines = [
        (f"Present value of the free cash flows, years 1-{last_year}", fmt_money(result["pv_cash_flows"], currency)),
        (terminal_label, fmt_money(result["terminal_value"], currency)),
        (f"Present value of the terminal value ({fmt_pct(share_of_terminal)} of EV)",
         fmt_money(result["pv_terminal_value"], currency)),
        ("= Enterprise value", fmt_money(bridge["enterprise_value"], currency)),
        ("- Net debt (debt - cash)", fmt_money(bridge["minus_net_debt"], currency)),
        ("- Minority interest", fmt_money(bridge["minus_minority_interest"], currency)),
        ("= Equity value", fmt_money(bridge["equity_value"], currency)),
    ]
    if is_number(bridge["value_per_share"]):
        lines.append(("/ Shares outstanding", f"{bridge['shares_outstanding'] / 1e6:,.1f} m"))
        lines.append(("= Value per share", f"{bridge['value_per_share']:,.2f} (price today {bridge['price']:,.2f})"))
    section_heading("**From enterprise value to equity value**",
                    help_text="The enterprise value belongs to lenders and shareholders together. Taking "
                              "away the net debt and the minority interest leaves the part of the "
                              "shareholders.")
    st.dataframe(pd.DataFrame(lines, columns=["", "Value"]), hide_index=True, width="stretch",
                 height=table_height(len(lines)))


# ---------------------------------------------------------------------------
# 5. Sensitivity table
# ---------------------------------------------------------------------------

def show_sensitivity(result, currency):
    """EV for each WACC (rows) and terminal growth (columns), coloured like a heat map.

    Green = above the base case, red = below it; the stronger the colour, the
    further away. So one look shows how much the value depends on the two
    assumptions, and in which direction.
    """
    sensitivity = result["sensitivity"]
    base_value = result["enterprise_value"]
    scale, unit = money_scale(base_value)
    row_names = []
    for wacc in sensitivity["waccs"]:
        row_names.append(f"WACC {wacc:.1%}")
    column_names = []
    for growth in sensitivity["growths"]:
        column_names.append(f"g {growth:.2%}")

    # The largest distance of any cell from the base case (as a share of the
    # base case). It gets the strongest colour, so the colours always use
    # their full range, whether the table moves by 5% or by 50%.
    largest_difference = 0.0
    for table_row in sensitivity["enterprise_values"]:
        for value in table_row:
            if is_number(value) and base_value != 0:
                largest_difference = max(largest_difference, abs(value - base_value) / abs(base_value))

    # Two tables of the same shape: the text of every cell and its colour.
    texts, colours = [], []
    middle_row, middle_column = len(row_names) // 2, len(column_names) // 2
    for row_number, table_row in enumerate(sensitivity["enterprise_values"]):
        text_row, colour_row = [], []
        for column_number, value in enumerate(table_row):
            if not is_number(value):
                text_row.append("n/a")
                colour_row.append(f"color: {GREY}")
                continue
            text_row.append(f"{value / scale:,.1f}")
            style = cell_colour(value, base_value, largest_difference)
            if row_number == middle_row and column_number == middle_column:
                style = f"font-weight: 700; border: 2px solid {ACCENT}; color: {ACCENT}"     # the base case
            colour_row.append(style)
        texts.append(text_row)
        colours.append(colour_row)
    table = pd.DataFrame(texts, index=row_names, columns=column_names)
    colour_table = pd.DataFrame(colours, index=row_names, columns=column_names)

    section_heading(f"**Sensitivity: enterprise value in {currency} {unit}** (the range of the DCF bar)",
                    help_text="Each row is a discount rate (WACC), each column a terminal growth g. The framed "
                              "cell is our base case, green cells are above it and red cells below it. 'n/a' "
                              "means the WACC is less than 1 pp above the growth, where the terminal value "
                              "formula breaks down. If a row shows the same value several times, our limit on "
                              "the terminal value applies.")
    # st.table shows every cell (no scrolling) and keeps the colours.
    st.table(table.style.apply(colours_for, axis=None, colours=colour_table))


def colours_for(table, colours):
    """Hands the prepared colour table to pandas (which asks for the style of all cells at once)."""
    return colours


def cell_colour(value, base_value, largest_difference):
    """The background of one cell of the sensitivity table: green above the base
    case, red below, stronger the further away from it."""
    if base_value == 0 or largest_difference == 0:
        return ""
    difference = (value - base_value) / abs(base_value)
    strength = abs(difference) / largest_difference * 0.6        # 0 .. 0.6 = how opaque the colour is
    if difference >= 0:
        return f"background-color: rgba(76, 183, 130, {strength:.2f})"
    return f"background-color: rgba(235, 87, 87, {strength:.2f})"


def table_height(row_count):
    """Height in pixels that shows a table with this many rows without a scroll bar."""
    return 35 * (row_count + 1) + 3


# ---------------------------------------------------------------------------
# 6. Cross-checks
# ---------------------------------------------------------------------------

def show_cross_checks(result, growth_bar, currency):
    """The DCF with the low / high ML growth, and the terminal value with an exit multiple."""
    section_heading("**Cross-checks**", help_text="Two quick checks whether the DCF is plausible.")
    columns = st.columns(2)
    growth_range = result["ml_growth_range"]
    columns[0].markdown(
        f"*ML growth uncertainty* (second DCF bar)  \n"
        f"low growth {fmt_pct(growth_range['growth_low']['growth_3y'])}: "
        f"{fmt_money(growth_range['growth_low']['enterprise_value'], currency)}  \n"
        f"base growth {fmt_pct(result['forecast']['growth_forecast']['growth_3y'])}: "
        f"{fmt_money(result['enterprise_value'], currency)}  \n"
        f"high growth {fmt_pct(growth_range['growth_high']['growth_3y'])}: "
        f"{fmt_money(growth_range['growth_high']['enterprise_value'], currency)}"
    )
    check = result["exit_multiple_check"]
    last_year = result["forecast"]["forecast_years"]
    columns[1].markdown(
        f"*Exit multiple instead of Gordon growth*  \n"
        f"if the business were sold after year {last_year} at the industry median of "
        f"{fmt_multiple(check['exit_multiple'])} EBITDA: EV {fmt_money(check['enterprise_value'], currency)}  \n"
        f"our Gordon terminal value equals {fmt_multiple(check['implied_exit_multiple_of_gordon'])} "
        f"the EBITDA of year {last_year}"
    )
