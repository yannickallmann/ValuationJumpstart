"""
tab_lbo.py - the "LBO" tab: leveraged buyout valuation.

Shows the details behind the LBO bar of the football field: the highest price
a private-equity fund can pay for a 20-25% IRR, and the whole deal at the
middle price (22.5% IRR), built like an LBO in an interview. Nothing is
computed here: everything comes from valuation/lbo.py (the "details" of the
LBO bar).

    sliders                 the deal: debt, interest, fees, holding period, target returns
    1. key figures          the maximum price for each target IRR
    2. year by year         growth, margin and debt repayment of every year (vertical sliders),
                            next to them: where the return comes from (value creation bridge)
    3. sources and uses     what the fund pays and how it is financed
    4. exit and returns     exit value, equity, money multiple, IRR
    6. debt schedule        the whole calculation, year by year

Every section starts with section_heading(), so the space above each heading
is the same everywhere on the tab (as on the DCF tab).
"""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ui.assumptions import assumption_sliders
from ui.formatting import fmt_money, fmt_multiple, fmt_pct, money_scale
from ui.style import ACCENT, GREEN, GREY, hint, style_chart
from ui.year_sliders import yearly_sliders

# Extra space (in pixels) above every section heading of the tab.
SECTION_GAP = 16

# The sliders at the top: how the deal is financed and how long the fund holds
# the company, then the returns the fund wants. Growth, margin and the debt
# repayment are set year by year further down.
SLIDER_KEYS = ["leverage_multiple", "lbo_interest_rate", "transaction_fees", "holding_years",
               "target_irr_low_value", "target_irr_high_value"]


def section_heading(text, help_text=None):
    """A bold heading above a section, always with the same space above it.
    help_text: the explanation behind the "?" next to the heading."""
    st.space(SECTION_GAP)
    st.markdown(text, help=help_text)


def render(company, bars, error):
    """Fill the LBO tab. company: the chosen company; bars, error: from ui/data.valuation_bars."""
    st.subheader("Leveraged buyout (LBO)",
                 help="The highest price a private equity fund could pay, mostly with borrowed money, and "
                      "still reach its target return.")
    if error:
        st.error(f"Sorry, we can't value this company: {error}")
        return
    assumption_sliders(company, SLIDER_KEYS, "lbo")
    lbo_bar = bars[5]
    if lbo_bar["low"] is None:
        st.warning(lbo_bar["warning"])
        return
    if lbo_bar["warning"]:
        st.info(lbo_bar["warning"])

    details = lbo_bar["details"]
    currency = company["financial_currency"]
    show_key_figures(details, currency)
    show_yearly_sliders(details, company)
    show_sources_uses_and_exit(details, currency)
    show_debt_schedule(details, currency)
    st.space(SECTION_GAP)
    hint(lbo_bar["explanation"])


# ---------------------------------------------------------------------------
# 1. Key figures
# ---------------------------------------------------------------------------

def show_key_figures(details, currency):
    """The maximum entry price (EV) for each target IRR, with its EV/EBITDA multiple."""
    st.space(SECTION_GAP)
    columns = st.columns(3)
    for column, label in zip(columns, ["low", "mid", "high"]):
        column.metric(
            f"Max. price for {fmt_pct(details['target_irrs'][label])} IRR",
            fmt_money(details["entry_values"][label], currency),
            f"{fmt_multiple(details['entry_multiples'][label])} EBITDA",
            delta_color="off",
        )


# ---------------------------------------------------------------------------
# 2. Growth, margin and debt repayment year by year
# ---------------------------------------------------------------------------

def show_yearly_sliders(details, company):
    """Three blocks of vertical sliders (ui/year_sliders.py), one slider per year of
    the holding period. Growth and margin are the same values as on the DCF tab."""
    forecast = details["forecast"]
    settings = details["settings"]
    years = settings["holding_years"]
    model_growth = forecast["model_growth_path"][:years]
    model_margins = [forecast["drivers"]["ebitda_margin"]] * years
    section_heading("**Year by year**",
                    help_text="Drag the sliders to change single years of the holding period. Growth and "
                              "margin are the same values as on the DCF tab.")
    left, right = st.columns(2, gap="large")
    with left:
        yearly_sliders(company, "growth_path", model_growth, "lbo", year_zero=forecast["last_growth"])
    with right:
        yearly_sliders(company, "margin_path", model_margins, "lbo", year_zero=forecast["last_margin"])

    # The debt repayment: the sliders set the cash sweep, the chart shows the result,
    # debt / EBITDA at the end of every year (year 0 = at entry).
    leverage = [details["debt_at_entry"] / details["entry_ebitda"]]
    for year in details["schedule"]:
        leverage.append(year["debt_to_ebitda"])
    left, right = st.columns(2, gap="large")
    with left:
        yearly_sliders(company, "sweep_path", default_sweep(details), "lbo",
                       result_line=("Debt / EBITDA", leverage))
    with right:
        show_bridge_chart(details)


def default_sweep(details):
    """The cash sweep of every year without the user's yearly sliders: the one value of
    the assumption "Cash used to repay debt" (100% unless changed on the assumptions page)."""
    settings = details["settings"]
    return [details["default_cash_sweep"]] * settings["holding_years"]


# ---------------------------------------------------------------------------
# 3. + 4. Sources and uses, exit and returns
# ---------------------------------------------------------------------------

def show_sources_uses_and_exit(details, currency):
    """Left: sources and uses at entry. Right: exit and the fund's return (at the middle price)."""
    settings = details["settings"]
    if settings["exit_multiple"] is None:
        exit_text = "entry multiple"
    else:
        exit_text = fmt_multiple(settings["exit_multiple"])
    uses = [
        ("Uses", "", ""),
        ("Purchase price (EV)", fmt_money(details["entry_value"], currency),
         f"{fmt_multiple(details['entry_multiple'])} EBITDA"),
        (f"Transaction fees ({fmt_pct(settings['transaction_fees'])})", fmt_money(details["fees"], currency), ""),
        ("= Total uses", fmt_money(details["entry_value"] + details["fees"], currency), ""),
        ("Sources", "", ""),
        ("Debt", fmt_money(details["debt_at_entry"], currency),
         f"{fmt_multiple(settings['leverage_multiple'])} EBITDA"),
        ("Equity of the fund", fmt_money(details["equity_in"], currency),
         f"{fmt_pct(details['equity_in'] / (details['entry_value'] + details['fees']))} of the total"),
        ("= Total sources", fmt_money(details["debt_at_entry"] + details["equity_in"], currency), ""),
    ]
    exit_lines = [
        (f"EBITDA in year {settings['holding_years']}", fmt_money(details["exit_ebitda"], currency), ""),
        (f"x Exit multiple ({exit_text})", fmt_multiple(details["exit_multiple"]), ""),
        ("= Exit value (EV)", fmt_money(details["exit_value"], currency), ""),
        ("- Debt at exit", fmt_money(details["debt_at_exit"], currency), ""),
        ("+ Cash at exit", fmt_money(details["cash_at_exit"], currency), ""),
        ("= Equity of the fund at exit", fmt_money(details["equity_out"], currency), ""),
        ("Money multiple (equity out / in)", f"{details['money_multiple']:.2f}x", ""),
        (f"IRR = multiple ^ (1 / {settings['holding_years']}) - 1", fmt_pct(details["irr"]), ""),
    ]
    section_heading(f"**The deal at the middle price** ({fmt_pct(details['target_irrs']['mid'])} IRR)",
                    help_text="Left: what the fund pays and how it is financed. Right: what the fund gets "
                              "back when it sells. The company is bought cash-free and debt-free: its old "
                              "debt is repaid out of the price.")
    columns = st.columns(2)
    columns[0].dataframe(pd.DataFrame(uses, columns=["Sources and uses", "Value", ""]), hide_index=True,
                         width="stretch")
    columns[1].dataframe(pd.DataFrame(exit_lines, columns=["Exit and return", "Value", ""]), hide_index=True,
                         width="stretch")
    st.caption(f"Interest rate on the debt: {fmt_pct(settings['interest_rate'])}, on the debt at the start "
               f"of each year.")


# ---------------------------------------------------------------------------
# 5. Where the return comes from (drawn next to the debt sliders)
# ---------------------------------------------------------------------------

def show_bridge_chart(details):
    """Waterfall chart: equity at entry, plus EBITDA growth, multiple change and debt
    paydown, minus the fees, gives the equity at exit."""
    bridge = details["bridge"]
    scale, unit = money_scale(details["equity_out"])
    labels = ["Equity in", "EBITDA growth", "Multiple change", "Debt paydown", "Fees", "Equity out"]
    values = [details["equity_in"] / scale, bridge["ebitda_growth"] / scale, bridge["multiple_change"] / scale,
              bridge["debt_paydown"] / scale, bridge["fees"] / scale, details["equity_out"] / scale]
    measures = ["absolute", "relative", "relative", "relative", "relative", "total"]
    texts = []
    for value in values:
        texts.append(f"{value:,.1f}")
    st.markdown("**Where the return comes from**",
                help="The fund's equity grows because the EBITDA grows (at the entry multiple), because "
                     "the exit multiple differs from the entry multiple, and because debt is repaid. "
                     "The fees are lost at the start. The parts add up exactly.")
    figure = go.Figure(go.Waterfall(
        x=labels, y=values, measure=measures, text=texts, textposition="outside",
        increasing={"marker": {"color": GREEN}}, decreasing={"marker": {"color": GREY}},
        totals={"marker": {"color": ACCENT}}, connector={"line": {"color": GREY, "width": 1}},
    ))
    style_chart(figure)
    figure.update_layout(height=420, margin={"l": 0, "r": 0, "t": 24, "b": 0}, showlegend=False,
                         yaxis={"title": unit})
    st.plotly_chart(figure, width="stretch", config={"displayModeBar": False})


# ---------------------------------------------------------------------------
# 6. Debt schedule
# ---------------------------------------------------------------------------

def show_debt_schedule(details, currency):
    """One column per year: from revenue to free cash flow, the debt repaid, and the leverage."""
    scale, unit = money_scale(details["debt_at_entry"])
    money_items = [
        ("Revenue", "revenue"),
        ("EBITDA", "ebitda"),
        ("EBIT", "ebit"),
        ("- Interest", "interest"),
        ("= Profit before tax", "profit_before_tax"),
        ("- Taxes", "taxes"),
        ("- Capex", "capex"),
        ("- Increase in working capital", "nwc_increase"),
        ("= Free cash flow (EBITDA - interest - taxes - capex - working capital)", "free_cash_flow"),
        ("Debt at the start of the year", "debt_start"),
        ("- Debt repaid", "repayment"),
        ("+ Borrowed (credit line)", "borrowed"),
        ("= Debt at year end", "debt_end"),
        ("Cash at year end", "cash_end"),
    ]
    table = {}
    entry_column = {}
    for label, key in money_items:
        entry_column[f"{label} ({unit})"] = ""
    entry_column[f"= Debt at year end ({unit})"] = f"{details['debt_at_entry'] / scale:,.1f}"
    entry_column[f"Cash at year end ({unit})"] = "0.0"
    entry_column["EBITDA margin"] = ""
    entry_column["Cash sweep (share of free cash flow)"] = ""
    entry_column["Debt / EBITDA"] = fmt_multiple(details["debt_at_entry"] / details["entry_ebitda"])
    entry_column["Net debt / EBITDA"] = fmt_multiple(details["debt_at_entry"] / details["entry_ebitda"])
    entry_column["Interest cover (EBITDA / interest)"] = ""
    table["Entry"] = entry_column
    for year in details["schedule"]:
        column = {}
        for label, key in money_items:
            column[f"{label} ({unit})"] = f"{year[key] / scale:,.1f}"
        column["EBITDA margin"] = fmt_pct(year["ebitda_margin"])
        column["Cash sweep (share of free cash flow)"] = fmt_pct(year["cash_sweep"])
        column["Debt / EBITDA"] = fmt_multiple(year["debt_to_ebitda"])
        column["Net debt / EBITDA"] = fmt_multiple(year["net_debt_to_ebitda"])
        column["Interest cover (EBITDA / interest)"] = fmt_multiple(year["interest_cover"])
        table[f"Year {year['year']}"] = column
    section_heading(f"**Debt schedule** (in {currency} {unit})",
                    help_text="Every year the company pays interest on the debt at the start of the year and "
                              "taxes on the profit after interest. The cash sweep decides how much of the "
                              "free cash flow repays debt; the rest stays in the company as cash.")
    st.dataframe(pd.DataFrame(table), width="stretch", height=35 * (len(money_items) + 6) + 3)
