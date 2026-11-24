# AI notice: Created with the assistance of Claude Code (Anthropic, Claude Opus 5.5).
# Reviewed and adapted by the project team.
"""
tab_lbo.py - the "LBO" tab: leveraged buyout valuation.

Shows the details behind the LBO bar of the football field: the highest price
a private-equity fund can pay for a 20-25% IRR, and the whole deal at the
middle price (22.5% IRR) with the debt schedule. Nothing is computed here:
everything comes from valuation/lbo.py (the "details" of the LBO bar).

    sliders               the drivers of the deal (debt, interest, cash sweep, holding
                          period), the target returns and the revenue growth
    1. key figures        the maximum price for each target IRR
    2. the deal           entry, exit, return (at the middle price)
    3. debt schedule      how the free cash flow repays the debt year by year

Every section starts with section_heading(), so the space above each heading
is the same everywhere on the tab (as on the DCF tab).
"""

import pandas as pd
import streamlit as st

from ui.assumptions import assumption_sliders
from ui.formatting import fmt_money, fmt_multiple, fmt_pct, money_scale
from ui.style import hint

# Extra space (in pixels) above every section heading of the tab.
SECTION_GAP = 16

# The sliders of the tab, in two rows of four: how the deal is financed and how long the
# fund holds the company, then the returns the fund wants and the revenue growth
# (the LBO uses the same operating forecast as the DCF).
SLIDER_KEYS = ["leverage_multiple", "lbo_interest_rate", "cash_sweep", "holding_years",
               "target_irr_low_value", "target_irr_high_value", "start_growth", "terminal_growth"]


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
    show_deal(details, currency, company)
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
# 2. The deal at the middle price
# ---------------------------------------------------------------------------

def show_deal(details, currency, company):
    """Entry, exit and return of the fund at the middle price."""
    settings = details["settings"]
    if settings["exit_multiple"] is None:
        exit_text = "at the entry multiple"
    else:
        exit_text = f"at {fmt_multiple(settings['exit_multiple'])} EBITDA"
    money_multiple = details["equity_out"] / details["equity_in"]
    entry = [
        ("Entry price (enterprise value)", fmt_money(details["entry_value"], currency)),
        ("Entry multiple", f"{fmt_multiple(details['entry_multiple'])} EBITDA"),
        (f"Debt ({settings['leverage_multiple']:.1f}x EBITDA)", fmt_money(details["debt_at_entry"], currency)),
        ("Equity of the fund", fmt_money(details["equity_in"], currency)),
        ("Interest rate on the debt", fmt_pct(settings["interest_rate"])),
        ("Cash sweep (share of FCF repaying debt)", fmt_pct(settings["cash_sweep"])),
    ]
    exit_lines = [
        (f"Exit after {settings['holding_years']} years {exit_text}", fmt_money(details["exit_value"], currency)),
        ("- Remaining debt", fmt_money(details["debt_at_exit"], currency)),
        ("+ Cash", fmt_money(details["cash_at_exit"], currency)),
        ("= Equity of the fund at exit", fmt_money(details["equity_out"], currency)),
        ("Money multiple (equity out / equity in)", f"{money_multiple:.2f}x"),
        ("IRR = money multiple ^ (1 / years) - 1", fmt_pct(details["irr"])),
    ]
    section_heading(f"**The deal at the middle price** ({fmt_pct(details['target_irrs']['mid'])} IRR)",
                    help_text="What the fund puts in (left) and what it gets back when it sells (right), if "
                              "it pays the middle price.")
    columns = st.columns(2)
    columns[0].dataframe(pd.DataFrame(entry, columns=["Entry", "Value"]), hide_index=True, width="stretch")
    columns[1].dataframe(pd.DataFrame(exit_lines, columns=["Exit", "Value"]), hide_index=True, width="stretch")


# ---------------------------------------------------------------------------
# 3. Debt schedule
# ---------------------------------------------------------------------------

def show_debt_schedule(details, currency):
    """One column per year: EBITDA, interest, taxes, free cash flow, repayment, debt and cash at year end."""
    scale, unit = money_scale(details["debt_at_entry"])
    items = [
        ("EBITDA", "ebitda"),
        ("- Interest", "interest"),
        ("- Taxes (on profit after interest)", "taxes"),
        ("= Free cash flow (after capex and working capital)", "free_cash_flow"),
        ("Debt repaid", "repayment"),
        ("Debt at year end", "debt_end"),
        ("Cash at year end", "cash_end"),
    ]
    table = {}
    for year in details["schedule"]:
        column = {}
        for label, key in items:
            column[f"{label} ({unit})"] = f"{year[key] / scale:,.1f}"
        table[f"Year {year['year']}"] = column
    section_heading(f"**Debt schedule** (in {currency} {unit})",
                    help_text="Every year the company pays interest and taxes, and the share of the free "
                              "cash flow set by the cash sweep pays back the debt.")
    st.dataframe(pd.DataFrame(table), width="stretch")
