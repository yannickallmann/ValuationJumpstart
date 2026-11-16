# AI notice: Created with the assistance of Claude Code (Anthropic).
# Reviewed and adapted by the project team.
"""
assumptions.py - the valuation assumptions, in a window the user can open at any time.

The DCF and the LBO depend on assumptions: the equity risk premium, the
terminal growth, the EBITDA margin, the debt of the LBO, ... Every input box
starts with the value the valuation uses by default for the chosen company
(valuation/dcf.py and valuation/lbo.py explain why). Only the values the user
CHANGES are handed to the valuation, as the assumptions dict:

    assumptions = assumptions_button(company)      # e.g. {"equity_risk_premium": 0.06}
    bars, error = valuation_bars(company["ticker"], assumptions)

The football field, the DCF tab and the LBO tab all use the same dict, so they
always show the same numbers.

HOW IT WORKS
    assumptions_button(company)   shows the button "Assumptions" on the result
                                  screen and returns the assumptions that are in use
    assumptions_window(company)   the window that opens: all input boxes, and the
                                  buttons "Apply" and "Reset to defaults"
The applied assumptions are kept in st.session_state["assumptions"][ticker]
(st.session_state = what the app remembers between two runs, see app.py). The
boxes of the window only exist while it is open, so what the user applied
must be stored there.
"""

import pandas as pd
import streamlit as st

from ui.data import default_assumptions
from ui.style import section_label

# The DCF inputs in percent: (key of the assumptions dict, label, help text).
DCF_PERCENT_INPUTS = [
    ("equity_risk_premium", "Equity risk premium (%)",
     "Extra return investors demand for shares instead of government bonds."),
    ("start_growth", "Revenue growth in the first years (%)",
     "Default: the 3-year forecast of the ML growth model."),
    ("terminal_growth", "Terminal growth (%)",
     "Growth of the cash flows forever after the last forecast year. Default 2%, at most the risk-free rate."),
    ("ebitda_margin", "EBITDA margin (%)",
     "Constant in the forecast. Default: average of the last 3 fiscal years."),
    ("da_pct_revenue", "D&A (% of revenue)", "Depreciation and amortization, 3-year average."),
    ("capex_pct_revenue", "Capex (% of revenue)",
     "Investments in fixed assets, 3-year average (default at most 1.5 x D&A)."),
    ("nwc_change_pct_revenue", "Increase in working capital (% of revenue)",
     "Money tied up in inventory and receivables each year, 3-year average (default between -2% and +3%)."),
    ("tax_rate", "Tax rate (%)", "Effective tax rate, 3-year average."),
]

# The LBO target returns in percent.
LBO_PERCENT_INPUTS = [
    ("target_irr_low_value", "Target IRR for the low end (%)",
     "A demanding fund: the price at this return is the LOW end of the LBO bar."),
    ("target_irr_high_value", "Target IRR for the high end (%)",
     "A less demanding fund: the price at this return is the HIGH end of the LBO bar."),
]


def company_defaults(company):
    """The default assumptions of a company (None for banks, insurers and companies without revenue).

    A private company brings its defaults along (ui/private_company.py).
    """
    defaults = company.get("default_assumptions")
    if defaults is None:
        defaults = default_assumptions(company["ticker"])
    return defaults


def assumptions_button(company):
    """Show the button that opens the window; return the assumptions in use (a dict)."""
    ticker = company["ticker"]
    applied = st.session_state["assumptions"].get(ticker, {})
    if company_defaults(company) is None:
        return {}                       # banks and insurers: nothing to change

    label = "Assumptions"
    if applied:
        label = f"Assumptions ({len(applied)} changed)"
    if st.button(label, width="stretch", help="Change the assumptions of the DCF and the LBO."):
        assumptions_window(company)
    return applied


# @st.dialog turns the function into a window ("dialog") that opens on top of
# the page when the function is called.
@st.dialog("Valuation assumptions", width="large")
def assumptions_window(company):
    """The window with all input boxes. 'Apply' stores what was changed and closes the window."""
    ticker = company["ticker"]
    defaults = company_defaults(company)
    applied = st.session_state["assumptions"].get(ticker, {})
    st.caption("Each box shows the value in use. The defaults come from the company's own "
               "figures and from our models; only what you change replaces them.")
    changed = {}

    # --- The DCF --------------------------------------------------------------------
    section_label("DCF")
    columns = st.columns(2)
    for position, (name, label, help_text) in enumerate(DCF_PERCENT_INPUTS):
        with columns[position % 2]:
            value = percent_input(ticker, name, label, help_text, defaults[name], applied)
        if value is not None:
            changed[name] = value

    # The way from the first-years growth to the terminal growth.
    col_years, col_growth_years = st.columns(2)
    forecast_years = col_years.slider(
        "Forecast years until the terminal value", min_value=5, max_value=15,
        value=int(applied.get("forecast_years", defaults["forecast_years"])), key=f"{ticker}_forecast_years",
        help="How many years are forecast in detail. After them the cash flows grow at the "
             "terminal growth forever.")
    if forecast_years != defaults["forecast_years"]:
        changed["forecast_years"] = forecast_years
    growth_years = col_growth_years.slider(
        "Years at the first-years growth", min_value=1, max_value=forecast_years,
        value=min(int(applied.get("growth_years", defaults["growth_years"])), forecast_years),
        key=f"{ticker}_growth_years",
        help="In these years revenue grows at the rate above (default 3: the ML model forecasts "
             "3 years). In the remaining forecast years the growth fades in equal steps to the "
             "terminal growth.")
    if growth_years != defaults["growth_years"]:
        changed["growth_years"] = growth_years

    limit_default = float(defaults["terminal_multiple_limit"])
    if not pd.isna(limit_default):
        limit_shown = round(limit_default, 1)
        limit = st.number_input(
            "Highest terminal value (x EBITDA)", min_value=1.0, max_value=200.0,
            value=round(float(applied.get("terminal_multiple_limit", limit_shown)), 1), step=0.5,
            format="%.1f", key=f"{ticker}_terminal_multiple_limit",
            help="The terminal value may not be worth more than this multiple of the EBITDA of the last "
                 "forecast year. Default: the 75% quartile of the peers' EV/EBITDA (what the most "
                 "expensive quarter of the peers trades at today). Set 200 to switch the limit off.")
        if limit != limit_shown:
            changed["terminal_multiple_limit"] = limit

    # --- The LBO --------------------------------------------------------------------
    section_label("LBO")
    col_debt, col_years = st.columns(2)
    leverage = col_debt.number_input(
        "Debt at entry (x EBITDA)", min_value=1.0, max_value=10.0,
        value=float(applied.get("leverage_multiple", defaults["leverage_multiple"])), step=0.5,
        key=f"{ticker}_leverage_multiple")
    if leverage != defaults["leverage_multiple"]:
        changed["leverage_multiple"] = leverage
    years = col_years.number_input(
        "Holding period (years)", min_value=1, max_value=5,
        value=int(applied.get("holding_years", defaults["holding_years"])), step=1,
        key=f"{ticker}_holding_years")
    if years != defaults["holding_years"]:
        changed["holding_years"] = int(years)
    columns = st.columns(2)
    for position, (name, label, help_text) in enumerate(LBO_PERCENT_INPUTS):
        with columns[position % 2]:
            value = percent_input(ticker, name, label, help_text, defaults[name], applied)
        if value is not None:
            changed[name] = value

    # --- Apply or reset ---------------------------------------------------------------
    # st.rerun() runs app.py again: the window closes and the valuation is
    # computed with the stored assumptions.
    st.write("")
    col_apply, col_reset = st.columns(2)
    if col_apply.button("Apply", type="primary", width="stretch"):
        st.session_state["assumptions"][ticker] = changed
        st.rerun()
    if col_reset.button("Reset to defaults", width="stretch"):
        st.session_state["assumptions"][ticker] = {}
        st.rerun()


def percent_input(ticker, name, label, help_text, default, applied):
    """One input box in percent. It starts at the value in use (the applied one,
    else the default). Returns the value as a decimal if it differs from the
    default, else None (then the valuation keeps its exact default)."""
    if pd.isna(default):
        default = 0.0
    default_shown = round(default * 100, 2)
    start = round(applied.get(name, default) * 100, 2)
    value = st.number_input(label, value=start, step=0.1, format="%.2f", key=f"{ticker}_{name}",
                            help=help_text)
    if value == default_shown:
        return None
    return value / 100
