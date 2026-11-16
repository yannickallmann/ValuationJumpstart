# AI notice: Created with the assistance of Claude Code (Anthropic, Claude Opus 5.5).
# Reviewed and adapted by the project team.
"""
assumptions.py - the valuation assumptions in the sidebar (all editable).

The DCF and the LBO depend on assumptions: the equity risk premium, the
terminal growth, the EBITDA margin, the debt of the LBO, ... Every input box
starts with the value the valuation uses by default for the chosen company
(valuation/dcf.py and valuation/lbo.py explain why). Only the values the user
CHANGES are handed to the valuation, as the assumptions dict:

    assumptions = edit_assumptions(company)      # e.g. {"equity_risk_premium": 0.06}
    bars, error = valuation_bars(company["ticker"], assumptions)

The football field, the DCF tab and the LBO tab all use the same dict, so they
always show the same numbers.
"""

import pandas as pd
import streamlit as st

from ui.data import default_assumptions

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


def edit_assumptions(company):
    """Show the assumption boxes; return a dict with the values the user changed."""
    ticker = company["ticker"]
    # A private company brings its defaults along (ui/private_company.py).
    defaults = company.get("default_assumptions")
    if defaults is None:
        defaults = default_assumptions(ticker)
    if defaults is None:
        return {}               # banks and insurers: nothing to edit

    assumptions = {}
    with st.expander("Valuation assumptions (DCF, LBO)"):
        st.caption("Each box starts with the default for this company. Only the values "
                   "you change are used.")

        st.markdown("**DCF**")
        for name, label, help_text in DCF_PERCENT_INPUTS:
            changed = percent_input(ticker, name, label, help_text, defaults[name])
            if changed is not None:
                assumptions[name] = changed

        # The way from the first-years growth to the terminal growth.
        forecast_years = st.slider(
            "Forecast years until the terminal value", min_value=5, max_value=15,
            value=int(defaults["forecast_years"]), key=f"{ticker}_forecast_years",
            help="How many years are forecast in detail. After them the cash flows grow at the "
                 "terminal growth forever.")
        if forecast_years != defaults["forecast_years"]:
            assumptions["forecast_years"] = forecast_years
        growth_years = st.slider(
            "Years at the first-years growth", min_value=1, max_value=forecast_years,
            value=min(int(defaults["growth_years"]), forecast_years), key=f"{ticker}_growth_years",
            help="In these years revenue grows at the rate above (default 3: the ML model forecasts "
                 "3 years). In the remaining forecast years the growth fades in equal steps to the "
                 "terminal growth.")
        if growth_years != defaults["growth_years"]:
            assumptions["growth_years"] = growth_years

        limit_default = float(defaults["terminal_multiple_limit"])
        if not pd.isna(limit_default):
            limit_shown = round(limit_default, 1)
            limit = st.number_input(
                "Highest terminal value (x EBITDA)", min_value=1.0, max_value=200.0, value=limit_shown, step=0.5,
                format="%.1f", key=f"{ticker}_terminal_multiple_limit",
                help="The terminal value may not be worth more than this multiple of the EBITDA of the last "
                     "forecast year. Default: the 75% quartile of the peers' EV/EBITDA (what the most "
                     "expensive quarter of the peers trades at today). Set 200 to switch the limit off.")
            if limit != limit_shown:
                assumptions["terminal_multiple_limit"] = limit

        st.markdown("**LBO**")
        # The key contains the ticker, so the boxes start again from the
        # defaults when another company is chosen.
        leverage = st.number_input("Debt at entry (x EBITDA)", min_value=1.0, max_value=10.0,
                                   value=float(defaults["leverage_multiple"]), step=0.5,
                                   key=f"{ticker}_leverage_multiple")
        if leverage != defaults["leverage_multiple"]:
            assumptions["leverage_multiple"] = leverage
        for name, label, help_text in LBO_PERCENT_INPUTS:
            changed = percent_input(ticker, name, label, help_text, defaults[name])
            if changed is not None:
                assumptions[name] = changed
        years = st.number_input("Holding period (years)", min_value=1, max_value=5,
                                value=int(defaults["holding_years"]), step=1, key=f"{ticker}_holding_years")
        if years != defaults["holding_years"]:
            assumptions["holding_years"] = int(years)
    return assumptions


def percent_input(ticker, name, label, help_text, default):
    """One input box in percent. Returns the new value as a decimal if the user
    changed it, else None (then the valuation keeps its exact default)."""
    if pd.isna(default):
        default = 0.0
    shown = round(default * 100, 2)
    value = st.number_input(label, value=shown, step=0.1, format="%.2f", key=f"{ticker}_{name}",
                            help=help_text)
    if value == shown:
        return None
    return value / 100
