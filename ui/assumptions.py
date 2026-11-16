# AI notice: Created with the assistance of Claude Code (Anthropic).
# Reviewed and adapted by the project team.
"""
assumptions.py - the valuation assumptions: where they come from and how the user changes them.

THE IDEA
Every assumption has a BASELINE: the value the app would use by itself. The
baseline comes from somewhere, and the app says from where:
    - from our machine-learning models (revenue growth, beta),
    - from the company's own figures (margins, capex, tax rate),
    - from its peers (the limit on the terminal value),
    - or it is a market standard (equity risk premium, LBO debt).
The user may replace any baseline by an own value (an OVERRIDE). Deleting the
own value brings the baseline back. Only the overrides are handed to the
valuation, as the assumptions dict:

    {"equity_risk_premium": 0.06, "start_growth": 0.04}

The overrides are kept in st.session_state["assumptions"][ticker] (what the
app remembers between two runs, see app.py), so every screen sees the same.

TWO PLACES TO CHANGE THEM
    assumptions_page(company)            step 2 of the flow: all assumptions on one
                                         page. An EMPTY box means "use the baseline"
                                         (shown in grey inside the box).
    assumption_sliders(company, keys)    on a result tab: sliders for the few
                                         assumptions that matter most for that
                                         method, so the user sees at once how the
                                         value reacts.
Both write to the same place, so they always agree.
"""

import pandas as pd
import streamlit as st

from ui.data import default_assumptions
from ui.style import group_title, hint, source_tag

# ---------------------------------------------------------------------------
# The assumptions
# ---------------------------------------------------------------------------
# One entry per assumption:
#   key       name in the assumptions dict of the valuation (valuation/dcf.py, lbo.py)
#   label     what the user sees
#   unit      "pct" (shown in percent, stored as a decimal), "x" (a multiple),
#             "beta" (a plain number) or "years" (whole years)
#   source    where the baseline comes from; from_ml = True marks our ML models
#   low, high the range of the slider (in the unit the user sees)
#   step      the step of the slider and of the +/- buttons
#   help      explanation shown at the (?) of the box
ASSUMPTIONS = [
    # --- Growth ---
    {"key": "start_growth", "group": "Revenue growth", "label": "Revenue growth, first years",
     "unit": "pct", "source": "ML growth model", "from_ml": True, "low": -10.0, "high": 30.0, "step": 0.1,
     "help": "Yearly revenue growth at the start of the forecast. Baseline: the 3-year forecast of our "
             "machine-learning growth model."},
    {"key": "growth_years", "group": "Revenue growth", "label": "Years at this growth",
     "unit": "years", "source": "The ML forecast covers 3 years", "from_ml": False, "low": 1, "high": 15, "step": 1,
     "help": "After these years the growth fades in equal steps to the terminal growth."},
    {"key": "forecast_years", "group": "Revenue growth", "label": "Forecast years",
     "unit": "years", "source": "Standard: 5 years", "from_ml": False, "low": 5, "high": 15, "step": 1,
     "help": "How many years are forecast in detail. After them the cash flows grow at the terminal growth forever."},
    {"key": "terminal_growth", "group": "Revenue growth", "label": "Terminal growth",
     "unit": "pct", "source": "2%, at most the risk-free rate", "from_ml": False, "low": 0.0, "high": 4.0, "step": 0.1,
     "help": "Growth of the cash flows forever after the last forecast year."},
    # --- Profitability and investment ---
    {"key": "ebitda_margin", "group": "Profitability and investment", "label": "EBITDA margin",
     "unit": "pct", "source": "Company: average of the last 3 years", "from_ml": False, "low": 0.0, "high": 70.0,
     "step": 0.1, "help": "EBITDA / revenue, constant in the forecast."},
    {"key": "da_pct_revenue", "group": "Profitability and investment", "label": "D&A, % of revenue",
     "unit": "pct", "source": "Company: 3-year average", "from_ml": False, "low": 0.0, "high": 30.0, "step": 0.1,
     "help": "Depreciation and amortization."},
    {"key": "capex_pct_revenue", "group": "Profitability and investment", "label": "Capex, % of revenue",
     "unit": "pct", "source": "Company: 3-year average, at most 1.5 x D&A", "from_ml": False, "low": 0.0, "high": 30.0,
     "step": 0.1, "help": "Investments in fixed assets."},
    {"key": "nwc_change_pct_revenue", "group": "Profitability and investment",
     "label": "Increase in working capital, % of revenue",
     "unit": "pct", "source": "Company: 3-year average, between -2% and +3%", "from_ml": False, "low": -5.0,
     "high": 10.0, "step": 0.1, "help": "Money tied up in inventory and receivables each year."},
    {"key": "tax_rate", "group": "Profitability and investment", "label": "Tax rate",
     "unit": "pct", "source": "Company: 3-year average", "from_ml": False, "low": 0.0, "high": 40.0, "step": 0.1,
     "help": "Effective tax rate on the operating profit."},
    # --- Discount rate and terminal value ---
    {"key": "unlevered_beta", "group": "Discount rate and terminal value", "label": "Unlevered beta",
     "unit": "beta", "source": "ML-adjusted peer beta", "from_ml": True, "low": 0.2, "high": 2.5, "step": 0.01,
     "help": "How strongly the business moves with the stock market, without the effect of debt. Baseline: the "
             "median beta of the peers, adjusted by our machine-learning model (for a private company: the "
             "total beta, see the DCF tab)."},
    {"key": "equity_risk_premium", "group": "Discount rate and terminal value", "label": "Equity risk premium",
     "unit": "pct", "source": "Market standard", "from_ml": False, "low": 3.0, "high": 9.0, "step": 0.1,
     "help": "Extra return investors demand for shares instead of government bonds."},
    {"key": "terminal_multiple_limit", "group": "Discount rate and terminal value",
     "label": "Highest terminal value, x EBITDA",
     "unit": "x", "source": "Peers: 75% quartile of EV/EBITDA", "from_ml": False, "low": 4.0, "high": 40.0, "step": 0.1,
     "help": "The terminal value may not be worth more than this multiple of the EBITDA of the last forecast year."},
    # --- LBO ---
    {"key": "leverage_multiple", "group": "LBO", "label": "Debt at entry, x EBITDA",
     "unit": "x", "source": "Typical buyout", "from_ml": False, "low": 1.0, "high": 8.0, "step": 0.5,
     "help": "How much debt the private-equity fund uses to pay for the company."},
    {"key": "target_irr_low_value", "group": "LBO", "label": "Target return, demanding fund",
     "unit": "pct", "source": "Typical private-equity target", "from_ml": False, "low": 10.0, "high": 40.0, "step": 0.5,
     "help": "The price at this yearly return (IRR) is the LOW end of the LBO bar."},
    {"key": "target_irr_high_value", "group": "LBO", "label": "Target return, less demanding fund",
     "unit": "pct", "source": "Typical private-equity target", "from_ml": False, "low": 10.0, "high": 40.0, "step": 0.5,
     "help": "The price at this yearly return (IRR) is the HIGH end of the LBO bar."},
    {"key": "holding_years", "group": "LBO", "label": "Holding period, years",
     "unit": "years", "source": "Typical: 5 years", "from_ml": False, "low": 3, "high": 5, "step": 1,
     "help": "After how many years the fund sells the company again (at most 5)."},
]
GROUPS = ["Revenue growth", "Profitability and investment", "Discount rate and terminal value", "LBO"]


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def company_baselines(company):
    """The baseline of every assumption for this company (a dict), or None for
    banks, insurers and companies without revenue.

    A private company brings its baselines along (ui/private_company.py).
    """
    baselines = company.get("default_assumptions")
    if baselines is None:
        baselines = default_assumptions(company["ticker"])
    return baselines


def overrides_of(company):
    """The values the user set for this company: {key: value}. Changing this dict changes what is stored."""
    store = st.session_state["assumptions"]
    if company["ticker"] not in store:
        store[company["ticker"]] = {}
    return store[company["ticker"]]


def to_shown(value, assumption):
    """A value of the valuation in the unit the user sees (percent instead of a decimal), rounded to the step."""
    if assumption["unit"] == "years":
        return int(value)
    if assumption["unit"] == "pct":
        value = value * 100
    decimals = 2 if assumption["step"] < 0.1 else 1
    return round(float(value), decimals)


def from_shown(value, assumption):
    """The opposite: what the user typed, as the valuation needs it."""
    if assumption["unit"] == "years":
        return int(value)
    if assumption["unit"] == "pct":
        return value / 100
    return float(value)


def as_text(shown_value, assumption):
    """A shown value with its unit, e.g. '7.5%', '15.3x', '5 years'."""
    if assumption["unit"] == "pct":
        return f"{shown_value:.1f}%"
    if assumption["unit"] == "x":
        return f"{shown_value:.1f}x"
    if assumption["unit"] == "years":
        return f"{shown_value} years"
    return f"{shown_value:.2f}"


def has_baseline(baselines, assumption):
    """False if the app has no baseline for this assumption (e.g. no beta, no peers)."""
    return assumption["key"] in baselines and not pd.isna(baselines[assumption["key"]])


# ---------------------------------------------------------------------------
# Step 2 of the flow: all assumptions on one page
# ---------------------------------------------------------------------------

def reset_all(company):
    """Button 'Reset all': forget every own value of this company (and empty the boxes)."""
    overrides_of(company).clear()
    for assumption in ASSUMPTIONS:
        box_key = f"box_{company['ticker']}_{assumption['key']}"
        if box_key in st.session_state:
            del st.session_state[box_key]


def assumptions_page(company):
    """All assumptions, grouped. An empty box uses the baseline that is shown in grey inside it."""
    baselines = company_baselines(company)
    if baselines is None:
        hint("This is a bank or insurer, or the company has no revenue in the database: "
             "there are no assumptions to set.")
        return
    overrides = overrides_of(company)

    hint("Every box shows its <b>baseline</b> in grey: the value the app uses by itself, and below the box "
         "where it comes from. Type your own value to replace it. Delete your value and the baseline is used again.")

    for group in GROUPS:
        group_title(group)
        columns = st.columns(3)
        position = 0
        for assumption in ASSUMPTIONS:
            if assumption["group"] != group:
                continue
            key = assumption["key"]
            with columns[position % 3]:
                position += 1
                # What the box shows at first: the user's own value, else nothing (= baseline).
                start = None
                if key in overrides:
                    start = to_shown(overrides[key], assumption)
                if has_baseline(baselines, assumption):
                    baseline_text = as_text(to_shown(baselines[key], assumption), assumption)
                    placeholder = f"{baseline_text}  (baseline)"
                else:
                    placeholder = "no baseline, type a value"
                value = st.number_input(
                    assumption["label"], value=start, step=assumption["step"], placeholder=placeholder,
                    key=f"box_{company['ticker']}_{key}", help=assumption["help"])
                source_tag(assumption["source"], assumption["from_ml"])
            # Store what is in the box: a number is an own value, an empty box means baseline.
            if value is None:
                overrides.pop(key, None)
            else:
                overrides[key] = from_shown(value, assumption)

    st.write("")
    col_text, col_reset = st.columns([4, 1])
    with col_text:
        if overrides:
            hint(f"{len(overrides)} own value(s). Everything else uses its baseline.")
        else:
            hint("No own values: the valuation uses all baselines.")
    col_reset.button("Reset all to baseline", on_click=reset_all, args=(company,), width="stretch")


# ---------------------------------------------------------------------------
# On the result tabs: sliders for the assumptions that matter most
# ---------------------------------------------------------------------------

def slider_changed(company, assumption, baseline_shown):
    """Called when a slider was moved: store the new value (or forget it if it is the baseline again)."""
    value = st.session_state[f"slider_{company['ticker']}_{assumption['key']}"]
    overrides = overrides_of(company)
    if abs(value - baseline_shown) < 1e-9:
        overrides.pop(assumption["key"], None)
    else:
        overrides[assumption["key"]] = from_shown(value, assumption)


def reset_sliders(company, keys):
    """Button 'Back to baseline': forget the own values of these assumptions (and move the sliders back)."""
    overrides = overrides_of(company)
    for key in keys:
        overrides.pop(key, None)
        slider_key = f"slider_{company['ticker']}_{key}"
        if slider_key in st.session_state:
            del st.session_state[slider_key]


def assumption_sliders(company, keys):
    """One slider per assumption in keys. Moving a slider changes the valuation at once.

    Below each slider: where its baseline comes from, and the baseline value
    if the user has moved away from it.
    """
    baselines = company_baselines(company)
    if baselines is None:
        return
    overrides = overrides_of(company)
    chosen = []
    for assumption in ASSUMPTIONS:
        if assumption["key"] in keys and has_baseline(baselines, assumption):
            chosen.append(assumption)
    if not chosen:
        return

    columns = st.columns(len(chosen))
    for column, assumption in zip(columns, chosen):
        key = assumption["key"]
        baseline_shown = to_shown(baselines[key], assumption)
        current = baseline_shown
        if key in overrides:
            current = to_shown(overrides[key], assumption)
        # The range must contain the baseline and the current value.
        low = min(assumption["low"], baseline_shown, current)
        high = max(assumption["high"], baseline_shown, current)
        if key == "growth_years":
            # Not more years at the first growth than there are forecast years.
            high = int(overrides.get("forecast_years", baselines["forecast_years"]))
            current = min(current, high)
        with column:
            st.slider(assumption["label"], min_value=low, max_value=high, value=current, step=assumption["step"],
                      key=f"slider_{company['ticker']}_{key}", help=assumption["help"],
                      on_change=slider_changed, args=(company, assumption, baseline_shown))
            if key in overrides:
                source_tag(f"your value · baseline {as_text(baseline_shown, assumption)}")
            else:
                source_tag(assumption["source"], assumption["from_ml"])

    changed_here = [key for key in keys if key in overrides]
    if changed_here:
        st.button("Back to baseline", key=f"reset_{company['ticker']}_{keys[0]}", on_click=reset_sliders,
                  args=(company, keys))


# ---------------------------------------------------------------------------
# For the football field tab: what did the user change?
# ---------------------------------------------------------------------------

def changed_assumptions(company):
    """Lines of text for every own value: 'Equity risk premium: 6.5% (baseline 5.5%, Market standard)'."""
    baselines = company_baselines(company)
    if baselines is None:
        return []
    overrides = overrides_of(company)
    lines = []
    for assumption in ASSUMPTIONS:
        key = assumption["key"]
        if key not in overrides:
            continue
        text = f"{assumption['label']}: {as_text(to_shown(overrides[key], assumption), assumption)}"
        if has_baseline(baselines, assumption):
            text += (f" (baseline {as_text(to_shown(baselines[key], assumption), assumption)}, "
                     f"{assumption['source']})")
        lines.append(text)
    return lines
