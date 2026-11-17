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
The user may replace any baseline by an own value (an OVERRIDE). A Reset
button, or emptying the box, brings the baseline back. Only the overrides are
handed to the valuation, as the assumptions dict:

    {"equity_risk_premium": 0.06, "start_growth": 0.04}

The overrides are kept in st.session_state["assumptions"][ticker] (what the
app remembers between two runs, see app.py), so every screen sees the same.

TWO PLACES TO CHANGE THEM
    assumptions_page(company)            step 2 of the flow: all assumptions on one
                                         page, each in a box with - and + buttons.
    assumption_sliders(company, keys)    on a result tab: sliders for the few
                                         assumptions that matter most for that
                                         method, so the user sees at once how the
                                         value reacts.
Both write to the same place, so they always agree.

HOW THE BOXES AND SLIDERS STAY CORRECT
Every change (typing, -, +, Reset, moving a slider) calls a small function
first (a "callback", on_change / on_click) that stores the new own value.
Then, when the page is drawn, every box and slider is set from the stored
values. So the stored values are the only truth, and what the user sees can
never disagree with what is computed.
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
     "label": "NWC increase, % of revenue",
     "unit": "pct", "source": "Company: 3-year average, between -2% and +3%", "from_ml": False, "low": -5.0,
     "high": 10.0, "step": 0.1, "help": "Increase in net working capital (NWC): money tied up in inventory and receivables "
                                          "each year."},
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
    {"key": "risk_free_rate", "group": "Discount rate and terminal value", "label": "Risk-free rate",
     "unit": "pct", "source": "Market: 10-year government bond", "from_ml": False, "low": 0.0, "high": 8.0,
     "step": 0.1, "help": "Yield of the 10-year government bond in the company's currency (from FRED). "
                          "It is the starting point of the cost of equity and of debt."},
    {"key": "debt_to_equity", "group": "Discount rate and terminal value", "label": "Debt / equity",
     "unit": "pct", "source": "Company: today's market values", "from_ml": False, "low": 0.0, "high": 200.0,
     "step": 5.0, "help": "The capital structure used to weight the WACC and to relever the beta. Bankers often "
                          "use a target structure here instead of today's."},
    {"key": "cost_of_debt", "group": "Discount rate and terminal value", "label": "Cost of debt (before tax)",
     "unit": "pct", "source": "Company: interest paid / debt", "from_ml": False, "low": 0.0, "high": 15.0,
     "step": 0.1, "help": "What the company pays on its debt. If there is no interest data, we use the "
                          "risk-free rate plus 1.5%."},
    {"key": "terminal_multiple_limit", "group": "Discount rate and terminal value",
     "label": "Terminal value cap, x EBITDA",
     "unit": "x", "source": "Peers: 75% quartile of EV/EBITDA", "from_ml": False, "low": 4.0, "high": 40.0, "step": 0.1,
     "help": "The terminal value may not be worth more than this multiple of the EBITDA of the last forecast year."},
    # --- LBO ---
    {"key": "leverage_multiple", "group": "LBO", "label": "Debt at entry, x EBITDA",
     "unit": "x", "source": "Typical buyout", "from_ml": False, "low": 1.0, "high": 8.0, "step": 0.5,
     "help": "How much debt the private-equity fund uses to pay for the company."},
    {"key": "target_irr_low_value", "group": "LBO", "label": "Target IRR, demanding fund",
     "unit": "pct", "source": "Typical private-equity target", "from_ml": False, "low": 10.0, "high": 40.0, "step": 0.5,
     "help": "The price at this yearly return (IRR) is the LOW end of the LBO bar."},
    {"key": "target_irr_high_value", "group": "LBO", "label": "Target IRR, relaxed fund",
     "unit": "pct", "source": "Typical private-equity target", "from_ml": False, "low": 10.0, "high": 40.0, "step": 0.5,
     "help": "The price at this yearly return (IRR) is the HIGH end of the LBO bar."},
    {"key": "holding_years", "group": "LBO", "label": "Holding period, years",
     "unit": "years", "source": "Typical: 5 years", "from_ml": False, "low": 3, "high": 5, "step": 1,
     "help": "After how many years the fund sells the company again (at most 5)."},
    {"key": "lbo_interest_rate", "group": "LBO", "label": "Interest rate on the debt",
     "unit": "pct", "source": "Risk-free rate + 4%", "from_ml": False, "low": 2.0, "high": 15.0, "step": 0.5,
     "help": "Buyout debt is risky, so lenders ask for about 4% above the risk-free rate."},
    {"key": "cash_sweep", "group": "LBO", "label": "Cash used to repay debt",
     "unit": "pct", "source": "Typical: all free cash flow", "from_ml": False, "low": 0.0, "high": 100.0, "step": 5.0,
     "help": "Share of the free cash flow that repays the debt each year. The rest stays in the company."},
    {"key": "lbo_exit_multiple", "group": "LBO", "label": "Exit multiple, x EBITDA",
     "unit": "x", "source": "Empty: sold at the multiple the fund paid", "from_ml": False, "low": 2.0, "high": 30.0,
     "step": 0.5, "start": 10.0,
     "help": "At which EV/EBITDA the fund sells. Leave it empty for the cautious standard: "
             "the same multiple as at the entry."},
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

def text_to_number(text):
    """What the user typed, as a number: '6.5', '6.5%', '6,5 %', '12x' or '5 years' all work.
    Returns None for an empty box and raises ValueError if it is not a number."""
    cleaned = text.strip().lower()
    for unit in ["%", "years", "year", "x"]:
        cleaned = cleaned.replace(unit, "")
    cleaned = cleaned.replace(",", ".").strip()
    if cleaned == "":
        return None
    return float(cleaned)


def set_own_value(company, assumption, shown_value):
    """Store a value the user chose (in the unit the user sees). The baseline itself is not stored."""
    baselines = company_baselines(company)
    overrides = overrides_of(company)
    if assumption["unit"] == "years":
        shown_value = max(int(round(shown_value)), 1)
    same_as_baseline = (has_baseline(baselines, assumption)
                        and abs(shown_value - to_shown(baselines[assumption["key"]], assumption)) < 1e-9)
    if same_as_baseline:
        overrides.pop(assumption["key"], None)
    else:
        overrides[assumption["key"]] = from_shown(shown_value, assumption)


def current_shown(company, assumption):
    """The value the valuation uses now, in the unit the user sees (None if there is none)."""
    key = assumption["key"]
    overrides = overrides_of(company)
    baselines = company_baselines(company)
    if key in overrides:
        return to_shown(overrides[key], assumption)
    if has_baseline(baselines, assumption):
        return to_shown(baselines[key], assumption)
    return None


def box_typed(company, assumption):
    """Called when the user typed into a box and pressed Enter (or clicked elsewhere)."""
    box_key = f"box_{company['ticker']}_{assumption['key']}"
    clear_error(company, assumption)
    errors = st.session_state["box_errors"]
    try:
        value = text_to_number(st.session_state[box_key])
    except ValueError:
        errors[box_key] = f"'{st.session_state[box_key]}' is not a number. We kept the old value."
        return
    if value is None:
        reset_one(company, assumption)          # an empty box means: back to the baseline
    else:
        set_own_value(company, assumption, value)


def box_step(company, assumption, direction):
    """The - and + buttons: one step down or up, starting from the value used now."""
    clear_error(company, assumption)
    value = current_shown(company, assumption)
    if value is None:
        # No value yet (e.g. the exit multiple): the first click gives its typical value
        # (or the middle of its range).
        start = assumption.get("start", (assumption["low"] + assumption["high"]) / 2)
        value = start - direction * assumption["step"]
    value = value + direction * assumption["step"]
    value = min(max(value, assumption["low"]), assumption["high"])
    set_own_value(company, assumption, round(value, 4))


def reset_one(company, assumption):
    """The Reset button of one box: back to the baseline."""
    clear_error(company, assumption)
    overrides_of(company).pop(assumption["key"], None)


def clear_error(company, assumption):
    """Forget the message 'not a number' of a box (it was about the last thing typed)."""
    box_key = f"box_{company['ticker']}_{assumption['key']}"
    st.session_state.setdefault("box_errors", {}).pop(box_key, None)


def reset_all(company):
    """Button 'Reset all to baseline': forget every own value of this company."""
    overrides_of(company).clear()


def assumption_box(company, assumption, baselines):
    """One assumption: a box with its value, - and + buttons, and below it where the value comes from.
    As soon as the value is not the baseline, a Reset button appears."""
    key = assumption["key"]
    box_key = f"box_{company['ticker']}_{key}"
    changed = key in overrides_of(company)
    value = current_shown(company, assumption)

    # The box always shows the value used now (see HOW THE BOXES AND SLIDERS STAY CORRECT above).
    if value is None:
        st.session_state[box_key] = ""
    else:
        st.session_state[box_key] = as_text(value, assumption)

    # A changed box gets a coloured frame (the CSS for "st-key-changed" is in ui/style.py).
    frame_key = f"changed_{box_key}" if changed else f"base_{box_key}"
    with st.container(key=frame_key):
        col_box, col_minus, col_plus = st.columns([4, 1, 1], gap="small", vertical_alignment="bottom")
        col_box.text_input(assumption["label"], key=box_key, help=assumption["help"],
                           on_change=box_typed, args=(company, assumption))
        col_minus.button("−", key=f"minus_{box_key}", on_click=box_step, args=(company, assumption, -1),
                         width="stretch")
        col_plus.button("+", key=f"plus_{box_key}", on_click=box_step, args=(company, assumption, 1),
                        width="stretch")

    error = st.session_state.get("box_errors", {}).get(box_key)
    if error:
        st.caption(error)
    if changed:
        col_tag, col_reset = st.columns([4, 2], vertical_alignment="center")
        with col_tag:
            if has_baseline(baselines, assumption):
                baseline_text = as_text(to_shown(baselines[key], assumption), assumption)
                source_tag(f"Your value. Baseline {baseline_text}")
            else:
                source_tag("Your value")
        col_reset.button("Reset", key=f"reset_{box_key}", icon=":material/undo:", type="tertiary",
                         on_click=reset_one, args=(company, assumption))
    else:
        source_tag(assumption["source"], assumption["from_ml"])


def assumptions_page(company):
    """All assumptions, grouped in rows of three boxes."""
    baselines = company_baselines(company)
    if baselines is None:
        hint("This is a bank or an insurer, or we have no revenue for it in our database. Our methods "
             "need both, so there is nothing to set here.")
        return
    overrides = overrides_of(company)

    hint("These are the numbers our valuation runs on. We filled every box for you: the revenue growth and "
         "the beta come from our machine-learning models (the purple tags), the rest from the company's own "
         "figures, its peers or market standards. You can change any of them by typing a new value or with "
         "the - and + buttons. If you change your mind, Reset brings our value back.")

    for group in GROUPS:
        group_title(group)
        columns = st.columns(3, gap="medium")
        position = 0
        for assumption in ASSUMPTIONS:
            if assumption["group"] != group:
                continue
            with columns[position % 3]:
                assumption_box(company, assumption, baselines)
            position += 1

    st.write("")
    col_text, col_reset = st.columns([4, 1], vertical_alignment="center")
    with col_text:
        if len(overrides) == 1:
            hint("You changed 1 value. Everything else is still our baseline.")
        elif overrides:
            hint(f"You changed {len(overrides)} values. Everything else is still our baseline.")
        else:
            hint("Nothing changed yet: the valuation uses all of our baselines.")
    col_reset.button("Reset all", on_click=reset_all, args=(company,), width="stretch",
                     disabled=not overrides)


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
    # Fewer forecast years: the years at the first growth cannot be more than that.
    if assumption["key"] == "forecast_years" and overrides.get("growth_years", 0) > value:
        overrides["growth_years"] = int(value)


def reset_sliders(company, keys):
    """Button 'Back to baseline': forget the own values of these assumptions.
    (The sliders move back by themselves: assumption_sliders sets them from the stored values.)"""
    overrides = overrides_of(company)
    for key in keys:
        overrides.pop(key, None)


def slider_format(assumption):
    """How a slider shows its number: '7.5%', '15.3x', '0.85' or '5'."""
    if assumption["unit"] == "pct":
        return "%.1f%%"
    if assumption["unit"] == "x":
        return "%.1fx"
    if assumption["unit"] == "beta":
        return "%.2f"
    return "%d"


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
            # The slider always shows the stored value. (Setting it here, before the slider
            # is drawn, also moves it back after "Back to baseline" or a change on the
            # assumptions page.)
            slider_key = f"slider_{company['ticker']}_{key}"
            st.session_state[slider_key] = current
            st.slider(assumption["label"], min_value=low, max_value=high, step=assumption["step"],
                      format=slider_format(assumption), key=slider_key, help=assumption["help"],
                      on_change=slider_changed, args=(company, assumption, baseline_shown))
            if key in overrides:
                source_tag(f"Your value. Baseline {as_text(baseline_shown, assumption)}")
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
    # The peers the user picked in the Multiples tab (see ui/tab_multiples.py).
    own_peers = st.session_state.get("peers", {}).get(company["ticker"])
    if own_peers:
        lines.append(f"Peers: your own list of {len(own_peers)} companies instead of the model's")
    return lines
