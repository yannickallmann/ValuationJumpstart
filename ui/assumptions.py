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
                                         page, each in a number box with - and + inside.
    assumption_sliders(company, keys, place)   on a result tab: sliders for the few
                                         assumptions that matter most for that
                                         method, so the user sees at once how the
                                         value reacts, and one "Reset to baseline"
                                         button for them.
    single_box(company, key, place)      one box on a result tab (the WACC on the DCF tab).
    current_value(company, key)          the value used now (own value or baseline).
Both write to the same place, so they always agree.

THE SOURCE TAGS
Below every box and slider a small tag says where the baseline comes from
("ML growth model", "Market standard", ...). A click on the tag opens a small
window (st.popover) with 1 to 3 sentences about that source ("about" in the
list below). Tags of our ML models are indigo, the others grey (CSS in TAG_CSS).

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
from ui.style import ACCENT_LIGHT, GREY, LINE, TEXT, group_title, hint

# ---------------------------------------------------------------------------
# The assumptions
# ---------------------------------------------------------------------------
# One entry per assumption:
#   key       name in the assumptions dict of the valuation (valuation/dcf.py, lbo.py)
#   label     what the user sees
#   unit      "pct" (shown in percent, stored as a decimal), "x" (a multiple),
#             "beta" (a plain number) or "years" (whole years)
#   source    where the baseline comes from (the text of the tag); from_ml = True marks our ML models
#   about     1 to 3 sentences about that source, shown when the user clicks the tag
#   low, high the range of the slider (in the unit the user sees)
#   step      the step of the slider and of the - and + of the box
#   help      explanation shown at the (?) of the box
ASSUMPTIONS = [
    # --- Growth ---
    {"key": "start_growth", "group": "Revenue growth", "label": "Revenue growth, first years",
     "unit": "pct", "source": "ML growth model", "from_ml": True, "low": -10.0, "high": 30.0, "step": 0.1,
     "about": ("The average yearly revenue growth of the next 3 years that our machine-learning growth model "
               "predicts. It learned from the history of thousands of listed companies how growth depends on "
               "past growth, size, margins, investment, debt, sector and interest rates. With only one year of "
               "revenue, we use the median growth of the sector instead."),
     "help": "Yearly revenue growth at the start of the forecast. Baseline: the 3-year forecast of our "
             "machine-learning growth model."},
    {"key": "growth_years", "group": "Revenue growth", "label": "Years at this growth",
     "unit": "years", "source": "The ML forecast covers 3 years", "from_ml": False, "low": 1, "high": 15, "step": 1,
     "about": ("Our growth model predicts the average growth of the next 3 years, so we use it for years 1 to "
               "3. After that the growth fades in equal steps to the terminal growth."),
     "help": "After these years the growth fades in equal steps to the terminal growth."},
    {"key": "forecast_years", "group": "Revenue growth", "label": "Forecast years",
     "unit": "years", "source": "Standard: 5 years", "from_ml": False, "low": 5, "high": 15, "step": 1,
     "about": ("Five years of detailed forecast is the usual length of a DCF. All years after them are covered "
               "by the terminal value."),
     "help": "How many years are forecast in detail. After them the cash flows grow at the terminal growth forever."},
    {"key": "terminal_growth", "group": "Revenue growth", "label": "Terminal growth",
     "unit": "pct", "source": "2%, at most the risk-free rate", "from_ml": False, "low": 0.0, "high": 4.0, "step": 0.1,
     "about": ("2% per year is about long-run inflation: no company can outgrow the economy forever. If the "
               "10-year government bond of the company's currency yields less (e.g. the Swiss franc), we use "
               "that yield instead."),
     "help": "Growth of the cash flows forever after the last forecast year."},
    # --- Profitability and investment ---
    {"key": "ebitda_margin", "group": "Profitability and investment", "label": "EBITDA margin",
     "unit": "pct", "source": "Company: average of the last 3 years", "from_ml": False, "low": 0.0, "high": 70.0,
     "step": 0.1,
     "about": ("The company's EBITDA divided by its revenue, averaged over its last 3 fiscal years (or fewer, "
               "if there are fewer). So one unusually good or bad year does not drive the whole valuation."),
     "help": "EBITDA / revenue, constant in the forecast."},
    {"key": "da_pct_revenue", "group": "Profitability and investment", "label": "D&A, % of revenue",
     "unit": "pct", "source": "Company: 3-year average", "from_ml": False, "low": 0.0, "high": 30.0, "step": 0.1,
     "about": ("Depreciation and amortization divided by revenue, averaged over the last 3 fiscal years (for a "
               "private company: the latest year you typed in). If the figure is missing, we take the median of"
               " listed companies in the same industry."),
     "help": "Depreciation and amortization."},
    {"key": "capex_pct_revenue", "group": "Profitability and investment", "label": "Capex, % of revenue",
     "unit": "pct", "source": "Company: 3-year average, at most 1.5 x D&A", "from_ml": False, "low": 0.0, "high": 30.0,
     "step": 0.1,
     "about": ("Capital expenditure divided by revenue, averaged over the last 3 fiscal years. We cap it at 1.5"
               " times D&A, because one big investment year would otherwise be repeated in every forecast year."
               " If the figure is missing, we take the industry median."),
     "help": "Investments in fixed assets."},
    {"key": "nwc_change_pct_revenue", "group": "Profitability and investment",
     "label": "NWC increase, % of revenue",
     "unit": "pct", "source": "Company: 3-year average, between -2% and +3%", "from_ml": False, "low": -5.0,
     "high": 10.0, "step": 0.1,
     "about": ("The yearly increase in net working capital divided by revenue, averaged over the last 3 fiscal "
               "years. We keep it between -2% and +3% of revenue, so that one unusual year is not repeated in "
               "every forecast year."),
     "help": "Increase in net working capital (NWC): money tied up in inventory and receivables "
                                          "each year."},
    {"key": "tax_rate", "group": "Profitability and investment", "label": "Tax rate",
     "unit": "pct", "source": "Company: 3-year average", "from_ml": False, "low": 0.0, "high": 40.0, "step": 0.1,
     "about": ("Taxes paid divided by the profit before tax, over the profitable years among the last 3 and "
               "within a realistic range (for a private company: the rate you typed in). If it is missing, we "
               "use a standard rate."),
     "help": "Effective tax rate on the operating profit."},
    # --- Discount rate and terminal value ---
    {"key": "unlevered_beta", "group": "Discount rate and terminal value", "label": "Unlevered beta",
     "unit": "beta", "source": "ML-adjusted peer beta", "from_ml": True, "low": 0.2, "high": 2.5, "step": 0.01,
     "about": ("The median unlevered beta of the most similar listed companies, each computed from 5 years of "
               "monthly share returns against the market. Our machine-learning model then moves it up or down "
               "by how the company differs from these peers, e.g. in growth, margins, size and debt. For a "
               "private company we divide it by the peers' correlation with the market (total beta), because "
               "its owner carries the whole risk."),
     "help": "How strongly the business moves with the stock market, without the effect of debt. Baseline: the "
             "median beta of the peers, adjusted by our machine-learning model (for a private company: the "
             "total beta, see the DCF tab)."},
    {"key": "equity_risk_premium", "group": "Discount rate and terminal value", "label": "Equity risk premium",
     "unit": "pct", "source": "Market standard", "from_ml": False, "low": 3.0, "high": 9.0, "step": 0.1,
     "about": ("5.5% is a common long-run estimate of the extra yearly return that shares earn over government "
               "bonds in developed markets."),
     "help": "Extra return investors demand for shares instead of government bonds."},
    {"key": "risk_free_rate", "group": "Discount rate and terminal value", "label": "Risk-free rate",
     "unit": "pct", "source": "Market: 10-year government bond", "from_ml": False, "low": 0.0, "high": 8.0,
     "step": 0.1,
     "about": ("The latest yield of the 10-year government bond in the currency of the company's figures (for "
               "the euro: the German bond). It is the return of an almost riskless investment."),
     "help": "Yield of the 10-year government bond in the company's currency. "
                          "It is the starting point of the cost of equity and of debt."},
    {"key": "debt_to_equity", "group": "Discount rate and terminal value", "label": "Debt / equity",
     "unit": "pct", "source": "Company: today's market values", "from_ml": False, "low": 0.0, "high": 200.0,
     "step": 5.0,
     "about": ("The company's debt divided by its market value (market capitalisation) today. A private company"
               " has no market value, so we use the median of listed companies in the same industry."),
     "help": "The capital structure used to weight the WACC and to relever the beta. Bankers often "
                          "use a target structure here instead of today's."},
    {"key": "cost_of_debt", "group": "Discount rate and terminal value", "label": "Cost of debt (before tax)",
     "unit": "pct", "source": "Company: interest paid / debt", "from_ml": False, "low": 0.0, "high": 15.0,
     "step": 0.1,
     "about": ("The interest expense of the last fiscal year divided by the debt, kept between the risk-free "
               "rate and 15%. Without interest data we use the risk-free rate plus 1.5%."),
     "help": "What the company pays on its debt. If there is no interest data, we use the "
                          "risk-free rate plus 1.5%."},
    {"key": "wacc", "group": "Discount rate and terminal value", "label": "WACC",
     "unit": "pct", "source": "Empty: computed from the parts", "from_ml": False, "low": 1.0, "high": 20.0,
     "step": 0.1,
     "about": ("Without a value we compute the WACC from the risk-free rate, the beta, the equity risk premium, "
               "the cost of debt and debt / equity (the DCF tab shows each step). In low-rate currencies like "
               "the Swiss franc this can be very low. If you type in your own WACC, it replaces the computed "
               "one, and the beta, risk premium and the other parts no longer change the discount rate."),
     "help": "Leave it empty to compute the WACC from its parts. Type in a value (e.g. 5.5) to use your own "
             "discount rate instead."},
    {"key": "terminal_multiple_limit", "group": "Discount rate and terminal value",
     "label": "Terminal value cap, x EBITDA",
     "unit": "x", "source": "Peers: 75% quartile of EV/EBITDA", "from_ml": False, "low": 4.0, "high": 40.0, "step": 0.1,
     "about": ("The EV/EBITDA at which the most expensive quarter of the industry peers trades today (the same "
               "peers as the industry multiple bar). It stops the terminal value formula from promising a price"
               " no buyer would pay."),
     "help": "The terminal value may not be worth more than this multiple of the EBITDA of the last forecast year."},
    # --- LBO ---
    {"key": "leverage_multiple", "group": "LBO", "label": "Debt at entry, x EBITDA",
     "unit": "x", "source": "Typical buyout", "from_ml": False, "low": 1.0, "high": 8.0, "step": 0.5,
     "about": ("Lenders usually provide about 5 times EBITDA in a leveraged buyout. The fund pays the rest of "
               "the price with its own money (equity)."),
     "help": "How much debt the private-equity fund uses to pay for the company."},
    {"key": "transaction_fees", "group": "LBO", "label": "Transaction fees, % of the price",
     "unit": "pct", "source": "Typical: 2% of the price", "from_ml": False, "low": 0.0, "high": 5.0, "step": 0.25,
     "about": ("Banks, lawyers and advisors charge about 1% to 3% of the price in a buyout. The fund pays the "
               "fees with its equity on top of the price, so they lower its return."),
     "help": "Fees of the deal (banks, lawyers, advisors), paid by the fund on top of the price."},
    {"key": "target_irr_low_value", "group": "LBO", "label": "Target IRR, demanding fund",
     "unit": "pct", "source": "Typical private-equity target", "from_ml": False, "low": 10.0, "high": 40.0, "step": 0.5,
     "about": ("Private-equity funds typically aim for a yearly return (IRR) of 20% to 25%. A demanding fund "
               "wants 25%, so it pays less: the low end of the bar."),
     "help": "The price at this yearly return (IRR) is the LOW end of the LBO bar."},
    {"key": "target_irr_high_value", "group": "LBO", "label": "Target IRR, relaxed fund",
     "unit": "pct", "source": "Typical private-equity target", "from_ml": False, "low": 10.0, "high": 40.0, "step": 0.5,
     "about": ("Private-equity funds typically aim for a yearly return (IRR) of 20% to 25%. A relaxed fund is "
               "happy with 20%, so it can pay more: the high end of the bar."),
     "help": "The price at this yearly return (IRR) is the HIGH end of the LBO bar."},
    {"key": "holding_years", "group": "LBO", "label": "Holding period, years",
     "unit": "years", "source": "Typical: 5 years", "from_ml": False, "low": 3, "high": 10, "step": 1,
     "about": ("Private-equity funds usually sell a company after 3 to 7 years. 5 years is the common "
               "assumption in an LBO model."),
     "help": "After how many years the fund sells the company again (3 to 10)."},
    {"key": "lbo_interest_rate", "group": "LBO", "label": "Interest rate on the debt",
     "unit": "pct", "source": "Risk-free rate + 4%", "from_ml": False, "low": 2.0, "high": 15.0, "step": 0.5,
     "about": ("Buyout loans are risky, so lenders charge about 4 percentage points more than the 10-year "
               "government bond yield."),
     "help": "Buyout debt is risky, so lenders ask for about 4% above the risk-free rate."},
    {"key": "cash_sweep", "group": "LBO", "label": "Cash used to repay debt",
     "unit": "pct", "source": "Typical: all free cash flow", "from_ml": False, "low": 0.0, "high": 100.0, "step": 5.0,
     "about": ("In a typical buyout, all free cash flow left after interest and taxes repays debt until the "
               "fund sells. Nothing is paid out to the fund before."),
     "help": "Share of the free cash flow that repays the debt each year. The rest stays in the company. "
             "On the LBO tab it can be set for every year on its own."},
    {"key": "lbo_exit_multiple", "group": "LBO", "label": "Exit multiple, x EBITDA",
     "unit": "x", "source": "Empty: sold at the multiple the fund paid", "from_ml": False, "low": 2.0, "high": 30.0,
     "step": 0.5, "start": 10.0,
     "about": ("Without a value, the fund sells at the same EV/EBITDA multiple it paid. This is the cautious "
               "standard: the return then comes only from growth and debt repayment, not from a higher price."),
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


# The look of the source tags: a small button with a thin frame, indigo for our ML models,
# grey for the rest; a click opens a small window with the source. The
# containers of the tags have keys that start with "abv_tag_" (ML: "abv_tag_ml_"); the
# CSS finds them by that start. The container that holds this CSS is hidden, so it
# takes no space on the page.
TAG_CSS = f"""
<style>
[class*="st-key-abv_tagstyle"] {{ display: none; }}
[class*="st-key-abv_tag_"] {{ margin-bottom: 0.4rem; }}
[class*="st-key-abv_tag_"] [data-testid="stPopover"] button {{
    min-height: 0; height: auto; padding: 0.05rem 0.4rem; border: 1px solid {LINE}; border-radius: 4px;
    background: transparent; color: {GREY}; line-height: 1.5;
}}
[class*="st-key-abv_tag_"] [data-testid="stPopover"] button p {{ font-size: 0.74rem; color: inherit; }}
[class*="st-key-abv_tag_"] [data-testid="stPopover"] button:hover {{
    border-color: rgba(255, 255, 255, 0.25); color: {TEXT};
}}
[class*="st-key-abv_tag_ml_"] [data-testid="stPopover"] button {{
    color: {ACCENT_LIGHT}; border-color: rgba(94, 106, 210, 0.45);
}}
[class*="st-key-abv_tag_ml_"] [data-testid="stPopover"] button:hover {{ border-color: {ACCENT_LIGHT}; }}
/* No arrow after the text: the tag should look like a tag, not like a menu. */
[class*="st-key-abv_tag_"] [data-testid="stPopover"] button [data-testid="stIconMaterial"],
[class*="st-key-abv_tag_"] [data-testid="stPopover"] button div[aria-hidden="true"] {{ display: none; }}
/* The sliders: a little room on the right, so the number above the knob is never cut off. */
[class*="st-key-abv_sliders_"] [data-testid="stSlider"] {{ padding-right: 0.75rem; }}
/* The "Reset to baseline" button below the sliders: small and quiet. */
[class*="st-key-abv_slreset_"] button {{
    min-height: 0; padding: 0.15rem 0.6rem; border: 1px solid {LINE}; background: transparent; color: {GREY};
}}
[class*="st-key-abv_slreset_"] button p {{ font-size: 0.8rem; }}
[class*="st-key-abv_slreset_"] button:hover:not(:disabled) {{ border-color: rgba(255, 255, 255, 0.25); color: {TEXT}; }}
</style>
"""


def tag_style(place):
    """Hand the CSS of the tags to the browser (once per place that shows tags)."""
    with st.container(key=f"abv_tagstyle_{place}"):
        st.markdown(TAG_CSS, unsafe_allow_html=True)


def info_tag(text, about, from_ml, key):
    """A small source tag (e.g. 'ML growth model') that opens a window with 'about' when clicked.
    key: a name that is unique on the page."""
    if from_ml:
        container_key = f"abv_tag_ml_{key}"
    else:
        container_key = f"abv_tag_{key}"
    with st.container(key=container_key):
        with st.popover(text):
            st.markdown(about)


def assumption_tag(company, assumption, baselines, place):
    """The tag below a box or slider: where the baseline comes from, or 'Your value' with
    the baseline once the user changed it. place: 'page' or the name of the tab."""
    key = assumption["key"]
    tag_key = f"{place}_{company['ticker']}_{key}"
    if key not in overrides_of(company):
        info_tag(assumption["source"], assumption["about"], assumption["from_ml"], tag_key)
        return
    if has_baseline(baselines, assumption):
        baseline_text = as_text(to_shown(baselines[key], assumption), assumption)
        info_tag(f"Your value. Baseline {baseline_text}",
                 f"You set this value yourself. Our baseline is {baseline_text} "
                 f"({assumption['source']}). {assumption['about']}", False, tag_key)
    else:
        info_tag("Your value", f"You set this value yourself. {assumption['about']}", False, tag_key)


# ---------------------------------------------------------------------------
# Step 2 of the flow: all assumptions on one page
# ---------------------------------------------------------------------------

# The yearly paths (the vertical sliders, ui/year_sliders.py) that are built
# from one assumption. When the user changes that assumption, their own path is
# dropped, so the yearly values follow the new value again.
PATHS_BUILT_FROM = {
    "start_growth": ["growth_path"],
    "growth_years": ["growth_path"],
    "ebitda_margin": ["margin_path"],
    "cash_sweep": ["sweep_path"],
}


def drop_paths_built_from(company, key):
    """Forget the user's yearly path(s) that are built from the assumption key."""
    overrides = overrides_of(company)
    for path_key in PATHS_BUILT_FROM.get(key, []):
        overrides.pop(path_key, None)


def set_own_value(company, assumption, shown_value):
    """Store a value the user chose (in the unit the user sees). The baseline itself is not stored."""
    baselines = company_baselines(company)
    overrides = overrides_of(company)
    if assumption["unit"] == "years":
        shown_value = max(int(round(shown_value)), 1)
    if assumption["key"] == "forecast_years":
        # At least 2 forecast years: the slider "years at the first growth" goes
        # from 1 to the forecast years, and a slider from 1 to 1 cannot be drawn.
        shown_value = max(shown_value, 2)
    same_as_baseline = (has_baseline(baselines, assumption)
                        and abs(shown_value - to_shown(baselines[assumption["key"]], assumption)) < 1e-9)
    if same_as_baseline:
        overrides.pop(assumption["key"], None)
    else:
        overrides[assumption["key"]] = from_shown(shown_value, assumption)
    drop_paths_built_from(company, assumption["key"])


def current_value(company, key):
    """The value the valuation uses now for one assumption, as the valuation needs it
    (e.g. 0.05 for 5%): the user's own value, else the baseline. None if there is neither.
    Used by the Growth tab, which draws the growth path from the same values as the DCF."""
    overrides = overrides_of(company)
    if key in overrides:
        return overrides[key]
    baselines = company_baselines(company)
    if baselines is not None and key in baselines and not pd.isna(baselines[key]):
        return baselines[key]
    return None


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


def box_changed(company, assumption):
    """Called when the user typed a number into a box (Enter or a click elsewhere) or
    clicked its - or + button."""
    value = st.session_state[f"box_{company['ticker']}_{assumption['key']}"]
    if value is None:
        reset_one(company, assumption)          # an empty box means: back to the baseline
    else:
        # Rounded, so that 0.1 + 0.2 = 0.30000000000000004 of the computer does not count as a change.
        set_own_value(company, assumption, round(value, 4))


def reset_one(company, assumption):
    """The Reset button of one box: back to the baseline."""
    overrides_of(company).pop(assumption["key"], None)
    drop_paths_built_from(company, assumption["key"])


def reset_all(company):
    """Button 'Reset all': forget every own value of this company."""
    overrides_of(company).clear()


def box_label(assumption):
    """The label of a box with its unit, because the box itself shows only the number:
    'Tax rate, %'. Labels that already name the unit stay as they are."""
    label = assumption["label"]
    if assumption["unit"] == "pct" and "%" not in label:
        return label + ", %"
    return label


def assumption_box(company, assumption, baselines):
    """One assumption: a number box with - and + inside, and below it where the value comes from.
    As soon as the value is not the baseline, a Reset button appears."""
    key = assumption["key"]
    box_key = f"box_{company['ticker']}_{key}"
    changed = key in overrides_of(company)

    # The box always shows the value used now (see HOW THE BOXES AND SLIDERS STAY CORRECT above).
    # None leaves the box empty (e.g. the exit multiple, which has no baseline number).
    st.session_state[box_key] = current_shown(company, assumption)

    # Whole years, or a number with as many decimals as the step needs (0.01 for the beta).
    if assumption["unit"] == "years":
        step, number_format = 1, "%d"
    elif assumption["step"] < 0.1:
        step, number_format = float(assumption["step"]), "%.2f"
    else:
        step, number_format = float(assumption["step"]), "%.1f"
    placeholder = None
    if key == "lbo_exit_multiple":
        placeholder = "Same as at entry"
    if key == "wacc":
        placeholder = "Computed"

    # A changed box gets a coloured frame (the CSS for "st-key-changed_" is in ui/style.py).
    frame_key = f"changed_{box_key}" if changed else f"base_{box_key}"
    with st.container(key=frame_key):
        st.number_input(box_label(assumption), value=None, step=step, format=number_format,
                        placeholder=placeholder, key=box_key, help=assumption["help"],
                        on_change=box_changed, args=(company, assumption))

    # Below the box: the source tag (click it for details), and a Reset button once changed.
    if changed:
        col_tag, col_reset = st.columns([4, 2], vertical_alignment="center")
        with col_tag:
            assumption_tag(company, assumption, baselines, "page")
        col_reset.button("Reset", key=f"reset_{box_key}", icon=":material/undo:", type="tertiary",
                         on_click=reset_one, args=(company, assumption))
    else:
        assumption_tag(company, assumption, baselines, "page")


def assumptions_page(company):
    """All assumptions, grouped in rows of three boxes."""
    baselines = company_baselines(company)
    if baselines is None:
        hint("This is a bank or an insurer, or we have no revenue for it in our database. Our methods "
             "need both, so there is nothing to set here.")
        return
    overrides = overrides_of(company)

    tag_style("page")
    hint("Our valuation runs on these numbers. Indigo tags come from our ML models, the rest from the "
         "company's figures, its peers or market standards. Click a tag to see more. Type a new value "
         "or use - and +.")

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


def single_box(company, key, place):
    """One assumption box outside the assumptions page, e.g. the WACC on the DCF tab.
    It stores its value in the same place as the page, so both always agree."""
    baselines = company_baselines(company)
    if baselines is None:
        return
    tag_style(place)
    for assumption in ASSUMPTIONS:
        if assumption["key"] == key:
            assumption_box(company, assumption, baselines)


# ---------------------------------------------------------------------------
# On the result tabs: sliders for the assumptions that matter most
# ---------------------------------------------------------------------------

def slider_changed(company, assumption, baseline_shown, slider_key):
    """Called when a slider was moved: store the new value (or forget it if it is the baseline again)."""
    value = st.session_state[slider_key]
    overrides = overrides_of(company)
    if abs(value - baseline_shown) < 1e-9:
        overrides.pop(assumption["key"], None)
    else:
        overrides[assumption["key"]] = from_shown(value, assumption)
    # Fewer forecast years: the years at the first growth cannot be more than that.
    if assumption["key"] == "forecast_years" and overrides.get("growth_years", 0) > value:
        overrides["growth_years"] = int(value)
    drop_paths_built_from(company, assumption["key"])


def reset_sliders(company, keys):
    """Button 'Reset to baseline': forget the own values of these assumptions.
    (The sliders move back by themselves: assumption_sliders sets every slider from the
    stored values before it is drawn, so the widgets show the baseline after the click.)"""
    overrides = overrides_of(company)
    for key in keys:
        overrides.pop(key, None)
        drop_paths_built_from(company, key)


def slider_format(assumption):
    """How a slider shows its number: '7.5%', '15.3x', '0.85' or '5'."""
    if assumption["unit"] == "pct":
        return "%.1f%%"
    if assumption["unit"] == "x":
        return "%.1fx"
    if assumption["unit"] == "beta":
        return "%.2f"
    return "%d"


def assumption_sliders(company, keys, place=None):
    """One slider per assumption in keys. Moving a slider changes the valuation at once.

    Below each slider: where its baseline comes from (a tag to click), and the
    baseline value if the user has moved away from it.
    place: a short name of the tab (e.g. "lbo"). All tabs are built in the same
    run, so two tabs may show a slider for the same assumption; the place keeps
    their names apart. Empty: the first key is used.
    The sliders come in the order of keys. Up to 5 stand in one row; more are
    split into rows of 4. Below them a small "Reset to baseline" button puts
    them all back (grey while nothing is changed).
    """
    if place is None:
        place = keys[0]
    baselines = company_baselines(company)
    if baselines is None:
        return
    overrides = overrides_of(company)
    # The assumptions in the order of keys (only those with a baseline).
    chosen = []
    for key in keys:
        for assumption in ASSUMPTIONS:
            if assumption["key"] == key and has_baseline(baselines, assumption):
                chosen.append(assumption)
    if not chosen:
        return

    per_row = len(chosen)
    if per_row > 5:
        per_row = 4
    tag_style(f"sliders_{place}")
    sliders_box = st.container(key=f"abv_sliders_{place}_{company['ticker']}")
    for position, assumption in enumerate(chosen):
        # A new row of columns every per_row sliders.
        if position % per_row == 0:
            columns = sliders_box.columns(per_row)
        column = columns[position % per_row]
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
            slider_key = f"slider_{place}_{company['ticker']}_{key}"
            st.session_state[slider_key] = current
            st.slider(assumption["label"], min_value=low, max_value=high, step=assumption["step"],
                      format=slider_format(assumption), key=slider_key, help=assumption["help"],
                      on_change=slider_changed, args=(company, assumption, baseline_shown, slider_key))
            assumption_tag(company, assumption, baselines, place)

    # Below the sliders: one small button that brings all of them back to the baseline.
    # It is always there (so nothing jumps when it appears), but grey while nothing is changed.
    changed_here = []
    for assumption in chosen:
        if assumption["key"] in overrides:
            changed_here.append(assumption["key"])
    with sliders_box.container(key=f"abv_slreset_{place}_{company['ticker']}"):
        st.button("Reset to baseline", key=f"reset_{place}_{company['ticker']}", icon=":material/undo:",
                  on_click=reset_sliders, args=(company, keys), disabled=not changed_here,
                  help="Puts these sliders back to our baseline values.")
