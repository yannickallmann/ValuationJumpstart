# AI notice: Created with the assistance of Claude Code (Anthropic).
# Reviewed and adapted by the project team.
"""
lbo.py - Leveraged Buyout (LBO): what could a private-equity investor pay?

THE IDEA
A private-equity (PE) fund buys the whole company, pays a large part of the
price with borrowed money (debt), uses the company's cash flows to repay that
debt, and sells the company again after 5 years. Because the debt shrinks, the
part that belongs to the fund (equity) grows, even if the company is sold at
the same multiple it was bought for.

    entry: price (EV) = debt (5 x EBITDA) + equity of the fund
    years 1-5: free cash flow after interest and taxes repays debt (cash sweep)
    exit:  EV at exit = entry multiple x EBITDA of year 5
           (or the exit multiple the user sets, assumption "lbo_exit_multiple")
           equity at exit = EV at exit - remaining debt + cash
    IRR = (equity at exit / equity at entry) ^ (1 / 5) - 1

The fund wants a high return (IRR, internal rate of return) because the
investment is risky. The higher the price it pays, the lower its IRR. So we
turn the question around: what is the HIGHEST price at which the fund still
earns its target IRR? We find it by bisection (see solve_entry_value).

THE BAR
    low  = highest price for an IRR of 25% (a demanding fund)
    high = highest price for an IRR of 20%
    mid  = highest price for an IRR of 22.5%
The LBO bar is often the lowest bar: it is the value for a financial buyer
who cannot save costs by merging the company with another one (no synergies).

HOW TO READ THIS FILE
    1. lbo_returns(entry_value, ...)     the fund's IRR for ONE entry price
                                         (debt schedule year by year)
    2. solve_entry_value(...)            the entry price for a target IRR (bisection)
    3. lbo_bar(inputs, assumptions)      the football-field bar: steps 1 and 2 for
                                         the 25%, 22.5% and 20% targets
"""

import numpy as np

from valuation import dcf
from valuation import market_bars

# ---------------------------------------------------------------------------
# Assumptions (each can be overridden with the assumptions dict, same name in lower case)
# ---------------------------------------------------------------------------

# Debt at entry = 5 x EBITDA of the last fiscal year (a typical LBO).
LEVERAGE_MULTIPLE = 5.0

# Share of the free cash flow used to repay debt each year (1.0 = 100%:
# all of it, nothing is paid out to the fund before the exit).
CASH_SWEEP = 1.0

# How many years the fund owns the company (the user can choose 3 to 10).
HOLDING_YEARS = 5

# Target IRRs of the fund: 25% gives the low end of the bar, 20% the high end.
TARGET_IRR_LOW_VALUE = 0.25
TARGET_IRR_HIGH_VALUE = 0.20

# Interest on the LBO debt = risk-free rate + 4%. LBO debt is risky
# ("leveraged loans"), so it costs much more than government bonds.
DEBT_SPREAD = 0.04

# The bisection searches entry prices between the debt (5x EBITDA) and this
# multiple of EBITDA.
MAX_ENTRY_MULTIPLE = 100.0
BISECTION_STEPS = 100


# ---------------------------------------------------------------------------
# 1. The IRR for one entry price
# ---------------------------------------------------------------------------

def lbo_returns(entry_value, entry_ebitda, rows, settings):
    """The fund's IRR if it pays entry_value (EV) for the company.

    rows: the operating forecast (dcf.operating_forecast()["rows"]).
    settings: leverage_multiple, cash_sweep, holding_years, interest_rate, tax_rate.
    Returns a dict with irr (None if the fund puts in no equity) and the debt schedule.
    """
    debt = settings["leverage_multiple"] * entry_ebitda
    equity_in = entry_value - debt
    if equity_in <= 0:
        return {"irr": None, "equity_in": equity_in, "schedule": []}

    cash = 0.0
    schedule = []
    for row in rows[:settings["holding_years"]]:
        # Interest on the debt at the start of the year (keeps it simple: no
        # circular calculation with the debt repaid during the year).
        interest = debt * settings["interest_rate"]
        # Unlike the DCF, the taxes are on the profit AFTER interest: the
        # interest really is paid by this company.
        taxes = max(row["ebit"] - interest, 0.0) * settings["tax_rate"]
        free_cash_flow = row["ebitda"] - interest - taxes - row["capex"] - row["nwc_increase"]
        if free_cash_flow >= 0:
            repayment = min(debt, settings["cash_sweep"] * free_cash_flow)
            debt = debt - repayment
            cash = cash + free_cash_flow - repayment       # what is not used for debt stays in the company
        else:
            repayment = 0.0
            debt = debt - free_cash_flow                     # a cash shortfall is borrowed (debt goes up)
        schedule.append({"year": row["year"], "ebitda": row["ebitda"], "interest": interest, "taxes": taxes,
                         "free_cash_flow": free_cash_flow, "repayment": repayment, "debt_end": debt,
                         "cash_end": cash})

    # Exit: sold at the same EV/EBITDA multiple as the entry, unless the user set an exit multiple.
    entry_multiple = entry_value / entry_ebitda
    exit_multiple = settings["exit_multiple"]
    if exit_multiple is None:
        exit_multiple = entry_multiple
    exit_ebitda = rows[settings["holding_years"] - 1]["ebitda"]
    exit_value = exit_multiple * exit_ebitda
    equity_out = exit_value - debt + cash
    if equity_out <= 0:
        irr = -1.0                                           # the fund loses everything
    else:
        irr = (equity_out / equity_in) ** (1 / settings["holding_years"]) - 1
    return {"irr": irr, "entry_value": entry_value, "entry_multiple": entry_multiple,
            "debt_at_entry": settings["leverage_multiple"] * entry_ebitda, "equity_in": equity_in,
            "exit_value": exit_value, "debt_at_exit": debt, "cash_at_exit": cash,
            "equity_out": equity_out, "schedule": schedule}


# ---------------------------------------------------------------------------
# 2. The entry price for a target IRR
# ---------------------------------------------------------------------------

def solve_entry_value(target_irr, entry_ebitda, rows, settings):
    """The highest entry EV at which the fund still earns target_irr (bisection).

    Bisection: we know the answer lies between a low price (IRR too high) and a
    high price (IRR too low). We try the middle, keep the half that still
    contains the answer, and repeat. After 100 halvings the interval is tiny.
    Returns (entry value or None, warning text or None).
    """
    # Lowest possible price: just above the debt (the fund puts in almost no
    # equity, so its IRR is huge, unless the company cannot carry the debt).
    # (At least 0.01x EBITDA, so that a buyout without debt still has a price
    # where the fund puts in some equity and the IRR can be computed.)
    low = max(settings["leverage_multiple"], 0.01) * entry_ebitda * 1.000001
    high = MAX_ENTRY_MULTIPLE * entry_ebitda
    irr_at_low = lbo_returns(low, entry_ebitda, rows, settings)["irr"]
    irr_at_high = lbo_returns(high, entry_ebitda, rows, settings)["irr"]
    if irr_at_low < target_irr:
        return None, (f"Even if the fund paid only {settings['leverage_multiple']:.1f}x EBITDA, all of it with "
                      f"debt, it would not reach {target_irr:.1%}. The company can't carry this much debt.")
    if irr_at_high > target_irr:
        return high, (f"The IRR stays above {target_irr:.0%} even at a price of {MAX_ENTRY_MULTIPLE:.0f}x EBITDA, "
                      f"so we stop the price there.")

    for step in range(BISECTION_STEPS):
        middle = (low + high) / 2
        if lbo_returns(middle, entry_ebitda, rows, settings)["irr"] > target_irr:
            low = middle           # IRR still too high: the fund could pay more
        else:
            high = middle          # IRR too low: the price is too high
    return (low + high) / 2, None


# ---------------------------------------------------------------------------
# 3. The bar
# ---------------------------------------------------------------------------

def lbo_bar(inputs, assumptions=None):
    """The LBO bar: highest entry EV for a 25% (low), 22.5% (mid) and 20% (high) IRR."""
    name = "LBO (IRR 20%-25%)"
    if assumptions is None:
        assumptions = {}

    # --- 1. Settings and the operating forecast (the same as in the DCF) ---------
    entry_ebitda = inputs["ebitda"]
    if not entry_ebitda > 0:
        return market_bars.warning_bar(name, "The EBITDA of the last fiscal year is not positive, so no "
                                             "bank would lend against it and a buyout with debt is not possible.")
    # The forecast must cover the whole holding period, so it gets at least as many
    # years as the fund holds the company (the DCF itself keeps its own forecast years).
    holding_years = int(assumptions.get("holding_years", HOLDING_YEARS))
    lbo_assumptions = dict(assumptions)
    lbo_assumptions["forecast_years"] = max(int(assumptions.get("forecast_years", dcf.FORECAST_YEARS)),
                                            holding_years)
    forecast = dcf.operating_forecast(inputs, lbo_assumptions)
    rows = forecast["rows"]
    risk_free_rate = assumptions.get("risk_free_rate", inputs["risk_free_rate"])
    settings = {
        "leverage_multiple": assumptions.get("leverage_multiple", LEVERAGE_MULTIPLE),
        "cash_sweep": assumptions.get("cash_sweep", CASH_SWEEP),
        "holding_years": holding_years,
        "interest_rate": assumptions.get("lbo_interest_rate", risk_free_rate + DEBT_SPREAD),
        "tax_rate": forecast["drivers"]["tax_rate"],
        # None = the fund sells at the same multiple it paid (the usual cautious assumption).
        "exit_multiple": assumptions.get("lbo_exit_multiple"),
    }
    target_low_value = assumptions.get("target_irr_low_value", TARGET_IRR_LOW_VALUE)
    target_high_value = assumptions.get("target_irr_high_value", TARGET_IRR_HIGH_VALUE)
    # The low end of the value needs the HIGHER return target (the fund pays less).
    # If the user typed them the other way round, swap them.
    if target_low_value < target_high_value:
        target_low_value, target_high_value = target_high_value, target_low_value
    target_mid = (target_low_value + target_high_value) / 2

    # --- 2. Solve for the three entry prices -----------------------------------
    warnings = []
    values = {}
    for label, target in [("low", target_low_value), ("mid", target_mid), ("high", target_high_value)]:
        value, warning = solve_entry_value(target, entry_ebitda, rows, settings)
        if value is None:
            return market_bars.warning_bar(name, warning)     # this target cannot be reached at all
        values[label] = value
        if warning and warning not in warnings:
            warnings.append(warning)

    # --- 3. Details: the full LBO at the middle price (for the LBO tab) ----------
    details = lbo_returns(values["mid"], entry_ebitda, rows, settings)
    details["settings"] = settings
    details["target_irrs"] = {"low": target_low_value, "mid": target_mid, "high": target_high_value}
    details["entry_values"] = values
    details["entry_multiples"] = {}
    for label in values:
        details["entry_multiples"][label] = values[label] / entry_ebitda
    exit_text = "the entry multiple"
    if settings["exit_multiple"] is not None:
        exit_text = f"{settings['exit_multiple']:.1f}x EBITDA"
    explanation = (f"The highest price a private equity fund could pay, if it borrows "
                   f"{settings['leverage_multiple']:.1f}x EBITDA, uses {settings['cash_sweep']:.0%} of the free "
                   f"cash flow to repay debt and sells after {settings['holding_years']} years at {exit_text}. "
                   f"Low end: {target_low_value:.0%} IRR, high end: {target_high_value:.0%} IRR.")
    return {"name": name, "low": values["low"], "mid": values["mid"], "high": values["high"],
            "explanation": explanation, "details": details, "warning": " ".join(warnings) or None}
