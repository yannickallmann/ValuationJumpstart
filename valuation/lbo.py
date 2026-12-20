"""
lbo.py - Leveraged Buyout (LBO): what could a private-equity investor pay?

THE IDEA
A private-equity (PE) fund buys the whole company, pays a large part of the
price with borrowed money (debt), uses the company's cash flows to repay that
debt, and sells the company again after a few years. Because the debt shrinks,
the part that belongs to the fund (equity) grows, even if the company is sold
at the same multiple it was bought for.

THE MODEL, STEP BY STEP (as in a "paper LBO")
1. Sources and uses at entry
       uses    = purchase price (EV = entry multiple x EBITDA of the last year)
                 + transaction fees (2% of the EV: banks, lawyers, advisors)
       sources = debt (5.0x EBITDA) + equity of the fund (the rest)
   The company is bought "cash-free, debt-free": its old debt is repaid
   out of the purchase price, so it starts with only the new LBO debt and no cash.
2. Every year of the holding period (the operating forecast is the same as in the DCF)
       interest        = debt at the start of the year x interest rate
       taxes           = (EBIT - interest) x tax rate          (no tax on a loss)
       free cash flow  = EBITDA - interest - taxes - capex - increase in working capital
       debt repaid     = cash sweep x free cash flow
                         (cash sweep = the share of the free cash flow that repays
                         debt, 100% by default; the user can set it for every year
                         with the vertical sliders on the LBO tab)
       cash            = what is not used to repay debt stays in the company
       If the free cash flow is negative, the company first uses its cash and
       then borrows the rest (a revolving credit line, added to the debt).
   How fast the debt falls (deleveraging) is a RESULT: it follows from the
   cash flow and the cash sweep, as in a real LBO.
3. Exit at the end of the holding period
       exit EV          = exit multiple x EBITDA of the exit year
                          (the entry multiple, unless the user sets one)
       equity at exit   = exit EV - debt + cash
       money multiple   = equity at exit / equity at entry
       IRR              = money multiple ^ (1 / years) - 1
   (No dividends are paid before the exit, so this IRR is exact.)
4. Where the return comes from (value creation bridge)
       equity at exit - equity at entry
         = EBITDA growth       (EBITDA exit - EBITDA entry) x entry multiple
         + multiple expansion  (exit multiple - entry multiple) x EBITDA exit
         + debt paydown        net debt at entry - net debt at exit
         - transaction fees

The fund wants a high return (IRR) because the investment is risky. The higher
the price it pays, the lower its IRR. So we turn the question around: what is
the HIGHEST price at which the fund still earns its target IRR? We find it by
bisection (see solve_entry_value).

THE BAR
    low  = highest price for an IRR of 25% (a demanding fund)
    high = highest price for an IRR of 20%
    mid  = highest price for an IRR of 22.5%
The LBO bar is often the lowest bar: it is the value for a financial buyer who
cannot save costs by merging the company with another one (no synergies).

HOW TO READ THIS FILE
    1. lbo_returns(entry_value, ...)     the whole deal for ONE entry price:
                                         sources and uses, debt schedule, exit, IRR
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

# Transaction fees, in % of the purchase price (EV). The fund pays them on
# top of the price, so they are part of its equity but do not buy anything.
TRANSACTION_FEES = 0.02

# Cash sweep: the share of the free cash flow that repays debt each year
# (1.0 = 100%: all of it, nothing piles up as cash). The user can set every
# year on its own (assumption "sweep_path", the sliders on the LBO tab).
CASH_SWEEP = 1.0

# How many years the fund owns the company (the user can choose 3 to 10).
HOLDING_YEARS = 5

# Target IRRs of the fund: 25% gives the low end of the bar, 20% the high end.
TARGET_IRR_LOW_VALUE = 0.25
TARGET_IRR_HIGH_VALUE = 0.20

# Interest on the LBO debt = risk-free rate + 4%. LBO debt is risky
# ("leveraged loans"), so it costs much more than government bonds.
DEBT_SPREAD = 0.04

# The bisection searches entry prices between the debt and this multiple of EBITDA.
MAX_ENTRY_MULTIPLE = 100.0
BISECTION_STEPS = 100


# ---------------------------------------------------------------------------
# 1. The whole deal for one entry price
# ---------------------------------------------------------------------------

def lbo_returns(entry_value, entry_ebitda, rows, settings):
    """The fund's deal if it pays entry_value (EV) for the company.

    rows: the operating forecast (dcf.operating_forecast()["rows"]).
    settings: leverage_multiple, transaction_fees, sweep_path, holding_years, interest_rate, tax_rate, exit_multiple.
    Returns a dict with irr (None if the fund puts in no equity), the sources
    and uses, the debt schedule, the exit and the value creation bridge.
    """
    # --- 1. Sources and uses ---------------------------------------------------
    fees = settings["transaction_fees"] * entry_value
    debt_at_entry = settings["leverage_multiple"] * entry_ebitda
    equity_in = entry_value + fees - debt_at_entry
    if equity_in <= 0:
        return {"irr": None, "equity_in": equity_in, "schedule": []}

    # --- 2. The debt schedule, year by year ------------------------------------------
    holding_years = settings["holding_years"]
    sweep_path = dcf.fit_path(settings["sweep_path"], holding_years)
    debt = debt_at_entry
    cash = 0.0
    revolver_years = []
    schedule = []
    for row in rows[:holding_years]:
        debt_start = debt
        # Interest on the debt at the start of the year (keeps it simple: no
        # circular calculation with the debt repaid during the year).
        interest = debt_start * settings["interest_rate"]
        # Unlike the DCF, the taxes are on the profit AFTER interest: the
        # interest really is paid by this company (the "tax shield" of debt).
        profit_before_tax = row["ebit"] - interest
        taxes = max(profit_before_tax, 0.0) * settings["tax_rate"]
        free_cash_flow = row["ebitda"] - interest - taxes - row["capex"] - row["nwc_increase"]

        # The cash sweep of this year repays debt (never more than the debt that is left).
        cash_sweep = sweep_path[row["year"] - 1]
        borrowed = 0.0
        if free_cash_flow >= 0:
            repayment = min(cash_sweep * free_cash_flow, debt_start)
            cash = cash + free_cash_flow - repayment
        else:
            # A negative free cash flow: first the cash in the company, then the
            # revolving credit line (new debt).
            repayment = 0.0
            from_cash = min(cash, -free_cash_flow)
            cash = cash - from_cash
            borrowed = -free_cash_flow - from_cash
            if borrowed > 0:
                revolver_years.append(row["year"])
        debt = debt_start - repayment + borrowed

        schedule.append({
            "year": row["year"], "revenue": row["revenue"], "ebitda": row["ebitda"],
            "ebitda_margin": row["ebitda_margin"], "ebit": row["ebit"],
            "debt_start": debt_start, "interest": interest, "profit_before_tax": profit_before_tax,
            "taxes": taxes, "capex": row["capex"], "nwc_increase": row["nwc_increase"],
            "free_cash_flow": free_cash_flow, "cash_sweep": cash_sweep, "repayment": repayment,
            "borrowed": borrowed, "debt_end": debt, "cash_end": cash,
            "debt_to_ebitda": debt / row["ebitda"] if row["ebitda"] > 0 else np.nan,
            "net_debt_to_ebitda": (debt - cash) / row["ebitda"] if row["ebitda"] > 0 else np.nan,
            "interest_cover": row["ebitda"] / interest if interest > 0 else np.nan,
        })

    # --- 3. Exit -----------------------------------------------------------------------
    # Sold at the same EV/EBITDA multiple as the entry, unless the user set an exit multiple.
    entry_multiple = entry_value / entry_ebitda
    exit_multiple = settings["exit_multiple"]
    if exit_multiple is None:
        exit_multiple = entry_multiple
    exit_ebitda = rows[holding_years - 1]["ebitda"]
    exit_value = exit_multiple * exit_ebitda
    equity_out = exit_value - debt + cash
    if equity_out <= 0:
        irr = -1.0                                           # the fund loses everything
    else:
        irr = (equity_out / equity_in) ** (1 / holding_years) - 1

    # --- 4. Where the return comes from (value creation bridge) -------------------------
    # The four parts add up exactly to equity at exit - equity at entry.
    bridge = {
        "ebitda_growth": (exit_ebitda - entry_ebitda) * entry_multiple,
        "multiple_change": (exit_multiple - entry_multiple) * exit_ebitda,
        "debt_paydown": debt_at_entry - (debt - cash),
        "fees": -fees,
    }

    return {"irr": irr, "money_multiple": equity_out / equity_in,
            "entry_value": entry_value, "entry_multiple": entry_multiple, "entry_ebitda": entry_ebitda,
            "fees": fees, "debt_at_entry": debt_at_entry, "equity_in": equity_in,
            "exit_multiple": exit_multiple, "exit_ebitda": exit_ebitda, "exit_value": exit_value,
            "debt_at_exit": debt, "cash_at_exit": cash, "equity_out": equity_out,
            "schedule": schedule, "bridge": bridge, "revolver_years": revolver_years}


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
    # Lowest possible price: the fund puts in almost no equity (the debt and a
    # tiny bit more pay for the price and the fees), so its IRR is huge, unless
    # the company cannot carry the debt.
    # (At least 0.01x EBITDA of debt, so that a buyout without debt still has a
    # price where the fund puts in some equity and the IRR can be computed.)
    debt = max(settings["leverage_multiple"], 0.01) * entry_ebitda
    low = debt / (1 + settings["transaction_fees"]) * 1.000001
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
    # The yearly growth and margins the user set go on with their last value.
    holding_years = int(assumptions.get("holding_years", HOLDING_YEARS))
    lbo_assumptions = dict(assumptions)
    lbo_assumptions["forecast_years"] = max(int(assumptions.get("forecast_years", dcf.FORECAST_YEARS)),
                                            holding_years)
    forecast = dcf.operating_forecast(inputs, lbo_assumptions)
    rows = forecast["rows"]
    risk_free_rate = assumptions.get("risk_free_rate", inputs["risk_free_rate"])
    settings = {
        "leverage_multiple": assumptions.get("leverage_multiple", LEVERAGE_MULTIPLE),
        "transaction_fees": assumptions.get("transaction_fees", TRANSACTION_FEES),
        # The cash sweep of every year: the user's yearly sliders, else the same share every year.
        "sweep_path": assumptions.get("sweep_path", [assumptions.get("cash_sweep", CASH_SWEEP)]),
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
    details["forecast"] = forecast              # for the yearly sliders on the LBO tab
    details["default_cash_sweep"] = assumptions.get("cash_sweep", CASH_SWEEP)
    details["target_irrs"] = {"low": target_low_value, "mid": target_mid, "high": target_high_value}
    details["entry_values"] = values
    details["entry_multiples"] = {}
    for label in values:
        details["entry_multiples"][label] = values[label] / entry_ebitda
    if details["revolver_years"]:
        years_text = ", ".join(str(year) for year in details["revolver_years"])
        warnings.append(f"In year {years_text} the free cash flow is negative, so the company borrows the "
                        f"difference on its credit line.")
    exit_text = "the entry multiple"
    if settings["exit_multiple"] is not None:
        exit_text = f"{settings['exit_multiple']:.1f}x EBITDA"
    explanation = (f"The highest price a private equity fund could pay, if it borrows "
                   f"{settings['leverage_multiple']:.1f}x EBITDA, pays {settings['transaction_fees']:.0%} fees, "
                   f"repays debt with the free cash flow (cash sweep) and sells after {settings['holding_years']} years at {exit_text}. "
                   f"Low end: {target_low_value:.0%} IRR, high end: {target_high_value:.0%} IRR.")
    return {"name": name, "low": values["low"], "mid": values["mid"], "high": values["high"],
            "explanation": explanation, "details": details, "warning": " ".join(warnings) or None}
