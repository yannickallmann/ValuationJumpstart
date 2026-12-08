# AI notice: Created with the assistance of Claude Code (Anthropic).
# Reviewed and adapted by the project team.
"""
football_field.py - all valuation methods of one company as bars of a "football field".

A football field chart shows the value of a company according to several
methods as horizontal bars next to each other. Each bar is a RANGE (low to
high) with a marker (mid), because every method depends on assumptions. Where
the bars overlap, the methods agree.

All bars are ENTERPRISE VALUE (the value of the whole business, before debt)
in the company's reporting currency, so they can be compared directly.

    from valuation.football_field import football_field
    bars = football_field("NESN.SW")
    bars = football_field(inputs={...private company...})        # see valuation/inputs.py
    bars = football_field("NESN.SW", assumptions={"equity_risk_premium": 0.06})
    bars = football_field("NESN.SW", assumptions={"peer_tickers": ("ULVR.L", "BN.PA")})   # own peers

Each bar: {"name", "low", "high", "mid", "explanation", "details", "warning"}.
"explanation" is one or two sentences on how the range was computed. A bar that
cannot be computed (e.g. negative EBITDA, or the 52-week bar of a private
company) has low / mid / high = None and a "warning" text.

From the command line (prints the bars):

    python -m valuation.football_field AAPL NESN.SW

HOW TO READ THIS FILE
    football_field() builds the bars in 7 numbered steps:
        1. the inputs                      inputs.py
        2. banks and insurers: no EV bars
        3. 52-week range                   market_bars.py
        4. industry and ML multiple        market_bars.py
        5. DCF (two bars)                  dcf.py
        6. LBO                             lbo.py
        7. analyst price targets           market_bars.py
    print_football_field() prints a table (command line).
"""

import sys

from valuation import dcf
from valuation import lbo
from valuation import market_bars
from valuation.inputs import complete_inputs, inputs_from_database

# The bars in the order of the chart (names used when a bar cannot be computed;
# the multiple bars name the multiple they use, e.g. "Industry EV/EBITDA ...").
BAR_NAMES = [
    "52-week trading range",
    "Industry multiple (peer quartiles)",
    "Adjusted multiple (ML, experimental)",
    "DCF (WACC +/- 1pp, growth +/- 0.5pp)",
    "DCF with ML growth uncertainty (10%-90%)",
    "LBO (IRR 20%-25%)",
    "Analyst price targets (12 months)",       # last in the list, so the other positions stay the same
]

# Errors that mean "the data of this company does not allow this method"
# (e.g. a missing number). They become a warning instead of crashing the app.
DATA_ERRORS = (ValueError, KeyError, TypeError, ZeroDivisionError)


def no_progress(text):
    """The default for the progress argument of football_field: do nothing."""


def football_field(ticker=None, inputs=None, assumptions=None, progress=no_progress):
    """The list of bars for a listed company (ticker) or a private one (inputs dict).

    progress: a function that is called with a short text before each step
    (the app shows these texts while the user waits).
    """
    if assumptions is None:
        assumptions = {}

    # --- 1. The inputs ---------------------------------------------------------
    progress("Reading the figures of the company")
    if ticker is not None:
        inputs = inputs_from_database(ticker)
    elif inputs is None:
        raise ValueError("Give a ticker or an inputs dict.")
    inputs = complete_inputs(inputs)

    # --- 2. Banks and insurers ---------------------------------------------------
    # For a bank, debt and deposits are its raw material, not financing, so
    # "enterprise value" and EBITDA mean nothing. They are valued with P/E or
    # P/B instead (not part of this project).
    if inputs["is_bank_or_insurance"]:
        bars = []
        for name in BAR_NAMES:
            bars.append(market_bars.warning_bar(
                name, "Bank or insurer: enterprise value methods are not meaningful (use P/E or P/B)."))
        return bars

    bars = []
    # --- 3. 52-week range ----------------------------------------------------------
    progress("52-week range of the share price")
    try:
        bars.append(market_bars.week52_bar(inputs))
    except DATA_ERRORS as error:
        bars.append(market_bars.warning_bar(BAR_NAMES[0], f"Could not be computed: {error}"))

    # --- 4. Industry multiple and ML-adjusted multiple ------------------------------
    progress("Finding the industry peers and their multiples (the first valuation also loads "
             "the database and the ML models: about a minute)")
    try:
        bars.append(market_bars.industry_multiple_bar(inputs, assumptions))
    except DATA_ERRORS as error:
        bars.append(market_bars.warning_bar(BAR_NAMES[1], f"Could not be computed: {error}"))
    progress("ML model: the most similar companies and the adjusted multiple")
    try:
        bars.append(market_bars.ml_multiple_bar(inputs, assumptions))
    except DATA_ERRORS as error:
        bars.append(market_bars.warning_bar(BAR_NAMES[2], f"Could not be computed: {error}"))

    # --- 5. DCF (two bars) ----------------------------------------------------------
    progress("DCF: growth forecast (ML), discount rate, cash flows, sensitivity table")
    try:
        bars.extend(dcf.dcf_bars(inputs, assumptions))
    except DATA_ERRORS as error:
        bars.append(market_bars.warning_bar(BAR_NAMES[3], f"Could not be computed: {error}"))
        bars.append(market_bars.warning_bar(BAR_NAMES[4], f"Could not be computed: {error}"))

    # --- 6. LBO -----------------------------------------------------------------------
    progress("LBO: the highest price for a 20-25% return")
    try:
        bars.append(lbo.lbo_bar(inputs, assumptions))
    except DATA_ERRORS as error:
        bars.append(market_bars.warning_bar(BAR_NAMES[5], f"Could not be computed: {error}"))

    # --- 7. Analyst price targets (a cross-check from outside) -----------------------
    progress("Analyst price targets")
    try:
        bars.append(market_bars.analyst_targets_bar(inputs))
    except DATA_ERRORS as error:
        bars.append(market_bars.warning_bar(BAR_NAMES[6], f"Could not be computed: {error}"))
    return bars


# ---------------------------------------------------------------------------
# Printing (command line)
# ---------------------------------------------------------------------------

def print_football_field(bars, title, currency, market_value=None):
    """One line per bar: low, mid, high (in billions, or millions below 10 billion)."""
    largest = 0.0
    for bar in bars:
        if bar["high"] is not None:
            largest = max(largest, abs(bar["high"]))
    if largest >= 1e10:
        divisor, unit = 1e9, "bn"
    else:
        divisor, unit = 1e6, "m"

    print(f"\n{title}  (Enterprise Value, {currency} {unit})")
    if market_value is not None:
        print(f"  market EV today: {market_value / divisor:,.1f}")
    print(f"  {'bar':42s} {'low':>10s} {'mid':>10s} {'high':>10s}")
    for bar in bars:
        if bar["low"] is None:
            print(f"  {bar['name']:42s} {'-':>10s} {'-':>10s} {'-':>10s}")
        else:
            print(f"  {bar['name']:42s} {bar['low'] / divisor:10,.1f} {bar['mid'] / divisor:10,.1f} "
                  f"{bar['high'] / divisor:10,.1f}")
        if bar["warning"]:
            print(f"  {'':42s} warning: {bar['warning']}")


if __name__ == "__main__":
    for name in sys.argv[1:] or ["AAPL", "NESN.SW"]:
        try:
            company = inputs_from_database(name)
        except ValueError as error:
            print(f"{name}: {error}")
            continue
        print_football_field(football_field(name), f"{name} {company['name']}", company["currency"],
                             company["enterprise_value"])
