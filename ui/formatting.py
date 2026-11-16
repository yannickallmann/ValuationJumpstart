# AI notice: Created with the assistance of Claude Code (Anthropic, Claude Opus 5.5).
# Reviewed and adapted by the project team.
"""
formatting.py - small helpers that turn numbers into readable text for the app.

    fmt_money(478_834_000_000, "USD")   -> "USD 478.8 bn"
    fmt_money(65_000_000, "EUR")        -> "EUR 65.0 m"
    fmt_pct(0.358)                      -> "35.8%"
    fmt_multiple(18.52)                 -> "18.5x"
    money_scale(478_834_000_000)        -> (1e9, "bn")   for chart axes
    is_number(float("nan"))             -> False

Missing values (None or NaN) are shown as "n/a" everywhere, so a missing
number never appears as "nan" in the app.
"""

import pandas as pd


def is_number(value):
    """True for a real number; False for None and NaN ("not a number" = missing in pandas)."""
    return value is not None and not pd.isna(value)


def fmt_money(value, currency=""):
    """An amount of money as text in billions ('bn') or millions ('m'), e.g. 'USD 478.8 bn'."""
    if not is_number(value):
        return "n/a"
    prefix = f"{currency} " if currency else ""
    if abs(value) >= 1e9:
        return f"{prefix}{value / 1e9:,.1f} bn"
    return f"{prefix}{value / 1e6:,.1f} m"


def fmt_pct(value, signed=False):
    """A decimal share as percent text, e.g. 0.358 -> '35.8%' (with '+' if signed)."""
    if not is_number(value):
        return "n/a"
    return f"{value:+.1%}" if signed else f"{value:.1%}"


def fmt_multiple(value):
    """A multiple as text, e.g. 18.52 -> '18.5x'."""
    return f"{value:.1f}x" if is_number(value) else "n/a"


def money_scale(largest_value):
    """Divisor and unit so that amounts are shown in billions ('bn') or millions ('m').

    Used for chart axes: all values of one chart are divided by the same
    number, chosen by the largest value of the chart.
    """
    if is_number(largest_value) and abs(largest_value) >= 1e9:
        return 1e9, "bn"
    return 1e6, "m"
