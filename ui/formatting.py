# AI notice: Created with the assistance of Claude Code (Anthropic, Claude Opus 5.5).
# Reviewed and adapted by the project team.
"""
formatting.py - small helpers that turn numbers into readable text for the app.

    fmt_money(478_834_000_000, "USD")   -> "USD 478.8 bn"
    fmt_money(65_000_000, "EUR")        -> "EUR 65.0 m"
    fmt_pct(0.358)                      -> "35.8%"
    fmt_multiple(18.52)                 -> "18.5x"
    money_scale(478_834_000_000)        -> (1e9, "bn")   for chart axes
    fmt_about(3_241)                    -> "about 3,200" (a count for texts)
    is_number(float("nan"))             -> False
    exchange_name("Swiss")              -> "SIX Swiss Exchange"
    plain_markdown("Cost: $5")          -> the same text, shown as it is by st.markdown

Missing values (None or NaN) are shown as "n/a" everywhere, so a missing
number never appears as "nan" in the app.
"""

import pandas as pd

# Yahoo Finance stores short exchange codes (column "exchange" of companies.csv),
# e.g. "Swiss" or "NasdaqGS". These are the names people know.
EXCHANGE_NAMES = {
    "Amsterdam": "Euronext Amsterdam",
    "Athens": "Athens Stock Exchange",
    "Brussels": "Euronext Brussels",
    "Cboe US": "Cboe US",
    "Copenhagen": "Nasdaq Copenhagen",
    "EBS": "SIX Swiss Exchange",
    "Helsinki": "Nasdaq Helsinki",
    "Irish": "Euronext Dublin",
    "LSE": "London Stock Exchange",
    "Lisbon": "Euronext Lisbon",
    "MCE": "Bolsa de Madrid",
    "Milan": "Borsa Italiana",
    "NCM": "Nasdaq",
    "NMS": "Nasdaq",
    "NYQ": "NYSE",
    "NYSE": "NYSE",
    "NYSE American": "NYSE American",
    "NasdaqCM": "Nasdaq",
    "NasdaqGM": "Nasdaq",
    "NasdaqGS": "Nasdaq",
    "Oslo": "Oslo Stock Exchange",
    "Paris": "Euronext Paris",
    "Stockholm": "Nasdaq Stockholm",
    "Swiss": "SIX Swiss Exchange",
    "TXSE": "Texas Stock Exchange",
    "Vienna": "Vienna Stock Exchange",
    "Warsaw": "Warsaw Stock Exchange",
    "XETRA": "Xetra (Frankfurt)",
}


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


def fmt_about(count):
    """A rough count for texts, rounded down to hundreds: 3,241 -> "about 3,200".
    Texts use it instead of a typed number, which would be wrong after a data update."""
    if not is_number(count) or count < 100:
        return "many"
    return f"about {int(count) // 100 * 100:,}"


def money_scale(largest_value):
    """Divisor and unit so that amounts are shown in billions ('bn') or millions ('m').

    Used for chart axes: all values of one chart are divided by the same
    number, chosen by the largest value of the chart.
    """
    if is_number(largest_value) and abs(largest_value) >= 1e9:
        return 1e9, "bn"
    return 1e6, "m"


def exchange_name(code):
    """The usual name of a stock exchange, e.g. 'Swiss' -> 'SIX Swiss Exchange' ('n/a' if missing).
    A code that is not in EXCHANGE_NAMES (e.g. after a data update) is shown as it is."""
    if not isinstance(code, str) or not code.strip():
        return "n/a"
    if code in EXCHANGE_NAMES:
        return EXCHANGE_NAMES[code]
    return code


def plain_markdown(text):
    """A text shown exactly as it is with st.markdown: characters that Markdown would
    read as formatting (e.g. '*' for bold, '$' for formulas) get a backslash in front.
    Used for texts from our database, such as the business description."""
    if not isinstance(text, str):
        return ""
    result = text.replace("\\", "\\\\")
    for character in "`*_[]#$<>|~":
        result = result.replace(character, "\\" + character)
    return result
