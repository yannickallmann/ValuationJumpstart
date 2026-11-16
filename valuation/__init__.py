"""
valuation - the valuation methods of the football field.

Read the files in this order:

    1. inputs.py           everything we need to know about ONE company, in one dict
                           (from the database, or typed in for a private company)
    2. market_bars.py      52-week range, industry EV/EBITDA, ML-adjusted EV/EBITDA
    3. dcf.py              discounted cash flow: forecast, WACC, terminal value,
                           sensitivity table, ML growth range
    4. lbo.py              leveraged buyout: the highest price for a 20-25% IRR
    5. football_field.py   puts all bars together: football_field(ticker)
    6. screener.py         a table of all companies to find cheap, good ones
                           (value investing); saved in data/screener.csv

All bars are Enterprise Value in the company's reporting currency.
Explanation with the formulas: docs/valuation.md.
"""
