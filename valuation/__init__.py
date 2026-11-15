# AI notice: Created with the assistance of Claude Code (Anthropic, Claude Opus 5.5).
# Reviewed and adapted by the project team.
"""
valuation - the valuation methods of the football field.

Every method computes a RANGE of enterprise values (a low and a high value)
and returns it as a Bar (see football_field.py). The app (ui/) only displays
the bars; it does not compute anything itself. So a new method (DCF, LBO)
only needs a function that returns a Bar.

    football_field.py   the Bar format and the bars that exist today:
                        52-week range, industry multiple, ML-adjusted multiple
    (planned) dcf.py    discounted cash flow
    (planned) lbo.py    leveraged buyout
"""
