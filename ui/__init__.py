# AI notice: Created with the assistance of Claude Code (Anthropic, Claude Opus 5.5).
# Reviewed and adapted by the project team.
"""
ui - the parts of the Streamlit app (one file per screen part or tab).

app.py decides which screen is shown (start, listed company, private company,
screener) and calls the functions of the files here:

    pick_company.py         listed company, step 1: choose the company
    private_company.py      private company, step 1: the form; and the Inputs tab
    tab_screener.py         the screener: criteria with switches, and the table
    assumptions.py          the assumptions: baselines with their source, the page
                            to change them, and the sliders on the result tabs
    style.py                colours, CSS and small text helpers (the look)
    data_update.py          the Data box at the bottom of the sidebar: how old the
                            data is, and the menu that downloads new data

The result of a valuation is shown in tabs, one file per tab:

    tab_football_field.py   the football field chart (main result)
    tab_overview.py         key figures of the company
    tab_growth.py           revenue growth forecast (ML model, ml/predict_growth.py)
    tab_multiples.py        peer median + ML-adjusted multiple (ml/predict_peer.py)
    tab_dcf.py              discounted cash flow (valuation/dcf.py)
    tab_lbo.py              leveraged buyout (valuation/lbo.py)

    data.py                 loading and caching of data, ML results and the valuation
    formatting.py           numbers as readable text

The tabs only DISPLAY results. All valuation numbers come from the package
valuation/ (one call of football_field() per company and assumptions).
"""
