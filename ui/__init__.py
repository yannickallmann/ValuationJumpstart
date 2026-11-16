# AI notice: Created with the assistance of Claude Code (Anthropic, Claude Opus 5.5).
# Reviewed and adapted by the project team.
"""
ui - the parts of the Streamlit app (one file per tab).

app.py builds the page frame (title, sidebar, tabs) and calls the render()
function of each file here to fill its tab:

    tab_football_field.py   the football field chart (main result)
    tab_overview.py         key figures of the company
    tab_growth.py           revenue growth forecast (ML model, ml/predict_growth.py)
    tab_multiples.py        peer median + ML-adjusted multiple (ml/predict_peer.py)
    tab_dcf.py              discounted cash flow (valuation/dcf.py)
    tab_lbo.py              leveraged buyout (valuation/lbo.py)

    sidebar.py              the company selection
    assumptions.py          the editable valuation assumptions (sidebar)
    data.py                 loading and caching of data, ML results and the valuation
    formatting.py           numbers as readable text

The tabs only DISPLAY results. All valuation numbers come from the package
valuation/ (one call of football_field() per company and assumptions).
"""
