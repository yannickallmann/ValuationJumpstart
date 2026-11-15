# Streamlit app

The app is the part the user sees. It brings together the data pipeline and
the ML models and shows the result as a **football field**: the value of a
company according to several methods, as horizontal bars next to each other.

This document describes **how the app is built now**. How we got there, step
by step, is in [app_development_log.md](app_development_log.md).

**Status:** frame (title, sidebar, tabs), the selection of a listed company
in the sidebar, and the Growth tab with the ML growth forecast. The Overview
tab shows who the company is; the other tabs are still placeholders. The
other results and the manual input for private companies are added in the
next steps.

## How to start the app

From the project folder (after `pip install -r requirements.txt`, see the
README):

```bash
streamlit run app.py
```

Streamlit prints a local address (usually http://localhost:8501) and opens
the app in the browser.

## How Streamlit works (in short)

A Streamlit app is a normal Python script. Every time the user changes
something on the page (picks a company, moves a slider), Streamlit runs the
**whole script again from top to bottom** and redraws the page. So there are
no "buttons with callbacks" to program: the page is simply rebuilt with the
new inputs. Slow steps (loading the database and the models) will be cached,
so they only run once.

## Structure of the page

One page with a sidebar and tabs:

| Area | Content |
|---|---|
| Title | Name of the app and the problem it solves |
| Sidebar (left) | Input: region filter and the list of listed companies (search by typing); later also the manual input for a private company |
| Tab "Football Field" | The main result: one bar per valuation method (Enterprise Value) |
| Tab "Overview" | Key figures of the company |
| Tab "Growth (ML)" | Revenue growth forecast of the growth model |
| Tab "Multiples (ML)" | Peer median and ML-adjusted multiple, waterfall, peer list |
| Tab "DCF" | Discounted cash flow (module not built yet) |
| Tab "LBO" | Leveraged buyout (module not built yet) |

## Files

| File | Role |
|---|---|
| `app.py` | Page frame: settings, title, sidebar, tabs. Gets the chosen company from the sidebar and hands it to `render(company)` of each tab file |
| `ui/__init__.py` | Marks `ui/` as a package and lists the tab files |
| `ui/data.py` | Loads the company database, the growth forecast per company and the growth model report, each only once (`@st.cache_data`) |
| `ui/sidebar.py` | `select_company()`: region filter + company list; returns the chosen company (one row of `companies.csv` as a dict); warning for banks and insurers |
| `ui/tab_football_field.py` | Football Field tab |
| `ui/tab_overview.py` | Overview tab (name, ticker, sector, industry, region) |
| `ui/tab_growth.py` | Growth tab: forecast and range, revenue chart, 5-year growth path, explanation (uses `ml/predict_growth.py`) |
| `ui/tab_multiples.py` | Multiples tab (will use `ml/predict_peer.py`) |
| `ui/tab_dcf.py` | DCF tab (placeholder) |
| `ui/tab_lbo.py` | LBO tab (placeholder) |

## Design decisions

| Decision | Choice | Reason |
|---|---|---|
| One page or several pages | One page with tabs | Matches the original plan ("one tab per method"); the input in the sidebar stays visible; the whole flow can be shown in one go in the demo video |
| Order of the tabs | Football Field, Overview, Growth, Multiples, DCF, LBO | Main result first; then the details in the order they build on each other (growth feeds the multiples and the DCF, the multiple can be the exit multiple of the LBO) |
| One file or several | `app.py` for the frame + one file per tab in `ui/` | Each file stays short and easy to follow; a new method (e.g. DCF) only needs its own tab file, so team members do not edit the same file |
| Folder name `ui/` (not `app/`) | `ui/` | A folder `app/` next to the file `app.py` can confuse Python imports |
| AI notice | A comment at the top of every new file | Course rule: AI-generated code must be cited in the source code (wording may still change) |
| Company selection | One list with search (`st.selectbox`), entries "Name (TICKER)" | With about 2,250 companies, typing a few letters is the fastest way to find one |
| Region filter | Optional filter All / US / Europe / Switzerland above the list | Shorter list; shows that the database covers three regions |
| Company at start | Apple (AAPL) | The user sees a result right away; Apple is also the example used in the model docs |
| Banks and insurers | In the list, with a warning in the sidebar | Hiding them would confuse a user who searches for e.g. UBS; the warning explains that EV multiples and a cash flow DCF do not fit them |
| Growth chart | Revenue in money (past: solid line; forecast: dashed line; 10%-90% range: shaded band); the growth rates in % as key figures above, as a row below and on mouse-over | Money shows what the growth means (how big the company gets, how the forecast continues the past, how wide the uncertainty is); the model docs ask to show the range |
| Overriding the forecast | Not yet | Only useful once the DCF exists (then a changed growth rate changes a value) |
| Model explanation | One line visible, details in a folded box ("How does the model work?") | Keeps the tab clean, but the method and its test result are one click away |
| Test numbers in the explanation | Read from `models/growth_model_report.json` | They stay correct when the model is retrained |

## The Growth tab

`growth_forecast(ticker)` (in `ui/data.py`) calls `inputs_from_database`
and `predict_growth` of `ml/predict_growth.py` and caches the result per
company. The tab shows:

1. **Key figures:** the forecast (average yearly growth of the next 3 years)
   and the low / high end of the range (10% / 90% quantile, calibrated so
   that about 80% of real values fall inside).
2. **Revenue chart:** the reported revenue of the last (up to) 4 fiscal years
   and the projected revenue of the next 5 years. The projection applies the
   growth path of the model: years 1-3 at the forecast, years 4-5 fading
   towards 2%. The band uses the same rule for the low and high end.
3. **Growth path:** the growth rate of each of the 5 forecast years (the
   input the DCF will use).
4. **Explanation** (folded): what the model predicts, which inputs it uses,
   and its error on the strictest test (new companies, later years) compared
   with the sector median.

Special cases: if the model returns a warning (bank or insurer, only one
year of revenue so the sector median is used), it is shown at the top of the
tab. If a company has no revenue in the database, the tab shows a message
instead of a forecast.

## How the chosen company reaches the tabs

`select_company()` (in `ui/sidebar.py`) returns the chosen company as a
dict, one row of `companies.csv` (`company["ticker"]`, `company["name"]`,
`company["sector"]`, ...). `app.py` hands this dict to every tab:
`tab_overview.render(company)`, `tab_growth.render(company)`, ... So all tabs
always show the same company, and a tab file never has to know how the
company was chosen. When the manual input for a private company is added,
it will deliver the same kind of dict.

Note on the region filter: if the selected company is not in the filtered
list (e.g. Apple with the filter "Switzerland"), the first company of the
list is selected.

## Interface to the valuation modules

Each valuation method gives its bar to the football field as a **low and a
high Enterprise Value** (as planned for all modules: data, ML, DCF, LBO). The
exact form is defined when the football field is built.
