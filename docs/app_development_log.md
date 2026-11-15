# App development log

This log shows how the Streamlit app was built: what we did in each step,
why, and what we decided. It has the same format as
[ml_learning_log.md](ml_learning_log.md) (the ML part). The current structure
of the app is described in [streamlit_app.md](streamlit_app.md).

The app is built with the help of Claude Code (an AI coding assistant); every
new file carries an AI notice at the top (see the course rules on AI use).

## Summary

| # | Step | What was done | Decision |
|---|---|---|---|
| A0 | Preparation | Own branch `streamlit-app`; missing packages installed; the model functions tested | Work only on the branch, `main` stays untouched |
| A1 | Frame of the app | `app.py` with title, problem statement, sidebar and 6 tabs with placeholders; one file per tab in `ui/` | One page with tabs; Football Field first; one file per tab |
| A2 | Company selection | Region filter + searchable company list in the sidebar; the chosen company is handed to every tab; database cached | Apple at start; banks and insurers stay in the list with a warning |

## Chronological log

### A0: Preparation

**What we did.** Created the branch `streamlit-app` from the current `main`,
so the app can be developed without changing `main`; it is merged later via
a pull request. Installed the missing packages from `requirements.txt`
(`streamlit`, `yfinance`, `lxml`).

**Problem found.** The saved models were created with scikit-learn 1.9.1;
with 1.9.0 installed, loading them gave many `InconsistentVersionWarning`s.
Installing scikit-learn 1.9.1 removed them. (`requirements.txt` does not pin
the version; worth discussing with the team before deployment.)

**Test of the functions the app will use.** Both models work:

| Company | Growth forecast (3y, per year) | EV/EBITDA: peer median -> adjusted (range) | Relevered beta |
|---|---|---|---|
| Apple (AAPL) | 7.5% (0.2% to 13.2%) | 18.5x -> 20.4x (15.3x to 27.9x) | 1.12 |
| Nestle (NESN.SW) | -0.8% (-6.5% to 6.4%) | 13.5x -> 13.2x (9.9x to 18.0x) | 0.53 |

`adjusted_multiple()` already returns everything a tab needs: `low` / `high`
(the bar), `peers` (peer list), `contributions` (waterfall) and `warnings`.
The **first** call takes about 11 seconds (it loads the text model), later
calls are instant, so the app must cache the models.

### A1: Frame of the app

**What we did.** `app.py` with the page settings, the title and a short
problem statement (course requirement 1), a sidebar for the input
(placeholder) and six tabs. Each tab is filled by a `render()` function in
its own file in `ui/`. All tabs show a placeholder for now.

**Decisions** (details and reasons in [streamlit_app.md](streamlit_app.md)):

* One page with tabs instead of several pages.
* Tab order: Football Field, Overview, Growth (ML), Multiples (ML), DCF, LBO.
* One file per tab in `ui/` instead of one long `app.py`.
* An AI notice comment at the top of every new file.

### A2: Company selection

**What we did.** The sidebar now has a region filter (All / US / Europe /
Switzerland) and a searchable list of all 2,245 companies ("Name (TICKER)").
`select_company()` in the new file `ui/sidebar.py` returns the chosen
company as a dict (one row of `companies.csv`), and `app.py` hands it to
every tab (`render(company)`). The Overview tab already shows name, ticker,
sector, industry and region, so it is visible that the selection arrives.
The new file `ui/data.py` loads the database once and caches it
(`@st.cache_data`), because Streamlit reruns the whole script on every click.

**Decisions.**

* Apple (AAPL) is selected when the app opens (also the example in the model docs).
* Banks and insurers (262 companies) stay in the list, with a warning in the
  sidebar instead of hiding them.

**Test.** Run with Streamlit's test tool (`streamlit.testing.v1.AppTest`):
no errors; Apple at start; filter "Switzerland" leaves 204 companies; UBS
shows the bank warning; Nestle shows Consumer Defensive / Packaged Foods /
Switzerland without a warning.
