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
| A3 | Growth tab | Forecast and range, revenue chart (past + 5-year projection with range), growth path, model explanation | Chart in money, growth in % as key figures; no override until the DCF exists |
| A4 | Multiples tab | Switches for multiple and peers, key figures incl. market multiple, waterfall, peer list, model explanation | EV/EBITDA and similar companies by default; switches as buttons (visible in the dark theme); beta and the conversion to enterprise value come later |
| A5 | Overview tab | Financials of the last fiscal year, market figures of today, business description; shared formatting helpers | Fiscal year (not TTM) to match the models; amounts in the reporting currency, price in the trading currency |
| A6 | Football Field | `valuation/` package with the `Bar` interface; three bars (52-week range, industry multiple, ML-adjusted multiple), DCF and LBO as "coming soon"; current EV as a line | Reporting currency; fixed EV/EBITDA rule; computing separated from display, so DCF/LBO only return a `Bar` |
| A7 | Clean-up | Shared formatting helpers used by all tabs; long lines shortened; clearer variable name | No change in behaviour (all values identical before and after) |
| A8 | Documentation for the team | Step-by-step guide to start the app; list of the next steps | Each team member runs the app locally for now; a public link is a later step |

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
Switzerland) and a searchable list of all companies ("Name (TICKER)"; 2,245 at
the time, about 3,200 since the data update of 23 Nov 2026).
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

### A3: Growth tab

**What we did.** The Growth tab now shows the forecast of the ML growth
model for the chosen company: the forecast and its 10%-90% range as key
figures, a chart of the revenue (reported years as a solid line, the next 5
years as a dashed line, the range as a shaded band), the growth rate of each
forecast year, and a folded explanation of the model. The forecast is cached
per company (`growth_forecast` in `ui/data.py`). The test numbers in the
explanation are read from the model report, so they stay correct after a
retraining.

**Decisions.**

* The chart shows revenue in money, not growth rates: it shows what the
  growth means and how wide the uncertainty is. The rates in % stay visible
  as key figures, as a row below the chart and on mouse-over.
* No field to override the forecast yet: it only makes sense once the DCF
  uses the growth.

**Test.** `AppTest` with Apple (7.5%, range 0.2% to 13.2%), Nestle (-0.8%),
SAP (5.0%) and UBS (6.2%, with the model's bank warning): no errors. Special
cases: a company without revenue in the database (ABVX.PA) shows a message
instead of a forecast; a company with only one year of revenue (BTRW.L)
shows the sector median with the model's warning.

**Technical note.** `st.plotly_chart(..., use_container_width=True)` is
deprecated in the installed Streamlit version; `width="stretch"` is used
instead.

### A4: Multiples tab

**What we did.** The Multiples tab now shows the peer model for the chosen
company: two switches (multiple and peers), four key figures (peer median,
ML-adjusted multiple, range, market multiple today), a waterfall chart from
the peer median to the adjusted multiple, the peer list and a folded
explanation with the test results read from the model report. The result is
cached per company, multiple and peer method (`peer_multiple` in
`ui/data.py`).

**Decisions and reasons.**

1. *Multiple:* a switch EV/EBITDA (default) / EV/Revenue. EV/EBITDA is the
   classic multiple of the original plan; EV/Revenue is needed for
   loss-making companies, where EV/EBITDA is not meaningful.
2. *Peers:* a switch "Similar companies" (default) / "Same industry".
   Similar companies is the model's default and was better in the strictest
   test (EV/EBITDA error 6.33x vs 7.20x for the industry median). The switch
   lets the user compare with the classic method, and it prepares the
   football field: the bar "Industry multiple" will use the industry peers
   (median and 25%-75% quartiles), the bar "ML multiple" the adjusted
   multiple.
3. *Market multiple:* shown as a fourth key figure for listed companies, so
   the user sees at once whether the market pays more or less than the model
   suggests (e.g. Apple: 30.0x in the market vs 20.3x adjusted).
4. *Waterfall:* a Plotly waterfall with one bar per feature group, the full
   text on mouse-over. The explainable adjustment is the core of the peer
   model, so it gets a prominent chart.
5. *Beta:* not shown here, but later in the DCF tab, where it is used (the
   discount rate).
6. *Conversion to enterprise value:* not done here, but in the Football
   Field step, so the conversion (multiple x EBITDA or revenue) happens in
   one place for all bars.
7. *Look of the switches:* the first version used radio buttons. When the
   app was viewed in the dark theme, the small radio circles were hard to
   see. They were replaced by segmented controls (joined buttons, the
   chosen one filled with colour, `required=True` so one option is always
   chosen). Both versions were compared in the browser before deciding; the
   buttons are clearly visible in both themes and are a standard Streamlit
   element, so the style of the app stays the same.

**Observation.** The similarity peers are sometimes surprising: Apple's 8
peers include Disney, Comcast and Verizon next to Amazon, Alphabet and
Microsoft (the text search matches similar words). This is a known
limitation of the peer model (see `ml_peer_adjustment.md`) and the reason
the peer list is shown in the tab.

**Test and fixes.** `AppTest` with Apple (both peer methods, both
multiples), Nestle, PUMA (negative EBITDA) and UBS (bank): no errors. The
test found two problems, both fixed:

* For banks the market multiple is missing and was shown as "nanx"; missing
  values (also NaN) are now shown as "n/a".
* The tip "switch to EV/Revenue" also appeared for banks, because their
  warning also says "not meaningful". The tip now only appears when the
  model itself recommends EV/Revenue (negative EBITDA, e.g. PUMA).

### A5: Overview tab

**What we did.** The Overview tab, which so far only showed name, sector,
industry and region, now also shows the key figures of the company in two
rows: the financials of the last fiscal year (revenue, EBITDA, EBITDA
margin, revenue growth) and the market figures of today (share price,
market cap, net debt, enterprise value), plus the business description
(folded). Every figure has a short help text. A new file
`ui/formatting.py` formats amounts of money ("USD 478.8 bn") and
percentages, and shows missing values as "n/a"; the Football Field will use
it too.

**Decisions and reasons.**

1. *Which figures:* two rows of four. These are exactly the numbers that go
   into the valuation (revenue and EBITDA for the multiples; market cap and
   net debt for the enterprise value); more would make the tab harder to read.
2. *Last fiscal year, not the last twelve months:* both ML models and the
   multiples are built on the last fiscal year, and the football field will
   use the fiscal-year EBITDA. The figures come from `fiscal_year_multiples`
   (`ml/peer_groups.py`), the same function the peer model uses, so the app
   shows the same numbers everywhere. A check for Apple, Nestle, Unilever,
   SAP, PUMA and UBS showed that its fiscal year and revenue match the
   revenue history of the growth model.
3. *Currencies:* amounts in the reporting currency of the company (the
   currency of the statements and of the enterprise value), the share price
   in the trading currency, as quoted on the exchange; both are labelled
   (e.g. Unilever: price in GBP, amounts in EUR).
4. *Business description:* shown, folded away. It explains what the company
   does and is the text the peer model uses to find similar companies.
5. *No history table:* the Growth tab already shows the revenue history as a
   chart.
6. *Sector, industry and region as text:* the first version showed them as
   metric cards (like the numbers). In the browser, long industry names were
   cut with "..." (the longest in the database is "Drug Manufacturers -
   Specialty & Generic"). They are now one line of text, which wraps instead
   of cutting; the cards only show numbers, which is what they are made for.

**Test.** `AppTest` with Apple, Unilever (two currencies), Nestle, PUMA, UBS
(bank: EBITDA and margin "n/a") and ABVX.PA (no financials in the database:
all financials "n/a", negative net debt = more cash than debt): no errors.

### A6: Football Field

**What we did.** The Football Field tab now shows the main result: one
horizontal bar per valuation method, as enterprise value, with the low and
high value at the ends, the calculation on mouse-over and today's enterprise
value as a dashed line. Three bars exist: 52-week range, industry multiple
and ML-adjusted multiple; DCF and LBO are shown as "coming soon". The bars
are computed in a new package `valuation/` (file `football_field.py`); the
tab only collects and draws them.

**Decisions and reasons.**

1. *Bars:* three real bars now, DCF and LBO as placeholders. The comparison
   "classic industry multiple vs ML-adjusted multiple" from the business
   case is visible already. The industry bar follows the original plan:
   25% to 75% quartile of the industry peers' multiples.
2. *Currency:* the reporting currency of the company. EBITDA, debt and
   enterprise value are in this currency, so no extra exchange rate is
   needed; the Overview tab uses the same currency.
3. *Multiple:* a fixed rule, EV/EBITDA, and EV/Revenue only if EV/EBITDA is
   not meaningful. The main result must not depend on the switch in the
   Multiples tab. During the test, PUMA showed that "not meaningful" has two
   cases: the fiscal-year EBITDA is missing or not positive, or it is
   positive but the EBITDA of the last twelve months is negative (then the
   peer model itself recommends EV/Revenue). Both cases use EV/Revenue, and
   a note in the tab names them.
4. *Code structure:* a new package `valuation/`, separate from the display
   in `ui/`, as `ml/` is separate from the app. Every method returns the
   same `Bar` (method, low, high, explanation, available). This implements
   the original plan ("every module delivers a minimum and a maximum value
   to the app"): a DCF or LBO module only needs a function that returns a
   `Bar`, and one line in `collect_bars` (see "Interface to the valuation
   modules" in `streamlit_app.md`).
5. *Labels:* values at both ends of each bar, the calculation on
   mouse-over, so every bar is traceable.

**Problem found before coding.** For about 245 companies (mostly with
several share classes, e.g. Swedish A/B shares), share price x number of
shares in the database does not equal the market cap, because only one
share class is counted. The 52-week range therefore scales today's market
cap with the price ratio (52-week price / today's price) instead of
multiplying the price by the number of shares. A check confirmed that the
enterprise value formula (market cap + debt - cash + minority interests)
matches `enterprise_value` for all companies.

**Added after the test.** A warning in the Football Field tab for banks and
insurers (enterprise value bars are not meaningful for them), so the main
result states this limitation directly and not only in the sidebar.

**Changed after viewing in the browser.** The label "Current EV" was first
written at the top of the dashed line. When today's enterprise value lies
on the right of the chart, Plotly's toolbar (zoom, download) partly hid the
label. The label moved into a legend below the chart ("Current enterprise
value: ..."), plus the value on mouse-over; the line itself stays. The
legend is always at the same place, for every company and any number of
bars, and the toolbar is kept.

**Test.** Bars computed for Apple, Nestle, Unilever, PUMA (EV/Revenue),
UBS (bank warning), ABVX.PA (no revenue: only the 52-week bar) and Atlas
Copco (several share classes); `AppTest`: no errors. Example (Nestle, CHF
bn): 52-week range 237.8 - 281.0, industry multiple 136.0 - 248.2,
ML-adjusted multiple 159.7 - 291.9, today's enterprise value 277.9.

### A7: Clean-up

**What we did.** A clean-up of the app code before sharing it with the
team, without any change in what the app shows:

* The small formatting helpers existed several times (`is_number`, a
  multiple formatter and a percent formatter in the Multiples tab, a
  billions/millions helper in the Growth tab, and the same logic inline in
  the Football Field tab). They now exist once, in `ui/formatting.py`
  (`fmt_multiple` and `money_scale` were added there), and all tabs use them.
* Lines longer than 100 characters were split (the line length the code
  checker of the editor uses).
* The loop variable `bar` in the Football Field tab was renamed to
  `method_bar`: the code checker (pylint) flags `bar` as a typical
  placeholder name, and the longer name says what it is (the bar of one
  valuation method).

**Test.** `AppTest` with Apple, Nestle, PUMA, UBS and ABVX.PA: no errors,
and all football field values identical to before the clean-up (e.g. Nestle
52-week range 237.8 - 281.0, industry multiple 136.0 - 248.2, ML-adjusted
multiple 159.7 - 291.9, CHF bn).

### A8: Documentation for the team

**What we did.** Before sharing the branch with the team, two sections
were added to `streamlit_app.md`: a step-by-step guide "How to start the
app" (download the branch, open a terminal, install the packages, start
the app, with notes for common problems) and "Next steps" (manual input for
private companies, DCF, LBO, pull request, README, deployment).

**Decisions and reasons.**

* *How the team views the app:* each member starts it on their own
  computer for now. A public link (Streamlit Community Cloud) would be
  simpler, but it needs access to the repository settings and a fixed
  scikit-learn version in `requirements.txt`; it is listed as a next step.
* *What is in "Next steps":* only planned work on the app. A separate step
  for warnings was dropped, because the important warnings were already
  added to the tabs while building them.

### A9: DCF, LBO and the valuation package

**What we did.** The branch `streamlit-app` was merged with `main`, where
the valuation package `valuation/` (inputs, market bars, DCF, LBO, football
field) had been built in the meantime. Both had a `valuation/football_field.py`;
the one of `main` was kept, because it computes all six bars in one call.
The app now gets all bars from `valuation_bars(ticker, assumptions)` and
draws them; the DCF and LBO tabs show the details of their bars; a folded
box in the sidebar makes the assumptions editable.

**Decisions and reasons.**

* *One interface instead of two:* the app's `Bar` dataclass was replaced by
  the plain dict of the valuation package (`name, low, mid, high,
  explanation, details, warning`). `mid` adds the base case (a black tick on
  the bar), `details` gives the DCF and LBO tabs everything they show.
* *Two ideas of the app moved into the package:* the 52-week range scales
  today's market cap (correct for companies with several share classes),
  and the multiple bars switch to EV/Revenue when EV/EBITDA is not
  meaningful (EBITDA not positive in the last fiscal year or the last twelve
  months, or the company's own EV/EBITDA above 100x).
* *Assumptions in the sidebar:* every box starts at the default of the
  chosen company; only changed values are passed on, so an untouched box
  gives exactly the same numbers as the command line
  (`python -m valuation.football_field`).
* *Banks and insurers:* no chart any more, only the warning (the package
  returns no values for them).

**Test.** In the browser with Apple (all six bars, DCF and LBO tabs, ERP
changed to 7.5%: DCF 1,380 - 1,890 -> 1,132 - 1,449 USD bn, LBO unchanged),
JPMorgan (bank: warning only) and Moderna (loss-making: EV/Revenue bars,
DCF and LBO not available with a warning); the Overview, Growth and
Multiples tabs work unchanged. Values identical to the command line.
