# Streamlit app

The app is the part the user sees. It brings together the data pipeline and
the ML models and shows the result as a **football field**: the value of a
company according to several methods, as horizontal bars next to each other.

This document describes **how the app is built now**. How we got there, step
by step, is in [app_development_log.md](app_development_log.md).

**Changes of 24 Nov 2026** (navigation frame):
* The app is called **Valuation Jumpstart**. The name is in one place only,
  `APP_NAME` in `ui/style.py` (browser tab, sidebar, start page).
* New sidebar and Data box, see [The sidebar](#the-sidebar) below.
* No step numbers any more: the line at the top of a page only says where
  the user is, e.g. "Listed company / Assumptions" (`top_line` in `ui/style.py`).
* "Continue" on the company choice is always visible: grey (disabled) until
  a company is chosen, then indigo.
* Going to another page hides the old page at once (see
  [The sidebar](#the-sidebar)).
* Start page: the story is now "a fast first draft that the analyst checks",
  not "everything is automated". The three buttons are plain (not indigo),
  because none of them is the one next step.
* Spacing: `st.space(...)` with 16 or 32 px instead of empty `st.write("")`
  lines; the sidebar uses a 4 px scale (32 px per line, 16 px indent).

**Changes of 24 Nov 2026, third round:**
* Start page: no sidebar; the app name is drawn at exactly the place of the
  sidebar logo (`HOME_PAGE`, `LOGO_LEFT`, `LOGO_TOP` in `ui/style.py`), so it
  stays put when the sidebar appears. Heading "A first valuation draft in
  seconds" with the problem statement. "Choose a company" starts a new
  valuation (`start_new_company` in `app.py`); the sidebar link "Listed
  company" resumes where the user was. No heading anchor links anywhere.
* Growth: the chart is built from the stored assumptions (own value, else
  baseline) with the DCF's fade rule, so it follows the sliders (before, it
  read the DCF result and ignored the sliders when the DCF could not be
  computed). The 80% band stays the ML model's interval. One point is hovered
  at a time, with larger text; nominal GDP is a muted green line, the 100 line
  a faint reference.
* Every slider group (Growth, DCF, LBO) has a "Reset to baseline" button,
  disabled while nothing in the group is changed (`assumption_sliders`).
* Screener: no row is selected at the start; clicking any cell chooses that
  company (`selection_mode="single-cell"`, no marker column) and opens a card
  below the table with sector, industry, country, the full description and
  "Value this company".
* Multiples: a "Business descriptions" popover next to "Edit peers" lists every
  peer with its full description.
* Each company appears once: second listings on another exchange are found by
  a word-for-word identical description (`mark_dual_listings` in
  `data_pipeline/load_data.py`; the listing in a stock index, then the larger
  market cap, is kept). This removed AMRZ (Amrize) and COPN.VI (Cosmo), so the
  screener counts 3,221 companies. The company list shows primary listings only.

**Changes of 24 Nov 2026, second round** (feedback on the redesign; it
replaces older notes where they differ):
* Frame: no indigo square next to the name; the sidebar title sits on the
  line of the breadcrumb `top_line` (`PAGE_TOP`, `SIDEBAR_HEADER`, `NAME_LIFT`
  in `ui/style.py`); bigger sidebar entries (16 px, 40 px rows). Main page at
  most 1400 px wide with 48 px side padding. The data sources are no longer
  named on the pages, only in the tooltip of "Data as of ..." (`SOURCES` in
  `ui/data_update.py`). Group titles (`group_title`) are bigger than the input
  labels. The valuation header (name, "Other company", "All assumptions") and
  the peer buttons use horizontal containers, so no button text is cut.
* Assumptions: the source tags under every box and slider are popovers with
  1 to 3 sentences on where the baseline comes from (`about` in `ASSUMPTIONS`,
  `ui/assumptions.py`). `assumption_sliders(company, keys, place)`: `place`
  keeps slider keys unique per tab; more than 5 sliders are split into rows of 4.
* Overview: three framed boxes (Company, Financials, Market); sector and
  industry are metrics. The description is read-only; "Edit description" opens
  a text area with "Cancel" and "Confirm" (both say that the peers can change);
  Confirm stores it through `description_typed`.
* Growth: one chart, indexed so the latest reported fiscal year = 100, with
  reported revenue, the ML forecast, the 80% prediction interval (10% to 90%
  quantile, calibrated: 83% of real values inside in the test), the analyst
  consensus (this and next fiscal year) and nominal GDP of the region. Hover
  shows the amounts; "x.x% p.a." labels at the right end. The key figures and
  the second chart are gone; "How to read the chart" explains the parts. A
  fiscal year is named after the calendar year it ends in (Apple's fiscal year
  2026 ended on 26 Sep 2026). The analyst line is hidden if the analysts'
  "this year" does not follow our latest reported year (`REPORTING_DAYS`).
* Multiples: order peers (switch, table, "Edit peers" / "Reset to the ML
  model's peers") > map > multiple switch, key figures, waterfall > folded
  boxes. "ML-adjusted peer multiple". The range is a "50% prediction interval"
  (25% to 75% quantile of the out-of-sample test errors), not 80%. Editing the
  peers keeps the same table (`st.data_editor`, only the "Use" ticks become
  clickable) and the map, which shows the model's peers, added peers (green)
  and removed peers (hollow). The table has a short "Business" column (pandas
  Styler tooltips do not work in `st.dataframe` / `st.data_editor`); the map
  hover shows the description.
* DCF: the same gap above every section (`section_heading`); the forecast
  drivers are in the "?" of the forecast heading.
* LBO: intro in the "?" of the heading; 8 sliders (debt, interest, cash
  sweep, holding period 3 to 10 years, both target IRRs, growth of the first
  years, terminal growth). `valuation/lbo.py` forecasts at least as many years
  as the holding period.
* Football field: "Market today" is a small legend below the bar names; the
  values sit 6 px away from the bars; no list of changed assumptions; a short
  disclaimer at the bottom.
* Private company: title "Company figures" and one intro line (both drawn by
  `private_company_form()`); section titles are subheaders with "?" help.
* Screener: all cards the same size; the limit boxes are always shown and
  greyed out when a card is off (the values stay); active cards are tinted
  indigo; the small % at the top right is the share of companies with data.
  "Leave out banks and insurers" is the 6th card of "Size and valuation".
  Big "N companies match" with a progress bar; "Change columns" popover;
  round row markers (`selection_mode="single-row-required"`, so one row is
  always chosen); "Value this company" below the table; "How the screener
  works" folded at the bottom.

**Changes of 24 Nov 2026** (pages):
* Less text on the pages: explanations moved into "?" help texts or folded
  boxes; sentences that only announce what comes next were removed.
* Overview: ticker, stock exchange (full name, `exchange_name()` in
  `ui/formatting.py`), country and region are key figures like the
  financials. The business description is not folded and can be edited.
* Multiples: with an edited description the tab finds the peers again
  (`description=` argument of `peer_multiple` in `ui/data.py` and of
  `adjusted_multiple` in `ml/predict_peer.py`; without it the result is the
  same as before) and says how many peers changed and how the ML-adjusted
  multiple moves. "Use these peers in the valuation" stores them as own peers
  (they then also change the football field), "Back to the original
  description" undoes the edit. The map of all companies stays; the bars
  "Why each peer was chosen" are below it, folded.
* Assumptions page: number boxes with the - and + buttons inside the box,
  like in the private company form. An empty box means the baseline.
* Screener: a big count "N / 3,223 companies" that changes with every
  criterion; free choice of the table columns; numbers sort as numbers in
  every column; search by business description (the same text model as the
  peers, `description_similarity` in `ui/tab_screener.py`); a click on a
  row shows "Value this company". Known limit: empty cells show "None"
  (Streamlit's table always does this for missing values).
* Private company: "Back" and "Continue" side by side, like on the other
  pages.

**Changes of 20 Nov 2026** (the tables below are not updated yet):
* Private company form: also D&A, capex, increase in working capital, tax
  rate, interest expense, net income, debt and cash (instead of net debt),
  minority interest, total assets, a currency and a fourth year. Empty
  optional fields are filled with the industry median. The description field
  shows in grey what makes a good description.
* Growth tab: "Compared with the economy", the company's growth next to the
  nominal GDP growth of its region (IMF World Economic Outlook, file
  `data/gdp_growth.csv`, made by `python -m data_pipeline.gdp`).
* DCF tab: a chart of the yearly free cash flows (grey) and their present
  values (indigo), the terminal value and the enterprise value.
* Screener: only reported figures, no scores. Each criterion has a switch and
  "at least" / "at most" boxes (`ui/tab_screener.py`). The old score screener
  (`valuation/screener.py`, `data/screener.csv`) was deleted.
* Multiples tab: two charts show why each peer was chosen (description
  part and figures part of the distance, and a map of all companies).
* Sidebar: a "Data" box with the date of the data and a button that starts
  the data pipeline as a separate process (`ui/data_update.py`; redesigned
  on 24 Nov, see below).
* Private company: a Multiples tab (peers from the typed-in description and
  figures, waterfall, editable peers; own peers also change the football
  field), via `private_peer_multiple` in `ui/data.py`.
* Analyst consensus (Yahoo Finance, `data_pipeline/analysts.py`, file
  `data/analyst_consensus.csv`): the football field has a bar "Analyst price
  targets (12 months)" (lowest, median and highest target turned into an EV
  like the 52-week range, shown right below it), and the Growth tab compares
  our ML forecast with the analysts' revenue growth for this and next fiscal
  year. Updated as step 8 of the data pipeline, or alone with
  `python -m data_pipeline.analysts` (`--targets-only`: seconds, from the
  download cache).

**Status (17 Nov 2026):** complete. A start screen with three choices
(listed company, private company, screener); for a valuation three steps
(company, assumptions, valuation); the valuation in one tab per method
(Overview, Growth, Multiples, DCF, LBO) and, last, the Football Field with
six bars (52-week range, industry multiple, ML-adjusted multiple, DCF, DCF
with ML growth uncertainty, LBO). The valuation itself is computed by the
package `valuation/` (see [valuation.md](valuation.md)). What is still open
is listed in [Next steps](#next-steps).

## How to start the app

You need Python and VS Code (as set up in the course). The first time takes
about 10 minutes.

1. **Download the code.** On the GitHub page of the repository, click the
   green button **Code** > **Download ZIP** and unzip the file.
2. **Open the folder in VS Code:** File > Open Folder > the unzipped folder
   (the one with `app.py` inside).
3. **Open a terminal:** Terminal > New Terminal (a window opens at the
   bottom).
4. **Install the packages** (only the first time): type this and press Enter:

   ```bash
   pip install -r requirements.txt
   ```

5. **Start the app:** type this and press Enter:

   ```bash
   streamlit run app.py
   ```

   The app opens in the browser. Choose what you want to do and follow the
   steps. To stop the app, click into the terminal and press `Ctrl + C`.
   After a change in the code, stop the app and start it again (Streamlit
   does not always reload changed files in the folder `ui/`).

If `pip` is not found, write `python -m pip install -r requirements.txt`
(Mac: `python3 -m pip ...`). If the terminal shows many
`InconsistentVersionWarning` messages, another scikit-learn version is installed: run `pip install -r requirements.txt` again (it pins the versions we used, Python 3.13).

## How Streamlit works (in short)

A Streamlit app is a normal Python script. Every time the user changes
something on the page (picks a company, moves a slider), Streamlit runs the
**whole script again from top to bottom** and redraws the page. A button can
call a small function first (`on_click=...`, a "callback"); our callbacks
only change what the app remembers (`st.session_state`), e.g. which screen
is shown. Slow steps (loading the database and the models, computing a
valuation) are cached, so they only run once.

## Structure of the app

The user is guided from one screen to the next (redesign of 17 Nov 2026,
modelled on the app Linear). A sidebar on the left, which can be folded
away, is the map of the app (`show_sidebar()` in `app.py`, see below).

### The sidebar

From top to bottom (redesign of 24 Nov 2026):

* **The app name** as a small logo (bigger, bold, a small indigo square in
  front). A click opens the start page.
* **Listed company, Private company, Screener**: one click opens that part
  at the step the user was on last time. Only the part the user is in shows
  its steps, indented and with a thin guide line, without numbers:
  * Listed company: "Company", "Assumptions", "Valuation". Once a company is
    chosen, its name replaces "Company" (a click goes back to the choice).
  * Private company: "Company figures", "Assumptions", "Valuation". Once the
    figures are stored, the company's name replaces "Company figures".
  * Screener: no steps.
  * States: the page the user is on has a lighter background and white
    text, the part the user is in is white, the other lines are grey, steps
    that are not possible yet (no valuation without a company) are dim.
    All lines are 32 px high with no gap, so the distances are all the same.
* **The Data box**, pinned to the very bottom (the sidebar content is a
  flex column, the box has `margin-top: auto`): "Data as of 23 Nov 2026"
  and a small "Update" menu (`st.popover`, `ui/data_update.py`). In it the
  user picks
  * Partial update: `python -m data_pipeline.update`, reuses the downloads
    of the last 7 days, about 1 hour (up to 1.5 hours, including about
    25 minutes for the analyst estimates);
  * Full update: `python -m data_pipeline.update --force-refresh`, downloads
    everything again, 4 to 6 hours (it may need restarts after Yahoo
    blocks us);

  and presses "Start". The update runs as a separate process; the box then
  shows "Full update running since 14:05", the last line of its output and
  "Check progress". At the end: "Update done" (all caches are cleared, so
  the next page uses the new data) or "The update failed, so we kept the old
  data" with the last lines, and "OK".

**The old page disappears at once.** While Streamlit builds a new page, it
normally leaves the old one on screen, greyed out ("stale", the elements
have `data-stale="true"`), until each part is replaced. At the top of
`app.py` we remember the page of the last run (`last_page` = screen and
step). If the page is different, `apply_style(new_page=True)` adds one CSS
rule that hides the stale elements of the main area. That CSS is the first
element of the run, so the old page vanishes immediately. It works for
every way of changing the page (sidebar, Back/Continue, start page, "Value
this company" in the screener), because we compare pages instead of
setting a flag in each button. On a normal rerun (a slider moved) the rule
is not sent, so charts do not blink.

| Screen | Steps | Files |
|---|---|---|
| Start | "What is a company worth?": three choices, each a block with a button | `app.py` |
| Listed company | 1. choose a company (the box starts empty) 2. check the assumptions 3. the valuation | `ui/pick_company.py`, `ui/assumptions.py`, the `ui/tab_*.py` files |
| Private company | 1. an empty form. Required (red star): name, region, sector, industry, revenue and EBITDA of the latest year, net debt. Without a star: revenue and EBITDA of the 2 years before (better growth forecast) and a description (better peers). "Continue" lists what is missing 2. check the assumptions 3. the valuation | `ui/private_company.py`, then the same as above |
| Screener | 1. switch on the criteria you want and type in the limits ("at least" / "at most") 2. the companies that fit, as a table, and a button "Value this company" that opens step 2 of a listed company | `ui/tab_screener.py`, figures from the company database |

The valuation (step 3) has one tab per method, and the Football Field, which
puts all methods together, comes last:

| Tab | Content | Sliders |
|---|---|---|
| Overview | Key figures of the company | - |
| Growth | Revenue growth forecast of the ML growth model, revenue chart, growth path | Revenue growth (first years), years at this growth, forecast years |
| Multiples | Peer median and ML-adjusted multiple, waterfall, peer list with "Edit peers" (untick peers, add any listed company; the own peers are stored in `st.session_state["peers"][ticker]` and also change the two multiple bars of the football field), and fold-out boxes that explain what the ML did for this company | - |
| DCF | Forecast, WACC, equity bridge, sensitivity heat map, cross-checks | EBITDA margin, terminal growth, equity risk premium, unlevered beta (private company: also revenue growth) |
| LBO | Maximum price per target return, the deal, debt schedule | Debt at entry, the two target returns, holding period |
| Football field | All bars side by side, today's enterprise value as a dashed line, the warnings, and a list of the assumptions the user changed | - |

A private company has no row in the database, so its tabs are Inputs, DCF,
LBO and Football field.

### Assumptions: baseline and own value

Every assumption has a **baseline**, the value the app uses by itself, and
the app says where it comes from (a small tag below the box or slider):
our ML models (revenue growth, beta; the tag is in the accent colour), the
company's own figures (margins, capex, tax rate), its peers (the limit on the
terminal value) or a market standard (equity risk premium, LBO debt).

- On the **assumptions page** (step 2) every box shows the value the
  valuation uses, with its unit ("5.5%", "15.3x", "5 years"). The user can
  type a value ("6.5", "6.5%" and "6,5 %" all work) or use the - and +
  buttons, which start from the baseline. A changed value is an **own
  value**: its box gets an indigo frame, the tag says "Your value. Baseline
  5.5%", and a Reset button brings the baseline back (so does emptying the
  box). "Reset all" resets every box.
- Besides the operating assumptions, the page has the inputs a banker would
  want to set: risk-free rate, debt / equity (target capital structure),
  cost of debt, an own **WACC** (empty = computed from its parts; a typed
  value replaces the computed WACC, e.g. 5.5% for Nestle instead of the 2.9%
  that the low Swiss franc rates give), and for the LBO the interest rate,
  the cash sweep and an exit multiple (empty = exit at the entry multiple).
  The DCF tab has the same WACC box below its WACC table; with an own WACC
  the table shows both the computed and the used WACC.
- On the **DCF, Growth and LBO tabs** the most important assumptions are
  sliders, so the user sees at once how the value reacts. "Back to baseline"
  resets the sliders of that tab.
- Both write to the same place, `st.session_state["assumptions"][ticker]`,
  which holds only the own values. So the page and the sliders always agree.
  Only these own values are handed to the valuation.

### Other details

- **Loading**: while a valuation is computed, a status box lists the steps (reading the
  figures, peers, ML multiple, DCF, LBO), so the user sees why it takes time
  (`progress` argument of `valuation/football_field.py`).
- **Look**: modelled on the app Linear: dark grey page, one font (Inter), thin lines
  instead of boxes, one indigo accent for the next action (`.streamlit/config.toml`,
  CSS and chart colours in `ui/style.py`). The DCF sensitivity table is a heat map
  (green above the base case, red below).

## Files

| File | Role |
|---|---|
| `app.py` | The frame: the screens and steps (see above), the buttons between them, and step 3: computes the bars once (`valuation_bars`) and hands them to the tab files |
| `ui/__init__.py` | Marks `ui/` as a package and lists the tab files |
| `ui/style.py` | The look: `APP_NAME`, chart colours, CSS (incl. the sidebar and `HIDE_OLD_PAGE`), small text helpers (`top_line`, `hint`, `group_title`), `style_chart` |
| `ui/data_update.py` | The Data box at the bottom of the sidebar: date of the data, "Update" menu (partial or full), status of a running update |
| `ui/data.py` | Loads the company database, the fiscal-year figures, the growth forecast and the peer multiple per company, the two model reports, the bars of the football field (`valuation_bars`, `private_valuation_bars`) and the baseline assumptions per company, each only once (`@st.cache_data`) |
| `ui/assumptions.py` | The list of assumptions with their sources; `assumptions_page(company)` (step 2), `assumption_sliders(company, keys)` (the sliders on the tabs), `current_value(company, key)` (the value used now) |
| `ui/formatting.py` | Turns numbers into readable text, used by all tabs: `fmt_money` (e.g. "USD 478.8 bn"), `fmt_pct`, `fmt_multiple` (e.g. "18.5x"), `money_scale` (billions or millions for chart axes), `is_number`; missing values become "n/a" |
| `ui/pick_company.py` | `pick_company()`: region filter + company list (step 1); `company_of(ticker)`: one row of `companies.csv` as a dict |
| `ui/private_company.py` | The form for a private company, `stored_private_company()`, and the Inputs tab |
| `ui/tab_screener.py` | The screener: criteria with switches and limits, table, "Value this company" |
| `ui/tab_football_field.py` | Football Field tab: draws the bars (range, base-case tick, values at the ends, current EV line) and their warnings; it computes nothing itself |
| `valuation/` | The valuation methods (no Streamlit, only computing): `inputs.py`, `market_bars.py`, `dcf.py`, `lbo.py`, `football_field.py`; see [valuation.md](valuation.md) |
| `ui/tab_overview.py` | Overview tab: name, sector, industry, region; financials of the last fiscal year; market figures of today; business description |
| `ui/tab_growth.py` | Growth tab: forecast and range, revenue chart, 5-year growth path, explanation (uses `ml/predict_growth.py`) |
| `ui/tab_multiples.py` | Multiples tab: switches for the multiple and the peers, key figures, waterfall, peer list, explanation (uses `ml/predict_peer.py`) |
| `ui/tab_dcf.py` | DCF tab: key figures, forecast table, WACC build-up, equity bridge, sensitivity table (base case highlighted), cross-checks |
| `ui/tab_lbo.py` | LBO tab: maximum price for each target IRR, the deal at the middle price (entry, exit, money multiple, IRR), debt schedule |

## Design decisions

| Decision | Choice | Reason |
|---|---|---|
| Sidebar or steps | Steps (company, assumptions, valuation); the sidebar is only a map of them (no inputs), and only the open part shows its steps | A sidebar full of inputs looked crowded; steps guide a first-time user and show that the assumptions come before the result |
| Step numbers | None, neither in the sidebar nor on the page | The sidebar already shows the order; numbers made the page look like a form |
| Order of the tabs | Overview, Growth, Multiples, DCF, LBO, Football Field | The methods in the order they build on each other (growth feeds the multiples and the DCF, the multiple can be the exit multiple of the LBO); the Football Field combines them all, so it comes last |
| Changing assumptions | An empty box means baseline; own values are tagged with the baseline next to them; sliders on the tabs | The user must see what comes from the ML models and what was changed, and must always be able to go back; the sliders show at once how much an assumption matters |
| One file or several | `app.py` for the frame + one file per tab in `ui/` | Each file stays short and easy to follow; a new method (e.g. DCF) only needs its own tab file, so team members do not edit the same file |
| Folder name `ui/` (not `app/`) | `ui/` | A folder `app/` next to the file `app.py` can confuse Python imports |
| AI notice | A comment at the top of every new file | Course rule: AI-generated code must be cited in the source code (wording may still change) |
| Company selection | One list with search (`st.selectbox`), entries "Name (TICKER)" | With about 3,200 companies, typing a few letters is the fastest way to find one |
| Region filter | Optional filter All / US / Europe / Switzerland above the list | Shorter list; shows that the database covers three regions |
| Company at start | None (the box starts empty) | The user decides what to value; nothing is computed before a company is chosen |
| Banks and insurers | In the list, with a warning | Hiding them would confuse a user who searches for e.g. UBS; the warning explains that EV multiples and a cash flow DCF do not fit them |
| Growth chart | Revenue in money (past: solid line; forecast: dashed line; 10%-90% range: shaded band); the growth rates in % as key figures above, as a row below and on mouse-over | Money shows what the growth means (how big the company gets, how the forecast continues the past, how wide the uncertainty is); the model docs ask to show the range |
| Overriding the forecast | All assumptions on the assumptions page (step 2), the most important ones also as sliders on the tabs, including the ML growth | One set of assumptions feeds the chart, the DCF tab and the LBO tab, so they always agree |
| Model explanation | One line visible, details in a folded box ("How does the model work?") | Keeps the tab clean, but the method and its test result are one click away |
| Test numbers in the explanations | Read from `models/growth_model_report.json` and `models/peer_models_report.json` | They stay correct when the models are retrained |
| Multiple (Multiples tab) | Switch EV/EBITDA (default) / EV/Revenue | EV/EBITDA is the classic multiple of the original plan; EV/Revenue is needed for companies with a negative EBITDA. If the model says EV/EBITDA is not meaningful (negative EBITDA), the tab suggests switching |
| Peers (Multiples tab) | Switch "Similar companies" (default) / "Same industry" | Similar companies is the model's default and was better in the strictest test; the switch lets the user compare with the classic industry peers. It also prepares the football field: the bar "Industry multiple" uses the industry peers, the bar "ML multiple" the adjusted multiple with similar companies |
| Look of the switches | Segmented control (joined buttons, the chosen one filled with colour; one option is always chosen) instead of radio buttons | In the dark theme the small radio circles were hard to see; filled buttons are visible in the light and the dark theme, and for two options they are the usual control. Standard Streamlit element, so the style of the app stays the same |
| Market multiple | Shown as a fourth key figure ("Market today") for listed companies | Shows at once whether the market pays more or less than the model suggests; not available for private companies |
| Waterfall | Plotly waterfall with one bar per feature group (sector / region, growth, profitability, size, debt, investment, risk, business description); details on mouse-over | The explainable adjustment is the core of the peer model, so it gets a prominent chart; the groups keep it readable, the hover text keeps the details |
| Peer list | Table with name, region, industry, multiple, margin, growth, revenue and (for similar companies) the similarity | The similarity search sometimes finds odd peers (e.g. a media company for a tech company); the user must be able to judge them |
| Beta | Not in the Multiples tab; shown later in the DCF tab | The beta comes from the same model but is an input of the DCF (discount rate); keeps the Multiples tab focused |
| Multiple to enterprise value | Not in the Multiples tab; done in the Football Field step | The conversion (multiple x EBITDA or revenue) is needed for all bars and should happen in one place |
| Key figures (Overview tab) | Two rows of four: financials (revenue, EBITDA, EBITDA margin, revenue growth) and market (share price, market cap, net debt, enterprise value) | Exactly the numbers that go into the valuation (revenue / EBITDA for the multiples; market cap and net debt for the enterprise value); more figures would make the tab harder to read |
| Basis of the financials | Last fiscal year (the year is shown), not the last twelve months (TTM) | Both ML models and the multiples are built on the last fiscal year; the overview must show the same EBITDA the football field will use. The figures come from the same function the peer model uses (`fiscal_year_multiples`) |
| Currencies (Overview tab) | Amounts in the reporting currency, share price in the trading currency, both labelled | The reporting currency is the currency of the financial statements and of the enterprise value; the share price is shown as quoted on the exchange (e.g. Unilever: price in GBP, amounts in EUR) |
| Sector, industry, region (Overview tab) | One line of text, not metric cards | Metric cards are made for short numbers and cut long names with "..." (e.g. "Drug Manufacturers - Specialty & Generic"); a text line wraps instead. The cards now only show numbers |
| Business description | Shown, not folded, editable (the Multiples tab then finds the peers again) | Explains what the company does; it is also the text the peer model uses to find similar companies, which helps to understand the peer list |
| History table in the Overview tab | No | The Growth tab already shows the revenue history as a chart; the same content twice would make the app harder to read |
| Shared formatting helpers | New file `ui/formatting.py` | Amounts of money are shown the same way in several tabs (Overview, Football Field); one place for the format |
| Bars of the football field | Six bars: 52-week range, industry multiple, ML-adjusted multiple, DCF, DCF with ML growth uncertainty, LBO; a black tick marks the base case of each bar | All methods of the business case side by side; the tick shows where the base case lies inside the range |
| Currency of the football field | Reporting currency of the company, labelled | EBITDA, debt and enterprise value are in this currency, so no extra exchange rate is needed; same as the Overview tab |
| Multiple of the football field | Fixed rule: EV/EBITDA; EV/Revenue only if EV/EBITDA is not meaningful (fiscal-year EBITDA missing or not positive, or the peer model recommends EV/Revenue because the EBITDA of the last twelve months is negative); a note says when EV/Revenue is used | The main result must follow a clear rule and must not change with the switch in the Multiples tab |
| Where the bars are computed | New package `valuation/`, separate from the display in `ui/` | Computing and displaying are separated (as `ml/` and `ml/predict_*.py` in the ML part); every method returns the same bar dict, see "Interface to the valuation modules" (the original plan: "every module delivers a minimum and a maximum value to the app") |
| Labels of the chart | Low and high value at both ends of every bar; how the bar was computed on mouse-over | The calculation is traceable for every bar |
| Label of the current EV line | In a legend below the chart (and on mouse-over), not as text on the line | A text at the top of the line was partly hidden by Plotly's toolbar (zoom, download) at the top right; the legend is always at the same place, for every company and any number of bars. The toolbar stays (e.g. "download as PNG") |
| 52-week range as enterprise value | Today's market cap x (52-week low or high / today's price) + debt - cash + minority interests | For about 245 companies with several share classes, price x number of shares in the database does not equal the market cap (only one class is counted); scaling the market cap avoids this |
| Banks and insurers in the football field | No chart, only the warning that enterprise value methods are not meaningful | The valuation package returns no values for them; an empty chart would say nothing |

## The Football Field tab

The main result of the app. `app.py` gets the bars from
`valuation_bars(ticker, assumptions)` (`ui/data.py`, which calls
`valuation/football_field.py`), and `show_chart` in
`ui/tab_football_field.py` draws them with Plotly: one horizontal bar from
low to high per method, a black tick at the base case, the two values
written at the ends, the explanation on mouse-over, and today's enterprise
value as a dashed yellow line, labelled in a legend below the chart. Methods
that cannot be computed (e.g. the DCF of a loss-making company) are shown as
a grey note in their row; their warnings are listed below the chart.

How each bar is computed (all in the reporting currency of the company):

| Bar | Low | High |
|---|---|---|
| 52-week range | EV at the 52-week low price | EV at the 52-week high price |
| Industry multiple | 25% quartile of the industry peers' multiples x EBITDA | 75% quartile x EBITDA |
| ML-adjusted multiple | low end of the peer model's range x EBITDA | high end x EBITDA |
| DCF | smallest EV of the WACC x terminal growth table | largest EV of the table |
| DCF with ML growth uncertainty | DCF with the low (10%) growth forecast | DCF with the high (90%) growth forecast |
| LBO | highest price for a 25% IRR | highest price for a 20% IRR |

* EV at a price = today's market cap x price / today's price + debt - cash
  + minority interests (the same formula as `enterprise_value` in
  `companies.csv`).
* EBITDA = EBITDA of the last fiscal year (the basis the peer model was
  trained on; the same figure as in the Overview tab). With EV/Revenue, the
  revenue of the last fiscal year is used instead.
* The industry peers are the companies of the same industry (or of the same
  sector if the industry has fewer than 8 companies); the ML-adjusted
  multiple uses the similar companies, exactly as in the Multiples tab.

Example (Nestle, CHF bn): 52-week range 237.8 - 281.0; industry multiple
136.0 - 248.2 (Packaged Foods, median 11.1x); ML-adjusted multiple
159.7 - 291.9 (adjusted 13.2x); DCF 209.4 - 722.0 (base 321.3); DCF with ML
growth 256.3 - 420.2; LBO 98.2 - 104.8; today's enterprise value 277.9.
The formulas of the DCF and LBO bars are in [valuation.md](valuation.md).

## The Overview tab

The tab shows who the company is and which numbers go into the valuation:

1. **Identity:** name, ticker, country and exchange; sector, industry and
   region as one line of text.
2. **Financials of the last fiscal year** (reporting currency): revenue,
   EBITDA, EBITDA margin (EBITDA / revenue) and revenue growth versus the
   year before. Revenue and EBITDA come from `fiscal_year_figures(ticker)`
   in `ui/data.py`, which uses `fiscal_year_multiples` of
   `ml/peer_groups.py`, the same figures the peer model works with. The
   revenue growth comes from the revenue history of the growth model (the
   same numbers as the chart in the Growth tab).
3. **Market figures of today:** share price (trading currency), market
   capitalisation, net debt (debt minus cash; a missing debt or cash value
   counts as 0 unless both are missing) and enterprise value (market cap +
   net debt + minority interests, from `companies.csv`).
4. **Business description**, from Yahoo Finance, not folded and editable;
   the Multiples tab shows whether the edited text changes the peers.

Every figure has a short help text (the "?" next to it). Missing values are
shown as "n/a", e.g. the EBITDA of a bank or all financials of a company
without revenue in the database.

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

## The Multiples tab

`peer_multiple(ticker, metric, peer_method)` (in `ui/data.py`) calls
`adjusted_multiple` of `ml/predict_peer.py` and caches the result for each
combination of company, multiple and peer method. The first call takes a few
seconds (the text model is loaded), later calls are instant. The tab shows:

1. **Two switches** (segmented controls): the multiple (EV/EBITDA or
   EV/Revenue) and the peers (similar companies or same industry).
2. **Key figures:** the peer median, the ML-adjusted multiple (with its
   change versus the peer median), the range (25% / 75% quantile of the
   model's test errors, so about half of the companies lie inside) and the
   multiple the market pays today.
3. **Waterfall:** from the peer median, one bar per group of differences to
   the peers, to the adjusted multiple. The bars add up exactly (the model is
   a linear formula). Green raises the multiple, red lowers it; the full
   explanation of each step appears on mouse-over.
4. **Peer list:** a table of the peers, with the similarity score when
   "Similar companies" is chosen.
5. **Explanation** (folded): how the peers are chosen, what the adjustment
   learns, and the result of the strictest test (new companies, later
   years) compared with the classic industry median.

All multiples are "enterprise value today / EBITDA (revenue) of the last
fiscal year", the basis the model was trained on.

Special cases: warnings of the model are shown at the top of the tab (e.g.
bank or insurer; EBITDA not positive). Only when the model itself
recommends EV/Revenue (negative EBITDA) does the tab add the tip to switch;
for banks it does not, because no EV multiple fits them. A missing market
multiple (e.g. banks) is shown as "n/a".

## How the chosen company reaches the tabs

Step 1 stores only the ticker (`st.session_state["company_ticker"]`);
`company_of(ticker)` (in `ui/pick_company.py`) turns it into the company
dict, one row of `companies.csv` (`company["ticker"]`, `company["name"]`,
`company["sector"]`, ...). `app.py` hands this dict to every tab:
`tab_overview.render(company)`, `tab_growth.render(company, bars)`, ... So
all tabs always show the same company, and a tab file never has to know how
the company was chosen. A private company is a dict of the same kind with
the ticker "PRIVATE" (`stored_private_company()` in
`ui/private_company.py`).

## Next steps

1. **Deployment on Streamlit Community Cloud** (optional). A public link,
   so the app can be used without installing anything.
2. **Team review** of the files in `ui/`.

Done: DCF and LBO modules and tabs, editable assumptions and growth, private
companies, the screener, the step-by-step design.

## Interface to the valuation modules

All bars come from ONE call (`ui/data.valuation_bars`, cached):

```python
from valuation.football_field import football_field

bars = football_field("NESN.SW", assumptions={"equity_risk_premium": 0.06})
```

Every bar is a plain dict:

```python
{
    "name": "DCF (WACC +/- 1pp, growth +/- 0.5pp)",   # shown on the chart
    "low": 209.4e9, "mid": 321.3e9, "high": 722.0e9,   # enterprise values, reporting currency, full units
    "explanation": "Base case: WACC 3.3%, ...",         # shown on mouse-over
    "details": {...},                                    # everything the DCF / LBO tab shows
    "warning": None,                                     # a text if the bar has a limitation
}
```

* A bar that cannot be computed has `low = mid = high = None` and a
  `warning` that says why (the chart shows "not available", the notes below
  the chart show the warning).
* The order is fixed: 52-week range, industry multiple, ML-adjusted
  multiple, DCF, DCF with ML growth uncertainty, LBO. The DCF tab reads
  `bars[3]["details"]`, the LBO tab `bars[5]["details"]`, so the detail tabs
  always show the same numbers as the chart.
* `assumptions` holds only the values the user changed (own values, see
  `ui/assumptions.py`); the names are the constants of `valuation/dcf.py`
  and `valuation/lbo.py` in lower case.
