# Streamlit app

The app, **Valuation Jumpstart**, is the part of the project the user sees. It
brings the data pipeline, the ML models and the valuation package together
and shows the result as a **football field**: the enterprise value of a company
according to several methods, as horizontal bars side by side. The app is meant
as a fast first draft that an analyst then checks, not as a finished valuation.
The methods behind the bars are described in [valuation.md](valuation.md).

## What the app does

### Start page

The start page states the problem in a few sentences and offers three choices:
value a listed company (one of about 3,200 US, European and Swiss companies),
value a private company (type in the figures you have) or screen companies
(filter the database, then value a company from the result).

### Listed company: company, assumptions, valuation

1. **Company.** An optional region filter and one searchable list ("Apple
   Inc. (AAPL)"). The box starts empty, so nothing is computed before the
   user chooses. Second share classes and second listings on another exchange
   are left out (`is_primary_listing`).
2. **Assumptions.** All assumptions on one page, in four groups (revenue
   growth; profitability and investment; discount rate and terminal value;
   LBO). See [Assumptions](#assumptions) below.
3. **Valuation.** One tab per method and the football field last. While the
   bars are computed, a status box lists the steps (figures, peers, ML
   multiple, DCF, LBO, analyst targets). The first valuation after a start
   also loads the database and the models and takes about a minute; later
   ones are quick.

The tabs of a listed company:

* **Overview.** Three framed boxes: the company (ticker, stock exchange,
  country, region, sector, industry), the financials of the last fiscal year
  (revenue, EBITDA, EBITDA margin, revenue growth) and the market today (share
  price, market cap, net debt, enterprise value). Amounts are in the reporting
  currency, the share price in the trading currency. Below them the business
  description, which the user can edit; the edited text is what the peer model
  then reads in the Multiples tab.
* **Growth.** One chart, indexed so that the latest reported fiscal year is
  100: reported revenue, the ML forecast with its 80% prediction interval, the
  analyst consensus for this and next fiscal year, and the nominal GDP growth
  of the region. Three sliders (starting growth, years at this growth,
  forecast years) move the forecast line at once; the band stays the model's
  interval, so the user sees whether an own growth lies inside it. Two folded
  boxes explain what the model did for this company and how it works.
* **Multiples.** The peers first: a switch "Similar companies" / "Same
  industry", the peer table, "Edit peers" (untick peers, add any listed
  company) and "Business descriptions". A map shows how close every possible
  peer is to the company. Then the multiple: a switch EV/EBITDA / EV/Revenue,
  four key figures (peer median, ML-adjusted peer multiple, its 50% prediction
  interval, the market multiple today) and a waterfall from the peer median to
  the adjusted multiple. Own peers are stored and also change the two multiple
  bars of the football field.
* **DCF.** Sliders for terminal growth, EBITDA margin, unlevered beta and
  equity risk premium. Then key figures (EV, value per share against the
  price, WACC, terminal growth), the revenue growth and the EBITDA margin
  year by year (see [Yearly sliders](#yearly-sliders)), a chart of the cash flows and their present
  values, the forecast table, the WACC build-up with a box for an own WACC,
  the equity bridge, the sensitivity table (WACC x terminal growth, coloured
  as a heat map) and the cross-checks.
* **LBO.** Six sliders (debt at entry, interest rate, transaction fees,
  holding period, both target IRRs), then the highest price for each target
  IRR. Below: growth, margin and cash sweep year by year (yearly sliders; the
  chart of the cash sweep shows the resulting debt / EBITDA), next to it a
  waterfall of where the fund's return comes from (EBITDA growth, multiple
  change, debt paydown, fees). Then sources and uses, exit and returns at the
  middle price, and the full debt schedule with the leverage ratios.
* **Football field.** All bars from low to high with a tick at the base case
  and the values at both ends, today's enterprise value as a dashed line
  ("Market today"), the warnings of the bars below the chart and a short
  disclaimer. The explanation of each bar appears on mouse-over.

### Private company

Step 1 is an empty form, "Company figures", in four parts: the company (name,
region, currency, sector, industry, description), revenue and EBITDA (latest
year required, up to three earlier years optional), the latest year (D&A,
capex, increase in working capital, tax rate, interest expense, net income)
and the balance sheet (debt, cash, minority interest, total assets). Required
fields have a red star; "Continue" lists what is still missing. Empty optional
fields are filled with the median of listed companies in the same industry.

Steps 2 and 3 work as for a listed company, with the tabs Inputs, Multiples,
DCF, LBO and Football field. Inputs shows what goes into the valuation and
which numbers were filled in. The Multiples tab finds peers from the typed-in
description and figures. As there is no Growth tab, the growth slider sits on
the DCF tab.

### Screener

The screener filters the database by reported figures, without any model or
score. The user can search by name, region, sector and industry, and by a
short business description ("we make chocolate and coffee"), which is ranked
with the same text vectors the peer model uses. Fifteen criteria in three
groups (size and valuation; growth and profitability; debt, risk and share
price) each have a card with a switch and "at least" / "at most" boxes. A
switched-off card keeps its limits, greyed out. A sixth card in the first
group leaves out banks and insurers. A large count ("128 companies match")
follows every change. In the table the user can choose the columns and sort
by any of them; a click on a row opens a card with the company's description
and "Value this company", which jumps to the assumptions of that company.

### Sidebar

The sidebar (on every page except the start page) is a map of the app, not a
place for inputs: the app name (back to the start page), then "Listed
company", "Private company" and "Screener". Only the open part shows its
steps; once a company is chosen, its name replaces "Company". Steps that are
not possible yet (no valuation without a company) are dimmed.

At the bottom is the Data box: "Data as of ..." (the mouse-over names the
sources) and an "Update" menu. A partial update (`python -m
data_pipeline.update`, reuses downloads of the last 7 days, 1 to 1.5 hours) or
a full update (`--force-refresh`, 4 to 6 hours) runs as a separate process
while the app keeps the old data; the box shows its last line of output. The
pipeline only replaces `data/current` if all checks pass. Afterwards the app
clears its caches. The ML models are not retrained by this button.

## Assumptions

Every assumption has a **baseline**, the value the app uses by itself, and a
small source tag below its box or slider that says where the baseline comes
from: our ML models (revenue growth, beta; tag in indigo), the company's own
figures (margin, D&A, capex, working capital, tax rate, debt / equity, cost of
debt), its peers (the terminal value cap) or a market standard (equity risk
premium, LBO settings). A click on the tag opens one to three sentences on that
source.

On the assumptions page each assumption is a number box with - and + inside.
A typed or changed value becomes an **own value**: the box gets an indigo frame,
the tag says "Your value" with the baseline next to it, and a Reset button (or
emptying the box) brings the baseline back. "Reset all" resets the company.

On the Growth, DCF and LBO tabs the assumptions that matter most for that
method are sliders, so the user sees at once how the value reacts. Each slider
group has a "Reset to baseline" button. Page and sliders write to the same
place (`st.session_state["assumptions"][ticker]`), which holds only the own
values, so they always agree. Only these own values go to the valuation.

### Yearly sliders

Growth, EBITDA margin and the LBO cash sweep can be set for every single year
(`ui/year_sliders.py`). One block is a chart (years 0 to N; dashed: our model,
indigo: the values used now) above one vertical slider per year, with year 0
as the actual value of the last fiscal year. The path is stored like any own
value (`growth_path`, `margin_path`, `sweep_path`). Growth and margin are
shared by the DCF and LBO tabs; the Growth tab draws the same path. Changing
the single value an own path is built from (starting growth, years at this
growth, EBITDA margin, cash sweep) drops the own path again.

The sliders come from the package `streamlit-vertical-slider`. We call its
inner component function, because its wrapper treats a value of 0 as "no
value" and has no change callback. With the callback a moved slider changes
the valuation in the same run, like every other slider.

Two assumptions are empty by default and change the method when set:

* **WACC.** Empty means computed from its parts. A typed value replaces the
  computed WACC; the beta, risk premium and the other parts then no longer
  change the discount rate. The box is on the assumptions page and below the
  WACC table of the DCF tab. It helps in low-rate currencies, where the
  computed WACC can be very low (Nestle: 2.9%).
* **LBO exit multiple.** Empty means the fund sells at the multiple it paid.

## How to start the app

You need Python 3.13. The README ("Starting the app") gives the exact
commands for Windows and Mac: they create a virtual environment `.venv` in the
project folder, install the packages into it and start the app with
`streamlit run app.py`.

The app opens in the browser. The data (`data/current/`) and the trained
models (`models/`) are included in the project folder, so nothing has to be downloaded.
`requirements.txt` pins the versions; the models were saved with scikit-learn
1.9.1, and another version may not load them or may give other numbers. After
a change in the code, restart the app (`Ctrl + C`, then start it again).

## How the code is organised

A Streamlit app is a Python script that runs again from top to bottom after
every click. `app.py` builds the frame (which page, the sidebar, the buttons
between steps) and calls one small file in `ui/` per page or tab. The tabs only
display; all numbers come from one call of `valuation/football_field.py` per
company and set of assumptions.

| File | Role |
|---|---|
| `app.py` | Start page, the three flows, sidebar, the valuation tabs |
| `ui/style.py` | `APP_NAME`, chart colours, CSS, text helpers (`top_line`, `hint`, `group_title`), `style_chart` |
| `ui/data.py` | Loading and caching of data, ML results and the valuation bars |
| `ui/data_update.py` | The Data box in the sidebar |
| `ui/assumptions.py` | List of assumptions with source tags, the assumptions page, the sliders, `current_value` |
| `ui/year_sliders.py` | The yearly sliders: growth, EBITDA margin and cash sweep per year |
| `ui/formatting.py` | Numbers as text (`fmt_money`, `fmt_pct`, `fmt_multiple`, ...); missing values become "n/a" |
| `ui/pick_company.py` | Region filter and company list; `company_of(ticker)` |
| `ui/private_company.py` | The private company form, `stored_private_company()`, the Inputs tab |
| `ui/tab_screener.py` | The screener |
| `ui/tab_overview.py`, `tab_growth.py`, `tab_multiples.py`, `tab_dcf.py`, `tab_lbo.py`, `tab_football_field.py` | One file per tab |

**What the app remembers.** `st.session_state` survives the reruns:

| Key | Content |
|---|---|
| `screen`, `listed_step`, `private_step` | Which part and step is open |
| `company_ticker` | The listed company chosen |
| `private_form` | The figures typed in for a private company |
| `assumptions[ticker]` | The own values per company (private company: ticker `"PRIVATE"`) |
| `peers[ticker]` | Own peers from the Multiples tab (passed to the valuation as `peer_tickers`) |
| `descriptions[ticker]` | An edited business description |
| `last_page` | The page of the last run, to hide the old page at once when the page changes |

**Caching.** The loaders in `ui/data.py` and `valuation_bars` /
`private_valuation_bars` use `@st.cache_data`, so a valuation computed before
(same company, same own values) appears at once. At the start of every run
`forget_old_results()` compares the change times of
`data/current/metadata.json` and the two model reports with those at caching
time; if the data or the models changed on disk, all caches are cleared. If an
update removed the chosen company, the app goes back to step 1 and says why.

**Bar order.** `football_field()` always returns the bars in the same order
(see [valuation.md](valuation.md)). The DCF tab reads `bars[3]["details"]`,
the LBO tab `bars[5]`, so the tabs show the numbers of the chart. The chart
moves the analyst bar, last in the list, up next to the 52-week range.

## Design decisions

| Decision | Reason |
|---|---|
| Guided steps (company, assumptions, valuation); the sidebar only as a map | A sidebar full of inputs looked crowded; steps show that the assumptions come before the result |
| Baseline with source tag, own values marked, reset everywhere | The user must see what comes from our models and what they changed, and must always be able to go back |
| Sliders on the method tabs in addition to the assumptions page | They show at once how much an assumption matters for that method |
| Tab order Overview, Growth, Multiples, DCF, LBO, Football field | The methods build on each other; the football field combines them, so it comes last |
| Last fiscal year, not the last twelve months | Both ML models and the multiples are built on the last fiscal year, so every tab shows the same EBITDA |
| Fixed rule for the multiple of the football field | The main result must not depend on the EV/EBITDA / EV/Revenue switch in the Multiples tab |
| Financial companies stay in the list, with a warning and no EV bars | Hiding them would confuse a user looking for UBS; EV methods do not fit them |
| Model explanations in folded boxes; test numbers read from the model reports | Clean tabs, but the method is one click away and the numbers stay right after a retraining |
| Peers editable, with a map and full descriptions | The similarity search sometimes finds odd peers, so the user must be able to judge and change them |
| Data update as a separate process | It takes hours; the app keeps running on the old data, and a failed update changes nothing |
| `app.py` for the frame, one file per tab in `ui/` | Short files; team members can work on different tabs; a folder `app/` next to `app.py` would confuse imports |

## How we got here

The app started as a single page with a sidebar for the company choice and six
tabs, the football field first. As the DCF, LBO and editable assumptions were
added, the sidebar filled with inputs and first-time users did not know where to
begin. We rebuilt it as a guided flow (company, assumptions, valuation) with a
start page and three choices, and gave it a dark theme with one accent colour
modelled on the app Linear. Feedback rounds then moved most explanations into
"?" help texts and folded boxes, because the tabs had become walls of text.

Two more paths grew next to the listed company. The screener first ranked
companies by our own value and quality scores; these were hard to explain, so
it now filters on reported figures only. Private companies reuse the same tabs,
with a form and industry medians in place of the database row. The full story
is in [process_and_learnings.md](process_and_learnings.md).
