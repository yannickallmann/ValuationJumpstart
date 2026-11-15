# Streamlit app

The app is the part the user sees. It brings together the data pipeline and
the ML models and shows the result as a **football field**: the value of a
company according to several methods, as horizontal bars next to each other.

This document describes **how the app is built now**. How we got there, step
by step, is in [app_development_log.md](app_development_log.md).

**Status:** frame (title, sidebar, tabs), the selection of a listed company
in the sidebar, the Football Field with three bars (52-week range, industry
multiple, ML-adjusted multiple), the Overview tab (who the company is and
its key figures), the Growth tab (ML growth forecast) and the Multiples tab
(peer median and ML-adjusted multiple). The DCF and LBO modules are not
built yet: their tabs are placeholders and their bars are shown as "coming
soon". What comes next is listed in [Next steps](#next-steps).

## How to start the app

You need Python and VS Code (as set up in the course). The first time takes
about 10 minutes.

1. **Download the code.** On the GitHub page of the repository, click the
   button **main** (top left) and choose **streamlit-app**. Then click the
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

   The app opens in the browser. Choose a company on the left and click
   through the tabs. To stop the app, click into the terminal and press
   `Ctrl + C`.

If `pip` is not found, write `python -m pip install -r requirements.txt`
(Mac: `python3 -m pip ...`). If the terminal shows many
`InconsistentVersionWarning` messages, run `pip install scikit-learn==1.9.1`.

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
| Tab "Football Field" | The main result: one bar per valuation method (enterprise value), today's enterprise value as a dashed line |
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
| `ui/data.py` | Loads the company database, the fiscal-year figures, the growth forecast and the peer multiple per company, and the two model reports, each only once (`@st.cache_data`) |
| `ui/formatting.py` | Turns numbers into readable text, used by all tabs: `fmt_money` (e.g. "USD 478.8 bn"), `fmt_pct`, `fmt_multiple` (e.g. "18.5x"), `money_scale` (billions or millions for chart axes), `is_number`; missing values become "n/a" |
| `ui/sidebar.py` | `select_company()`: region filter + company list; returns the chosen company (one row of `companies.csv` as a dict); warning for banks and insurers |
| `ui/tab_football_field.py` | Football Field tab: collects the bars (`collect_bars`) and draws them; it computes nothing itself |
| `valuation/__init__.py` | Marks `valuation/` as a package; lists the valuation methods |
| `valuation/football_field.py` | The `Bar` format (the interface for all valuation methods) and the bars of today: `bar_52_week_range`, `bar_industry_multiple`, `bar_ml_multiple`, `planned_bar`; the rule which multiple is used (`choose_metric`). No Streamlit: only computing |
| `ui/tab_overview.py` | Overview tab: name, sector, industry, region; financials of the last fiscal year; market figures of today; business description |
| `ui/tab_growth.py` | Growth tab: forecast and range, revenue chart, 5-year growth path, explanation (uses `ml/predict_growth.py`) |
| `ui/tab_multiples.py` | Multiples tab: switches for the multiple and the peers, key figures, waterfall, peer list, explanation (uses `ml/predict_peer.py`) |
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
| Business description | Shown, folded away | Explains what the company does; it is also the text the peer model uses to find similar companies, which helps to understand the peer list |
| History table in the Overview tab | No | The Growth tab already shows the revenue history as a chart; the same content twice would make the app harder to read |
| Shared formatting helpers | New file `ui/formatting.py` | Amounts of money are shown the same way in several tabs (Overview, Football Field); one place for the format |
| Bars of the football field (today) | Three bars: 52-week range, industry multiple, ML-adjusted multiple; DCF and LBO shown as "coming soon" | The comparison "classic industry multiple vs ML-adjusted multiple" from the business case is visible now; DCF and LBO are added when their modules exist |
| Currency of the football field | Reporting currency of the company, labelled | EBITDA, debt and enterprise value are in this currency, so no extra exchange rate is needed; same as the Overview tab |
| Multiple of the football field | Fixed rule: EV/EBITDA; EV/Revenue only if EV/EBITDA is not meaningful (fiscal-year EBITDA missing or not positive, or the peer model recommends EV/Revenue because the EBITDA of the last twelve months is negative); a note says when EV/Revenue is used | The main result must follow a clear rule and must not change with the switch in the Multiples tab |
| Where the bars are computed | New package `valuation/`, separate from the display in `ui/` | Computing and displaying are separated (as `ml/` and `ml/predict_*.py` in the ML part); every method returns the same `Bar` format, so DCF and LBO only need a function that returns a `Bar` (the original plan: "every module delivers a minimum and a maximum value to the app") |
| Labels of the chart | Low and high value at both ends of every bar; how the bar was computed on mouse-over | The calculation is traceable for every bar |
| Label of the current EV line | In a legend below the chart (and on mouse-over), not as text on the line | A text at the top of the line was partly hidden by Plotly's toolbar (zoom, download) at the top right; the legend is always at the same place, for every company and any number of bars. The toolbar stays (e.g. "download as PNG") |
| 52-week range as enterprise value | Today's market cap x (52-week low or high / today's price) + debt - cash + minority interests | For about 245 companies with several share classes, price x number of shares in the database does not equal the market cap (only one class is counted); scaling the market cap avoids this |
| Banks and insurers in the football field | Bars are shown, with a warning that they are not meaningful | Consistent with the sidebar warning; the main result should state the limitation directly |

## The Football Field tab

The main result of the app. `collect_bars(company)` (in
`ui/tab_football_field.py`) gathers one `Bar` per method from
`valuation/football_field.py`, and `show_chart` draws them with Plotly: one
horizontal bar from low to high per method, the two values written at the
ends, the explanation on mouse-over, and today's enterprise value as a
dashed red line, labelled in a legend below the chart. Methods that cannot
be computed (DCF and LBO for now, or a
multiple for a company without EBITDA and revenue) are shown as a grey note
in their row.

How each bar is computed (all in the reporting currency of the company):

| Bar | Low | High |
|---|---|---|
| 52-week range | EV at the 52-week low price | EV at the 52-week high price |
| Industry multiple | 25% quartile of the industry peers' multiples x EBITDA | 75% quartile x EBITDA |
| ML-adjusted multiple | low end of the peer model's range x EBITDA | high end x EBITDA |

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
159.7 - 291.9 (adjusted 13.2x); today's enterprise value 277.9.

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
4. **Business description** (folded), from Yahoo Finance.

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

## Next steps

What is planned for the app (in this order):

1. **Manual input for private companies.** A second input mode in the
   sidebar: the user types in the figures of a private company (revenue
   history, EBITDA, debt, sector, region, an optional business
   description). Both ML models already accept such an input. The input
   delivers the same company dict as the selection of a listed company, so
   the tabs work unchanged.
2. **DCF module.** `valuation/dcf.py` with a function that returns a `Bar`
   (see "Interface to the valuation modules" below); the DCF tab shows the
   cash flow projection (using the growth path of the growth model), the
   WACC (using the relevered beta of the peer model) and the WACC / terminal
   growth sensitivity table. The growth forecast becomes editable here,
   because a changed growth rate then changes a value.
3. **LBO module.** `valuation/lbo.py` with a function that returns a `Bar`
   (maximum entry price for an IRR of 20% and 25%); the LBO tab shows the
   debt schedule, IRR and MOIC.
4. **Pull request.** Bring the branch `streamlit-app` up to date with
   `main`, review by the team, merge into `main`.
5. **README.** How to start the app, the new folders `ui/` and
   `valuation/` in the project structure, the status of the app.
6. **Deployment on Streamlit Community Cloud** (optional). A public link,
   so the app can be used without installing anything.

## Interface to the valuation modules (for DCF and LBO)

Every valuation method gives its bar to the football field as a `Bar`
(defined in `valuation/football_field.py`):

```python
from valuation.football_field import Bar

Bar(
    method="DCF",                 # name shown on the chart
    low=240.0e9,                  # lowest enterprise value of the method
    high=310.0e9,                 # highest enterprise value of the method
    explanation="WACC 6-8%, terminal growth 1.5-2.5% (sensitivity table).",
    available=True,               # False if it cannot be computed (low/high None)
)
```

* `low` and `high` are **enterprise values** in the **reporting currency**
  of the company (the currency of its statements and of `enterprise_value`
  in `companies.csv`), in full units (240.0e9, not 240).
* `explanation` is shown on mouse-over: one or two sentences on how the
  range was computed.
* If the method cannot be computed for a company, return
  `Bar(method, explanation="why not", available=False)`.

**Adding a new method** (e.g. the DCF):

1. Write the module, e.g. `valuation/dcf.py`, with a function that returns a
   `Bar` (for example `bar_dcf(...)`).
2. In `collect_bars` (`ui/tab_football_field.py`), replace
   `planned_bar("DCF")` by a call of that function.

The football field then shows the new bar automatically; the chart code
does not change. The DCF can use the growth path of the growth model
(`predict_growth(...)["path"]`, shown in the Growth tab) and the relevered
beta of the peer model (`adjusted_beta(...)["relevered_beta"]`).
