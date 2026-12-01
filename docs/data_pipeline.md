# Data pipeline

The data pipeline downloads company data from the internet (Yahoo Finance,
SEC EDGAR, FRED), cleans it, checks it and saves it as CSV files in `data/current/`. The Streamlit app and the ML
training script only read these CSV files (with `data_pipeline/load_data.py`),
so they never need to call an API themselves.

All settings (folders, waiting times, thresholds, URLs) are in `config.py`.

## How to run

From the project folder, with the virtual environment active:

```
python -m data_pipeline.update                    # partial update, ~3,500 tickers (~3,230 companies): about 1 h (up to 1.5 h), reuses the downloads of the last 7 days
python -m data_pipeline.update --limit 30         # quick test with ~30 companies spread over the regions
python -m data_pipeline.update --tickers AAPL,NESN.SW,ULVR.L    # only these tickers
python -m data_pipeline.update --limit 30 --tickers AAPL        # sample + these tickers
python -m data_pipeline.update --regions US,Switzerland         # only some regions
python -m data_pipeline.update --force-refresh    # full update: ignore the cache, download everything again (4 to 6 h)
python -m data_pipeline.tickers                   # only refresh data/tickers/universe_snapshot.csv
python -m data_pipeline.sec_edgar AAPL MSFT JNJ   # test the SEC download for a few US tickers (uses data/sec_cache)
python -m data_pipeline.validate                  # re-run the checks on data/staging by hand
```

From Python / Streamlit:

```python
from data_pipeline.update import run_update
result = run_update(progress=lambda message, fraction: bar.progress(fraction, text=message))
if result.success: ...          # result.message is a readable text, result.report has errors/warnings/stats
```

If Yahoo blocks us (rate limit), the run stops with the message
"rate limited - run again later, progress is saved". Just run it again later:
every company that was already downloaded in the last 7 days is taken from the
cache, so the run continues where it stopped.

## The steps

| Step | File | What it does |
|---|---|---|
| 1 | `tickers.py` | Reads the member lists of S&P 500 / 400 / 600, STOXX Europe 600 and SPI from Wikipedia and builds the Yahoo ticker of each company (e.g. `NESN.SW`). Adds the European mid and small caps from Yahoo's stock screener ("Yahoo screener") and the large US companies that are in no S&P index ("Yahoo screener US"), see below. If a page or the screener fails, the rows of that source from `data/tickers/universe_snapshot.csv` are used. Duplicates (e.g. Swiss companies in STOXX 600 and SPI) are merged. |
| 2 | `download.py` | For each ticker downloads `info` and the three annual statements from Yahoo Finance and saves them in `data/raw_cache/<ticker>.json`. Pauses between tickers, waits longer when Yahoo says "too many requests". Also downloads 20 years of monthly prices and the stock splits (`actions=True`, same request) in batches of 100 tickers (tickers without prices are asked again one by one, because Yahoo's parallel request leaves out some tickers without an error), and the monthly prices of the three market indices used for beta (one request; if Yahoo gives nothing for an index, its old prices from `data/current/index_prices_monthly.csv` are reused with a warning, so the companies of that region keep their beta). |
| 3 | `sec_edgar.py` | Long annual history (10-15+ years) of the **US** companies from SEC EDGAR, see below. Keeps a reduced copy per company in `data/sec_cache/CIK<number>.json`. If this step fails, the update still continues (see "SEC EDGAR step"). |
| 4 | `macro.py` | Downloads 10-year government bond yields from FRED (risk-free rate for the DCF) and FX rates from Yahoo. If a FRED series fails, the old values from `data/current/macro.csv` are reused (with a warning). |
| 5 | `process.py` | Builds the clean tables from the raw caches and writes them to `data/staging/`. Our own beta is calculated here (`beta.py`), the historic multiples in `history_multiples.py`. |
| 6 | `validate.py` | Quality checks on `data/staging/`. Errors block the update, warnings do not. |
| 7 | `update.py` | Only if there are no errors: `data/current` is moved to `data/backups/<date_time>` (the newest 3 backups are kept; if an old backup cannot be deleted, this is only a warning) and `data/staging` becomes `data/current`. If there are errors, `data/current` is not touched and `data/staging` is kept so you can look at it. |
| 8 | `gdp.py`, `analysts.py` | Extras outside the checked database, run after step 7: economic growth from the IMF (`data/gdp_growth.csv`) and the analyst consensus (`data/analyst_consensus.csv`: price targets from the download cache, revenue estimates downloaded again, about 20-30 minutes). If the revenue estimates of a company cannot be downloaded, its old estimates are kept (with their own date). If this step fails, the update is still a success (a warning in the log). |

Log files of each run are in `data/logs/`.

## European mid and small caps (Yahoo screener)

The US side has large, mid and small companies (S&P 500, 400 and 600), the
STOXX Europe 600 only the large European ones. Wikipedia has no list of
European mid and small caps (MDAX/SDAX have no tickers, France and the Nordics
have no member tables), so `tickers.py` asks Yahoo's stock screener
(`yf.screen`, same source as all other data) for every share above
500 million euros on 16 main exchanges (London, Paris, Amsterdam, Brussels,
Milan, Madrid, Lisbon, Dublin, Athens, Helsinki, Stockholm, Copenhagen, Oslo,
Warsaw, Xetra, Vienna). Switzerland is left out: the SPI already has its small
companies. Cleanup, because the exchanges also trade many foreign shares:

1. London lines starting with "0" are foreign shares -> removed.
2. Only companies that report in a European currency (in London and Oslo also
   US dollars) -> removes Apple, Microsoft & co. on Xetra and Vienna.
3. One row per company name: the larger share class and the home exchange
   (Xetra and Vienna are asked last).
4. After the download (`update.drop_foreign_listings`): a screener-only share
   is removed if Yahoo's home country is not European (e.g. UK investment
   funds without a country) or if the same company is already in an index
   (e.g. Fresenius on Vienna while FRE.DE is in the STOXX 600).

London's size limit is given in pence, because Yahoo's filter counts British
shares in pence. Result of the update of 23 Nov 2026: about 1,470 screener
shares (about 470 of them also STOXX 600 members), 170 foreign shares removed
after the download (rule 4) -> Europe grew from 540 to 1,381 companies.

## Large US companies outside the S&P indices (Yahoo screener US)

The S&P indices do not take every large US company: recent IPOs (S&P wants
about 12 months of trading; e.g. SpaceX, listed in June 2026, and
Anthropic), companies without profits (e.g. Cloudflare, Snowflake),
partnerships (e.g. Enterprise Products) and companies with few freely traded
shares (e.g. Southern Copper). So `tickers.get_us_screener_rows()` asks the
screener for every share above **5 billion US dollars** on NYSE, Nasdaq and
NYSE American. Same cleanup as for Europe: only companies that report in US
dollars, no tickers with "-" (second share classes and preferred shares such
as BRK-A), one row per company name, and after the download only companies
whose Yahoo home country is the United States (removes TSMC, Novartis, Shell
& co., which are listed in New York as ADRs). S&P members found by the
screener are merged with their index row ("S&P 500; Yahoo screener US").

Result of the update of 23 Nov 2026: 147 more US companies, e.g. SpaceX,
Anthropic, Cloudflare, Snowflake, Southern Copper, Enterprise Products.

**The whole database after both screeners: 3,514 tickers in the universe,
280 foreign shares removed after the download -> 3,233 companies: US 1,648,
Europe 1,381, Switzerland 204** (before: 2,245 = US 1,501, Europe 540,
Switzerland 204).

## SEC EDGAR step (sec_edgar.py)

Yahoo only has the last 4-5 annual reports. To train the ML model that
forecasts revenue growth and cash flows we want a longer history. US
companies file their annual report (form 10-K) with the SEC, and since
2009-2011 the numbers are machine readable (XBRL). The SEC offers them for
free, no API key needed.

* Ticker -> CIK (the SEC's company number) from
  `https://www.sec.gov/files/company_tickers.json` (same ticker format as
  Yahoo, e.g. `BRK-B`).
* One request per company:
  `https://data.sec.gov/api/xbrl/companyfacts/CIK##########.json`
  (all numbers the company ever reported). We use this "companyfacts" API and
  not the "frames" API (one file per tag and calendar year with all
  companies), because companyfacts gives the exact fiscal years of each
  company (the same years as Yahoo), while frames sort everything into
  calendar years, so for a company with a June or September year end the
  balance sheet would be from a different date than the income statement.
* Only annual numbers: forms 10-K / 20-F / 40-F (and amendments), periods of
  350-380 days. Every 10-K also shows the two previous years; if a number was
  restated later, the value of the newest report is used.
* XBRL tag -> our column: dictionaries `DURATION_ITEMS` (income statement,
  cash flow) and `INSTANT_ITEMS` (balance sheet) in `sec_edgar.py`. Several
  tags per column; the first one with a value wins (for revenue: see `revenue_by_year()` below),
  decided per company **and
  year** (many companies switched from `SalesRevenueNet` to
  `RevenueFromContractWithCustomer...` around 2018).
* Rules of the SEC: we send a User-Agent with a contact e-mail
  (`config.SEC_USER_AGENT`), wait 0.15 s before each request (limit is 10 per
  second) and retry with longer pauses on errors 429/503.
* Cache: `data/sec_cache/` keeps only the tags we use (about 50 KB instead of
  3-8 MB per company). Files younger than `SEC_CACHE_MAX_AGE_DAYS` (30) are
  not downloaded again. If you add a tag to the dictionaries, the cache files
  are downloaded again automatically.
* Speed (measured Nov 2026, 1,503 US tickers): 1,493 requests, about 15
  minutes without cache (5 GB unpacked, roughly 0.4 GB over the internet
  because the SEC compresses), about 15 seconds with cache. The cache folder
  is about 70 MB.
* Coverage (Nov 2026): 1,489 of 1,503 US companies have SEC rows, 86% have
  at least 8 years with revenue, the median is 17 years (2009-2025).
  No CIK in the SEC list: e.g. delisted or renamed tickers. When a company
  puts a new holding company on top of itself (ExxonMobil, Navient in 2026),
  the ticker moves to a new CIK without history; `config.SEC_CIK_OVERRIDES`
  points such tickers to the old CIK.
* If the SEC fails: companies whose download failed use their older cache
  file; if there is none, their SEC rows of the current
  `data/current/financials_history.csv` are reused; if there are none
  either, their Yahoo rows are used. Each case is a **warning**, the update
  is not stopped.

## Folders

| Folder | In git? | Content |
|---|---|---|
| `data/tickers/` | yes | `universe_snapshot.csv`, fallback list of all tickers |
| `data/current/` | yes | the live database (files below) |
| `data/staging/` | no | new data that is being checked |
| `data/raw_cache/` | no | raw Yahoo answers, one JSON per ticker |
| `data/sec_cache/` | no | reduced SEC companyfacts, one JSON per US company, and the SEC ticker list |
| `data/backups/` | no | the last 3 versions of `data/current` |
| `data/logs/` | no | log files |

## Currencies (read this!)

* **companies.csv**: all money values of a row are in the company's **reporting
  currency** (`financial_currency`), the currency of its annual report. Market
  data (price, 52-week high/low, market cap) is converted from the trading
  currency into the reporting currency, so that e.g. market cap + debt - cash
  is correct. Example: Unilever (`ULVR.L`) trades in London in pence but
  reports in EUR, so its `price` is in EUR. `price_local` is the price in the
  trading currency (`trading_currency`, pence already converted to GBP).
* Columns ending in `_usd` are converted to US dollars (`fx_to_usd` = USD per
  1 unit of the reporting currency). Use them to compare company sizes.
* **financials.csv**: in the reporting currency (column `currency`).
* **financials_history.csv**: SEC rows in USD; Yahoo rows in the reporting
  currency (column `currency`).
* **prices_monthly.csv**: in the trading currency (column `currency`), UK pence
  are converted to GBP.
* **multiples_history.csv**: in the currency of the statements of that row
  (column `currency`: USD for SEC rows, reporting currency for Yahoo rows).
  The market cap is converted from the trading currency with **today's** FX
  rate (no historic FX rates); `currency_mismatch = True` marks the rows where
  this conversion was needed.
* Multiples (EV/EBITDA, ...) and ratios have no currency.

## Files in data/current

### companies.csv (one row per company)

| Column | Meaning |
|---|---|
| ticker, name, region, country, exchange | Identification. region is US, Europe or Switzerland |
| source_index | Index membership, e.g. `S&P 500` or `STOXX 600; SPI` |
| index_sector | Sector from Wikipedia (GICS for US, STOXX supersector for Europe, empty for SPI-only) |
| sector, industry | Yahoo sector and industry (same system for all regions, use these for grouping) |
| trading_currency, financial_currency, fx_to_usd | See "Currencies" |
| price_local | Share price in the trading currency |
| price, high_52w, low_52w | Share price and 52-week range in the reporting currency |
| shares_outstanding | Number of shares |
| market_cap | Market capitalisation = share price x number of shares (value of the equity) |
| total_debt, cash, minority_interest | Latest values: Yahoo's summary first, else the last balance sheet. If Yahoo's summary says 0 but the balance sheet shows debt (or cash), the balance sheet wins (Nov 2026: 18 companies, e.g. Schindler, Saga). Missing values are set to 0 |
| debt_or_cash_missing | True if neither source had a debt or a cash value, so we assumed 0. The Football Field tab then shows a note |
| enterprise_value | EV = market_cap + total_debt - cash + minority_interest. The value of the whole business for shareholders and lenders. We compute it ourselves, because Yahoo's value mixes currencies for some companies |
| revenue_ttm, ebitda_ttm | Revenue and EBITDA of the last twelve months (TTM). Fallback: latest annual value |
| ebit, net_income | EBIT (latest annual), net income (TTM, fallback annual) |
| revenue_growth_1y, revenue_cagr_3y | Revenue growth of the last fiscal year and average growth over 3 years (from annual statements). Only consecutive fiscal years count (300 to 430 days apart); with a gap the value is empty |
| ebitda_margin | EBITDA / revenue |
| net_debt_to_ebitda | (debt - cash) / EBITDA, only if EBITDA > 0 |
| debt_to_equity, roe, roa | Debt / equity, net income / equity (return on equity), net income / total assets |
| capex_pct_revenue, da_pct_revenue | Capex and depreciation & amortization as share of revenue (average of last 3 years) |
| nwc_change_pct_revenue | Investment in net working capital as share of revenue (positive = cash tied up), average of last 3 years |
| tax_rate | Effective tax rate (tax / profit before tax, last 3 profitable years, clipped to 0-50%) |
| beta, employees | Yahoo beta (5y monthly vs. local index), number of employees |
| beta_regression | **Our own beta**: regression of the last 60 monthly returns (`adj_close`) of the share on the returns of the market index of its region. Empty if fewer than 36 months overlap or if outside -1..4 |
| beta_adjusted | Blume adjustment: 0.67 x beta_regression + 0.33 x 1 |
| beta_r_squared | How much of the share's movement the market explains (0-1). Low = noisy beta |
| beta_months | Number of monthly returns used (max. 60) |
| debt_to_equity_market | total_debt / market_cap (market-value D/E, as decimal: 0.25 = 25%) |
| beta_unlevered | beta_adjusted without the effect of debt (Hamada). Empty for banks/insurers |
| ev_ebitda, ev_revenue | Multiples. ev_ebitda only if EBITDA > 0, ev_revenue only if revenue > 0 |
| market_cap_usd, enterprise_value_usd, revenue_usd | In US dollars |
| business_summary, website | Company description from Yahoo |
| data_date | Date the raw data was downloaded |
| is_bank_or_insurance | A financial company (bank, insurer, lender, broker with a bank-like balance sheet, investment holding): the industry and ticker lists in the block "FINANCIAL COMPANIES" of `process.py`, else the industry contains "Bank" or "Insurance". Insurance brokers are not financial; V, MA and PYPL are not either. EV/EBITDA, EV/Revenue and a DCF are not meaningful for them (428 primary listings) |
| has_positive_ebitda | EBITDA > 0 |
| ev_ebitda_plausible | 0 < EV/EBITDA <= 100 (`EV_EBITDA_MAX`) |
| usable_for_multiples | Not a bank/insurer, positive EBITDA, plausible multiple, market cap, EV and sector present, main share class. Only these rows are used for industry EV/EBITDA multiples and should be used for ML training of EV/EBITDA |
| ev_revenue_plausible | 0 < EV/Revenue <= 30 (`EV_REVENUE_MAX`) |
| usable_for_ev_revenue | Not a bank/insurer, revenue > 0, plausible EV/Revenue, market cap, EV and sector present, main share class. Also covers **loss-making** companies (negative EBITDA), for which EV/EBITDA cannot be used |
| is_primary_listing | False for the second share class of a company (e.g. GOOG next to GOOGL); such rows are not used for medians |

### financials.csv (one row per company and fiscal year, usually 4-5 years)

`ticker, fiscal_year_end, currency, revenue, ebitda, ebit, net_income,
pretax_income, tax_provision, interest_expense, depreciation_amortization,
capex, change_in_working_capital, operating_cash_flow, free_cash_flow,
total_debt, cash, total_equity, total_assets, minority_interest,
shares_outstanding`

* `capex` is stored as a **positive** number (money spent).
* `change_in_working_capital` has the sign of the cash flow statement:
  negative = cash was tied up in working capital.
* If Yahoo has no EBITDA row, EBITDA = EBIT + depreciation & amortization.
  If there is no free cash flow row, FCF = operating cash flow - capex.
* The mapping from Yahoo row names to our columns (with fallbacks) is the
  dictionary `FINANCIAL_ITEMS` in `process.py`.

### financials_history.csv (long history for ML training, one row per company and fiscal year)

Same columns as financials.csv plus `fiscal_year` and `source`:

`ticker, fiscal_year, fiscal_year_end, currency, revenue, ..., shares_outstanding, source`

* `source = "SEC"`: US companies with at least `SEC_MIN_YEARS_WITH_REVENUE`
  (4) SEC years with revenue. Usually 2009-2010 until today (15+ years), in USD.
* `source = "Yahoo"`: all European and Swiss companies, and US companies the
  SEC could not cover (no CIK, no XBRL data, download failed). Same rows as
  financials.csv.
* One company never mixes both sources (they define some items differently).
* `fiscal_year` = calendar year in which the fiscal year ends (Apple's year
  ending 2024-09-28 is 2024). 52/53-week years ending in the first 7 days of
  January count for the previous year (2016-01-02 -> 2015).
* `financials.csv` is unchanged (Yahoo only); use it for the latest values.

How the SEC columns are built (differences to Yahoo):

| Column | SEC tags (first available) / rule |
|---|---|
| revenue | `revenue_by_year()` in `sec_edgar.py` (changed 27 Nov 2026; before, the largest tag won, which counted excise taxes for e.g. BF-B, TAP, STZ and mixed gross and net revenue): 1. tag order `Revenues`, `...ExcludingAssessedTax`, the three `SalesRevenue...` tags, `...IncludingAssessedTax` last; 2. a tag below half of another tag in the same year is a sub-total and is ignored; 3. if "including tax" is smaller than "excluding tax", the smaller one is used; 4. one main tag per company (the first with a value in the newest year), other tags only fill missing years; 5. at a tag change the two tags must agree within 10%, otherwise the older years get no revenue (no fake growth). SEC revenue is within +-10% of Yahoo for 97.9% of US non-financial companies |
| ebit | `OperatingIncomeLoss`; if missing: pretax income + interest expense (like Yahoo's EBIT) |
| ebitda | ebit + depreciation_amortization (no EBITDA tag at the SEC) |
| net_income | `NetIncomeLoss`, `ProfitLoss` |
| pretax_income, tax_provision | `IncomeLossFromContinuingOperationsBeforeIncomeTaxes...`, `IncomeTaxExpenseBenefit` |
| interest_expense | `InterestExpense`, `InterestExpenseNonoperating`, `InterestExpenseDebt` |
| depreciation_amortization | `DepreciationDepletionAndAmortization`, `DepreciationAndAmortization`, `DepreciationAmortizationAndAccretionNet`, `Depreciation` (the last one is without amortization, a bit too small) |
| capex (positive) | `PaymentsToAcquirePropertyPlantAndEquipment`, `PaymentsToAcquireProductiveAssets`, `PaymentsToAcquireMachineryAndEquipment` |
| operating_cash_flow | `NetCashProvidedByUsedInOperatingActivities` (`...ContinuingOperations`) |
| free_cash_flow | operating_cash_flow - capex |
| change_in_working_capital | only `IncreaseDecreaseInOperatingCapital` (sign flipped to the cash flow sign). Few companies report this total, so the column is **mostly empty** for SEC rows. Adding up the single items (receivables, inventories, payables, ...) is unreliable because companies use very different items |
| cash | `CashAndCashEquivalentsAtCarryingValue`, `CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents` |
| total_debt | **approximation**, first rule that works: 1) `DebtLongtermAndShorttermCombinedAmount` (all debt); 2) `LongTermDebt` (incl. current part) + `ShortTermBorrowings` or `CommercialPaper`; 3) `LongTermDebtNoncurrent` + `DebtCurrent`; 4) `LongTermDebtNoncurrent` + `LongTermDebtCurrent` + short-term borrowings (the `...AndCapitalLeaseObligations...` tags are fallbacks). Operating lease liabilities are not included (Yahoo often includes them), so SEC debt is often lower than Yahoo's. Banks: mostly incomplete |
| total_equity | `StockholdersEquity`, `StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest` |
| total_assets, minority_interest | `Assets`, `MinorityInterest` |
| shares_outstanding | `CommonStockSharesOutstanding` (balance sheet date); otherwise the 10-K cover page number `dei:EntityCommonStockSharesOutstanding` (counted up to 120 days after year end). **Not adjusted for later stock splits** (e.g. Apple before 2014 and 2020) |

Balance sheet values are taken on the fiscal year end date (the end date of
the income statement year).

### prices_monthly.csv

`ticker, date, close, adj_close, currency` - monthly prices for the last 20
years (`PRICE_HISTORY_PERIOD`, 240 months for most shares; younger companies
have fewer). `date` is the first day of the month, the price is the close of
the last trading day of that month (for the running month: the latest close).

* `close` is adjusted for **stock splits** only (Yahoo with
  `auto_adjust=False`): Apple's `close` of April 2014 is 21 USD, not the
  about 600 USD paid on that day, because of the later 7-for-1 (2014) and
  4-for-1 (2020) splits. So `close` x today's number of shares gives the
  correct market cap, also for old months.
* `adj_close` is adjusted for dividends and splits (use it for returns).
* Beta still uses only the last 60 months.

### splits.csv

`ticker, date, split_ratio` - all stock splits Yahoo knows for our companies
(in the last 20 years), from the same batch download as the prices
(`yf.download(..., actions=True)`). `split_ratio` 4.0 = 4-for-1 split (one
share becomes four), 0.1 = 1-for-10 "reverse split". The data is monthly, so
`date` is the **first day of the month** of the split, not the exact day.
Checked (Nov 2026): AAPL 7.0 (2014-06) and 4.0 (2020-08), NVDA 4.0 (2021-07)
and 10.0 (2024-06), GOOGL 20.0 (2022-07).

### multiples_history.csv (historic multiples for ML training, one row per company and fiscal year)

The multiples of every company **at the end of each fiscal year** of
`financials_history.csv`: up to 17 years for US companies (SEC), 4-5 years for
the others (Yahoo). Many more training rows for the multiple models than the
~3,200 rows of companies.csv. Built by `data_pipeline/history_multiples.py`.

| Column | Meaning |
|---|---|
| ticker, fiscal_year, fiscal_year_end, source | Like financials_history.csv (`source` SEC or Yahoo) |
| region, sector, industry | From companies.csv (today's classification) |
| currency, trading_currency, currency_mismatch | `currency` = currency of the statements of that row. `currency_mismatch` = trading currency differs, the market cap was converted with today's FX rate (approximation) |
| price_date, price_local, price | Month of the price used (`YYYY-MM`), share price in the trading currency (`close` of prices_monthly.csv, split-adjusted) and in `currency` |
| shares_reported, split_factor, shares_adjusted | Share count as in financials_history.csv, the factor used to bring it to today's split basis (see below) and the result |
| shares_check_ok | The split-adjusted share count of the **latest** fiscal year is within 25% (`HISTORY_SHARES_MAX_DIFFERENCE`) of today's share count (companies.csv `shares_outstanding` or market_cap / price). Same value for all rows of a company |
| market_cap | price x shares_adjusted |
| total_debt, cash, minority_interest | Of that fiscal year, missing = 0 (like companies.csv) |
| enterprise_value | market_cap + total_debt - cash + minority_interest |
| revenue, ebitda | Of that fiscal year (annual values, not TTM) |
| ev_ebitda, ev_revenue | Only if EBITDA > 0 / revenue > 0 |
| market_cap_usd, enterprise_value_usd | Converted with today's FX rate (for size comparisons) |
| is_bank_or_insurance, is_primary_listing | Like companies.csv |
| ev_ebitda_plausible, ev_revenue_plausible | 0 < x <= 100 (`EV_EBITDA_MAX`) / 0 < x <= 30 (`EV_REVENUE_MAX`) |
| usable_for_multiples, usable_for_ev_revenue | All checks together: not a bank/insurer, main share class, `shares_check_ok`, market cap, EV and sector present, plausible multiple. **Use only these rows for training.** `currency_mismatch` rows are not excluded; filter them yourself if needed |

**Share price.** The last monthly `close` in the month of the fiscal year end
(e.g. September 2015 for Apple's year ending 2015-09-26). If that month is
missing, up to 2 months earlier (`HISTORY_PRICE_MAX_MONTHS_BACK`), otherwise
the row has no market cap.

**Stock splits.** Prices are split-adjusted (see prices_monthly.csv), so the
old share counts must be brought to today's "split basis" too:
`shares_adjusted = shares_reported x product of the later splits`. But the
reported counts are a mix:

* An SEC value is taken from the **newest** annual report that contains that
  year, and after a split companies restate the previous year. Example
  Apple: 2012 = 939 million (as filed, needs x7 x4 = x28), 2013 = 6,294
  million (from the 2014 report, already x7, needs only x4).
* Yahoo's 4-5 years are usually already adjusted (NVDA January 2023: 24.7
  billion, i.e. already after the 10-for-1 split of June 2024).

So for each year we try all possibilities "the first k later splits are
already included" (k = 0, 1, 2, ...) and take the one closest to the share
count of the next newer year (from new to old; the newest year is compared
with today's count). Share counts change only by a few percent per year,
splits by x1.5, x2, x4, x10 ..., so the right choice is clear. A split in the
same month as the fiscal year end is also handled this way (we only know the
month).

Fallbacks (the number of cases is written to the log):

* **Unit errors**: some SEC share counts are reported in thousands by
  mistake (Advance Auto Parts 2009: 93,623 instead of 93.6 million). A jump
  by a factor between 500 and 2,000 (or 500,000 and 2 million) compared with
  the next newer year is corrected by x1,000 (x1,000,000)
  (`UNIT_ERROR_FACTORS`).
* **Splits Yahoo does not know**: if the adjusted count still jumps from one
  fiscal year to the directly following one by a typical split ratio (2, 3,
  4, 5, ..., 10, 20, ..., 100, or 1/2, 1/10 ... for reverse splits) within 3%
  (`SPLIT_GUESS_RATIOS`, `SPLIT_GUESS_TOLERANCE`), the jump is treated as a
  split and the older years are multiplied by it. Risk: a merger or rights
  issue that exactly doubles the share count is treated as a split too (rare;
  e.g. Banc of California / PacWest 2023, a bank, so not usable anyway).

Spot check (Nov 2026), EV/EBITDA per fiscal year, no jumps at split dates:
| Fiscal year | AAPL | NVDA | MSFT | NESN.SW | SAP.DE |
|---|---|---|---|---|---|
| 2012 | 10.6 | 9.8 | 10.9 | - | - |
| 2013 | 7.9 | 7.8 | 10.2 | - | - |
| 2014 | 10.3 | 12.4 | 11.5 | - | - |
| 2019 | 13.8 | 21.7 | 20.6 | - | - |
| 2020 | 26.4 | 42.1 | 25.0 | - | - |
| 2021 | 20.1 | 58.3 | 26.3 | - | - |
| 2022 | 17.6 | 55.5 | 20.3 | 20.9 | 18.4 |
| 2023 | 21.8 | 84.8 | 25.6 | 17.2 | 22.3 |
| 2024 | 26.7 | 44.0 | 26.9 | 13.5 | 42.1 |
| 2025 | 26.4 | 35.3 | 24.7 | 15.8 | 20.1 |

Splits in this period: AAPL 7:1 (June 2014) and 4:1 (Aug 2020), NVDA 4:1 (July 2021) and 10:1 (June 2024). NVDA's high values are real (high growth valuation, low EBITDA in 2010 and 2023). NESN.SW and SAP.DE have only the 4-5 Yahoo years. Fiscal years: AAPL ends in September, NVDA in January, MSFT in June.

### sector_multiples.csv

Median, 25% and 75% quantile of EV/EBITDA and of EV/Revenue per group.
Column `group_type`:

* `all` - all usable companies
* `sector` - per Yahoo sector (all regions together, any count - check the counts!)
* `sector_region` - per sector and region, only if at least 5 companies
* `industry` - per Yahoo industry, only if at least 5 companies

EV/EBITDA (`count`, `ev_ebitda_median`, `ev_ebitda_p25`, `ev_ebitda_p75`)
uses the companies with `usable_for_multiples`; EV/Revenue
(`ev_revenue_count`, `ev_revenue_median`, `ev_revenue_p25`, `ev_revenue_p75`)
the companies with `usable_for_ev_revenue` (more companies, also
loss-making ones). If one of the two counts of a sector x region or industry
group is below 5, that multiple is left empty. Second share classes are not
used.

### index_prices_monthly.csv

`region, index_ticker, date, close, adj_close` - monthly prices of the market
index of each region (up to 20 years). Downloaded together with the share prices.

| Region | Index | Yahoo ticker | Note |
|---|---|---|---|
| US | S&P 500 | `^GSPC` | |
| Switzerland | SPI (Swiss Performance Index) | `^SSHI` | `^SSMI` (SMI) is the fallback |
| Europe | STOXX Europe 600 | `^STOXX` | `^STOXX50E` (Euro Stoxx 50) is the fallback; `^SXXP` does not work on Yahoo |

All three were checked with yfinance 1.8.0 (Nov 2026): at least 120 months of history.
They are in `config.MARKET_INDEX_BY_REGION`. If an index cannot be downloaded,
the update still works; the beta columns of that region are empty and
`validate.py` warns.

### sector_betas.csv

Median **unlevered** beta per group, for the valuation of a company by the
beta of its industry. Columns: `group_type` (`all`, `sector`, `sector_region`,
`industry`, same rules as sector_multiples.csv: at least 5 companies for
sector x region and industry), `sector`, `industry`, `region`, `beta_count`
(companies used), `median_beta_unlevered`, `median_beta_adjusted`,
`median_debt_to_equity_market`. Banks/insurers and companies without
`beta_unlevered` are not used. (sector_multiples.csv is unchanged.)

### macro.csv

`date, series, value, description` - government bond yields in percent since
2010: `DGS10` (US, daily), `IRLTLT01CHM156N` (Switzerland), `IRLTLT01DEM156N`
(Germany, use for EUR), `IRLTLT01GBM156N` (UK), `IRLTLT01FRM156N` (France),
the last four monthly. `load_data.latest_risk_free_rate("DGS10")` returns the
latest value as decimal (0.049 = 4.9%).

### fx_rates.csv

`currency, usd_per_unit, date` - US dollars for 1 unit of the currency (USD = 1,
GBp = GBP / 100).

### universe.csv and metadata.json

`universe.csv` is the ticker list this database was built from.
`metadata.json` has the time of the update, duration, number of companies per
region, failed tickers, warnings, check statistics and the yfinance version.

## Beta (beta.py)

Beta = how strongly a share moves with the market
= Cov(share returns, market returns) / Var(market returns), with monthly
returns. Used in the DCF for the cost of equity (CAPM).

1. Monthly returns from `adj_close` (dividends and splits included). Months
   missing in the price history give no return (a gap is never treated as one month).
2. Returns of the share and of the index of its region are matched by month;
   the last 60 common months (`BETA_MONTHS`) are used, at least 36
   (`BETA_MIN_MONTHS`), otherwise `beta_regression` is empty.
3. Betas outside -1..4 (`BETA_MIN`, `BETA_MAX`) are treated as bad data and set to
   empty; the count is written to the log.
4. `beta_adjusted` = 0.67 x raw + 0.33 x 1 (Blume): measured betas tend to move
   towards 1, Bloomberg uses the same adjustment.
5. **Unlevering** removes the effect of debt, so that companies with different
   debt can be compared: `beta_unlevered = beta / (1 + (1 - tax) x D/E)`
   with `D/E = debt_to_equity_market`, `tax = tax_rate` (fallback
   `DEFAULT_TAX_RATE` = 25%). The app takes the median unlevered beta of the
   industry from `sector_betas.csv` and **relevers** it with the D/E and tax rate of
   the company it values: `beta_relevered = beta_unlevered x (1 + (1 - tax) x D/E)`.
   The functions are `beta.unlever_beta()` and `beta.relever_beta()`.

Test (Nov 2026, our beta / Yahoo `beta`): AAPL 1.09 / 1.09, MSFT 1.05 / 1.05,
NESN.SW 1.05 / 0.48, ULVR.L 0.62 / 0.47, SAP.DE 1.01 / 0.71. Yahoo's value is
5y monthly against a different index and updated at other dates, so values
differ; for Swiss and European shares the difference is larger.

## Quality checks (validate.py)

Errors (block the update):
* a file or required column is missing; tickers not unique
* less than 85% of the tickers downloaded, or less than 75% in one region
* less than 95% with market cap, 90% with revenue, 90% with sector
* infinite numbers; market cap <= 0
* median EV/EBITDA of usable companies not between 5 and 40 (only a warning if fewer than 20 usable companies)
* newest US 10-year yield older than 30 days or outside -2% to 20%; FX rate missing for a currency
* fewer than 90% of the companies of the current database. This also stops a
  small test run (`--limit`) from replacing a full database. To go back from a
  full database to a test database, delete or rename `data/current` first.
* financials_history.csv: a required column is missing, a ticker + fiscal_year
  appears twice, a `source` other than SEC / Yahoo, or a company of
  financials.csv is missing (data would be lost)
* splits.csv or multiples_history.csv missing / a required column missing;
  a ticker + fiscal_year appears twice in multiples_history.csv

Warnings (do not block the update, because the SEC step is optional):
* less than 70% of the US companies have SEC rows (`MIN_SHARE_US_WITH_SEC`)
* median number of SEC years with revenue per US company below 8
  (`MIN_MEDIAN_SEC_YEARS`)
* both only with at least 20 US companies; in a small test run the numbers
  are only written to `metadata.json` (`stats`)
* SEC download failed for some companies (older SEC data or Yahoo rows used)
* less than 80% of the companies have `beta_regression` (`MIN_SHARE_WITH_BETA`,
  only with at least 20 companies), or a market index has 36 months of prices or fewer
* multiples_history.csv: `splits.csv` is empty; less than 60% of the rows
  with an EV are usable for EV/EBITDA (`MIN_SHARE_HISTORY_ROWS_USABLE`); the
  median EV/EBITDA of a fiscal year (with at least 20 usable rows) is not
  between 5 and 40; the EV of the latest fiscal year is within 30% of
  today's EV (companies.csv) for less than 60% of the companies
  (`MIN_SHARE_HISTORY_EV_CLOSE_TO_TODAY`; the share price has moved since the
  fiscal year end, so not all can be close, but a low share means a share
  count or unit problem)

## Development history

How the pipeline grew, in order, and which problem each step solved:

* **v1 - Yahoo-only snapshot.** Universe from Wikipedia (S&P 500/400/600,
  STOXX 600, SPI), `info` + annual statements per ticker from Yahoo, cache,
  quality checks before replacing `data/current`. Result: 2,245 companies with
  today's market cap, EV and multiples.
  *Problem found:* Yahoo only gives the last 4-5 annual reports - too short
  to train a growth / cash flow forecast.
* **v2 - SEC EDGAR history for US companies.** XBRL "companyfacts" per
  company, mapped to the same columns as Yahoo -> `financials_history.csv`
  (median 17 years, 2009-2025; Europe/Switzerland keep their Yahoo years).
* **v3 - own beta.** Regression beta of 60 monthly returns against the index
  of the company's region (S&P 500, SPI, STOXX 600) instead of Yahoo's beta
  (different index and dates), Blume adjustment, unlevered peer betas per
  sector / industry (`sector_betas.csv`) for relevering in the DCF.
* **Fixes found in review.**
  * ML.PA had a Yahoo market cap of 0, and one such value made the whole
    update fail validation -> single bad values are now warnings (only many
    of them are an error), and a market cap of 0 is replaced by price x shares.
  * Companies with two share classes were counted twice in peer medians, and
    Lindt (LISN.SW / LISP.SW) had a market cap about 4x wrong for one class ->
    `is_primary_listing`: only the main share class is used for medians and ML.
* **v4 - historic multiples and EV/Revenue.** The multiple models only had
  ~2,250 training rows (one per company, today). Changes:
  * 20 years of monthly prices instead of 10 (so every SEC year has a price)
    and stock splits from the same Yahoo request (`splits.csv`).
  * Split adjustment of old share counts: prices are split-adjusted, reported
    share counts are a mix (SEC restates the previous year after a split,
    Yahoo is mostly adjusted) -> per year the split factor that fits the
    neighbouring years; fallbacks for unknown splits and SEC unit errors.
  * `multiples_history.csv`: EV/EBITDA and EV/Revenue per company and fiscal
    year (about 25,700 rows, of which about 16,700 usable for EV/EBITDA).
  * EV/Revenue (`usable_for_ev_revenue`, quartiles in `sector_multiples.csv`)
    so that loss-making companies (negative EBITDA) can be valued too.
* **Simplification for readers (16 Nov 2026).** No new feature and no changed
  number: the code was rewritten so that it reads more like a notebook. Every
  file now starts with a "HOW TO READ THIS FILE" map (numbered steps ->
  function names), small helper functions that were used only once were moved
  into their caller as commented steps (e.g. the steps of
  `update.run_steps`, the eight steps of `process.build_tables`), and list
  comprehensions, nested functions and one-line if/else were replaced by plain
  loops. Removed: the unused setting `MARKET_INDEX_NAMES` and fallbacks for
  cases that no longer occur. Checked by rebuilding all tables offline from
  the caches before and after: every table is identical cell by cell.
* **v5 - European mid and small caps (23 Nov 2026).** Europe had only the
  STOXX 600 (large companies) against S&P 500/400/600 in the US, so the data
  was skewed towards large European companies. Added the Yahoo screener (see
  "European mid and small caps"): Europe grew from about 540 to 1,381
  companies, e.g. Redcare Pharmacy and Apotea. `macro.py`
  also downloads the 10-year yields of Sweden, Denmark, Norway and Poland
  (`MORE_BOND_YIELDS`), so these companies get the risk-free rate of their
  own currency instead of the German one.
  Also added: the large US companies outside the S&P indices ("Yahoo
  screener US", above 5 billion dollars, +147 companies, e.g. SpaceX), so
  recent IPOs and companies without profits are covered too. 3,233
  companies in total. And two download fixes: Yahoo's parallel price
  request silently skipped up to 25% of the tickers (in one run 441 US
  companies had no price history, so no historic multiples and no beta);
  missing tickers are now asked again one by one, and `validate.py`
  stops the update if fewer than 90% of a region's companies have prices.
  The FX rates and the market indices are now also asked one by one.

## Known limitations

* Debt and cash: today's enterprise value uses Yahoo's total debt (with leases) and total cash (with short-term investments); the history uses the balance sheet of each year (SEC debt without operating leases). The median difference is about 1%, and the ML target compares a company with its peers of the same year, so most of it cancels out.
* Some SEC revenue cannot be cleaned with a tag rule: MO (only one tag, incl. excise tax), RSG, restated companies (GFF, SWX, GEF), SUPN (the SEC maps it to the combined Supernus/Indivior filer) and NBIS (its history up to 2021 is Yandex).
* Beta: stock returns include dividends, the US and EU index returns do not. Measured effect: about 0.003 on a beta after the peer median, far below the estimation noise.

* Yahoo Finance is not an official data source: values can be missing, late or
  occasionally wrong (e.g. a wrong unit for some UK price months).
* Yahoo blocks too many requests. A partial update (with the cache of the
  last 7 days) takes about 1 h (up to 1.5 h), of which about 25 minutes are
  the analyst estimates; a full download from scratch takes 4 to 6 h and may
  need to be started several times (the cache makes this cheap).
* Index members are taken from Wikipedia today, so the universe has
  survivorship bias (companies that left an index are not in the history).
* Sectors: the app should use Yahoo `sector` / `industry`, not `index_sector`
  (different systems per region).
* Bank/insurer detection uses the Yahoo industry name only. E.g. Legal &
  General is "Asset Management" on Yahoo and is not flagged.
* Missing debt / cash / minority interest are treated as 0.
* Beta: the indices are **price indices** (without dividends), the shares use
  `adj_close` (with dividends). Dividends are small compared with the
  monthly price moves, so the effect on beta is small, but not zero.
* Beta of UK shares (Europe region): prices are in GBP, the STOXX Europe 600 is
  in EUR. We do not convert, so the beta also contains some GBP/EUR movement
  (and the same holds for the other non-EUR shares: CHF, SEK, DKK, NOK, PLN).
  The STOXX 600 itself is not a pure EUR index either.
* Beta: one index per region: Swiss shares are measured against the SPI, all
  other European shares against the STOXX 600, whatever their home country.
* Beta: the newest month is the running month (partial); 5 years of monthly
  returns give a standard error of about 0.2-0.3 on beta. Beta uses today's
  index members only (survivorship, see above), and the debt ratio is of today,
  not of the last 5 years.
* `debt_to_equity_market` uses `total_debt` (includes leases, missing = 0)
  and the market cap of today.
* Total debt from Yahoo includes lease liabilities.
* FX rates are today's rates; historic statements are not converted.
* PEDU.SW was reported as dead but works again (renamed Infomaniak); only
  WKB.SW is in `KNOWN_DEAD_TICKERS`.
* FRED blocks browser-like User-Agents; `config.FRED_HEADERS` is therefore empty
  (Wikipedia needs the browser User-Agent, FRED must not get it).
* SEC EDGAR history only exists for US companies (European and Swiss
  companies do not file with the SEC); they keep the 4-5 Yahoo years.
* SEC data starts with XBRL reporting: 2009 for large companies, 2011 for
  small ones (plus the comparison years in the first report).
* Companies use different XBRL tags, some use their own company-specific tags
  that we do not read. Banks and insurers often have no revenue, capex or
  debt in our columns (e.g. Berkshire Hathaway has no total_debt). Recent
  IPOs and spin-offs have only a few SEC years.
* SEC total_debt is an approximation without lease liabilities (see table
  above); change_in_working_capital is mostly empty for SEC rows.
* SEC and Yahoo values of the same year can differ (restated values,
  different definitions), so the two sources are never mixed for one company.
  Comparison on ~2,300 company-years of 594 US companies (Nov 2026): within 2%
  for revenue 91%, net income 97%, operating cash flow / pretax income / tax /
  total assets 99-100%, capex 82%, D&A 71%. Bigger differences:
  * `ebit`: Yahoo's EBIT = pretax income + interest expense, the SEC value is
    operating income (`OperatingIncomeLoss`); only 38% within 2%, median
    SEC/Yahoo 0.99. So `ebit` and `ebitda` of SEC rows and Yahoo rows are
    not exactly the same thing.
  * `total_debt`: only 28% within 2% (no operating leases at the SEC).
  * revenue of banks, insurers and oil & gas companies: banks often tag
    only a part of their revenue (e.g. fees), oil & gas companies include
    gains on hedging contracts. Most of the revenue differences are there.
* `fiscal_year` is not the calendar year: Apple's fiscal 2024 ended in
  September 2024, Microsoft's in June 2024. For a comparison across companies
  in the same calendar period, use `fiscal_year_end`.
* Share counts in old SEC years are not adjusted for later stock splits in
  financials_history.csv (multiples_history.csv adjusts them, see there).
* multiples_history.csv: today's FX rates for old years (`currency_mismatch`);
  today's sector / industry and index membership (survivorship bias: only
  companies that are in an index today); debt and cash of the fiscal year
  with the price of the last month of the fiscal year; annual EBITDA /
  revenue, not TTM; SEC EBITDA is EBIT + D&A and missing for companies without
  a D&A tag (e.g. Alphabet before 2021), so their EV/EBITDA is empty there.
* Split dates are only known to the month (monthly data).
