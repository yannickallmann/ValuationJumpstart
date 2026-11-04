# Data pipeline

The data pipeline downloads company data from the internet (Yahoo Finance,
SEC EDGAR, FRED), cleans it, checks it and saves it as CSV files in `data/current/`. The Streamlit app and the ML
training script only read these CSV files (with `data_pipeline/load_data.py`),
so they never need to call an API themselves.

All settings (folders, waiting times, thresholds, URLs) are in `config.py`.

## How to run

From the project folder, with the virtual environment active:

```
python -m data_pipeline.update                    # full update, ~2250 companies, about 1.5-2 hours (+15 min SEC without cache)
python -m data_pipeline.update --limit 30         # quick test with ~30 companies spread over the regions
python -m data_pipeline.update --tickers AAPL,NESN.SW,ULVR.L    # only these tickers
python -m data_pipeline.update --limit 30 --tickers AAPL        # sample + these tickers
python -m data_pipeline.update --regions US,Switzerland         # only some regions
python -m data_pipeline.update --force-refresh    # ignore the cache, download everything again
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
| 1 | `tickers.py` | Reads the member lists of S&P 500 / 400 / 600, STOXX Europe 600 and SPI from Wikipedia and builds the Yahoo ticker of each company (e.g. `NESN.SW`). If a Wikipedia page fails, the rows of that index from `data/tickers/universe_snapshot.csv` are used. Duplicates (Swiss companies in STOXX 600 and SPI) are merged. |
| 2 | `download.py` | For each ticker downloads `info` and the three annual statements from Yahoo Finance and saves them in `data/raw_cache/<ticker>.json`. Pauses between tickers, waits longer when Yahoo says "too many requests". Also downloads 10 years of monthly prices in batches of 100 tickers, and the monthly prices of the three market indices used for beta (one request). |
| 3 | `sec_edgar.py` | Long annual history (10-15+ years) of the **US** companies from SEC EDGAR, see below. Keeps a reduced copy per company in `data/sec_cache/CIK<number>.json`. If this step fails, the update still continues (see "SEC EDGAR step"). |
| 4 | `macro.py` | Downloads 10-year government bond yields from FRED (risk-free rate for the DCF) and FX rates from Yahoo. If a FRED series fails, the old values from `data/current/macro.csv` are reused (with a warning). |
| 5 | `process.py` | Builds the clean tables from the raw caches and writes them to `data/staging/`. Our own beta is calculated here (`beta.py`). |
| 6 | `validate.py` | Quality checks on `data/staging/`. Errors block the update, warnings do not. |
| 7 | `update.py` | Only if there are no errors: `data/current` is moved to `data/backups/<date_time>` (the newest 3 backups are kept) and `data/staging` becomes `data/current`. If there are errors, `data/current` is not touched and `data/staging` is kept so you can look at it. |

Log files of each run are in `data/logs/`.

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
  tags per column; the first one with a value wins (for revenue: the largest),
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
| total_debt, cash, minority_interest | Latest values. Missing debt/cash/minority interest are set to 0 |
| enterprise_value | EV = market_cap + total_debt - cash + minority_interest. The value of the whole business for shareholders and lenders. We compute it ourselves, because Yahoo's value mixes currencies for some companies |
| revenue_ttm, ebitda_ttm | Revenue and EBITDA of the last twelve months (TTM). Fallback: latest annual value |
| ebit, net_income | EBIT (latest annual), net income (TTM, fallback annual) |
| revenue_growth_1y, revenue_cagr_3y | Revenue growth of the last fiscal year and average growth over 3 years (from annual statements) |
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
| ev_ebitda, ev_revenue | Multiples. ev_ebitda only if EBITDA > 0 |
| market_cap_usd, enterprise_value_usd, revenue_usd | In US dollars |
| business_summary, website | Company description from Yahoo |
| data_date | Date the raw data was downloaded |
| is_bank_or_insurance | Yahoo industry contains "Bank" or "Insurance". EV/EBITDA is not meaningful for them |
| has_positive_ebitda | EBITDA > 0 |
| ev_ebitda_plausible | 0 < EV/EBITDA <= 100 (`EV_EBITDA_MAX`) |
| usable_for_multiples | Not a bank/insurer, positive EBITDA, plausible multiple, market cap, EV and sector present. Only these rows are used for industry multiples and should be used for ML training of multiples |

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
| revenue | the LARGEST of `Revenues`, `RevenueFromContractWithCustomerExcludingAssessedTax`, `...IncludingAssessedTax`, `SalesRevenueNet`, `SalesRevenueGoodsNet`, `SalesRevenueServicesNet` (some companies use `Revenues` for a small part of their revenue, so "first tag wins" would be wrong here) |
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

`ticker, date, close, adj_close, currency` - monthly prices for the last 10
years. `adj_close` is adjusted for dividends and splits (use it for returns).

### sector_multiples.csv

EV/EBITDA median, 25% and 75% quantile (and EV/Revenue median) over all rows
with `usable_for_multiples`. Column `group_type`:

* `all` - all usable companies
* `sector` - per Yahoo sector (all regions together, any count - check `count`!)
* `sector_region` - per sector and region, only if at least 5 companies
* `industry` - per Yahoo industry, only if at least 5 companies

### index_prices_monthly.csv

`region, index_ticker, date, close, adj_close` - monthly prices of the market
index of each region (10 years). Downloaded together with the share prices.

| Region | Index | Yahoo ticker | Note |
|---|---|---|---|
| US | S&P 500 | `^GSPC` | |
| Switzerland | SPI (Swiss Performance Index) | `^SSHI` | `^SSMI` (SMI) is the fallback; `^SSHI` has the full 10 years |
| Europe | STOXX Europe 600 | `^STOXX` | `^STOXX50E` (Euro Stoxx 50) is the fallback; `^SXXP` does not work on Yahoo |

All three were checked with yfinance 1.8.0 (Nov 2026): 120 months of history.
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

Warnings (do not block the update, because the SEC step is optional):
* less than 70% of the US companies have SEC rows (`MIN_SHARE_US_WITH_SEC`)
* median number of SEC years with revenue per US company below 8
  (`MIN_MEDIAN_SEC_YEARS`)
* both only with at least 20 US companies; in a small test run the numbers
  are only written to `metadata.json` (`stats`)
* SEC download failed for some companies (older SEC data or Yahoo rows used)
* less than 80% of the companies have `beta_regression` (`MIN_SHARE_WITH_BETA`,
  only with at least 20 companies), or a market index has 36 months of prices or fewer

## Known limitations

* Yahoo Finance is not an official data source: values can be missing, late or
  occasionally wrong (e.g. a wrong unit for some UK price months).
* Yahoo blocks too many requests. A full run takes about 1.5-2 hours; it may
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
* Share counts in old SEC years are not adjusted for later stock splits.
