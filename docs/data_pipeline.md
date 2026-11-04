# Data pipeline

The data pipeline downloads company data from the internet, cleans it, checks
it and saves it as CSV files in `data/current/`. The Streamlit app and the ML
training script only read these CSV files (with `data_pipeline/load_data.py`),
so they never need to call an API themselves.

All settings (folders, waiting times, thresholds, URLs) are in `config.py`.

## How to run

From the project folder, with the virtual environment active:

```
python -m data_pipeline.update                    # full update, ~2250 companies, about 1.5-2 hours
python -m data_pipeline.update --limit 30         # quick test with ~30 companies spread over the regions
python -m data_pipeline.update --tickers AAPL,NESN.SW,ULVR.L    # only these tickers
python -m data_pipeline.update --limit 30 --tickers AAPL        # sample + these tickers
python -m data_pipeline.update --regions US,Switzerland         # only some regions
python -m data_pipeline.update --force-refresh    # ignore the cache, download everything again
python -m data_pipeline.tickers                   # only refresh data/tickers/universe_snapshot.csv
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
| 2 | `download.py` | For each ticker downloads `info` and the three annual statements from Yahoo Finance and saves them in `data/raw_cache/<ticker>.json`. Pauses between tickers, waits longer when Yahoo says "too many requests". Also downloads 10 years of monthly prices in batches of 100 tickers. |
| 3 | `macro.py` | Downloads 10-year government bond yields from FRED (risk-free rate for the DCF) and FX rates from Yahoo. If a FRED series fails, the old values from `data/current/macro.csv` are reused (with a warning). |
| 4 | `process.py` | Builds the clean tables from the raw cache and writes them to `data/staging/`. |
| 5 | `validate.py` | Quality checks on `data/staging/`. Errors block the update, warnings do not. |
| 6 | `update.py` | Only if there are no errors: `data/current` is moved to `data/backups/<date_time>` (the newest 3 backups are kept) and `data/staging` becomes `data/current`. If there are errors, `data/current` is not touched and `data/staging` is kept so you can look at it. |

Log files of each run are in `data/logs/`.

## Folders

| Folder | In git? | Content |
|---|---|---|
| `data/tickers/` | yes | `universe_snapshot.csv`, fallback list of all tickers |
| `data/current/` | yes | the live database (files below) |
| `data/staging/` | no | new data that is being checked |
| `data/raw_cache/` | no | raw Yahoo answers, one JSON per ticker |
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
* Total debt from Yahoo includes lease liabilities.
* FX rates are today's rates; historic statements are not converted.
* PEDU.SW was reported as dead but works again (renamed Infomaniak); only
  WKB.SW is in `KNOWN_DEAD_TICKERS`.
* FRED blocks browser-like User-Agents; `config.FRED_HEADERS` is therefore empty
  (Wikipedia needs the browser User-Agent, FRED must not get it).
