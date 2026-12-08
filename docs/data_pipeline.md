# Data pipeline

The data pipeline (`data_pipeline/*.py`) builds the company database that the app and the ML
models use.

## What it produces and why

A valuation needs today's market data (price, market cap, debt, cash), the financial
statements of the last years and a peer group. Free APIs are slow and block heavy use, so we
do not call them from the app. Instead the pipeline downloads everything once, cleans and
checks it, and saves plain CSV files in `data/current/`. The Streamlit app and the training
scripts only read these files (through `data_pipeline/load_data.py`). All settings (folders,
waiting times, thresholds, URLs) are in `config.py`.

| Source | What we take |
|---|---|
| Yahoo Finance (`yfinance` 1.8.0) | Company info, the last 4-5 annual statements, 20 years of monthly prices, stock splits, market indices, FX rates, analyst consensus, stock screener |
| SEC EDGAR (XBRL "companyfacts") | Annual statements of US companies, mostly since 2007-2009 (median 17 years) |
| FRED | 10-year government bond yields (risk-free rate) |
| IMF World Economic Outlook (via DBnomics) | Real and nominal GDP growth per region, past and forecast |
| Wikipedia | Member lists of the indices |

The universe: S&P 500, 400 and 600 (US large, mid and small caps), STOXX Europe 600, SPI
(all Swiss listed companies), plus two lists from Yahoo's stock screener: European shares
above 500 million euros on 16 exchanges (the mid and small caps that the STOXX 600 leaves
out) and US shares above 5 billion dollars that are in no S&P index (recent IPOs, companies
without profits, partnerships). The current database (update of 30 Nov 2026) has 3,243
companies: US 1,653, Europe 1,386, Switzerland 204. 846 European and 152 US companies come
only from the screeners.

## How to run

From the project folder, with the virtual environment active:

```
python -m data_pipeline.update                      # partial update: about 1.5 h, reuses downloads of the last 7 days
python -m data_pipeline.update --force-refresh      # full update: downloads everything again, 4 to 6 h
python -m data_pipeline.update --limit 30           # quick test with about 30 companies
python -m data_pipeline.update --regions US,Switzerland --tickers AAPL,NESN.SW
python -m data_pipeline.validate                    # re-run the checks on data/staging
```

The app can start the same update with `run_update(progress=...)` from
`data_pipeline/update.py`. If Yahoo blocks us ("too many requests"), the run stops with
"rate limited - run again later, progress is saved". Every company already downloaded in the
last 7 days is taken from the cache (`data/raw_cache/`), so the next run continues where the
last one stopped. The last update took about 1.5 hours: 64 minutes for the database and about 25 more for
the analyst estimates.

## The 8 steps

| Step | File | What it does |
|---|---|---|
| 1 | `tickers.py` | Reads the index member lists from Wikipedia, builds the Yahoo ticker (e.g. `NESN.SW`), adds the two screener lists and merges duplicates (e.g. `STOXX 600; SPI`). If a source fails, its rows from `data/tickers/universe_snapshot.csv` are used. |
| 2 | `download.py` | Per ticker: Yahoo `info` and the three annual statements into `data/raw_cache/<ticker>.json`. In batches: 20 years of monthly prices with stock splits, and the three market indices for beta. Tickers that a batch silently skips are asked again one by one. |
| 3 | `sec_edgar.py` | Long annual history of the US companies from SEC EDGAR, cached in `data/sec_cache/`. Optional: if it fails, older cache files, the old SEC rows or the Yahoo rows are used (with a warning). |
| 4 | `macro.py` | Bond yields from FRED and FX rates from Yahoo. A failed FRED series keeps its old values (with a warning). |
| 5 | `process.py` | Builds all tables from the caches into `data/staging/`; beta in `beta.py`, historic multiples in `history_multiples.py`. |
| 6 | `validate.py` | Quality checks on `data/staging/`. Errors block the update, warnings do not. |
| 7 | `update.py` | Only if there is no error: `data/current` moves to `data/backups/<date_time>` and `data/staging` becomes `data/current`. |
| 8 | `gdp.py`, `analysts.py` | Extras outside the checked database: `data/gdp_growth.csv` and `data/analyst_consensus.csv`. A failure here is only a warning. |

## Staging, quality checks and backups

A new database is never written directly into `data/current`. It is built in
`data/staging/`, checked, and only then swapped in; the newest three backups are kept. After
an error `data/current` is not touched and `data/staging` stays for inspection. Logs are in
`data/logs/`.

Main errors (block the update): a file or required column missing, duplicate tickers or
duplicate ticker + fiscal year rows; fewer than 85% of the tickers downloaded (75% in one
region); fewer than 95% with market cap or 90% with revenue or sector; infinite values;
median EV/EBITDA of the usable companies outside 5 to 40; US 10-year yield older than 30
days or implausible; a missing FX rate; fewer than 90% of a region with a price history;
fewer than 90% of the company count of the current database. The last rule also stops a
small `--limit` test run from replacing the full database.

Warnings (do not block): low SEC coverage (under 70% of US companies, or median below 8 SEC
years), under 80% of companies with our own beta, a market index with too little history,
and plausibility checks on `multiples_history.csv` (share of usable rows, median EV/EBITDA
per year, latest-year EV close to today's EV for at least 60% of companies).

## Currencies

* companies.csv: every money value of a row is in the company's **reporting currency**
  (`financial_currency`), the currency of its annual report. Market data (price, 52-week
  range, market cap) is converted from the trading currency, so that market cap + debt -
  cash is consistent. Example: Unilever (`ULVR.L`) trades in London in pence but reports in
  EUR, so its `price` is in EUR; `price_local` is the price in the trading currency (pence
  already turned into GBP).
* Columns ending in `_usd` are converted to US dollars with `fx_to_usd` (USD per unit of the
  reporting currency). Use them only to compare sizes.
* financials.csv: reporting currency (column `currency`).
* financials_history.csv: SEC rows in USD, Yahoo rows in the reporting currency.
* prices_monthly.csv: trading currency, UK pence converted to GBP.
* multiples_history.csv: currency of the statements of that row. The market cap is converted
  from the trading currency with **today's** FX rate (we have no historic rates);
  `currency_mismatch = True` marks these rows (687 of 30,020).
* Multiples and ratios have no currency. Reporting currencies in the data: USD, EUR, GBP,
  CHF, SEK, PLN, NOK, DKK and GEL.

## Key rules

**SEC revenue.** Companies tag revenue differently and change tags over time.
`revenue_by_year()` in `sec_edgar.py` uses a fixed tag order (`Revenues`, then
`...ExcludingAssessedTax`, the `SalesRevenue...` tags, and `...IncludingAssessedTax` last).
A tag below half of another tag in the same year is a sub-total and is ignored; if
"including tax" is smaller than "excluding tax", the smaller one is used. Each company has
one main tag (the first with a value in the newest year); other tags only fill missing
years, and at a tag change both tags must agree within 10%, otherwise the older years get no
revenue (no fake growth). SEC revenue is within 10% of Yahoo for about 98% of US
non-financial companies.

**Financial companies** (`is_bank_or_insurance`). For banks, insurers, lenders and
investment holdings, debt is raw material rather than financing, and EBITDA has no meaning.
We therefore use no EV/EBITDA, EV/Revenue or DCF for them. `is_bank_or_insurance()` in
`process.py` applies, in this order: ticker lists `NOT_FINANCIAL_TICKERS` (e.g. V, MA, PYPL)
and `FINANCIAL_TICKERS` (mostly "Capital Markets" and "Asset Management" companies that are
clearly financial), then the industry lists (insurance brokers are not financial; banks,
mortgage finance, credit services and similar are), then any Yahoo industry containing
"Bank" or "Insurance". 429 companies are flagged.

**Debt and cash.** Today's debt and cash come from Yahoo's summary first, else from the last
balance sheet. If the summary says 0 but the balance sheet shows debt (or cash), the balance
sheet wins (18 companies when we added the rule, e.g. Schindler and Saga). If neither source
has a value, we assume 0 and set `debt_or_cash_missing = True`; the Football Field tab then
shows a note (one company in the current data). A missing minority interest is 0. Enterprise
value = market cap + debt - cash + minority interest, computed by us because Yahoo's value
mixes currencies for some companies.

**Growth over consecutive years.** `revenue_growth_1y` and `revenue_cagr_3y` only use fiscal
years that follow each other (year ends 300 to 430 days apart, the same test as the growth
model). With a gap the value is empty instead of showing a two-year change as one year.

**Historic multiples: splits and units** (`history_multiples.py`). For each fiscal year in
`financials_history.csv` we take the last monthly `close` of the fiscal year end month (up
to 2 months earlier if missing) and multiply it by the share count. Prices are
split-adjusted, but reported share counts are a mix: the SEC restates the previous year
after a split, Yahoo's years are mostly adjusted already. So for each year we try "the first
k later splits are already included" (k = 0, 1, 2, ...) and take the factor whose result is
closest to the next newer year (the newest year is compared with today's count). Two
fallbacks: a jump by about x1,000 or x1,000,000 against the next year is treated as a unit
error in the SEC data and corrected; a jump by a typical split ratio (2, 3, 4, 10, ... or
1/2, 1/10, ...) within 3% is treated as a split Yahoo does not know. A company's rows are
only usable if the adjusted count of its latest year is within 25% of today's count
(`shares_check_ok`).

**Beta** (`beta.py`). Our own beta is the slope of the share's monthly returns (`adj_close`)
on the returns of its region's index: S&P 500 (`^GSPC`) for the US, SPI (`^SSHI`) for
Switzerland, STOXX Europe 600 (`^STOXX`) for Europe. We use the last 60 common months, at
least 36; months missing in a price history give no return. Betas outside -1 to 4 are
treated as bad data. Then:

```
beta_adjusted   = 0.67 x beta_regression + 0.33 x 1                 (Blume)
beta_unlevered  = beta_adjusted / (1 + (1 - tax) x D/E)             (Hamada, D/E = debt / market cap)
beta_relevered  = beta_unlevered x (1 + (1 - tax) x D/E of the valued company)
```

The tax rate is the company's own (fallback 25%). `sector_betas.csv` holds the median
unlevered beta per group, for reference; the DCF uses the ML-adjusted peer beta (see
ml_peer_adjustment.md), relevered with `beta.relever_beta()`. 94% of the companies have a regression beta.

## Files in data/current

### companies.csv (one row per company, 3,243 rows)

| Column | Meaning |
|---|---|
| ticker, name, region, country, exchange | Identification; region is US, Europe or Switzerland |
| source_index | How the company entered the universe, e.g. `S&P 500` or `STOXX 600; SPI; Yahoo screener` |
| sector, industry | Yahoo sector and industry, the same system for all regions (use these for grouping). `index_sector` is the Wikipedia sector and differs by region |
| trading_currency, financial_currency, fx_to_usd | See "Currencies" |
| price_local, price, high_52w, low_52w | Share price in the trading currency; price and 52-week range in the reporting currency |
| shares_outstanding, market_cap | Number of shares; market cap = price x shares |
| total_debt, cash, minority_interest, debt_or_cash_missing | See "Debt and cash" |
| enterprise_value | market_cap + total_debt - cash + minority_interest |
| revenue_ttm, ebitda_ttm, net_income, ebit | Last twelve months from Yahoo, else the latest annual value; ebit is always the latest annual value |
| revenue_growth_1y, revenue_cagr_3y | Consecutive fiscal years only |
| ebitda_margin, net_debt_to_ebitda, debt_to_equity, roe, roa | Ratios; empty without a positive denominator |
| capex_pct_revenue, da_pct_revenue, nwc_change_pct_revenue, tax_rate | Shares of revenue, averages of the last 3 years; tax rate = tax / pretax profit of the last 3 profitable years, clipped to 0-50% |
| beta, employees | Yahoo's beta (for comparison) and employees |
| beta_regression, beta_adjusted, beta_r_squared, beta_months, debt_to_equity_market, beta_unlevered | Our own beta, see "Beta"; unlevered beta is empty for financial companies |
| ev_ebitda, ev_revenue | Only if EBITDA > 0 / revenue > 0 |
| market_cap_usd, enterprise_value_usd, revenue_usd | In US dollars |
| business_summary, website, data_date | Yahoo description, website, download date |
| is_bank_or_insurance | Financial company, see "Key rules" |
| is_primary_listing | False for a second share class or second listing (e.g. GOOG next to GOOGL); not used in medians or ML |
| has_positive_ebitda, ev_ebitda_plausible, ev_revenue_plausible | EBITDA > 0; 0 < EV/EBITDA <= 100; 0 < EV/Revenue <= 30 |
| usable_for_multiples | Not financial, primary listing, positive EBITDA, plausible EV/EBITDA, market cap, EV and sector present (2,606 companies) |
| usable_for_ev_revenue | The same with revenue > 0 and a plausible EV/Revenue, so it includes loss-making companies (2,732 companies) |

### financials_history.csv (one row per company and fiscal year, 30,020 rows)

The long history for ML training. Columns: `ticker, fiscal_year, fiscal_year_end, currency`,
the statement items `revenue, ebitda, ebit, net_income, pretax_income, tax_provision,
interest_expense, depreciation_amortization, capex, change_in_working_capital,
operating_cash_flow, free_cash_flow, total_debt, cash, total_equity, total_assets,
minority_interest, shares_outstanding`, and `source`.

* `source = "SEC"` (23,113 rows, 1,494 US companies): US companies with at least 4 SEC years
  with revenue whose newest SEC year is at most one year older than their newest Yahoo year,
  in USD. Most histories start between 2007 and 2009 (XBRL filings start in 2009, 2011 for
  small companies, but include earlier comparison years). The median US company has 17
  years with revenue.
* `source = "Yahoo"` (6,907 rows): all European and Swiss companies and the US companies the
  SEC could not cover; the same 4-5 years as `financials.csv`. This includes 23 US companies
  whose SEC revenue stops years ago (e.g. DTE Energy in 2017, after a change of the revenue
  tag): without this rule their valuation would start from these old figures. The saved ML
  models were trained before this rule was added (on 30,324 rows) and are unchanged.
* One company never mixes both sources, because they define some items differently.
* `fiscal_year` is the calendar year in which the fiscal year ends (Apple's year ending
  2024-09-28 is 2024; a 52/53-week year ending in the first 7 days of January counts for the
  previous year).
* `capex` is positive (money spent); `change_in_working_capital` has the cash flow sign
  (negative = cash tied up). Missing EBITDA = EBIT + D&A; missing free cash flow = operating
  cash flow - capex.
* SEC rows: EBIT is `OperatingIncomeLoss` (Yahoo: pretax income + interest), EBITDA = EBIT +
  D&A (the SEC has no EBITDA tag), total debt is an approximation without operating leases,
  `change_in_working_capital` is mostly empty, and share counts are not adjusted for later
  splits. The tag lists are the dictionaries `DURATION_ITEMS` and `INSTANT_ITEMS` in
  `sec_edgar.py`.

### multiples_history.csv (one row per company and fiscal year, 30,020 rows)

EV/EBITDA and EV/Revenue of every company at the end of each fiscal year of
`financials_history.csv`. This gives the peer models about seven times more usable training
rows than `companies.csv`. 19,220 rows are usable for EV/EBITDA and 20,831 for EV/Revenue.

| Column | Meaning |
|---|---|
| ticker, fiscal_year, fiscal_year_end, source | As in financials_history.csv |
| region, sector, industry | From companies.csv (today's classification) |
| currency, trading_currency, currency_mismatch | See "Currencies" |
| price_date, price_local, price | Month of the price used and the split-adjusted price in trading and statement currency |
| shares_reported, split_factor, shares_adjusted | Reported share count, factor to today's split basis, result |
| shares_check_ok | Adjusted count of the latest year within 25% of today's count; same value for all rows of a company |
| market_cap, total_debt, cash, minority_interest, enterprise_value | As in companies.csv, with the balance sheet of that fiscal year |
| revenue, ebitda, ev_ebitda, ev_revenue | Annual values of that year (not TTM) |
| market_cap_usd, enterprise_value_usd | Converted with today's FX rate |
| is_bank_or_insurance, is_primary_listing, ev_ebitda_plausible, ev_revenue_plausible | As in companies.csv |
| usable_for_multiples, usable_for_ev_revenue | All checks together, including `shares_check_ok`. Use only these rows for training |

### Other files

| File | Content |
|---|---|
| `financials.csv` | The latest 4-5 Yahoo annual statements (12,889 rows), same items as above. The mapping from Yahoo labels is `FINANCIAL_ITEMS` in `process.py` |
| `prices_monthly.csv` | `ticker, date, close, adj_close, currency`: 20 years of monthly prices. `close` is adjusted for splits only (so close x today's shares = market cap), `adj_close` also for dividends (use it for returns) |
| `splits.csv` | `ticker, date, split_ratio`: 1,476 stock splits (4.0 = 4-for-1, 0.1 = 1-for-10); `date` is the first day of the month |
| `index_prices_monthly.csv` | Monthly prices of the three market indices used for beta |
| `sector_multiples.csv` | Median, 25% and 75% quantile of EV/EBITDA and EV/Revenue per `group_type` (`all`, `sector`, `sector_region`, `industry`); sector x region and industry groups need at least 5 companies |
| `sector_betas.csv` | Median unlevered beta, adjusted beta and market D/E per group, same groups and rules |
| `macro.csv` | `date, series, value, description`: 10-year yields in percent since 2010 for the US (`DGS10`, daily) and monthly for Switzerland, Germany (used for EUR), UK, France, Sweden, Denmark, Norway and Poland |
| `fx_rates.csv` | `currency, usd_per_unit, date` for the 9 currencies plus GBp |
| `universe.csv`, `metadata.json` | The ticker list the database was built from, and the run summary |

### Analyst consensus (data/analyst_consensus.csv)

Written in step 8, outside the checked database: per company the price targets (low, median,
mean, high, number of analysts, recommendation) and the expected revenue growth for this and
next fiscal year. The price targets come from the download cache; the revenue estimates need
one extra Yahoo request per company (about 20-30 minutes). If the request for a company
fails, its old estimates are kept with their own `estimates_date`, so a blocked run does not
wipe the file. The current file has price targets for 3,075 and revenue estimates for 3,094
companies. The app turns the targets into an enterprise value for the football field and
compares the estimates with the ML growth forecast.

`data/gdp_growth.csv` (also step 8) holds real growth, inflation and nominal GDP growth per
region and year from the IMF, including its 5-year forecasts.

## Known limitations

* Yahoo Finance is not an official data source: values can be missing, late or wrong, and
  Yahoo throttles heavy use (a full download may need several starts).
* Index members, sectors and FX rates are today's, also in historic rows, so the history has
  survivorship bias.
* Only US companies have the long SEC history (mostly from 2007-2009); European and Swiss companies have 4-5 Yahoo years.
* SEC and Yahoo differ for some items (on about 2,300 company-years: revenue within 2% for
  91%, EBIT 38% because of the definition, total debt 28% because of leases). Today's EV
  uses Yahoo's debt with leases, the history the SEC balance sheet without them; the ML
  targets compare peers of the same year, so most of this cancels out.
* Some SEC revenue cannot be fixed by a tag rule, e.g. MO (only a tag including excise tax),
  restated companies (GFF, SWX, GEF), SUPN and NBIS (history of another filer). Banks,
  insurers and oil and gas companies are the least comparable.
* A financial company with an unusual Yahoo industry label can be missed.
* Beta: price indices against `adj_close` with dividends (effect about 0.003 on a peer
  median), no currency conversion for non-EUR European shares, one index per region, and a
  standard error of about 0.2-0.3 from five years of monthly returns.
* Split dates are known only to the month; a merger that exactly doubles the share count can
  look like a 2-for-1 split (rare).
* Historic multiples use annual EBITDA and revenue, not TTM; SEC EBITDA is missing where a
  company has no D&A tag.

## How we got here

We started with a Yahoo-only snapshot of the index members (about 2,250 companies). It gave
today's multiples but only 4-5 years of statements, too short to train a growth forecast, so
we added the SEC EDGAR history for US companies. The peer models then had only one training
row per company, so we computed the multiples per fiscal year (`multiples_history.csv`),
which needed 20 years of prices, the split data and the split logic above. Our own
regression beta replaced Yahoo's beta, which uses other indices and dates.

The STOXX 600 covers only large European companies, while the US side had mid and small caps
too. The Yahoo screener filled this gap and also brought in large US companies outside the
S&P indices; Europe grew from about 540 to about 1,390 companies. A review of the data then
led to stricter rules: the fixed SEC revenue tag order (the earlier "largest tag wins" rule
counted excise taxes and mixed gross and net revenue), explicit lists of financial companies
instead of the industry name alone, growth only over consecutive years, and marked values
(`debt_or_cash_missing`) instead of silent fallback numbers. More details are in
[process_and_learnings.md](process_and_learnings.md).
