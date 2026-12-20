# ML model: revenue growth forecast

The DCF needs a forecast of how fast a company's revenue will grow. We let a machine learning
model learn this from the history of about 2,700 listed companies. The model only uses numbers
that a user can also type in for a **private company**: no share price, no market cap, no
multiples.

| File | Role |
|---|---|
| `ml/growth_features.py` | Builds the feature row of one company (`make_feature_row`, shared by training and prediction) and the training table |
| `ml/train_growth_model.py` | Trains, tests and saves the model (`train_and_save()` or `python -m ml.train_growth_model`, about 2 minutes) |
| `ml/predict_growth.py` | `predict_growth(inputs)`, `inputs_from_database(ticker)`, `growth_path(...)` |
| `models/growth_model.joblib` | Final model, two quantile models for the range, sector medians for the fallback |
| `models/growth_model_report.json` | All numbers of the last training run (20 Dec 2026) |

## What the model predicts

The target is the **average yearly revenue growth over the next 3 years** (3-year CAGR),
measured from the base year t, the last known fiscal year:

    target = (revenue[t+3] / revenue[t]) ^ (1/3) - 1

Three years cover the part of the DCF where company-specific growth matters most; after that the
DCF fades the growth to the terminal growth anyway. A longer target would also leave fewer
training rows. Only consecutive fiscal years count (300 to 430 days apart) and revenue must be
positive. The target is winsorized to -50% and +100% per year, because more extreme values are
almost always acquisitions or spin-offs. Banks and insurers are left out: their "revenue"
(interest and premium income) means something else.

## Features

All features are measured at base year t. Missing values are allowed.

| Feature | Meaning |
|---|---|
| `growth_1y`, `growth_prev` | Revenue growth t-1 to t, and t-2 to t-1 |
| `cagr_3y_past` | Average yearly growth t-3 to t |
| `log_revenue_usd` | Size: log10 of revenue in USD (9 = 1 bn USD), converted at today's FX rate |
| `ebitda_margin`, `margin_change` | EBITDA / revenue, and its change against t-1 |
| `capex_pct_revenue`, `da_pct_revenue` | Capex and D&A as a share of revenue |
| `net_debt_to_ebitda` | (debt - cash) / EBITDA, only if EBITDA > 0, clipped to -5 to 15 |
| `ebitda_negative` | 1 if EBITDA <= 0 |
| `risk_free_rate` | Average 10-year government bond yield of year t in the currency of the company's numbers (EUR: Germany; currencies without own data: the region) |
| `sector` | Yahoo sector |

Each feature is clipped to a plausible range (`FEATURE_LIMITS` in `growth_features.py`).
`region` (US, Europe, Switzerland) is computed but is not a feature; we only use it to report
errors per region.

## Training data

One row is one company and one base year t for which the revenue of t to t+3 is known. Sources:
`financials_history.csv` (SEC EDGAR for US companies, Yahoo for the others), `companies.csv`
(sector, region, FX) and `macro.csv` (interest rates). Second share classes
(`is_primary_listing = False`) are left out so that no company counts twice.

| | Rows | Companies |
|---|---:|---:|
| All | 17,040 | 2,692 |
| US | 15,745 | 1,397 |
| Europe | 1,136 | 1,136 |
| Switzerland | 159 | 159 |

Base years run from 2006 to 2023. US companies have 10 to 15 years from the SEC and give many
rows each, so 92% of the rows are US. European and Swiss companies only have 4 Yahoo years: one
row per company (base year 2021 to 2023, mostly 2022) and no past growth features.

## How we test it

* **Company split** (main test): 80% of the companies for training, 20% for testing
  (`GroupShuffleSplit`, seed 42). All rows of a company are on the same side, so the model cannot
  learn Apple 2015 and be tested on Apple 2016. Test set: 3,357 rows of 539 companies (232
  European, 34 Swiss).
* **Time split**: train on base years up to 2016 (their targets end by 2019), test on base years
  from 2019. This is a forecaster at the end of 2019 who has to predict COVID and the inflation
  years. Training is US only here, because all Yahoo rows are recent.
* **Strictest split** (company and time): train on the training companies' years up to 2016,
  test on the test companies' years from 2019. The company split shows the model the same market
  phase through other companies, the time split shows it the same companies; this split leaks
  neither. Test set: 1,342 rows of 539 companies. The training saves it as `strict_split` in the
  report, and the Growth tab shows it first (`ui/tab_growth.growth_test_text`).

Settings are tuned with a 3-fold cross-validation grouped by company inside the training set;
the test set is only used at the end. The error measure is the **MAE** (mean absolute error) in percentage points: forecast 5%,
real 8% gives 3 pp.

**Baselines.** ML only makes sense if it beats simple rules: last year's growth continues, the
median 3-year growth of the sector, or the past 3-year CAGR continues. The first and last fall
back to the sector median when past growth is missing, so for Europe and Switzerland all three
are the same.

## The chosen model

The final model is **gradient boosting** (`HistGradientBoostingRegressor`) with **absolute
error** as the loss: many small decision trees, each correcting the errors of the previous ones.
It learns non-linear effects ("small and fast-growing") and handles missing values itself.
Every training compares it with Ridge regression, keeps the one with the lower company-split MAE
and refits it on all rows.

**Forecast range.** Two more boosting models with quantile loss predict the 10% and 90% quantile.
On their own only 75% of the test values fell inside, so we widen the range on both sides by a
margin measured in a cross-validation on the training set (conformalized quantile regression).
With the margin of 1.8 pp, **81%** of the test values are inside (goal 80%), and the range is
26.4 pp wide on average.

## Results

MAE in pp, from `models/growth_model_report.json`. Lower is better.

| Method | Company split | US | Europe | Switzerland | Time split | Strictest split |
|---|---:|---:|---:|---:|---:|---:|
| **Gradient boosting (absolute error)** | **8.45** | 8.37 | 9.05 | 11.30 | **9.57** | **10.01** |
| Ridge regression | 9.69 | 9.56 | 10.85 | 14.16 | 10.18 | 10.75 |
| Baseline: sector median | 10.30 | 10.27 | 10.50 | 11.44 | 10.63 | 10.62 |
| Baseline: past 3y CAGR continues | 12.87 | 13.06 | 10.50 | 11.44 | 13.41 | 13.90 |
| Baseline: last year's growth continues | 16.12 | 16.59 | 10.50 | 11.44 | 17.57 | 18.28 |

On new companies the model is 1.9 pp (18%) better than the best baseline, the sector median. In
the strictest split the gap shrinks to 0.6 pp (6%): part of the company-split advantage comes
from knowing the market phase of the test years. "Last year's growth continues" is by far the
worst rule, because growth is noisy and **mean-reverting**: high growth usually slows down, low
growth recovers. The model learns this, which is the main reason it wins. A typical error is
still 8 to 10 pp, so the app always shows the range. On its own training rows the model is off
by 7.0 pp (test 8.5 pp), so it memorizes part of the training data.

**What the model looks at.** Permutation importance (how much the test MAE rises, in pp, when one
feature is shuffled): size 1.71, `risk_free_rate` 0.51, `growth_1y` 0.47, `sector` 0.31,
`ebitda_margin` 0.25, `cagr_3y_past` and `growth_prev` 0.16, all others 0.11 or less. Ridge agrees: larger companies,
utilities and high-margin companies grow slower.

## How the app uses it

`ui/data.py` builds the inputs of a listed company with `inputs_from_database` and calls
`predict_growth`; for a private company the inputs come from the input form. The result holds
`growth_3y`, `growth_low`, `growth_high`, `path` and a `warning`.

In `valuation/dcf.py` the forecast is the **start growth** of the DCF. By default revenue grows
at that rate in years 1 to 3 and then fades in equal steps to the terminal growth in years 4 and
5 (`fade_growth_path`), because very high or negative growth rarely lasts. Example with 15% and
a terminal growth of 2%: 15%, 15%, 15%, 10.7%, 6.3%. The terminal growth is 2%, capped at the
risk-free rate of the currency. On the Assumptions page the user can overwrite the start growth,
the number of forecast years and how long the start growth lasts. The low and high forecasts
give the "DCF with ML growth uncertainty" bar of the football field. The Growth tab
(`ui/tab_growth.py`) draws reported revenue, the forecast with its 80% band, the analyst
consensus and the region's nominal GDP on one indexed chart.

**Fallback.** The model needs at least 2 years of revenue (one past growth rate). With only one
year, `predict_growth` returns the median growth of the sector, with the sector's 10% and 90%
quantile as the range, and a warning. Banks and insurers get a forecast with a warning, since
they are not in the training data. All values are clipped to -50% to +100%.

## Limitations

* **Mostly US training rows.** 92% of the rows are US. European and Swiss rows have no past
  growth and all come from 2021 to 2023, so geography and the post-COVID period cannot be
  separated. The model applies rules learned mostly from US companies to everyone, and the
  interest rate of the currency partly acts as a region signal.
* **Switzerland is the weak spot.** Only 159 companies, 34 of them in the test set. The model
  beats the sector median in the company split (11.3 vs 11.4 pp) but loses in the time split
  (15.9 vs 12.1) and the strictest split (14.5 vs 11.5). Swiss forecasts need care.
* **Survivorship bias.** The companies are today's index members. Firms that shrank, failed or
  were taken over are missing, so forecasts are probably a bit optimistic.
* **Data gaps.** Interest rates start in 2010 (8% of the rows have no rate), FX uses today's rate
  for all years, and acquisitions are not separated from organic growth.
* **Clipping instead of dropping.** Only 57% of the rows have all numeric features, and no
  European or Swiss row does. Dropping incomplete rows would make the model US-only, so we clip
  extreme values and leave missing ones to the boosting model, at the price that clipped values
  hide how extreme a company was. Rows of one company also overlap (base years 2015 and 2016
  share two target years), so the rows hold less independent information than their count.

## How we got here

We started with Ridge regression because it is easy to explain, then added gradient boosting,
which was better in every split. Boosting with absolute error also beat squared error in every
split (on an earlier database of about 2,200 companies: 8.56 against 8.82 pp in the company
split), so the code only keeps absolute error.

We also tested whether `region` and the interest rate should be features. All European and Swiss
rows come from the same few years, so a region feature risks learning "post-COVID" instead of
geography. This comparison ran on an earlier version of the database (boosting, MAE in pp, bias
= mean forecast minus mean real growth of Swiss test companies):

| Variant | Company split | Strictest split | Bias Switzerland |
|---|---:|---:|---:|
| (a) region + rate of the region | 8.58 | 9.43 | -1.5 pp |
| **(b) no region, rate of the region** | **8.58** | 9.43 | -0.1 pp |
| (c) no region, US rate for all | 8.62 | 9.45 | +4.9 pp |
| (d) no region, no rate | 8.89 | 9.16 | +5.6 pp |

We chose (b): the best MAE with one feature less than (a) and no regional offset. Later we
replaced the rate of the region with the rate of the reporting currency. The strictest split
changed how we judge the model. In the company split boosting looked far ahead, but on new years
of new companies its lead over the sector median shrinks, and variant (d) was even slightly
better there. We kept (b) because (d) overestimates Swiss growth by 5.6 pp, and since then the
strictest split runs at every training and is the first number the Growth tab shows. The full
story is in [process_and_learnings.md](process_and_learnings.md).
