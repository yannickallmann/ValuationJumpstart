# ML model: revenue growth forecast

The DCF needs a forecast of how fast a company's revenue will grow. Instead of
guessing, we let a machine learning (ML) model learn this from the history of
about 2,000 listed companies. The model only uses numbers that can also be typed
in for a **private company** (no share price, no market cap, no multiples).

Files:

| File | Role |
|---|---|
| `ml/growth_features.py` | Turns a company's history into the feature row (`make_feature_row`, used by training AND prediction) and builds the training table |
| `ml/train_growth_model.py` | Trains, evaluates and saves the model (`train_and_save()`, or `python -m ml.train_growth_model`) |
| `ml/predict_growth.py` | `predict_growth(inputs)`, `inputs_from_database(ticker)`, `growth_path(...)`, `predict_from_features(table)` (many companies at once); CLI `python -m ml.predict_growth AAPL NESN.SW` |
| `models/growth_model.joblib` | The trained models (final model + two quantile models for the range + sector medians for the fallback) |
| `models/growth_model_report.json` | All numbers of the last training run |

## What the model predicts (the target)

The **average yearly revenue growth over the next 3 years**, measured from the
base year t (the last known fiscal year):

    target = (revenue[t+3] / revenue[t]) ^ (1/3) - 1

This is the 3-year **CAGR** (compound annual growth rate). Example: revenue goes
from 100 to 133.1 in three years -> 10% per year.

* Only consecutive fiscal years count (300-430 days apart), revenue must be > 0.
* The target is **winsorized** to -50% ... +100% per year: more extreme values
  are almost always acquisitions, spin-offs or other one-offs, not "normal"
  growth, and would distort the training.
* Banks and insurers are left out: their "revenue" (interest and premium
  income) means something different.

## What the model looks at (the features)

All at base year t. Missing values are allowed.

| Feature | Meaning |
|---|---|
| `growth_1y` | Revenue growth t-1 -> t |
| `growth_prev` | Revenue growth t-2 -> t-1 |
| `cagr_3y_past` | Average yearly growth t-3 -> t |
| `log_revenue_usd` | Size: log10 of revenue in USD (9 = 1 bn USD). Converted with today's FX rate (approximation) |
| `ebitda_margin`, `margin_change` | EBITDA / revenue, and its change vs. t-1 |
| `capex_pct_revenue`, `da_pct_revenue` | Investment (capex) and depreciation & amortization as share of revenue |
| `net_debt_to_ebitda` | (debt - cash) / EBITDA, only if EBITDA > 0, clipped to -5 ... 15 |
| `ebitda_negative` | 1 if EBITDA <= 0 |
| `risk_free_rate` | Average 10-year government bond yield of the calendar year t in the company's region (US: DGS10, Switzerland: CH, Europe: Germany) |
| `sector` | Yahoo sector |

`region` (US / Europe / Switzerland) is also computed, but **not used by the
model**; it is only used to report the errors per region (see "Feature
variants" below for why).

Every feature is clipped to a sensible range (see `FEATURE_LIMITS` in
`growth_features.py`). The SAME function `make_feature_row()` computes the
features for training and for the app, so they can never differ.

## Training data

One row = one company and one base year t, where the revenue of t, t+1, t+2
and t+3 is known. Source: `financials_history.csv` (SEC EDGAR for US
companies, Yahoo for the others) + `companies.csv` (sector, region, FX) +
`macro.csv` (interest rates). Banks/insurers and second share classes
(`is_primary_listing = False`, e.g. GOOG next to GOOGL) are left out, so no
company is counted twice.

Numbers of the final training run of 4 Nov 2026 (`models/growth_model_report.json`):

| | Rows | Companies |
|---|---:|---:|
| All | 16,362 | 1,925 |
| US | 15,763 | 1,326 |
| Europe | 436 | 436 |
| Switzerland | 163 | 163 |
| Source SEC | 15,737 | 1,300 |
| Source Yahoo | 625 | 625 |

Base years 2006-2023. US companies have 10-15+ years from the SEC, so they
give many rows each. European and Swiss companies only have 4 Yahoo years:
that gives exactly **one** row per company (base year 2021-2022) and **no past
growth** for these rows (growth_1y etc. are missing).

## How we test the model (split)

* **Main split: 80% / 20% by company** (`GroupShuffleSplit`, seed 42). All
  rows of a company are either in the training set or in the test set. If we
  split by rows, the model could see Apple 2015 in training and be tested on
  Apple 2016, which would look better than it really is.
  Train: 13,107 rows / 1,540 companies; test: 3,255 rows / 385 companies
  (3,139 US, 82 Europe, 34 Switzerland).
* **Extra check: split by time.** Train on base years <= 2016 (their targets
  end in 2019 at the latest), test on base years >= 2019. This is like a
  forecaster standing at the end of 2019 who must predict the COVID years and
  the inflation years after it. 2017 and 2018 are left out, because their
  targets would overlap with the test years. Train: 8,221 rows (only US, the
  Yahoo rows are all recent); test: 5,827 rows.
* **Strictest check: split by company AND time** (added later as "growth model v2", see
  below and [ml_learning_log.md](ml_learning_log.md)). Each of the two splits above leaks one thing: the
  company split lets the model see other companies' later years (the same
  market phase as the test rows), the time split lets it see the same
  companies before and after. Here the model learns from the training
  companies' base years <= 2016 and is tested on the OTHER (test) companies'
  base years >= 2019. Train: 6,595 rows; test: 1,168 rows (the training
  companies' recent years and the test companies' early years are not used).
* Settings of the models (light tuning) are chosen with a 3-fold
  cross-validation **inside** the training set, grouped by company; the test
  set is only used at the very end.

## Baselines (simple rules without ML)

ML is only worth it if it beats simple rules of thumb:

1. **Last year's growth continues**: forecast = growth_1y (sector median if missing)
2. **Sector median**: median 3-year growth of the sector in the training set
3. **Past 3y CAGR continues**: forecast = cagr_3y_past (sector median if missing)

## Models

* **Ridge regression**: a linear formula (weighted sum of the features).
  Missing values are filled with the median (+ a 0/1 "was missing" column),
  numbers are standardised, sector one-hot encoded. Easy to explain.
* **Gradient boosting** (`HistGradientBoostingRegressor`): many small decision
  trees, each one corrects the errors of the previous ones. Can learn
  non-linear effects ("small AND fast-growing") and handles missing values
  itself. We tested two versions: loss = squared error and loss = absolute
  error (less sensitive to outliers). Absolute error was better in every
  split, so the code only keeps that one.
* The final model is the one with the smallest test MAE: **Gradient boosting
  (absolute error)**.
* **Range**: two more boosting models with loss = quantile predict the 10% and
  90% quantile. Out of the box their range was too narrow (only 72.6% of the
  test cases inside), so it is **calibrated**: in a cross-validation on the
  training set we measure how far the real values lie outside the range, and
  widen it by that margin (1.9 pp on each side) so that 80% are inside
  ("conformalized quantile regression").

## Feature variants: region and interest rate

All European and Swiss training rows come from the base years 2021-2022. A
`region` feature therefore risks learning "post-COVID years" instead of
geography, and the same could happen with the interest rate of each region
(Swiss rates of 0-1% look like the US low-rate years). We tested four variants
with both splits. (The code of this comparison, of the squared-error model
and of the company + time split was removed when the code was simplified on
16 Nov 2026; it is in the git history, commit `3d69140`. The tables below are
the results of those runs.)
"Bias" = mean forecast minus mean real growth per region in the company-split
test set (pp); a large bias = systematic offset for a region.

| Variant | Model | MAE company split | MAE time split | MAE company + time | Bias Europe | Bias Switzerland | Bias US |
|---|---|---:|---:|---:|---:|---:|---:|
| (a) region + rate of the region | Ridge | 9.82 | 9.63 | 9.51 | +0.54 | +1.31 | -0.26 |
| (a) region + rate of the region | Boosting (abs. error) | 8.58 | 9.39 | 9.43 | -0.27 | -1.50 | -0.54 |
| **(b) no region, rate of the region** | Ridge | 9.85 | 9.63 | 9.51 | +3.52 | +9.59 | -0.44 |
| **(b) no region, rate of the region** | **Boosting (abs. error)** | **8.58** | 9.39 | 9.43 | -0.16 | -0.12 | -0.70 |
| (c) no region, US rate for all | Ridge | 9.83 | 9.55 | 9.41 | +1.77 | +7.07 | -0.36 |
| (c) no region, US rate for all | Boosting (abs. error) | 8.62 | 9.41 | 9.45 | -0.32 | +4.91 | -0.73 |
| (d) no region, no rate | Ridge | 9.88 | 9.66 | 9.54 | +1.80 | +7.29 | -0.38 |
| (d) no region, no rate | Boosting (abs. error) | 8.89 | 9.33 | 9.16 | +0.04 | +5.55 | -0.84 |

(Numbers of the run of 7 Nov 2026 on the final database; the first run of
4 Nov 2026 gave almost the same values, e.g. 8.56 instead of 8.58 for (b).)

Rule: best company-split MAE, prefer the simpler variant if within 0.2 pp,
reject variants with a systematic per-region offset.

* (b) has the best MAE (8.56) and no clear offset in the chosen model (all
  regions within 1 pp). **(b) is used.**
* (a) is within 0.2 pp but has one feature more (region) -> not chosen.
* (c) and (d) forecast about 5 pp too much for Swiss companies -> rejected.
* In the time split all variants are about the same (9.3-9.4): there the
  model is trained on US rows only, so region and the Swiss/European rates
  are never seen in training.
* In the company + time split, (d) "no rate" is 0.27 pp better than (b)
  (9.16 vs 9.43), but (d) has a +5.6 pp offset for Swiss companies. That is
  not a clear win, so **(b) stays** (rule: do not change the model unless the
  strictest split clearly favours another variant).

Mean growth per region in the test set, chosen model:

| Region | Mean real growth | Mean forecast | Bias | Rows |
|---|---:|---:|---:|---:|
| US | 9.93% | 9.27% | -0.65 pp | 3,139 |
| Europe | 3.48% | 3.41% | -0.07 pp | 82 |
| Switzerland | 4.07% | 3.32% | -0.74 pp | 34 |

Careful: the Ridge version of (b) has big offsets (+9.6 pp Switzerland). The
boosting model avoids them because it can "see" that the very low or
negative rates of 2021-2022 Europe/Switzerland go together with low growth.
So the regional rate still partly acts as a **region proxy**. Example: the
same private industrial company gets 8.1% with the Swiss rate (0.5%) and 12.0%
with the US rate (4.3%).

## Results (test set, company split, final model = variant b)

MAE = mean absolute error = average distance between forecast and real growth,
in percentage points (pp). Forecast 5%, real 8% -> 3 pp. Lower is better.

| Method | MAE overall | US | Europe | Switzerland | SEC | Yahoo | Median AE overall |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Gradient boosting (absolute error)** | **8.56** | 8.61 | 6.22 | 10.18 | 8.60 | 7.76 | 5.36 |
| Gradient boosting (squared error) | 8.82 | 8.85 | 6.67 | 11.31 | 8.84 | 8.29 | 5.54 |
| Ridge regression | 9.85 | 9.87 | 6.85 | 15.46 | 9.85 | 9.78 | 6.63 |
| Baseline: sector median | 10.61 | 10.67 | 8.14 | 11.50 | 10.65 | 9.69 | 6.27 |
| Baseline: past 3y CAGR continues | 13.02 | 13.16 | 8.14 | 11.50 | 13.15 | 9.69 | 7.44 |
| Baseline: last year's growth continues | 16.71 | 16.99 | 8.14 | 11.50 | 16.98 | 9.69 | 9.14 |

(For Europe and Switzerland the three baselines are identical: their rows have
no past growth, so all baselines fall back to the sector median.)

Range 10%-90% on the test set: **79.7%** of the real values inside (US 79.5%,
Europe 89.0%, Switzerland 76.5%), average width 26.2 pp.

### Extra check: split by time (train <= 2016, test >= 2019)

| Method | MAE overall | US | Europe | Switzerland | Median AE overall |
|---|---:|---:|---:|---:|---:|
| **Gradient boosting (absolute error)** | **9.39** | 9.35 | 7.70 | 15.45 | 6.24 |
| Ridge regression | 9.63 | 9.52 | 8.17 | 16.89 | 6.75 |
| Gradient boosting (squared error) | 9.71 | 9.62 | 8.01 | 17.37 | 6.57 |
| Baseline: sector median | 10.05 | 10.14 | 8.39 | 11.90 | 6.35 |
| Baseline: past 3y CAGR continues | 13.29 | 13.75 | 8.39 | 11.90 | 8.08 |
| Baseline: last year's growth continues | 18.24 | 19.26 | 8.39 | 11.90 | 10.74 |

### Strictest check: split by company AND time (train <= 2016 on training companies, test >= 2019 on other companies)

| Method | MAE overall | US | Europe | Switzerland | Median AE overall | Train MAE |
|---|---:|---:|---:|---:|---:|---:|
| **Gradient boosting (absolute error)** | **9.43** | 9.50 | 7.32 | 12.37 | 6.30 | 5.42 |
| Ridge regression | 9.51 | 9.45 | 7.35 | 16.60 | 6.73 | 8.94 |
| Gradient boosting (squared error) | 9.66 | 9.70 | 7.43 | 13.63 | 6.49 | 6.49 |
| Baseline: sector median | 10.18 | 10.30 | 8.09 | 11.46 | 6.44 | - |
| Baseline: past 3y CAGR continues | 13.52 | 14.01 | 8.09 | 11.46 | 8.19 | - |
| Baseline: last year's growth continues | 18.85 | 19.93 | 8.09 | 11.46 | 10.95 | - |

Test rows: 1,168 of 383 companies (US 1,052 / Europe 82 / Switzerland 34; the
European and Swiss rows are never in training here, because they only have
recent years). Compared with the company split (8.58), the error rises by
0.85 pp: part of the company-split advantage came from "knowing" the market
phase of the test years. The model still beats the sector median by 0.75 pp
(7%). **Train vs test**: the boosting model's error on its own training rows
is 5.42 pp vs 9.43 pp on the test rows, so it does learn part of the training
rows by heart (overfitting); Ridge (8.94 vs 9.51) much less. We keep boosting
because its TEST error is still the lowest, which is what counts.

### What the models look at

Permutation importance of the final model (how much the test MAE gets worse,
in pp, if one feature is shuffled randomly): size (`log_revenue_usd`) 1.75,
`risk_free_rate` 0.61, `growth_1y` 0.55, `sector` 0.39, `ebitda_margin` 0.22,
`cagr_3y_past` 0.20, `growth_prev` 0.19; all others 0.10 or less.

Ridge (coefficients in pp of yearly growth per standard deviation of a
feature, or for belonging to a sector): bigger companies grow slower
(-4.5 pp per std. dev. of log size), high-margin companies grow slower
(-2.9 pp), utilities grow slower (-4.3 pp), healthcare faster (+2.2 pp),
higher past growth -> higher future growth (+1.5 pp).

## Honest assessment

* **Yes, ML beats the simple rules, but not by a lot.** On new companies the
  best model is 2.05 pp (19%) better than the best baseline (sector median)
  and 8.2 pp better than "last year's growth continues". In the time split the
  advantage shrinks to 0.7 pp (7%), and the median error is about the same as
  the sector median.
* "Last year's growth continues" is by far the worst rule: growth is very
  noisy and **mean-reverting** (high growth usually slows down, low growth
  recovers). The model learns this, which is the main reason it wins.
* A typical error is still large: about 5 pp in the median and 8-9 pp on
  average. Revenue growth over 3 years is simply hard to predict (acquisitions,
  crises, product cycles). The range (26 pp wide on average) shows this
  honestly and should be shown in the app.
* For Switzerland the time split is worse than the sector median (15.5 vs
  11.9 pp, but only 163 rows). For Swiss and European companies the forecast
  should be read with care.

## How the app uses it

```python
from ml.predict_growth import inputs_from_database, predict_growth, growth_path

result = predict_growth(inputs_from_database("NESN.SW"))      # listed company
result = predict_growth({"revenue_history": [40e6, 46e6, 52e6], "ebitda": 7.8e6,
                         "ebitda_prev": 6.4e6, "capex": 2.1e6,
                         "depreciation_amortization": 1.5e6, "net_debt": 10e6,
                         "sector": "Industrials", "region": "Switzerland",
                         "fx_to_usd": 1.22, "risk_free_rate": 0.005})   # private company
result["growth_3y"], result["growth_low"], result["growth_high"], result["path"], result["warning"]
```

* Money values in full units (52e6, not 52), all in the same currency.
  `fx_to_usd` = USD per unit of that currency (only used for the size feature).
  `region` is not used by the model, but keep it in the inputs (useful for
  the app and for the error breakdown).
* **At least 2 years of revenue** (one growth rate) are needed for the model.
  With only 1 year, `predict_growth` returns the median growth of the sector
  (range = 10%-90% quantile of the sector) with a `warning`, and
  `model_name` says "Sector median ...". 3-4 years are better.
* `path` = growth of the next 5 years for the DCF: years 1-3 = the predicted
  average, years 4-5 **fade** linearly towards the terminal growth (default 2%),
  because very high (or negative) growth rarely lasts: competitors catch up
  and markets mature. Example 15% -> 15%, 15%, 15%, 10.7%, 6.3%.
* Low <= forecast <= high is guaranteed (the three values are sorted), and all
  values are clipped to the training range -50% ... +100%.
* Banks and insurers get a forecast, but with a `warning` (not in the training data).

Example forecasts (final model of 4 Nov 2026, average yearly growth of the
next 3 years, range 10%-90%):

| Company | Forecast | Range | Base year / source |
|---|---:|---|---|
| Apple (AAPL) | 8.5% | 0.5% to 14.5% | 2026, SEC |
| Nestlé (NESN.SW) | 0.4% | -7.2% to 7.9% | 2025, Yahoo |
| Unilever (ULVR.L) | -1.1% | -7.8% to 6.1% | 2025, Yahoo |
| UFP Technologies (UFPT, small cap) | 11.8% | 0.4% to 24.4% | 2025, SEC |
| Private Swiss industrial firm (52m CHF revenue, +13%/year past) | 8.1% | -5.6% to 21.4% | manual input |

Retraining: `python -m ml.train_growth_model` (about 2 minutes) or the
"Retrain model" button (`train_and_save()`). The numbers above change a bit
when the database is updated.

## Limitations

* **Survivorship bias**: the companies are today's index members. Companies
  that shrank, went bankrupt or were taken over are missing, so the history
  looks better than reality and the forecasts are probably a bit too
  optimistic.
* **Europe and Switzerland have very little history** (4 Yahoo years -> one
  training row per company, without past growth, all from base years
  2021-2022). The model learns the effect of past growth almost only from US
  companies. Geography and the post-COVID period cannot be separated with
  this data; the regional interest rate partly acts as a region proxy (see
  "Feature variants").
* **Interest rates**: `macro.csv` starts in 2010, so base years 2006-2009 have
  no risk-free rate (the model treats it as missing). The rate partly acts as
  a "which period" signal, not only as an economic effect.
* **FX**: revenue is converted to USD with today's exchange rate, also for old
  years (only matters for the size feature).
* Acquisitions are not separated from organic growth; the target is only
  winsorized to -50% ... +100%.
* Very small companies with high past growth can get very high forecasts
  (e.g. 5m -> 8m USD revenue gives 61%); the wide range shows the uncertainty.
* SEC and Yahoo define some items differently (e.g. debt with or without
  leases), see [data_pipeline.md](data_pipeline.md).
* The rows of one company overlap (base year 2015 and 2016 share two target
  years), so the 16,362 rows contain less independent information than the
  number suggests.
