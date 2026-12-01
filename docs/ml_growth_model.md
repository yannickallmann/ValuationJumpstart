# ML model: revenue growth forecast

The DCF needs a forecast of how fast a company's revenue will grow. Instead of
guessing, we let a machine learning (ML) model learn this from the history of
about 3,200 listed companies. The model only uses numbers that can also be typed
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
| `risk_free_rate` | Average 10-year government bond yield of the calendar year t in the currency of the company's numbers (USD, CHF, GBP, SEK, DKK, NOK, PLN: their own yield; EUR: Germany; any other currency: the yield of the region). Until 23 Nov 2026 it was the yield of the region, so all European companies got the German one |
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

Numbers of the training run of 24 Nov 2026 on the database of 23 Nov 2026
(3,233 companies, `models/growth_model_report.json`); in brackets the run of
4 Nov 2026 on the old database (2,245 companies):

| | Rows | Companies |
|---|---:|---:|
| All | 17,727 (16,362) | 2,762 (1,925) |
| US | 16,401 (15,763) | 1,436 (1,326) |
| Europe | 1,163 (436) | 1,163 (436) |
| Switzerland | 163 (163) | 163 (163) |

Base years 2006-2023. US companies have 10-15+ years from the SEC, so they
give many rows each. European and Swiss companies only have 4 Yahoo years:
that gives exactly **one** row per company (base year almost always 2022) and
**no past growth** for these rows (growth_1y etc. are missing). 92.5% of the
rows are US.

## How we test the model (split)

* **Main split: 80% / 20% by company** (`GroupShuffleSplit`, seed 42). All
  rows of a company are either in the training set or in the test set. If we
  split by rows, the model could see Apple 2015 in training and be tested on
  Apple 2016, which would look better than it really is.
  Train: 13,958 rows / 2,209 companies; test: 3,769 rows / 553 companies
  (3,523 US, 222 Europe, 24 Switzerland).
* **Extra check: split by time.** Train on base years <= 2016 (their targets
  end in 2019 at the latest), test on base years >= 2019. This is like a
  forecaster standing at the end of 2019 who must predict the COVID years and
  the inflation years after it. 2017 and 2018 are left out, because their
  targets would overlap with the test years. Train: 8,449 rows (only US, the
  Yahoo rows are all recent); test: 6,878 rows.
* **Strictest check: split by company AND time** (added later as "growth model v2", see
  below and [ml_learning_log.md](ml_learning_log.md)). Each of the two splits above leaks one thing: the
  company split lets the model see other companies' later years (the same
  market phase as the test rows), the time split lets it see the same
  companies before and after. Here the model learns from the training
  companies' base years <= 2016 and is tested on the OTHER (test) companies'
  base years >= 2019. Train: 6,611 rows; test: 1,426 rows (the training
  companies' recent years and the test companies' early years are not used).
  Since 30 Nov 2026 `ml/train_growth_model.py` runs this check at every
  training and saves it as `strict_split` in `models/growth_model_report.json`;
  the Growth tab reads it from there (before, the two numbers were typed into
  `ui/tab_growth.py` and went out of date after each retraining).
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
  90% quantile. Out of the box their range was too narrow (only 76.2% of the
  test cases inside; 72.6% on the old database), so it is **calibrated**: in
  a cross-validation on the training set we measure how far the real values
  lie outside the range, and widen it by that margin (1.6-1.8 pp on each
  side) so that at least 80% are inside ("conformalized quantile
  regression").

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

## Results with the database of 23 Nov 2026 (3,233 companies)

The European mid and small caps and the large US companies outside the S&P
(see [data_pipeline.md](data_pipeline.md)) were added, and the risk-free rate
is now the one of the reporting currency. Same code, same split rules.

| Method | Company split: overall | US | Europe | Switzerland | Strictest check: overall | US | Europe | Switzerland |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Gradient boosting (absolute error)** | **7.80** | 7.63 | 9.70 | 14.72 | **9.54** | 9.27 | 10.03 | 18.26 |
| Ridge regression | 9.15 | 8.99 | 10.72 | 18.00 | 9.92 | 9.33 | 11.88 | 20.79 |
| Baseline: sector median | 9.94 | 9.87 | 10.76 | 12.54 | 10.49 | 10.40 | 10.71 | 12.60 |
| Baseline: past 3y CAGR continues | 12.03 | 12.11 | 10.76 | 12.54 | 13.05 | 13.50 | 10.71 | 12.60 |
| Baseline: last year's growth continues | 15.01 | 15.29 | 10.76 | 12.54 | 17.75 | 19.18 | 10.71 | 12.60 |

Test rows: company split 3,769 rows of 553 companies (US 3,523 / Europe 222
/ Switzerland 24); strictest check 1,426 rows of 551 companies (US 1,180 /
Europe 222 / Switzerland 24). Train MAE of boosting: 7.53 (company split),
6.73 (strictest check). Time split: boosting 9.84 vs sector median 10.93.
Range 10%-90%: 83.2% of the real values inside, average width 26.4 pp.

**Per region, with every company tested once** (5-fold company
cross-validation, because 24 Swiss test companies are too few to judge):

| Region | Companies | Boosting MAE | Sector median MAE | Boosting median AE | Sector median median AE | Bias boosting |
|---|---:|---:|---:|---:|---:|---:|
| US | 1,436 | 8.59 | 10.59 | 5.18 | 6.09 | -0.7 pp |
| Europe | 1,163 | 8.54 | 9.90 | 5.37 | 5.99 | +0.4 pp |
| Switzerland | 163 | 12.21 | 11.95 | 6.60 | 7.50 | +5.4 pp |

What changed against the old database:

* **US and overall better** (company split 8.58 -> 7.80). More US companies
  (recent IPOs, companies without profits) in training and test.
* **Europe looks worse (6.39 -> 9.70), but the test companies changed**: the
  new European mid and small caps grow less steadily than the large STOXX 600
  companies, so even the sector median gets worse there (8.14 -> 10.76). The
  model still beats it (9.70 vs 10.76; cross-validated 8.54 vs 9.90) and has
  no offset (+0.4 pp).
* **Switzerland is the weak spot**: in the cross-validation the model is
  about as good as the sector median (12.2 vs 12.0 on average, 6.6 vs 7.5 in
  the median). Both forecast about 5 pp too much: Swiss companies grew less
  than their sectors in 2022-2025. The Swiss forecast should be read with
  care (the app shows the wide range).
* Strictest check: 9.54 vs 10.49 for the sector median (before: 9.43 vs
  10.18). The gain over the baseline (0.95 pp) is even a bit larger.

**What the model looks at** (database of 23 Nov 2026). Permutation importance
of the final model (how much the test MAE gets worse, in pp, if one feature
is shuffled randomly): size (`log_revenue_usd`) 1.41, `risk_free_rate` 0.59,
`growth_1y` 0.58, `sector` 0.37, `ebitda_margin` 0.29, `growth_prev` 0.20;
all others 0.15 or less. Ridge (coefficients in pp of yearly growth per
standard deviation of a feature, or for belonging to a sector): bigger
companies grow slower (-5.1 pp per std. dev. of log size), utilities grow
slower (-4.3 pp), basic materials slower (-2.6 pp), high-margin companies
slower (-2.6 pp), healthcare and financial services faster (+2.4 / +2.3 pp),
higher past growth -> higher future growth (+1.5 pp). The same picture as on
the old database.

## Results with the old database (4-7 Nov 2026, 2,245 companies, final model = variant b)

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

### What the models look at (old database)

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
  best model is 2.1 pp (22%) better than the best baseline (sector median)
  and 7.2 pp better than "last year's growth continues" (database of 23 Nov
  2026). In the strictest check the advantage shrinks to 0.95 pp (9%).
* "Last year's growth continues" is by far the worst rule: growth is very
  noisy and **mean-reverting** (high growth usually slows down, low growth
  recovers). The model learns this, which is the main reason it wins.
* A typical error is still large: about 5 pp in the median and 8-9 pp on
  average. Revenue growth over 3 years is simply hard to predict (acquisitions,
  crises, product cycles). The range (26 pp wide on average) shows this
  honestly and should be shown in the app.
* For Switzerland the model is not better than the sector median (cross-
  validated 12.2 vs 12.0 pp, only 163 companies) and forecasts about 5 pp too
  much. For Swiss companies the forecast should be read with care. For Europe
  it now has 1,163 companies and beats the sector median clearly.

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

Example forecasts (final model of 23 Nov 2026, average yearly growth of the
next 3 years, range 10%-90%):

| Company | Forecast | Range | Base year / source |
|---|---:|---|---|
| Apple (AAPL) | 6.9% | -1.1% to 16.1% | 2026, SEC |
| Nestlé (NESN.SW) | -0.4% | -6.5% to 6.8% | 2025, Yahoo |
| Unilever (ULVR.L) | 0.4% | -8.3% to 6.0% | 2025, Yahoo |
| UFP Technologies (UFPT, small cap) | 11.3% | 0.1% to 26.7% | 2025, SEC |
| SpaceX (SPCX, from the US screener) | 6.0% | -6.3% to 20.1% | 2025, Yahoo |
| Private Swiss industrial firm (52m CHF revenue, +13%/year past) | 8.9% | -11.3% to 31.0% | manual input |

(Old model of 4 Nov 2026: Apple 8.5%, Nestlé 0.4%, Unilever -1.1%, UFPT
11.8%, private firm 8.1%.) SpaceX shows the model's main weakness for very
large companies: size is its strongest feature and it expects mean
reversion, so it forecasts only 6% for a company that grew much faster. In
the app the user can overwrite the growth on the Assumptions page.

Retraining: `python -m ml.train_growth_model` (about 2 minutes) or the
"Retrain model" button (`train_and_save()`). The numbers above change a bit
when the database is updated.

## Limitations

* **Survivorship bias**: the companies are today's index members. Companies
  that shrank, went bankrupt or were taken over are missing, so the history
  looks better than reality and the forecasts are probably a bit too
  optimistic.
* **Europe and Switzerland have very little history** (4 Yahoo years -> one
  training row per company, without past growth, almost all from the base
  year 2022). The model learns the effect of past growth only from US
  companies. Geography and the post-COVID period cannot be separated with
  this data, so `region` is not a feature (see "Feature variants"): the model
  applies one set of rules, learned mostly from US rows, to every company.
  The per-region errors show how well these rules transfer. The interest
  rate of the currency partly acts as a region proxy.
* **Interest rates**: `macro.csv` starts in 2010, so base years 2006-2009 have
  no risk-free rate (the model treats it as missing). The rate partly acts as
  a "which period" signal, not only as an economic effect.
* **FX**: revenue is converted to USD with today's exchange rate, also for old
  years (only matters for the size feature).
* Acquisitions are not separated from organic growth; the target is only
  winsorized to -50% ... +100%.
* **Clipping and filling in instead of dropping rows**: we keep every
  company-year with a revenue and a target, even if some numbers are extreme
  or missing. Extreme features are clipped to the ranges in `FEATURE_LIMITS`
  (1-3% of the rows per feature), the target to -50% ... +100% (about 1% of
  the rows). Missing numbers stay in: boosting handles them itself (it learns
  on which side of a split "missing" goes), Ridge fills them with the
  training median plus a 0/1 "was missing" column. This has a cost: a clipped
  value hides how extreme a company really was, a filled-in median pretends a
  typical value, and a clipped target teaches a weaker effect than reality
  (the test errors are also measured on the clipped target, so the rare
  extreme cases look a bit better than they are). The textbook alternative
  is to drop every row with a missing or implausible value. We do not,
  because data is scarce: only about 57% of the rows have all 11 numbers,
  and **no European or Swiss row does** (their only training year has no
  past growth). Dropping incomplete rows would turn the model into a US-only
  model and remove 38% of the US rows as well.
* Very small companies with high past growth can get very high forecasts
  (e.g. 5m -> 8m USD revenue gives 61%); the wide range shows the uncertainty.
* SEC and Yahoo define some items differently (e.g. debt with or without
  leases), see [data_pipeline.md](data_pipeline.md).
* The rows of one company overlap (base year 2015 and 2016 share two target
  years), so the 17,727 rows contain less independent information than the
  number suggests.
