# ML model: peer median + ML adjustment (EV/EBITDA, EV/Revenue and beta)

A classic **comparable companies** ("comps") valuation takes the median
multiple of similar listed companies (the **peers**) and applies it to the
company we value. The same idea gives the **beta** for the DCF: the median
unlevered beta of the peers, relevered with the company's own debt.

Our model keeps the peer median as the anchor and learns two things:

1. **Which companies are the best peers** (iteration 4): instead of "same
   Yahoo industry", the peers are the 8 companies whose **business
   description** and **financial profile** are most similar ("similarity
   peers").
2. **How far the company should sit above or below its peers** (the ML
   adjustment): a Ridge regression learned from 18,700 company-years how the
   multiple depends on growth, margin, size, debt, ... *relative to the peers*.

        adjusted multiple = peer median x ML adjustment
        adjusted beta     = peer median + ML adjustment

Because Ridge is a linear formula, the adjustment is shown as a **waterfall**
(peer median -> growth -> profitability -> ... -> adjusted multiple) whose
steps add up exactly.

This document shows the **current model** first, then the **way we got
there** (iterations 1-5, including the first version with its original
results). A short chronological summary of all ML decisions is in
[ml_learning_log.md](ml_learning_log.md).

**Current defaults** (chosen with the strictest test, see "How we test"):

| Choice | Default | Other option (selectable) |
|---|---|---|
| Peers | similarity peers (description + financials), k = 10 (tuned on all rows; 8-12 in the test parts) | `peer_method="industry"` (same industry if >= 8 peers, else sector) |
| Adjustment model | Ridge regression (explainable waterfall) | gradient boosting is shown in the tests only |
| Text representation | TF-IDF + SVD (50 numbers per description, 12 used as features) | sentence embeddings were tested (not better than TF-IDF for any target) |
| Multiple basis | EV today / EBITDA (revenue) of the last fiscal year | the TTM multiple is shown for information |
| Data filter | rows with a currency mismatch or failed share-count check are dropped | keeping them changes the result by < 0.1x |

## How the app uses it

```python
from ml.predict_peer import adjusted_multiple, adjusted_beta

r = adjusted_multiple("NESN.SW")                                   # EV/EBITDA, default peers (similarity)
r = adjusted_multiple("PUM.DE", metric="ev_revenue")               # EV/Revenue, also for loss-makers
r = adjusted_multiple("NESN.SW", peer_method="industry")           # classic industry peers
r = adjusted_multiple("NESN.SW", region_filter="Switzerland")      # only Swiss peers (if enough)
r["peers"]            # list of dicts: ticker, name, region, industry, similarity, text_similarity, ev_ebitda, ...
r["peer_median"]      # median multiple of the peers (the company itself is never its own peer)
r["adjusted"]         # peer median x ML adjustment (also r["adjusted_multiple"])
r["low"], r["high"]   # range of the football field bar
r["contributions"]    # waterfall [(text, change in x), ...]; peer_median + sum = adjusted (exactly)
r["warnings"]         # e.g. "EBITDA is not positive: use metric='ev_revenue'"

b = adjusted_beta("NESN.SW")      # same keys (unlevered beta) + relevered_beta, relevered_low/high, ...

# Private company: a dict instead of a ticker. "description" is optional (English text).
r = adjusted_multiple(inputs={
    "name": "Alpen Packaging AG", "sector": "Industrials",
    "industry": "Specialty Industrial Machinery", "region": "Switzerland",
    "description": "Alpen Packaging designs and manufactures automated packaging machines ...",
    "revenue_history": [80e6, 90e6, 100e6], "ebitda_history": [11e6, 13e6, 15e6],
    "ebitda": 15e6, "ebitda_prev": 13e6, "capex": 4e6, "depreciation_amortization": 3e6,
    "net_debt": 20e6, "net_income": 8e6, "total_assets": 120e6,
    "fx_to_usd": 1.22, "risk_free_rate": 0.005})
```

* `peer_method=None` uses the method that was better in the main test (saved
  in the model file); both methods can always be selected.
* The typed description of a private company is turned into numbers with the
  saved text model (`models/text_model.joblib`), exactly like the
  descriptions of the listed companies.
* Without a description, similar peers are found by sector and financials
  only (with a warning), and the text features count as "missing".
* The waterfall shows groups (growth, profitability, size, debt, investment,
  risk, business description); the single parts per feature are in
  `r["contributions_detail"]`.
* `metric="ev_revenue"` works for loss-making companies (EV/EBITDA is not
  meaningful when EBITDA is negative; the app warns in that case).
* The range (low / high) is the 25% / 75% quantile of the model's errors in
  the main test, so about half of the companies lie inside the range.

Files:

| File | Role |
|---|---|
| `ml/panel.py` | The training data: one row per company and fiscal year (the "panel"), leave-one-out peer medians per year, similarity peers per year, out-of-fold growth forecasts |
| `ml/text_features.py` | Business description -> numbers (TF-IDF + SVD); fitted model and vectors of all companies |
| `ml/similarity_peers.py` | Distance between companies (description + financials + sector) and the k nearest peers |
| `ml/peer_groups.py` | Industry peer rule, multiple definitions and data filters, fiscal-year multiples of today, peer list |
| `ml/relative_features.py` | The feature row "company minus peer median" (used by training AND app); metrics from the database (each fiscal year uses only data up to that year) or from a manual-input dict |
| `ml/train_peer_models.py` | Evaluation (3 splits, train and test error) and the final models (`python -m ml.train_peer_models`) |
| `ml/experiments.py` | The extra tests behind the choices (data filter, text representation, neural network) -> `models/ml_experiments_report.json` |
| `ml/predict_peer.py` | `adjusted_multiple(...)` and `adjusted_beta(...)` (or `python -m ml.predict_peer NESN.SW`) |
| `ml/train_all.py` | Retrains everything: growth model, text model, peer models (`python -m ml.train_all`, about 20 minutes) |
| `models/multiple_model.joblib`, `models/beta_model.joblib` | Ridge models for both peer methods + feature names, similarity settings, range quantiles, test results |
| `models/text_model.joblib`, `models/description_vectors.npz` | TF-IDF + SVD text model and the 50 numbers per company |
| `models/peer_models_report.json` | All numbers of the last training run (incl. `iteration_1_snapshot`) |
| `models/archive/iteration_1_snapshot/` | The models and reports of the first version (kept for comparison) |

## The data: a panel of company-years

Iteration 1 learned from **one date** (today's multiples, 1,849 companies).
Now every company contributes one row per fiscal year (the "panel", from
`multiples_history.csv` of the data pipeline):

| Target | Rows | Companies | US / Europe / Switzerland | Years |
|---|---:|---:|---|---|
| log EV/EBITDA (only rows with EBITDA > 0) | 18,678 | 2,337 | 14,429 / 3,795 / 454 | 2007-2026 |
| log EV/Revenue (also loss-makers) | 20,994 | 2,482 | 16,446 / 4,055 / 493 | 2007-2026 |
| unlevered beta (one value per company) | 2,711 | 2,711 | 1,389 / 1,158 / 164 | today |

(Database of 23 Nov 2026 with 3,233 companies. Before, with 2,245 companies:
16,061 / 18,030 / 1,908 rows; Europe had 1,436 EV/EBITDA rows.)

* Only **primary listings** (no second share class), no banks or insurers.
* Rows whose market cap had a **currency mismatch** or a failed
  **share-count check** are dropped (the experiment below shows that keeping
  them changes almost nothing).
* The US companies have SEC history back to 2007, European and Swiss
  companies only the recent Yahoo years (about 2021-2025). So most rows, and
  all early rows, are American.
* **Peer median of a row** = median multiple of the peers **in the same
  fiscal year**, without the company itself (leave-one-out). Industry peers:
  same industry if >= 8 peers that year, else same sector. Similarity peers:
  the k most similar companies that have a multiple that year.
* **Target** = log(multiple) - log(peer median), limited to +-1.5 (a factor
  of 4.5 either way), so a few extreme multiples cannot dominate.
* **No share price in the features**: the features describe the business
  (growth, margins, size, debt, ...), never the market value, otherwise the
  model could "read" the answer.

### Features

All features are "company minus peer median" of the same year (for size:
log10 of revenue, so +1 = 10 times the peers' revenue):

| Feature | Meaning | Multiples | Beta |
|---|---|:-:|:-:|
| `predicted_growth` | Revenue growth forecast of our growth model (next 3 years, per year); out-of-fold in training (see below) | x | x |
| `revenue_growth_1y`, `revenue_cagr_3y` | Past revenue growth (last year, last 3 years per year) | x | x |
| `revenue_cagr_2y` | Past revenue growth (last 2 years per year) | x | |
| `ebitda_margin` | EBITDA / revenue | x | x |
| `margin_change` | Change of the EBITDA margin vs the year before | x | |
| `roa` | Return on assets = net income / total assets | x | x |
| `log_revenue_usd` | Size | x | x |
| `net_debt_to_ebitda` | (debt - cash) / EBITDA | x | x |
| `capex_pct_revenue` | Capex in % of revenue | x | x |
| `da_pct_revenue` | Depreciation & amortization in % of revenue | x | |
| `margin_volatility` | Swings of the EBITDA margin (standard deviation over the past years) | x | x |
| `growth_volatility` | Swings of revenue growth | | x |
| `text_1` ... `text_12` | The first 12 numbers of the description vector, company minus peers | x | x |
| `sector`, `region` | Categories (one-hot = one 0/1 column per category) | x | x |

Every number of fiscal year t is computed only from fiscal years <= t, so
the model never sees the future of a row.

## How we test (and why the test changed during the project)

A test is only honest if the model could really have known everything it
uses. Information can "leak" from the test rows into the training in two
directions:

* **The company leaks** if the model has seen the same company before. A
  model that learned "Nestlé 2015 traded 20% above its peers" finds Nestlé
  2023 easy. A new or private company in the app has no such history.
* **The time leaks** if the model has seen other companies in the test years.
  In 2021 almost all software companies traded at very high multiples; a model
  that learned from 2021 rows of *other* software companies "knows" this mood
  of the market, an analyst using a model built in 2018 would not.

We first tested with the two usual splits separately, then realised that each
of them leaks one dimension:

| Split | Training rows | Test rows | What leaks |
|---|---|---|---|
| Company split (5-fold GroupKFold by company) | 4/5 of the companies, all years | the other 1/5, all years | **time** (other companies' later years) |
| Time split | all companies, years <= 2018 | all companies, years >= 2021 | **company** (same companies before and after) |
| **Company + time split (main)** | other companies, years <= 2018 | held-out companies, years >= 2021 | nothing |

The company + time split is therefore the **main evaluation**: all headline
numbers, the choice of the model, of the peer method, of the similarity
weights and k, of the text representation and of all hyperparameters use
it. The other two splits are only shown as secondary results.

How it works, step by step (5 times, once per company fold):

1. The companies are cut into 5 fixed groups ("folds", seed 42). One fold is
   the test companies, the other 4 are the training companies.
2. Training rows: the training companies' fiscal years up to 2018. Test rows:
   the test companies' fiscal years from 2021. The years 2019-2020 are a
   **gap** (a 3-year growth target of 2018 ends in 2021; a gap keeps the test
   period clean).
3. Everything that is *fitted* is fitted on the training rows only:
   * the text model (TF-IDF + SVD) on the training companies' descriptions,
   * the growth model on the training companies' base years <= 2015 (their
     3-year targets end by 2018); the training companies get "nested"
     out-of-fold forecasts (from a growth model without their own fold), the
     test companies a forecast from a model trained on all training companies,
   * the standardization (mean / standard deviation) of the similarity
     financials, the similarity weights and k,
   * the hyperparameters of Ridge (penalty), gradient boosting (tree size,
     leaf size, learning rate) and the neural network (size, penalty), with an
     **inner** 3-fold cross-validation that is also grouped by company,
   * the scalers / imputers inside the model pipelines.
4. Peer medians may use other companies' multiples **of the same year** (that
   is market data an analyst has on the valuation date), but never the
   company itself (leave-one-out) or its other share class.

**How much data is lost?** Each row is used at most once as a test row,
and only rows of the right years are used at all:

| EV/EBITDA rows (18,678 in total) | Company split | Company + time split |
|---|---:|---:|
| Training rows per part | about 14,950 (80%) | about 5,950 (32%) |
| Test rows (all parts together) | 18,678 (100%) | 9,473 (51%) |
| Rows never used for testing | 0 | 9,205 (years <= 2020) |

For EV/Revenue: training rows about 6,600 per part (vs 16,800 in the company
split), 10,629 test rows of 20,994. So the strict test trains on about a
third of the data of the company split and tests on about half of the
rows. The EV/EBITDA rows of 2019-2020 are never used (the gap). The
**final app model** is trained on ALL rows afterwards; the strict test only
measures how good this way of building the model is.

European and Swiss companies only have recent years (2021+), so they are
**never in training** in the strict split (all 3,795 European and 454 Swiss
EV/EBITDA rows are test rows): their test result shows
how well a model learned on US history transfers to Europe.

**Can it overfit?** Yes, every model can. Overfitting means the model
learns the training rows by heart (including their noise) instead of general
rules, and then does worse on new rows. Next to every test error we report
the **train error** (the error on the rows the model learned from):

* In the **company split**, Ridge has almost the same train and test error
  (EV/EBITDA 5.44x vs 5.49x): it does not overfit, its penalty (alpha 1000)
  is strong. Gradient boosting has 5.00x vs 5.37x: it overfits a bit, but
  its test error is still lower.
* In the **company + time split** all train errors are much lower than the
  test errors (Ridge 4.53x vs 6.33x). Most of this gap is **not**
  overfitting: the training years (2007-2018) had lower and calmer multiples
  than the test years (2021-2026), and an error in "turns" (x) grows with the
  level of the multiple. The baselines (no model at all) show the same jump
  from the company split to the strict split (industry median 6.41x -> 7.20x).
* The strict split itself guards against the "hidden" overfitting of
  choosing settings: every setting (Ridge alpha, tree size, k, text weight)
  was chosen on the training rows only, so the test rows cannot have
  influenced it.

## Results of the current model (training run of 24 Nov 2026, database of 23 Nov 2026)

The database grew from 2,245 to 3,233 companies (European mid and small
caps, large US companies outside the S&P). Because European rows are only
test rows in the main split, the test mix changed a lot (Europe: 1,436 ->
3,795 of the EV/EBITDA test rows). Compare the regions one by one, not only
the overall number: the overall MAE fell (6.33x -> 5.99x) mostly because
there are more European rows, which have lower multiples and so smaller
errors in "turns". Per region the errors are about the same as before
(US 6.82x -> 6.96x, Europe 4.47x -> 4.61x, Switzerland 6.73x -> 6.43x), and
the ranking of the methods did not change.

How to read the tables:

* **MAE** = mean absolute error = average distance between the predicted and
  the actual multiple, in "turns" (x). 1.0x = e.g. 11x predicted vs 12x actual.
* **Median AE** = the typical error (half of the companies have a smaller one).
* **Closer than industry median** = share of rows where the method is closer
  to the actual multiple than the classic industry peer median (50% = no
  better than the classic method).
* **Train MAE** = the error on the rows the model learned from (see "Can it
  overfit?" above).
* "Ridge" = the app model; "gradient boosting" (HistGradientBoostingRegressor,
  many small decision trees) is the comparison model; its settings (tree
  size, leaf size, learning rate) are tuned by inner cross-validation.

### EV/EBITDA, main test: company + time split

Training rows per part: 5,891-6,059 (all US: the European and Swiss
companies have no rows <= 2018); test rows: 9,473 (US 5,224 / Europe 3,795 /
Switzerland 454, i.e. every European and Swiss row is a test row).

| Method | MAE overall | MAE US | MAE Europe | MAE Switzerland | Median AE | Closer than industry median | Train MAE |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline: sector median (LOO, same year) | 7.07x | 8.06x | 5.71x | 7.01x | 4.32x | 39.6% | - |
| Baseline: industry peer median (LOO, same year) | 6.89x | 7.83x | 5.60x | 6.88x | 4.16x | - | - |
| Industry peers + Ridge | 6.65x | 7.60x | 5.31x | 6.98x | 3.97x | 53.7% | 4.86x |
| Industry peers + gradient boosting | 6.35x | 7.26x | 5.03x | 6.91x | 3.84x | 54.9% | 3.47x |
| Similarity peer median (no ML) | 6.11x | 7.09x | 4.71x | 6.50x | 3.47x | 57.1% | - |
| **Similarity peers + Ridge (app)** | **5.99x** | 6.96x | 4.61x | 6.43x | **3.37x** | **57.8%** | 4.55x |
| Similarity peers + gradient boosting | 5.95x | 6.88x | 4.60x | 6.54x | 3.39x | 58.0% | 3.93x |

* Similarity peers alone reduce the error by 11% (6.89x -> 6.11x); the Ridge
  adjustment on top another 2% (-> 5.99x). Together: -13%, and 58% of the
  rows are closer than with the classic industry median.
* In Switzerland the industry + Ridge model is **worse** than the industry
  median (6.98x vs 6.88x); with similarity peers it is better (6.43x).
* Gradient boosting is only 0.04x better than Ridge but cannot be explained
  as a waterfall and overfits more (train 3.93x), so the app uses Ridge.
* (Old database, run of 7 Nov 2026: industry median 7.20x, similarity
  median 6.48x, similarity + Ridge 6.33x.)

### EV/Revenue, main test: company + time split

Training rows per part: 6,522-6,758; test rows: 10,629 (US 6,081 / Europe
4,055 / Switzerland 493). Includes loss-making companies.

| Method | MAE overall | MAE US | MAE Europe | MAE Switzerland | Median AE | Closer than industry median | Train MAE |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline: sector median (LOO, same year) | 2.38x | 2.55x | 2.07x | 2.74x | 1.21x | 37.1% | - |
| Baseline: industry peer median (LOO, same year) | 2.19x | 2.32x | 1.94x | 2.64x | 1.13x | - | - |
| Industry peers + Ridge | 2.10x | 2.19x | 1.90x | 2.67x | 0.88x | 60.8% | 1.44x |
| Industry peers + gradient boosting | 1.83x | 1.95x | 1.63x | 2.11x | 0.80x | 64.2% | 0.79x |
| Similarity peer median (no ML) | 1.77x | 1.92x | 1.49x | 2.25x | 0.81x | 60.4% | - |
| **Similarity peers + Ridge (app)** | **1.77x** | 1.91x | 1.48x | 2.35x | **0.75x** | **61.8%** | 1.19x |
| Similarity peers + gradient boosting | 1.72x | 1.86x | 1.45x | 2.23x | 0.73x | 62.6% | 0.88x |

* Here the gain comes **entirely from the similarity peers** (2.19x ->
  1.77x, -19%). Ridge on top does not lower the MAE (1.77x both), only the
  typical error (median 0.81x -> 0.75x). In Switzerland Ridge makes it
  worse (2.25x -> 2.35x). (Old database: 2.18x -> 1.76x, the same picture.)
* Gradient boosting is better here (1.72x) but overfits strongly
  (train 0.88x). We still use Ridge in the app for the waterfall; the honest
  statement is: for EV/Revenue the value of the app comes from the peers, not
  from the adjustment.

### Unlevered beta: company split

Beta is **one value per company** (measured over the last years), so there is
no "time" to split: the company split is the honest test here (5 folds,
about 2,170 training companies, 2,711 test companies).

| Method | MAE overall | MAE US | MAE Europe | MAE Switzerland | Median AE | Closer than industry median | Train MAE |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline: sector median (LOO) | 0.247 | 0.245 | 0.246 | 0.276 | 0.196 | 41.2% | - |
| Baseline: industry peer median (LOO) | 0.224 | 0.214 | 0.228 | 0.283 | 0.168 | - | - |
| Industry peers + Ridge | 0.213 | 0.199 | 0.221 | 0.283 | 0.162 | 55.0% | 0.210 |
| Industry peers + gradient boosting | 0.211 | 0.197 | 0.219 | 0.267 | 0.160 | 54.7% | 0.175 |
| Similarity peer median (no ML) | 0.208 | 0.199 | 0.210 | 0.262 | 0.153 | 55.1% | - |
| **Similarity peers + Ridge (app)** | **0.205** | 0.194 | 0.210 | 0.262 | 0.155 | 54.7% | 0.200 |
| Similarity peers + gradient boosting | 0.207 | 0.196 | 0.212 | 0.265 | 0.158 | 54.0% | 0.168 |

Beta errors are large compared with the betas themselves (typical unlevered
beta 0.6-0.9): single measured betas are very noisy. All ML methods are
within 0.008 of each other; similarity peers + Ridge has the lowest MAE.
The errors are a bit higher than with the old database (0.194), because the
new European small companies have noisier betas (Europe 0.187 -> 0.210).

### Secondary tests (each leaks one dimension)

Shown for comparison only; each of them is too optimistic in one way.
(Database of 23 Nov 2026.)

| EV/EBITDA, MAE (train MAE) | Company split (leaks time) | Time split (leaks the company) | **Company + time (main)** |
|---|---:|---:|---:|
| Baseline: industry peer median | 6.35x | 6.89x | 6.89x |
| Similarity peer median | 5.64x | 6.10x | 6.11x |
| Industry peers + Ridge | 5.89x (5.82x) | 6.61x (4.85x) | 6.65x (4.86x) |
| **Similarity peers + Ridge** | 5.42x (5.37x) | 5.95x (4.53x) | **5.99x (4.55x)** |
| Similarity peers + gradient boosting | 5.26x (4.66x) | 5.84x (4.00x) | 5.95x (3.93x) |
| % closer than industry median (sim. + Ridge) | 58.5% | 57.8% | 57.8% |

| EV/Revenue, MAE (train MAE) | Company split (leaks time) | Time split (leaks the company) | **Company + time (main)** |
|---|---:|---:|---:|
| Baseline: industry peer median | 2.00x | 2.19x | 2.19x |
| Similarity peer median | 1.58x | 1.77x | 1.77x |
| Industry peers + Ridge | 1.83x (1.80x) | 2.09x (1.44x) | 2.10x (1.44x) |
| **Similarity peers + Ridge** | 1.54x (1.53x) | 1.76x (1.18x) | **1.77x (1.19x)** |
| Similarity peers + gradient boosting | 1.45x (1.24x) | 1.70x (1.02x) | 1.72x (0.88x) |
| % closer than industry median (sim. + Ridge) | 63.9% | 61.4% | 61.8% |

* The company split looks better (5.42x) mainly because its test rows
  include the calm early years; the time split and the main split test the
  same rows (2021+), and the main split is only a little worse (5.95x vs
  5.99x): knowing the same company from earlier years helps only a little.
* The ranking of the methods is the same in all three tests, so the choices
  would not change; only the size of the numbers does. (Old database, main
  split: similarity + Ridge 6.33x, industry median 7.20x.)

### Today's multiples (snapshot test, comparable with iteration 1)

The app values a company **today**. So we also predict today's multiple of
every company with the models of the company split (each company is predicted
by the model that did not see it; secondary, leaks time).

| EV/EBITDA today | Today's EV / last fiscal year EBITDA (what the app uses) | Today's EV / TTM EBITDA (what iteration 1 used) |
|---|---:|---:|
| Rows | 2,508 | 2,637 |
| Baseline: industry peer median | 7.00x | 5.79x |
| Iteration 1: industry peers + Ridge (snapshot model, old database) | - | 5.75x |
| Industry peers + Ridge (panel model) | 6.45x | 6.06x |
| Similarity peer median | 6.31x | 5.58x |
| **Similarity peers + Ridge (panel model, app)** | **6.03x** (59.1% closer) | 5.64x (51.9% closer) |
| Similarity peers + gradient boosting | 5.82x | 5.63x |

(Database of 23 Nov 2026. Old database: 1,739 / 1,849 rows, industry median
7.44x / 5.95x, similarity + Ridge 6.60x / 5.67x.)

The important finding here is in the right column: the **panel model
does not fit TTM multiples** (see iteration 2): on the TTM basis the
industry + Ridge panel model is worse than the plain industry median (6.06x
vs 5.79x), while on the fiscal-year basis it helps (7.00x -> 6.45x). The app
therefore uses today's EV divided by the EBITDA (revenue) of the **last
fiscal year**, the same definition as in training. On the TTM basis the
similarity peers are about as good as iteration 1 was on the old database
(5.58x / 5.64x vs 5.75x).

## Iteration 1: snapshot model (one date)

This is the first version of the model (4 Nov 2026), kept unchanged with its
original results. Its models and report are archived in
`models/archive/iteration_1_snapshot/`; file and function names below refer to
that version. It used industry peers, one snapshot of today's TTM multiples and
a random 5-fold split of the companies.

A classic **comparable companies** ("comps") valuation takes the median
EV/EBITDA multiple of similar listed companies (the **peers**) and applies it
to the company we value. The same idea gives the **beta** for the DCF: the
median unlevered beta of the peers, relevered with the company's own debt.

The weakness: the median treats every company like the average peer. A company
that grows faster than its peers usually deserves a higher multiple. Our model
keeps the peer median as the anchor and only learns the **adjustment**:

    adjusted multiple = peer median x ML adjustment
    adjusted beta     = peer median + ML adjustment

The ML model learns from about 1,850-1,900 listed companies how far a
company's value sits above or below its peer median, depending on how the
company differs from its peers. Because the model is a linear formula (Ridge
regression), the adjustment can be shown as a **waterfall**:

    Industry median 9.8x -> lower growth -0.4x -> larger company -0.4x -> more debt +0.3x ... -> adjusted 9.1x

Files:

| File | Role |
|---|---|
| `ml/peer_groups.py` | Peer rule (industry, else sector), leave-one-out peer medians, peer list |
| `ml/relative_features.py` | The feature row "company minus peer median" (`make_feature_row`, used by training AND app); metrics from the database or from a manual-input dict (private company) |
| `ml/train_peer_models.py` | Trains and evaluates both models (`train_and_save()`, or `python -m ml.train_peer_models`) |
| `ml/predict_peer.py` | `adjusted_multiple(ticker=None, inputs=None, region_filter=None)` and `adjusted_beta(...)` (or `python -m ml.predict_peer AAPL NESN.SW`) |
| `ml/train_all.py` | Trains the growth model, then the peer models (`train_all()`, the app's "Retrain model" button, or `python -m ml.train_all`) |
| `models/multiple_model.joblib`, `models/beta_model.joblib` | The trained Ridge models + feature names, range quantiles, metrics, training date |
| `models/peer_models_report.json` | All numbers of the last training run |

### 1. How the peers are chosen (`peer_groups.py`)

1. Same Yahoo **industry** (e.g. "Packaged Foods") if it has at least
   `MIN_PEERS` = 8 usable peers,
2. otherwise the same **sector** (e.g. "Consumer Defensive"),
3. otherwise all usable companies (only in a tiny test database).

Optional `region_filter` (e.g. `"Switzerland"`): first try industry and
sector inside the region; if too small, fall back to all regions.

"Usable" peers: for the multiple, `usable_for_multiples` (no banks/insurers,
EBITDA > 0, 0 < EV/EBITDA <= 100); for beta, a `beta_unlevered` from at least
36 months of prices (no banks/insurers). Only the **primary listing** of a
company is used (`is_primary_listing`), otherwise Alphabet would be its own peer
via GOOG / GOOGL. When the app values a listed company, the company itself
and its other share class (same `name`) are removed from its peers.

With the final database 89% of the companies get an industry peer group
(multiple: 1,638 industry / 211 sector; beta: 1,691 / 219), median 24-26 peers.

**Leave-one-out (LOO).** For the training and the test, each company's peer
median is computed **without the company itself**. Otherwise the company's own
multiple would be part of its "prediction" and the test would be too easy. A
new or private company is not in the database, so nothing needs to be excluded.

### 2. Features (`relative_features.py`)

Every feature is **company metric minus the median of the same metric over its
peers** (metrics are clipped to sensible ranges first, see `METRIC_LIMITS`):

| Feature | Meaning | Multiple | Beta |
|---|---|:-:|:-:|
| `predicted_growth_vs_peers` | Revenue growth forecast of our growth model (next 3 years, per year). Growth is the key driver of a multiple | x | x |
| `revenue_growth_1y_vs_peers` | Revenue growth last year | x | x |
| `revenue_cagr_3y_vs_peers` | Average revenue growth last 3 years | x | x |
| `ebitda_margin_vs_peers` | EBITDA / revenue | x | x |
| `log_revenue_usd_vs_peers` | Size: log10 of revenue in USD (+1 = 10x larger than the peer median) | x | x |
| `net_debt_to_ebitda_vs_peers` | (debt - cash) / EBITDA | x | |
| `capex_pct_revenue_vs_peers` | Capex / revenue | x | x |
| `roa_vs_peers` | Return on assets = net income / total assets (ROE is distorted by tiny or negative equity) | x | x |
| `margin_volatility_vs_peers` | Earnings volatility: standard deviation of the yearly EBITDA margin (last up to 10 years of financials_history) | | x |
| `growth_volatility_vs_peers` | Standard deviation of yearly revenue growth (same years) | | x |
| `sector`, `region` | Categories (one-hot) | x | x |

Missing values are filled with the median by the model (plus a "was missing"
flag). For a **private company**, all metrics can be computed from a dict typed
in by hand (`revenue_history`, `ebitda_history`, `ebitda`, `capex`, `net_debt`,
`net_income`, `total_assets`, `fx_to_usd`, ... or the metrics directly); the
growth forecast then comes from `ml.predict_growth`.

### 3. Targets and models (`train_peer_models.py`)

* **Multiple**: target = log(EV/EBITDA) - log(LOO peer median). Logs because
  multiples are ratios: the model predicts a percentage adjustment. 1,849 rows.
* **Beta**: target = beta_unlevered - LOO peer median (a difference). 1,910 rows.
* Targets are winsorized for training (multiple: +/-1.5 in logs = 4.5x the
  median; beta: +/-1.0); the evaluation uses the real values.
* **Ridge regression** (imputer + scaler + one-hot, penalty strength chosen by
  RidgeCV) is the **app model**: its prediction is a sum of one part per
  feature, which gives the waterfall. **Gradient boosting** (many small decision
  trees) is trained for comparison only.
* **Evaluation**: 5-fold cross-validation (KFold, shuffled, seed 42, one row per
  company): the model learns on 80% of the companies and predicts the other
  20%; repeated 5 times, so every company gets one out-of-sample prediction.
* **Range** for the football field bar: adjusted multiple x exp(25% and 75%
  quantile of the cross-validated log errors) = adjusted x 0.77 ... x 1.31;
  beta: adjusted -0.17 ... +0.15. By construction about half of the companies
  were inside this range in the test.

### 4. Results (final database, Nov 2026, 5-fold cross-validation)

#### EV/EBITDA multiple (1,849 companies)

MAE = mean absolute error in turns of EBITDA ("x"); "closer" = share of
companies where the method is closer to the actual multiple than the LOO peer median.

| Method | MAE overall | MAE US | MAE Europe | MAE Switzerland | Median AE overall | Closer than peer median |
|---|---:|---:|---:|---:|---:|---:|
| **ML: peer median + Ridge (app)** | **5.75x** | 5.78x | 4.52x | 9.27x | **3.45x** | **54.9%** |
| ML: peer median + gradient boosting (comparison) | 5.56x | 5.53x | 4.41x | 9.38x | 3.31x | 54.2% |
| Baseline: peer median (LOO) | 5.95x | 5.98x | 4.81x | 9.17x | 3.68x | - |
| Baseline: sector median (LOO) | 6.22x | 6.28x | 5.04x | 9.43x | 3.79x | 40.8% |
| Baseline: median of all companies | 6.80x | 6.80x | 5.71x | 10.21x | 4.40x | 43.2% |

| Ridge closer than peer median | overall | US | Europe | Switzerland |
|---|---:|---:|---:|---:|
| % of companies | 54.9% | 54.7% | 57.3% | 50.0% |
| Rows | 1,849 | 1,258 | 447 | 144 |

#### Unlevered beta (1,910 companies)

| Method | MAE overall | MAE US | MAE Europe | MAE Switzerland | Median AE overall | Closer than peer median |
|---|---:|---:|---:|---:|---:|---:|
| **ML: peer median + Ridge (app)** | **0.204** | 0.193 | 0.204 | 0.284 | **0.161** | **56.0%** |
| ML: peer median + gradient boosting (comparison) | 0.203 | 0.194 | 0.204 | 0.267 | 0.159 | 52.2% |
| Baseline: peer median (LOO) | 0.210 | 0.203 | 0.206 | 0.284 | 0.165 | - |
| Baseline: sector median (LOO) | 0.240 | 0.234 | 0.239 | 0.285 | 0.189 | 36.9% |
| Baseline: median of all companies | 0.275 | 0.273 | 0.268 | 0.311 | 0.230 | 38.0% |

| Ridge closer than peer median | overall | US | Europe | Switzerland |
|---|---:|---:|---:|---:|
| % of companies | 56.0% | 56.8% | 54.9% | 53.0% |
| Rows | 1,910 | 1,298 | 448 | 164 |

**Note on betas:** a regression beta from 60 monthly returns has a standard
error of about 0.2-0.3. The "actual" beta we compare with is itself that noisy,
so even a perfect model could only look modestly better than the peer median.
A typical error of 0.16-0.20 is about the size of this measurement noise.

#### What the Ridge model learned (in plain words)

Multiple (per step, all else equal):

* +5 pp forecast revenue growth vs peers -> multiple **+10.7%** (the strongest effect)
* +5 pp revenue growth last 3 years -> +2.0%; last year -> +0.3%
* +5 pp return on assets -> +3.6%
* +1x net debt / EBITDA -> +2.6% (EV includes debt; stable, highly leveraged
  businesses such as utilities and REITs trade at high EV multiples)
* +5 pp EBITDA margin -> -1.9% (at a given growth and ROA, a higher margin
  means EBITDA is already "high" relative to the price)
* 10 times the revenue of the peer median -> -3.7%
* Sector and region effects are small (within +/-1.5%), because the peer
  median already reflects the sector.

Beta: +5 pp forecast growth -> +0.029; +5 pp ROA -> +0.041; +5 pp EBITDA
margin -> -0.013; more volatile margins / growth -> +0.007 each; region
Switzerland -0.049 vs. Europe +0.048.

### 5. Example waterfalls (final models)

Nestlé (`NESN.SW`), actual EV/EBITDA 16.9x:

| Step | Change | Value |
|---|---:|---:|
| Peer median, industry Packaged Foods (32 peers) | | 9.79x |
| Typical gap Consumer Defensive / Switzerland | -0.08x | |
| Lower forecast revenue growth (-1.8 pp) | -0.35x | |
| Lower revenue growth last year / last 3 years | -0.16x | |
| Higher EBITDA margin (+4.0 pp) | -0.14x | |
| Larger company (16x the peer median revenue) | -0.41x | |
| Higher debt (+1.5x net debt / EBITDA) | +0.33x | |
| Capex, return on assets | +0.09x | |
| **Adjusted multiple** (range 7.0x - 11.9x) | | **9.08x** |

SAP (`SAP.DE`), actual 20.2x: industry Software - Application median 19.51x ->
typical gap Europe -0.50x -> lower forecast growth (-3.9 pp) -1.44x -> lower
past growth -0.37x -> higher margin -0.67x -> larger company -0.84x -> lower
debt -0.15x -> higher ROA +0.41x -> **15.94x** (range 12.3x - 20.9x).

Apple (`AAPL`), actual 30.0x: the industry "Consumer Electronics" has fewer
than 8 usable peers, so the sector Technology is used (257 peers, median
17.10x) -> higher forecast growth +0.75x -> higher margin -1.06x -> larger
company -1.30x -> much higher ROA (+23 pp) +2.72x -> ... -> **17.93x**. The
model moves in the right direction but explains only a small part of
Apple's premium.

Private company (made-up Swiss machine maker, revenue CHF 100m, EBITDA 15m):
industry Specialty Industrial Machinery median 15.28x (83 peers) -> higher
forecast growth +0.72x -> higher past growth +0.35x -> lower margin +0.29x ->
smaller company +0.94x -> ... -> **17.40x**. With `region_filter="Switzerland"`:
Swiss peers median 11.98x (21 peers) -> **13.85x**.

Beta example: Nestlé peer median unlevered beta 0.478 -> adjusted 0.398
(typical gap Switzerland -0.055, lower forecast growth -0.010, ...) -> relevered
with D/E 0.28 and tax 22.5%: **0.486** (peer median relevered: 0.583). Nestlé's
own measured unlevered beta is 0.85, an example of how noisy single betas are.

### 6. Honest assessment

* The ML adjustment helps, but only a little: the multiple MAE drops from
  5.95x to 5.75x (-3.4%), the median error from 3.68x to 3.45x (-6%), and the
  adjusted multiple is closer to the actual multiple than the peer median for
  55% of the companies (50% would be no better than chance). For beta:
  0.210 -> 0.204, 56% closer.
* In **Switzerland** the multiple model is not better than the peer median
  (50.0% closer, MAE 9.27x vs 9.17x); only 144 Swiss companies, many with
  very high multiples.
* The peer median itself is already a strong baseline (much better than the
  sector median or the overall median): choosing good peers matters more than
  the ML adjustment.
* Gradient boosting is only slightly better than Ridge (multiple MAE 5.56x vs
  5.75x, but fewer companies closer than the peer median: 54.2% vs 54.9%), so the explainable
  Ridge model is used in the app.
* The Ridge penalty is strong (alpha = 300 / 100), so the adjustments are
  small and conservative: most of a company's premium or discount remains
  unexplained (brand, moat, management, market sentiment are not in the data).

### 7. Limitations

* **Snapshot at one date**: multiples and betas are of November 2026, the
  metrics of the latest fiscal year. The model learns a cross-section, not how
  multiples change over time; in another market phase the weights would differ.
* **Yahoo data quality**: EBITDA, debt and sector/industry labels come from
  Yahoo Finance; errors in EBITDA directly distort the multiple.
* **Survivorship**: only today's index members (successful survivors).
* **Noisy betas**: see the note above; the "true" beta is unknown.
* The training peer medians use peers from all regions; with a `region_filter`
  the adjustment is an approximation.
* Mild overlap in the evaluation: the target of company B uses a peer median
  that may contain company A, which is in the test fold. Company A's own value
  is never used for its own prediction, so this effect is small.
* The growth forecast feature comes from our growth model, which was trained on
  the history of the same companies (but not on the latest year, which has no
  future yet).
* Earnings volatility is measured over up to 10 SEC years for US companies but only
  4-5 Yahoo years for European/Swiss companies, so it is noisier there.
* Banks and insurers are not covered (EV/EBITDA and unlevered beta are not
  meaningful for them); the functions still return a result with a warning.

## Iteration 2: panel data (all fiscal years instead of one date)

**What we tried.** Iteration 1 learned from 1,849 multiples of one date. The
data pipeline now delivers the EV/EBITDA and EV/Revenue of every company and
fiscal year (split-adjusted share counts, enterprise value at the fiscal
year end). We built the panel (16,061 EV/EBITDA rows, 18,030 EV/Revenue
rows), computed the peer medians per year (leave-one-out, industry peers)
and trained the same Ridge adjustment on it. New: EV/Revenue as a second
target (it also works for loss-makers), more features (margin change, D&A,
2-year growth, margin swings) and gradient boosting as comparison.

**Why.** 1,849 rows are little for an ML model, and one date mixes up "this
company is special" with "this is the market mood today". With 20 years the
model sees how multiples relate to growth and margins in many market phases.

**New problem: honest testing.** With many rows per company, a random split
by row would put Nestlé 2015 in training and Nestlé 2016 in the test (the
model "recognises" the company). We first evaluated with the usual
**company split** (all years of a company in the same fold), then added a
**time split** (train <= 2018, test >= 2021), and then realised that each of
them leaks one dimension (time or company, see "How we test"). Since then the
**company + time split** is the main test, and everything that is fitted
(text model, growth model, scalers, similarity settings, hyperparameters)
is fitted on the training part only. The growth forecast used as a feature
is **out-of-fold**: for a training company it comes from a growth model that
did not see this company, for the strict split from a growth model trained
only on the training companies' base years <= 2015.

**Result (EV/EBITDA, industry peers, no text features, main split):**

| Method | MAE | US | Europe | Switzerland | Closer than industry median | Train MAE |
|---|---:|---:|---:|---:|---:|---:|
| Baseline: industry peer median | 7.20x | 7.69x | 5.44x | 7.21x | - | - |
| Industry peers + Ridge | 6.86x | 7.43x | 4.63x | 7.48x | 54.7% | 4.89x |
| Industry peers + gradient boosting | 6.47x | 7.04x | 4.31x | 6.95x | 58.4% | 3.48x |

Ridge lowers the error by 4.7% (iteration 1: 3.4%, on its own easier test).
For EV/Revenue (industry peers + Ridge, with text): 2.18x -> 1.99x (-9%).

**A data finding that changed the app: TTM vs fiscal year.** The panel
multiples are EV / EBITDA of a **fiscal year**. Today's multiples in
`companies.csv` (iteration 1) are EV / **TTM** EBITDA (last twelve months).
When we applied the panel model to today's TTM multiples, it was **worse**
than the plain industry median (final run: 6.21x vs 5.95x). The reason: the
TTM EBITDA often differs a lot from the last fiscal-year EBITDA (ratio
TTM / fiscal year: 5% quantile 0.65, median 1.06, 95% quantile 1.93), and
the model's features (margin, growth, debt / EBITDA) are computed from the
fiscal year. A company with a fresh EBITDA jump has a "wrong" multiple for
the features. With today's EV divided by the **last fiscal year's** EBITDA
the same model helps (7.44x -> 7.03x, -5.5%). Decision: the app uses the
fiscal-year multiple (`peer_groups.fiscal_year_multiples`); the TTM multiple
is still shown for information.

**Data filter experiment.** Rows with a currency mismatch or a failed share
count check (527 EV/EBITDA rows on the database of 23 Nov 2026; 327 on the
old one) were dropped or kept (`ml/experiments.py`, run of 24 Nov 2026):

| Main split, similarity peers + Ridge | Dropped (chosen) | Kept |
|---|---:|---:|
| EV/EBITDA: test rows | 9,473 | 10,000 |
| EV/EBITDA: industry median -> model | 6.89x -> 5.99x (-13.1%) | 6.79x -> 5.95x (-12.4%) |
| EV/Revenue: industry median -> model | 2.19x -> 1.77x (-19.2%) | 2.15x -> 1.77x (-17.7%) |

(Old database: EV/EBITDA 7.20x -> 6.33x dropped vs 7.13x -> 6.24x kept,
7,003 vs 7,330 test rows; EV/Revenue 2.18x -> 1.76x vs 2.17x -> 1.76x.)
The gain is about the same either way (the MAE values are on slightly
different test rows). Decision: keep dropping them; flagged market caps are a known
data risk and the result does not depend on them.

**What we learned.** More data helps the adjustment a little, but the main
lessons were about **testing**: what you compare against (the TTM vs fiscal
year basis) and how you split (company and time) can change the conclusion
more than the model itself.

## Iteration 3: the business description as information

**What we tried.** Every company has a business description (Yahoo, English,
about 170 words). We turned it into numbers in two ways:

* **TF-IDF + SVD** (classic text mining): count the words and word pairs of
  each description, weight rare words higher (TF-IDF = term frequency x
  inverse document frequency; "semiconductor" says more than "company"),
  then compress the 30,000 word columns into 50 numbers with a
  truncated SVD (singular value decomposition: it finds the 50 "topics" in
  which the descriptions differ most). Sentences that appear in hundreds of
  descriptions ("The company was founded in ...") are removed first.
* **Sentence embeddings** (a small pre-trained neural network,
  all-MiniLM-L6-v2): 384 numbers per description that capture meaning, not
  only words; reduced to 50 numbers with PCA (principal component analysis,
  the same idea as the SVD).

The first 12 of the 50 numbers (company minus peers) were added as Ridge
features. The full 50 numbers are used in iteration 4 to find similar
companies. In every part of the strict split the text model is fitted on the
training companies' descriptions only.

**Result (main split, EV/EBITDA, Ridge;** `ml/experiments.py`, database of
23 Nov 2026, run of 24 Nov 2026; the old database in brackets):

| Text representation | Industry peers + Ridge | Similarity peer median | Similarity peers + Ridge | Train MAE (sim. + Ridge) |
|---|---:|---:|---:|---:|
| No text (financials only) | 6.63x (6.86x) | 6.42x (6.75x) | 6.29x (6.62x) | 4.77x |
| **TF-IDF + SVD (chosen)** | 6.65x (6.86x) | **6.11x** (6.48x) | **5.99x** (6.33x) | 4.55x |
| Sentence embeddings (MiniLM) | 6.69x (6.89x) | 6.13x (6.50x) | 6.04x (6.37x) | 4.64x |

Same comparison for EV/Revenue (main split) and beta (company split):

| Text representation | EV/Revenue: similarity median | EV/Revenue: similarity + Ridge | Beta: similarity median | Beta: similarity + Ridge |
|---|---:|---:|---:|---:|
| No text (financials only) | 1.85x (1.84x) | 1.87x (1.85x) | 0.238 (0.227) | 0.235 (0.225) |
| **TF-IDF + SVD (chosen)** | **1.77x** (1.76x) | **1.77x** (1.76x) | **0.209** (0.196) | **0.207** (0.194) |
| Sentence embeddings (MiniLM) | 1.81x (1.80x) | 1.83x (1.81x) | 0.213 (0.202) | 0.209 (0.198) |

(The beta numbers of this experiment use fixed boosting settings and differ
by 0.002 from the training run, 0.205.)

For beta the description is essential: peers found by financials alone are
worse than the plain industry median (0.238 vs 0.224), with the description
they are better (0.209). A company's business (what it sells, to whom)
drives its market risk more than its size or margin.

**What we learned.**

* As **features in the regression**, the description numbers add nothing
  (industry peers + Ridge 6.65x with text vs 6.63x without). Twelve abstract
  "topic" numbers are hard for a linear model to use.
* As a way to **find peers** they help a lot (similarity peer median 6.42x ->
  6.11x when the description is added to the financials): see iteration 4.
* The neural sentence embeddings are **not better** than the simple TF-IDF
  (EV/EBITDA 6.04x vs 5.99x, EV/Revenue 1.83x vs 1.77x, beta 0.209 vs 0.207:
  the embeddings are slightly worse for all three targets, on the old and on
  the new database). Our rule was to prefer TF-IDF unless the
  embeddings are more than 3% better. TF-IDF is also small, fast, runs
  without a neural network library, and its "topics" can be inspected.

## Iteration 4: similarity peers

**What we tried.** Instead of "same Yahoo industry", find the k most similar
companies by

    distance = w_text x (1 - cosine similarity of the descriptions)
             + w_fin x (standardized financial distance)
             + sector penalty (if the sector differs)

* cosine similarity: how much two description vectors point in the same
  direction (1 = same words / topics, 0 = nothing in common);
* financial distance: size (log revenue), EBITDA margin, revenue growth and
  net debt / EBITDA, each standardized (minus mean, divided by the standard
  deviation, limited to +-3) so that no metric dominates; w_fin = 1 - w_text;
* the weights are tuned on the training rows: w_text in {0, 0.25, 0.5, 0.75,
  1}, sector penalty in {0, 0.1, 0.25, 1}, k in {8, 10, 12, 15}; the tuning
  criterion is the error of the similarity peer median (in logs).

Peers are searched **per fiscal year** among the companies with a multiple in
that year (never the company itself or its other share class).

**Chosen settings** (database of 23 Nov 2026; almost the same in all 5
parts of the test splits, so they are stable; the old database gave the
same text weights):

| Target | Text weight | Sector penalty | k |
|---|---:|---:|---:|
| EV/EBITDA | 0.5 | 0 | 8 (10 on all rows) |
| EV/Revenue | 0.25 | 0 | 8 (10 on all rows) |
| Unlevered beta | 0.75 | 0 (0.1 in 2 of 5 parts) | 10 (12 in 1 of 5 parts) |

A sector penalty of 0 means: the sector label does not help once the
description is known (a description says more than "Industrials").

**Result (main split).** See the tables in "Results of the current model".
Summary:

| Main split, MAE | Industry median | Industry + Ridge | Similarity median | **Similarity + Ridge** |
|---|---:|---:|---:|---:|
| EV/EBITDA | 6.89x | 6.65x | 6.11x | **5.99x** |
| EV/Revenue | 2.19x | 2.10x | 1.77x | **1.77x** |
| Beta (company split) | 0.224 | 0.213 | 0.208 | **0.205** |

Per region (EV/EBITDA, similarity + Ridge vs industry median): US 6.96x vs
7.83x, Europe 4.61x vs 5.60x, Switzerland 6.43x vs 6.88x.
(Old database: EV/EBITDA 7.20x / 6.86x / 6.48x / 6.33x, EV/Revenue 2.18x /
1.99x / 1.76x / 1.76x, beta 0.209 / 0.197 / 0.196 / 0.194.)

**Decision.** Similarity peers are the default for all three targets; the
industry method stays selectable (`peer_method="industry"`), because
analysts know it and can check it easily.

**What we learned.** This confirms the lesson of iteration 1 in a much
bigger way: **choosing the peers matters more than adjusting the median**.
The similarity peers alone give -11% (EV/EBITDA) and -19% (EV/Revenue); the
Ridge adjustment adds -2% and 0%.

## Iteration 5: a neural network

**What we tried.** An MLP (multi-layer perceptron, sklearn `MLPRegressor`):
a small neural network with one or two hidden layers of 32-64 "neurons",
compared with Ridge and gradient boosting on exactly the same rows and
splits (main split, similarity peers, the same features plus the log of the
peer median). Its size and penalty (alpha) are tuned by inner
cross-validation grouped by company, on the training rows only; it stops
early when a held-out 10% of the training rows stops improving.

Result (main split, all models with the same features incl. log of the peer
median; Ridge and boosting numbers differ by up to 0.06x from the main tables
because of this extra feature; `ml/experiments.py`, database of 23 Nov 2026,
run of 24 Nov 2026):

| Main split | EV/EBITDA MAE | US | Europe | Switzerland | Closer than industry median | Train MAE | EV/Revenue MAE | Train MAE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Similarity peer median (no ML) | 6.11x | 7.09x | 4.71x | 6.50x | 57.1% | - | 1.77x | - |
| Similarity peers + Ridge | 5.98x | 6.95x | 4.59x | 6.47x | 58.2% | 4.55x | 1.76x | 1.18x |
| Similarity peers + gradient boosting | **5.94x** | 6.86x | 4.59x | 6.59x | 58.4% | 3.81x | **1.68x** | 0.86x |
| Similarity peers + neural network (MLP) | 6.18x | 7.07x | 4.88x | 6.77x | 56.2% | 3.91x | 1.77x | 0.94x |
| Industry peers + neural network (MLP) | 6.49x | 7.24x | 5.37x | 7.22x | 53.0% | 3.70x | 1.89x | 0.82x |

Old database (7,003 test rows): similarity median 6.48x, Ridge 6.33x,
boosting 6.22x, MLP 6.51x (Switzerland 7.38x), industry MLP 6.72x
(Switzerland 8.86x); EV/Revenue 1.76x / 1.76x / 1.65x / 1.71x / 1.82x.

Chosen by the inner cross-validation: mostly one hidden layer of 32 neurons
with the strongest penalty tested (alpha = 1.0), on both databases.

**What we learned.**

* For EV/EBITDA the neural network is **worse than the similarity median
  without any model** (6.18x vs 6.11x) and clearly worse than Ridge (5.98x).
  For EV/Revenue it is only as good as Ridge (1.77x vs 1.76x; on the old
  database a little better, 1.71x vs 1.76x) and worse than gradient boosting
  (1.68x).
* It overfits: its train error is much lower than the test error (3.91x vs
  6.18x), and the inner cross-validation almost always picked the smallest
  network with the strongest penalty, a sign that the data does not support
  a more complex model.
* In **Switzerland and Europe** it is the worst of the similarity methods
  (Switzerland 6.77x, Europe 4.88x), and the industry-peer network is the
  worst method in Switzerland overall (7.22x): a flexible model learned on
  US rows transfers badly to markets it has never seen.
* Why? The data is "tabular" (a few dozen numbers per row) and noisy, and a
  large part of the relevant information is already in the peer median.
  On such data, tree models (gradient boosting) are usually stronger than
  neural networks, and a strongly penalised linear model is hard to beat.

**Decision.** No neural network in the app. Ridge stays (explainable,
stable), gradient boosting remains the accuracy benchmark in the tests.

## What the Ridge model learned (in plain words)

Final EV/EBITDA model (similarity peers, all rows, alpha 1000, training run of
24 Nov 2026), effect of a difference to the peers on the multiple, all else
equal:

| Difference to the peers | Effect on EV/EBITDA |
|---|---:|
| +5 pp forecast revenue growth | +10.5% |
| +5 pp past revenue growth (1-3 years) | about 0% (-0.5% to +0.9%; the forecast already contains it) |
| +5 pp EBITDA margin | -3.0% |
| +5 pp change of the EBITDA margin vs last year | -4.0% |
| +5 pp return on assets | +3.2% |
| 10 times the revenue | -4.1% |
| +1x net debt / EBITDA | +5.8% |
| +5 pp D&A in % of revenue | -4.5% |
| +5 pp capex in % of revenue | +0.7% |
| +5 pp swings of the EBITDA margin | +1.9% |

* **Growth** is by far the strongest driver, as finance theory says
  (EV/EBITDA = value of all future cash flows / today's EBITDA).
* A margin **jump** this year lowers the multiple: the market does not expect
  the new EBITDA level to last, so EV / EBITDA falls (and the other way
  round). This is the same "denominator effect" as in the TTM finding.
* More **debt** goes with a higher EV/EBITDA: EV includes the debt, and
  companies with stable cash flows (which deserve higher multiples) can carry
  more debt.
* High **D&A** lowers the EV/EBITDA multiple: part of the EBITDA is needed to
  replace the assets, so EBITDA overstates the cash flow.
* With similarity peers, **size** matters less (-4.1% per 10x revenue),
  because the peers are already of similar size; with industry peers the
  model needs a stronger size term (-8.1% per 10x revenue) to correct for
  peers that are much smaller or larger. (Old database: +1.4% and -9.3%; with
  more small European companies in the data, larger companies now trade a
  bit below their similarity peers.)

For EV/Revenue, a higher EBITDA margin has a strong positive effect (+11.5%
per +5 pp), as expected: revenue is worth more if more of it becomes profit.

## Examples (final models)

Training run of 24 Nov 2026, database of 23 Nov 2026. Multiples are today's
EV / last fiscal year (the basis of the model). The waterfall steps are
groups of features; peer median + all steps = adjusted value. The final
models use k = 10 peers (8 on the old database).

### Nestlé (NESN.SW), EV/EBITDA, similarity peers

| Step | Change | Value |
|---|---:|---:|
| Peer median (10 similarity peers) | | 13.73x |
| Typical gap Consumer Defensive / Switzerland | +0.55x | |
| Growth: lower forecast growth (-2.0 pp), lower growth last 3 years (-4.9 pp) | -0.68x | |
| Profitability: higher margin (+11.2 pp), lower margin change (-2.0 pp) | -0.50x | |
| Size (revenue 2.1x the peers) | -0.18x | |
| Debt (+0.4x net debt / EBITDA) | +0.33x | |
| Investment (D&A, capex) | -0.07x | |
| Business description, margin swings | -0.07x | |
| **Adjusted multiple** (range 9.82x - 18.28x) | | **13.11x** |

Actual: 17.0x. Peers:

| Peer | Region | EV/EBITDA | Similarity |
|---|---|---:|---:|
| Danone (BN.PA) | Europe | 12.1x | 0.73 |
| Sysco (SYY) | US | 12.7x | 0.72 |
| Tyson Foods (TSN) | US | 12.1x | 0.70 |
| Ahold Delhaize (AD.AS) | Europe | 6.4x | 0.68 |
| PepsiCo (PEP) | US | 15.5x | 0.68 |
| Starbucks (SBUX) | US | 29.4x | 0.68 |
| The Coca-Cola Company (KO) | US | 29.8x | 0.66 |
| US Foods (USFD) | US | 17.2x | 0.65 |
| Südzucker (SZU.DE) | Europe | 9.2x | 0.64 |
| Performance Food Group (PFGC) | US | 14.8x | 0.64 |

With industry peers (Packaged Foods, 44 peers): median 9.83x -> adjusted
8.50x (the model must correct for the much smaller peers: size -0.94x).
Nestlé trades above both; brand strength and its "safe haven" status are not
in the data. Starbucks, Sysco, US Foods and Ahold are food-related but not
food producers: the similarity search sometimes finds "same words, different
business model".

### Apple (AAPL), EV/EBITDA

Similarity peers (Amazon, Alphabet, Disney, Comcast, Netflix, T-Mobile US,
Microsoft, American Express, Meta, Verizon): median 14.62x; +2.12x for the
much higher return on assets, +0.79x for low capex / D&A, +1.07x typical US
Technology gap, +0.82x description, -0.42x size -> **18.72x** (range 14.0x -
26.1x). Actual: 29.2x. Industry method: Consumer Electronics has fewer than 8
peers, so the whole Technology sector is used (315 peers, median 16.80x) and
the size step is -3.41x (Apple's revenue is 229x the peer median) -> 16.25x.

### Roche (ROP.SW), EV/EBITDA

Similarity peers: Merck & Co., GSK, Gilead, Sanofi, AstraZeneca, Merck KGaA,
Novartis, Lonza, Bristol-Myers Squibb, Abbott (median 14.55x) -> **15.44x**.
Actual: 15.8x. Industry peers (Drug Manufacturers - General, 22 peers):
median 15.06x -> 13.10x. The similarity peers are the classic "big pharma"
peer group an analyst would choose.

### SAP (SAP.DE), EV/EBITDA

Similarity peers: ADP, Salesforce, Adobe, Cognizant, Intuit, Autodesk,
Oracle, ServiceNow, Workday, Dassault Systèmes (median 17.75x); -1.94x
because SAP's margin jumped this year (+12.2 pp margin change: the model
expects part of the jump to be temporary), -0.69x lower forecast growth,
-0.80x description -> **14.02x**. Actual: 17.6x. Industry peers (Software -
Application, 70 peers): median 17.03x -> 11.25x.

### A loss-making company on EV/Revenue: PUMA (PUM.DE)

PUMA's EBITDA of the last twelve months is negative, so EV/EBITDA is not
meaningful (the app warns: "EV/EBITDA is not meaningful, use EV/Revenue
instead").

| Step | Change | Value |
|---|---:|---:|
| Peer median EV/Revenue (10 similarity peers) | | 1.90x |
| Typical gap Consumer Cyclical / Europe | -0.23x | |
| Growth: lower forecast (-3.1 pp), revenue -11.7 pp vs peers last year | -0.12x | |
| Profitability: lower return on assets (-5.4 pp), lower margin (-3.3 pp) | -0.24x | |
| Risk, description, other | -0.02x | |
| **Adjusted EV/Revenue** (range 0.92x - 1.93x) | | **1.29x** |

Actual: 0.79x (the adjustment moves the value from 1.90x towards it). Peers:
Hasbro, Avantor, Viatris, Newell Brands, Chemours, JetBlue, Groupe Bruxelles
Lambert, Air Products, Baxter, Wacker Chemie: with text weight 0.25 the
EV/Revenue peers are chosen mostly by the financial profile (similar size,
low margin, shrinking revenue), not by the product, which is why they look
odd as a list.

### Nestlé, unlevered beta

Similarity peers (10): Südzucker, Danone, Sysco, Hormel, Tyson, Bell Food
Group, Starbucks, US Foods, Pilgrim's Pride, Casey's: median 0.450 ->
adjusted **0.398** (range 0.234 - 0.539) -> relevered with D/E 0.29 and tax
22.5%: **0.487**. Nestlé's own measured unlevered beta is 0.84, an example of
how noisy single betas are (Südzucker's measured beta is about 0).

### A private company with a description

"Alpen Packaging AG" (made up): Swiss, Specialty Industrial Machinery,
revenue CHF 80m -> 90m -> 100m, EBITDA CHF 15m, net debt CHF 20m,
description: *"Alpen Packaging designs and manufactures automated packaging
machines and filling lines for food, beverage and pharmaceutical producers.
The company also offers spare parts, maintenance and digital monitoring
services."*

| Step | Change | Value |
|---|---:|---:|
| Peer median EV/EBITDA (10 similarity peers) | | 17.18x |
| Typical gap Industrials / Switzerland | +0.34x | |
| Growth | -0.94x | |
| Profitability (higher margin change and return on assets) | -0.19x | |
| Size (revenue 0.30x the peers) | +0.37x | |
| Debt | -0.02x | |
| Investment, risk | -0.02x | |
| Business description | -0.43x | |
| **Adjusted multiple** (range 12.2x - 22.7x) | | **16.29x** |

| Peer | Region | EV/EBITDA | Similarity |
|---|---|---:|---:|
| Jensen-Group (JEN.BR) | Europe | 8.3x | 0.67 |
| SKAN Group (SKAN.SW) | Switzerland | 45.1x | 0.61 |
| PVA TePla (TPE.DE) | Europe | 26.8x | 0.58 |
| Harvia (HARVIA.HE) | Europe | 18.3x | 0.56 |
| SP Group (SPG.CO) | Europe | 10.8x | 0.56 |
| Momentum Group (MMGR-B.ST) | Europe | 16.0x | 0.55 |
| Elopak (ELO.OL) | Europe | 6.9x | 0.55 |
| Elma Electronic (ELMN.SW) | Switzerland | 34.7x | 0.55 |
| Midera Food Processing (MFP) | US | 25.8x | 0.55 |
| Zignago Vetro (ZV.MI) | Europe | 7.9x | 0.54 |

With the new European mid and small caps, the peers are now mostly
European machinery and packaging companies of a similar size (Jensen makes
laundry machines, Elopak cartons, Zignago Vetro glass containers). Without
the description, the peers are found by financials and sector only (Lumibird,
Harvia, PVA TePla, Qt Group, Avon Technologies, Medartis, ...: similar size
and margins, but lasers, saunas, software and medtech) and the result is
19.04x: the description gives more sensible peers. With industry peers (101
Specialty Industrial Machinery companies, median 14.25x, but 25x larger on
average) the result is 15.95x. With `region_filter="Switzerland"`: 9.69x.

## Honest assessment

* **The real progress is the peer choice.** On the strictest test the
  similarity peers lower the error of the classic industry median by 11%
  (EV/EBITDA) and 19% (EV/Revenue). The ML adjustment on top adds 2% for
  EV/EBITDA and nothing (in MAE) for EV/Revenue.
* **Compared with iteration 1** on its own basis (today's TTM multiples):
  5.75x (old Ridge, old database) -> 5.64x (similarity + Ridge) / 5.58x
  (similarity median). On the strict test, which iteration 1 never had, the
  new app model is 13% better than the industry median, the old approach
  (industry + Ridge) only 3.5%.
* **The errors stay large.** A typical (median) error of 3.4x on a typical
  multiple of 12-14x means the comps value is a range, not a point. Brand,
  moat, management, takeover speculation and market mood are not in the
  data.
* **Switzerland and Europe**: the strict test is a real out-of-sample test
  for them (no European or Swiss row is ever in training). The similarity
  model works there too (Europe 5.60x -> 4.61x, Switzerland 6.88x -> 6.43x);
  the industry + Ridge model does not (Switzerland 6.98x, worse than its
  median).
* **Gradient boosting** is always a little better than Ridge (EV/EBITDA
  5.95x vs 5.99x, EV/Revenue 1.72x vs 1.77x) but overfits more (much lower
  train error) and cannot be shown as a waterfall. We kept Ridge for the
  app, knowingly giving up less than 0.1x of accuracy for explainability.
* **Beta**: the peer methods are close together (0.205-0.213, industry
  median 0.224); iteration 1 had 0.204 on the old, smaller database. Single
  betas are so noisy that no model can predict them well.
* **Neural network**: no gain. On EV/EBITDA it is worse than Ridge (6.18x vs
  5.98x) and even than the plain similarity median; it overfits and transfers
  worst to Switzerland and Europe (the same on the old and the new database).

## Limitations

* **Today's description for all years**: the description vector of a company
  is from today and is used for its rows of 2007-2026. A company that changed
  its business (e.g. from hardware to software) gets today's peers in old
  years. In the strict test the text model is fitted only on training
  companies, but their descriptions are still today's.
* **Survivorship**: only today's index members are in the data; companies
  that went bankrupt or were taken over are missing, so history looks
  "better" than it was.
* **Europe and Switzerland in training**: they only have recent years, so the
  rules are learned (almost) only from US history. The final app model is
  trained on all rows and does include them.
* **Shared denominator**: the target (EV / EBITDA) and some features (margin
  change, debt / EBITDA) use the same EBITDA. A part of the "learned" effect
  of a margin jump is mechanical (EBITDA up -> multiple down), not an
  insight about value. It is still useful for the app, because the app uses
  the same definition.
* **Growth feature in the app**: in training the growth forecast is
  out-of-fold; in the app it comes from the final growth model, which has
  seen the company's history (but not its future).
* **Region filter**: with `region_filter`, the peers are restricted to one
  region (if at least k remain), but the model was trained with peers from
  all regions, so the adjustment is an approximation.
* **Similarity peers can look odd**: the search uses words and four financial
  numbers, so it sometimes finds companies with similar words but a
  different business model (Starbucks for Nestlé) or, for EV/Revenue,
  companies that are mainly financially similar. The peer list is shown in
  the app so the user can judge it.
* **Beta**: one value per company, measured from past prices, very noisy;
  no time dimension, so only the company split is possible.
* **Yahoo data quality**: EBITDA, debt, sector / industry labels and
  descriptions come from Yahoo Finance (US history from SEC filings).
* Banks and insurers are not covered (EV multiples and unlevered beta are not
  meaningful for them).
* **Clipping and filling in instead of dropping rows**: company metrics are
  clipped to the ranges in `METRIC_LIMITS` (relative_features.py), the
  training target is clipped to `TARGET_LIMITS` (the evaluation uses the real,
  unclipped multiples), and missing numbers are filled in: Ridge uses the
  training median plus a 0/1 "was missing" column, boosting handles missing
  values itself, and the similarity search treats a missing metric as
  "average" (z = 0). A clipped or filled-in value hides how unusual a company
  really is, so the model can under-react to extreme cases. The stricter
  alternative, dropping every company-year with a missing or implausible
  value, would cost a large share of the rows, most of all in Europe and
  Switzerland (Yahoo has only 4-5 years there, so the first years have no
  past growth), so we accept this limitation because data is scarce. See the same point in
  [ml_growth_model.md](ml_growth_model.md#limitations).
