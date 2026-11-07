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
   adjustment): a Ridge regression learned from 16,000 company-years how the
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
| Peers | similarity peers (description + financials), k = 8 for multiples, 12 for beta | `peer_method="industry"` (same industry if >= 8 peers, else sector) |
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
| log EV/EBITDA (only rows with EBITDA > 0) | 16,061 | 1,652 | 14,171 / 1,436 / 454 | 2007-2026 |
| log EV/Revenue (also loss-makers) | 18,030 | 1,724 | 16,022 / 1,515 / 493 | 2007-2026 |
| unlevered beta (one value per company) | 1,908 | 1,908 | 1,298 / 446 / 164 | today |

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

| EV/EBITDA rows (16,061 in total) | Company split | Time split | Company + time split |
|---|---:|---:|---:|
| Training rows per part | about 12,850 (80%) | 7,325 (46%) | about 5,860 (36%) |
| Test rows (all parts together) | 16,061 (100%) | 7,003 (44%) | 7,003 (44%) |
| Rows never used for testing | 0 | 9,058 (years <= 2020) | 9,058 (years <= 2020) |

For EV/Revenue: training rows about 6,490 per part (vs 14,420 in the company
split), 7,845 test rows of 18,030. So the strict test trains on less than
half of the data of the company split and tests on less than half of the
rows. The 1,733 EV/EBITDA rows of 2019-2020 are never used (the gap). The
**final app model** is trained on ALL rows afterwards; the strict test only
measures how good this way of building the model is.

European and Swiss companies only have recent years (2021+), so they are
**never in training** in the strict split (all 1,436 European and 454 Swiss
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

## Results of the current model (training run of 7 Nov 2026)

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

Training rows per part: 5,787-5,903 (all US: the European and Swiss
companies have no rows <= 2018); test rows: 7,003 (US 5,113 / Europe 1,436 /
Switzerland 454, i.e. every European and Swiss row is a test row).

| Method | MAE overall | MAE US | MAE Europe | MAE Switzerland | Median AE | Closer than industry median | Train MAE |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline: sector median (LOO, same year) | 7.37x | 7.86x | 5.68x | 7.17x | 4.60x | 33.9% | - |
| Baseline: industry peer median (LOO, same year) | 7.20x | 7.69x | 5.44x | 7.21x | 4.46x | - | - |
| Industry peers + Ridge | 6.86x | 7.41x | 4.66x | 7.66x | 4.21x | 54.4% | 4.83x |
| Industry peers + gradient boosting | 6.56x | 7.07x | 4.43x | 7.66x | 4.01x | 56.8% | 3.16x |
| Similarity peer median (no ML) | 6.48x | 6.96x | 4.67x | 6.78x | 3.73x | 56.2% | - |
| **Similarity peers + Ridge (app)** | **6.33x** | 6.82x | 4.47x | 6.73x | **3.64x** | **57.2%** | 4.53x |
| Similarity peers + gradient boosting | 6.24x | 6.72x | 4.35x | 6.85x | 3.60x | 57.3% | 3.90x |

* Similarity peers alone reduce the error by 10% (7.20x -> 6.48x); the Ridge
  adjustment on top another 2% (-> 6.33x). Together: -12%, and 57% of the
  rows are closer than with the classic industry median.
* In Switzerland the industry + Ridge model is **worse** than the industry
  median (7.66x vs 7.21x); with similarity peers it is better (6.73x).
* Gradient boosting is only 0.09x better than Ridge but cannot be explained
  as a waterfall and overfits more (train 3.90x), so the app uses Ridge.

### EV/Revenue, main test: company + time split

Training rows per part: 6,411-6,538; test rows: 7,845 (US 5,837 / Europe
1,515 / Switzerland 493). Includes loss-making companies.

| Method | MAE overall | MAE US | MAE Europe | MAE Switzerland | Median AE | Closer than industry median | Train MAE |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline: sector median (LOO, same year) | 2.33x | 2.36x | 2.04x | 2.84x | 1.28x | 34.4% | - |
| Baseline: industry peer median (LOO, same year) | 2.18x | 2.23x | 1.87x | 2.62x | 1.21x | - | - |
| Industry peers + Ridge | 1.99x | 1.95x | 1.70x | 3.35x | 0.94x | 62.1% | 1.41x |
| Industry peers + gradient boosting | 1.71x | 1.76x | 1.42x | 2.10x | 0.82x | 66.2% | 0.80x |
| Similarity peer median (no ML) | 1.76x | 1.81x | 1.42x | 2.15x | 0.88x | 60.3% | - |
| **Similarity peers + Ridge (app)** | **1.76x** | 1.81x | 1.40x | 2.35x | **0.83x** | **61.1%** | 1.17x |
| Similarity peers + gradient boosting | 1.67x | 1.72x | 1.35x | 2.10x | 0.79x | 62.4% | 0.85x |

* Here the gain comes **entirely from the similarity peers** (2.18x ->
  1.76x, -19%). Ridge on top does not lower the MAE (1.76x both), only the
  typical error (median 0.88x -> 0.83x) and the error in logs (0.504 ->
  0.486). In Switzerland Ridge makes it worse (2.15x -> 2.35x).
* Gradient boosting is clearly better here (1.67x) but overfits strongly
  (train 0.85x). We still use Ridge in the app for the waterfall; the honest
  statement is: for EV/Revenue the value of the app comes from the peers, not
  from the adjustment.

### Unlevered beta: company split

Beta is **one value per company** (measured over the last years), so there is
no "time" to split: the company split is the honest test here (5 folds,
about 1,525 training companies, 1,908 test companies).

| Method | MAE overall | MAE US | MAE Europe | MAE Switzerland | Median AE | Closer than industry median | Train MAE |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline: sector median (LOO) | 0.239 | 0.233 | 0.238 | 0.284 | 0.189 | 36.7% | - |
| Baseline: industry peer median (LOO) | 0.209 | 0.201 | 0.206 | 0.284 | 0.165 | - | - |
| Industry peers + Ridge | 0.197 | 0.186 | 0.197 | 0.284 | 0.153 | 56.2% | 0.192 |
| Industry peers + gradient boosting | 0.195 | 0.186 | 0.189 | 0.275 | 0.150 | 55.6% | 0.142 |
| Similarity peer median (no ML) | 0.196 | 0.190 | 0.188 | 0.268 | 0.147 | 52.9% | - |
| **Similarity peers + Ridge (app)** | **0.194** | 0.186 | 0.187 | 0.271 | **0.145** | 54.6% | 0.188 |
| Similarity peers + gradient boosting | 0.194 | 0.189 | 0.184 | 0.264 | 0.146 | 53.1% | 0.149 |

Beta errors are large compared with the betas themselves (typical unlevered
beta 0.6-0.9): single measured betas are very noisy. All ML methods are
within 0.003 of each other; similarity peers + Ridge is best by a hair, and
is better than iteration 1 (0.204).

### Secondary tests (each leaks one dimension)

Shown for comparison only; each of them is too optimistic in one way.

| EV/EBITDA, MAE (train MAE) | Company split (leaks time) | Time split (leaks the company) | **Company + time (main)** |
|---|---:|---:|---:|
| Baseline: industry peer median | 6.41x | 7.20x | 7.20x |
| Similarity peer median | 5.71x | 6.42x | 6.48x |
| Industry peers + Ridge | 5.95x (5.89x) | 6.80x (4.84x) | 6.86x (4.83x) |
| **Similarity peers + Ridge** | 5.49x (5.44x) | 6.23x (4.50x) | **6.33x (4.53x)** |
| Similarity peers + gradient boosting | 5.37x (5.00x) | 6.09x (3.96x) | 6.24x (3.90x) |
| % closer than industry median (sim. + Ridge) | 58.4% | 57.6% | 57.2% |

| EV/Revenue, MAE (train MAE) | Company split (leaks time) | Time split (leaks the company) | **Company + time (main)** |
|---|---:|---:|---:|
| Baseline: industry peer median | 1.95x | 2.18x | 2.18x |
| Similarity peer median | 1.54x | 1.76x | 1.76x |
| Industry peers + Ridge | 1.77x (1.73x) | 1.97x (1.42x) | 1.99x (1.41x) |
| **Similarity peers + Ridge** | 1.50x (1.48x) | 1.74x (1.18x) | **1.76x (1.17x)** |
| Similarity peers + gradient boosting | 1.41x (1.21x) | 1.63x (0.88x) | 1.67x (0.85x) |
| % closer than industry median (sim. + Ridge) | 64.3% | 61.4% | 61.1% |

* The company split looks much better (5.49x) mainly because its test rows
  include the calm early years; the time split and the main split test the
  same rows (2021+), and the main split is only a little worse (6.23x vs
  6.33x): knowing the same company from earlier years helps only a little.
* The ranking of the methods is the same in all three tests, so the choices
  would not change; only the size of the numbers does.

### Today's multiples (snapshot test, comparable with iteration 1)

The app values a company **today**. So we also predict today's multiple of
every company with the models of the company split (each company is predicted
by the model that did not see it; secondary, leaks time).

| EV/EBITDA today | Today's EV / last fiscal year EBITDA (what the app uses) | Today's EV / TTM EBITDA (what iteration 1 used) |
|---|---:|---:|
| Rows | 1,739 | 1,849 |
| Baseline: industry peer median | 7.44x | 5.95x |
| Iteration 1: industry peers + Ridge (snapshot model) | - | 5.75x |
| Industry peers + Ridge (panel model) | 7.03x | 6.21x |
| Similarity peer median | 6.88x | 5.59x |
| **Similarity peers + Ridge (panel model, app)** | **6.60x** (57.5% closer) | 5.67x (54.5% closer) |
| Similarity peers + gradient boosting | 6.51x | 5.58x |

The important finding here is in the right column: the **panel model
does not fit TTM multiples** (see iteration 2): on the TTM basis the
industry + Ridge panel model is worse than the plain industry median (6.21x
vs 5.95x), while on the fiscal-year basis it helps (7.44x -> 7.03x). The app
therefore uses today's EV divided by the EBITDA (revenue) of the **last
fiscal year**, the same definition as in training. Compared with iteration
1 on its own basis (TTM), the similarity peers are better than the old model
(5.59x / 5.67x vs 5.75x).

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
count check (327 EV/EBITDA rows) were dropped or kept:

| Main split, similarity peers + Ridge | Dropped (chosen) | Kept |
|---|---:|---:|
| EV/EBITDA: test rows | 7,003 | 7,330 |
| EV/EBITDA: industry median -> model | 7.20x -> 6.33x (-12.1%) | 7.13x -> 6.24x (-12.5%) |
| EV/Revenue: industry median -> model | 2.18x -> 1.76x (-19.3%) | 2.17x -> 1.76x (-18.9%) |

The gain is the same either way (the MAE values are on slightly different
test rows). Decision: keep dropping them; flagged market caps are a known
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

**Result (main split, EV/EBITDA, Ridge):**

| Text representation | Industry peers + Ridge | Similarity peer median | Similarity peers + Ridge | Train MAE (sim. + Ridge) |
|---|---:|---:|---:|---:|
| No text (financials only) | 6.86x | 6.75x | 6.62x | 4.77x |
| **TF-IDF + SVD (chosen)** | 6.86x | **6.48x** | **6.33x** | 4.53x |
| Sentence embeddings (MiniLM) | 6.89x | 6.50x | 6.37x | 4.63x |

Same comparison for EV/Revenue (main split) and beta (company split):

| Text representation | EV/Revenue: similarity median | EV/Revenue: similarity + Ridge | Beta: similarity median | Beta: similarity + Ridge |
|---|---:|---:|---:|---:|
| No text (financials only) | 1.84x | 1.85x | 0.227 | 0.225 |
| **TF-IDF + SVD (chosen)** | **1.76x** | **1.76x** | **0.196** | **0.194** |
| Sentence embeddings (MiniLM) | 1.80x | 1.81x | 0.202 | 0.198 |

For beta the description is essential: peers found by financials alone are
worse than the plain industry median (0.227 vs 0.209), with the description
they are better (0.196). A company's business (what it sells, to whom)
drives its market risk more than its size or margin.

**What we learned.**

* As **features in the regression**, the description numbers add nothing
  (industry peers + Ridge 6.86x with and without text). Twelve abstract
  "topic" numbers are hard for a linear model to use.
* As a way to **find peers** they help a lot (similarity peer median 6.75x ->
  6.48x when the description is added to the financials): see iteration 4.
* The neural sentence embeddings are **not better** than the simple TF-IDF
  (EV/EBITDA 6.37x vs 6.33x, EV/Revenue 1.81x vs 1.76x, beta 0.198 vs 0.194: the embeddings are slightly worse for all three targets). Our rule was to prefer TF-IDF unless the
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

**Chosen settings** (the same in all 5 parts of the strict split, so they
are stable):

| Target | Text weight | Sector penalty | k |
|---|---:|---:|---:|
| EV/EBITDA | 0.5 | 0 | 8 |
| EV/Revenue | 0.25 | 0 (0.1 on all rows) | 8 (10 in 3 of 5 parts) |
| Unlevered beta | 0.75 | 0 | 12 |

A sector penalty of 0 means: the sector label does not help once the
description is known (a description says more than "Industrials").

**Result (main split).** See the tables in "Results of the current model".
Summary:

| Main split, MAE | Industry median | Industry + Ridge | Similarity median | **Similarity + Ridge** |
|---|---:|---:|---:|---:|
| EV/EBITDA | 7.20x | 6.86x | 6.48x | **6.33x** |
| EV/Revenue | 2.18x | 1.99x | 1.76x | **1.76x** |
| Beta (company split) | 0.209 | 0.197 | 0.196 | **0.194** |

Per region (EV/EBITDA, similarity + Ridge vs industry median): US 6.82x vs
7.69x, Europe 4.47x vs 5.44x, Switzerland 6.73x vs 7.21x.

**Decision.** Similarity peers are the default for all three targets; the
industry method stays selectable (`peer_method="industry"`), because
analysts know it and can check it easily.

**What we learned.** This confirms the lesson of iteration 1 in a much
bigger way: **choosing the peers matters more than adjusting the median**.
The similarity peers alone give -10% (EV/EBITDA) and -19% (EV/Revenue); the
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
because of this extra feature):

| Main split | EV/EBITDA MAE | US | Europe | Switzerland | Closer than industry median | Train MAE | EV/Revenue MAE | Train MAE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Similarity peer median (no ML) | 6.48x | 6.96x | 4.67x | 6.78x | 56.2% | - | 1.76x | - |
| Similarity peers + Ridge | 6.33x | 6.82x | 4.46x | 6.72x | 57.4% | 4.53x | 1.76x | 1.17x |
| Similarity peers + gradient boosting | **6.22x** | 6.71x | 4.32x | 6.82x | 57.5% | 3.45x | **1.65x** | 0.84x |
| Similarity peers + neural network (MLP) | 6.51x | 6.95x | 4.70x | 7.38x | 55.2% | 3.87x | 1.71x | 0.93x |
| Industry peers + neural network (MLP) | 6.72x | 7.06x | 4.80x | 8.86x | 54.2% | 3.76x | 1.82x | 0.86x |

Chosen by the inner cross-validation: mostly one hidden layer of 32 neurons
with the strongest penalty tested (alpha = 1.0).

**What we learned.**

* For EV/EBITDA the neural network is **worse than the similarity median
  without any model** (6.51x vs 6.48x) and clearly worse than Ridge (6.33x).
  For EV/Revenue it is better than Ridge (1.71x vs 1.76x) but worse than
  gradient boosting (1.65x).
* It overfits: its train error is much lower than the test error (3.87x vs
  6.51x), and the inner cross-validation always picked the smallest network
  with the strongest penalty, a sign that the data does not support a more
  complex model.
* In **Switzerland** it is the worst method (7.38x and 8.86x): a flexible
  model learned on US rows transfers badly to a market it has never seen.
* Why? The data is "tabular" (a few dozen numbers per row) and noisy, and a
  large part of the relevant information is already in the peer median.
  On such data, tree models (gradient boosting) are usually stronger than
  neural networks, and a strongly penalised linear model is hard to beat.

**Decision.** No neural network in the app. Ridge stays (explainable,
stable), gradient boosting remains the accuracy benchmark in the tests.

## What the Ridge model learned (in plain words)

Final EV/EBITDA model (similarity peers, all rows, alpha 1000), effect of a
difference to the peers on the multiple, all else equal:

| Difference to the peers | Effect on EV/EBITDA |
|---|---:|
| +5 pp forecast revenue growth | +12.1% |
| +5 pp past revenue growth (1-3 years) | about 0% (the forecast already contains it) |
| +5 pp EBITDA margin | -3.5% |
| +5 pp change of the EBITDA margin vs last year | -4.0% |
| +5 pp return on assets | +3.3% |
| 10 times the revenue | +1.4% |
| +1x net debt / EBITDA | +5.8% |
| +5 pp D&A in % of revenue | -4.6% |
| +5 pp capex in % of revenue | +1.0% |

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
* With similarity peers, **size** hardly matters (+1.4%), because the peers
  are already of similar size; with industry peers the model needs a strong
  size term (-9.3% per 10x revenue) to correct for peers that are much
  smaller or larger.

For EV/Revenue, a higher EBITDA margin has a strong positive effect (+13.6%
per +5 pp), as expected: revenue is worth more if more of it becomes profit.

## Examples (final models)

Multiples are today's EV / last fiscal year (the basis of the model). The
waterfall steps are groups of features; peer median + all steps = adjusted
value (checked for every example below: difference < 1e-9).

### Nestlé (NESN.SW), EV/EBITDA, similarity peers

| Step | Change | Value |
|---|---:|---:|
| Peer median (8 similarity peers) | | 13.48x |
| Typical gap Consumer Defensive / Switzerland | -0.26x | |
| Growth: lower forecast growth (-2.5 pp), lower growth last year (-4.5 pp) | -0.82x | |
| Profitability: higher margin (+7.7 pp), lower margin change (-1.9 pp) | -0.33x | |
| Size (revenue 1.8x the peers) | +0.04x | |
| Debt (+0.5x net debt / EBITDA) | +0.37x | |
| Investment (D&A, capex) | -0.06x | |
| Business description | +0.74x | |
| **Adjusted multiple** (range 9.85x - 18.01x) | | **13.15x** |

Actual: 17.1x. Peers:

| Peer | Region | EV/EBITDA | Similarity |
|---|---|---:|---:|
| Danone (BN.PA) | Europe | 12.0x | 0.73 |
| The Coca-Cola Company (KO) | US | 29.7x | 0.68 |
| Starbucks (SBUX) | US | 30.5x | 0.67 |
| PepsiCo (PEP) | US | 15.7x | 0.67 |
| Tyson Foods (TSN) | US | 11.7x | 0.64 |
| Ahold Delhaize (AD.AS) | Europe | 6.3x | 0.64 |
| Sysco (SYY) | US | 12.3x | 0.61 |
| Performance Food Group (PFGC) | US | 14.7x | 0.61 |

With industry peers (Packaged Foods, 29 peers): median 11.06x -> adjusted
9.19x (the model must correct for the much smaller peers: size -1.08x).
Nestlé trades above both; brand strength and its "safe haven" status are not
in the data. Starbucks, Sysco and Ahold are food-related but not food
producers: the similarity search sometimes finds "same words, different
business model".

### Apple (AAPL), EV/EBITDA

Similarity peers (Amazon, Alphabet, Disney, Comcast, Microsoft, Netflix,
Meta, Verizon): median 18.52x; +1.74x for the much higher return on assets,
+0.63x for low capex / D&A, +0.88x typical US Technology gap, -1.15x
description -> **20.35x** (range 15.3x - 27.9x). Actual: 30.0x.
Industry method: Consumer Electronics has fewer than 8 peers, so the whole
Technology sector is used (236 peers, median 19.58x) and the size step is
-4.08x (Apple's revenue is 149x the peer median) -> 17.00x.

### Roche (ROP.SW), EV/EBITDA

Similarity peers: Merck & Co., GSK, Gilead, Sanofi, Merck KGaA, AstraZeneca,
Bristol-Myers Squibb, Novartis (median 13.92x) -> **13.01x**. Actual: 15.8x.
Industry peers (Drug Manufacturers - General, 20 peers, incl. Eli Lilly at
45.7x and Cosmo at 76.8x): median 16.38x -> 12.44x. The similarity peers are
the classic "big pharma" peer group an analyst would choose.

### SAP (SAP.DE), EV/EBITDA

Similarity peers: Salesforce, ADP, Cognizant, Adobe, Intuit, Oracle,
Autodesk, Genpact (median 16.94x); -2.15x because SAP's margin jumped this
year (+12.3 pp margin change: the model expects part of the jump to be
temporary), -0.84x lower forecast growth -> **14.48x**. Actual: 20.5x.
Industry peers (Software - Application, 50 peers): median 20.55x -> 14.55x.

### A loss-making company on EV/Revenue: PUMA (PUM.DE)

PUMA's EBITDA of the last twelve months is negative (net loss EUR -438m), so
EV/EBITDA is not meaningful (the app warns: "use metric='ev_revenue'").

| Step | Change | Value |
|---|---:|---:|
| Peer median EV/Revenue (8 similarity peers) | | 1.22x |
| Typical gap Consumer Cyclical / Europe | -0.03x | |
| Growth: lower forecast (-2.2 pp), revenue -10.5 pp vs peers last year | -0.08x | |
| Profitability: lower return on assets (-5.1 pp), lower margin (-2.7 pp) | -0.13x | |
| Risk, description, other | +0.02x | |
| **Adjusted EV/Revenue** (range 0.69x - 1.47x) | | **1.00x** |

Actual: 0.85x (the adjustment moves the value from 1.22x towards it). Peers:
Hasbro, Avantor, Viatris, Chemours, Newell Brands, JetBlue, MarineMax,
Entain: with text weight 0.25 the EV/Revenue peers are chosen mostly by the
financial profile (similar size, low margin, shrinking revenue), not by the
product, which is why they look odd as a list.

### Nestlé, unlevered beta

Similarity peers (12): Danone, Coca-Cola, Starbucks, Emmi, Constellation
Brands, Coca-Cola HBC, Bell Food Group, Hormel, Tyson, Keurig Dr Pepper, ...
median 0.473 -> adjusted **0.431** (range 0.280 - 0.570) -> relevered with
D/E 0.28 and tax 22.5%: **0.525**. Nestlé's own measured unlevered beta is
0.85, an example of how noisy single betas are.

### A private company with a description

"Alpen Packaging AG" (made up): Swiss, Specialty Industrial Machinery,
revenue CHF 80m -> 90m -> 100m, EBITDA CHF 15m, net debt CHF 20m,
description: *"Alpen Packaging designs and manufactures automated packaging
machines and filling lines for food, beverage and pharmaceutical producers.
The company also offers spare parts, maintenance and digital monitoring
services."*

| Step | Change | Value |
|---|---:|---:|
| Peer median EV/EBITDA (8 similarity peers) | | 22.57x |
| Typical gap Industrials / Switzerland | -0.57x | |
| Growth | -0.56x | |
| Profitability (higher margin change and return on assets) | -0.43x | |
| Size (revenue 0.19x the peers) | -0.21x | |
| Debt | +0.24x | |
| Investment, risk | -0.13x | |
| Business description | -1.49x | |
| **Adjusted multiple** (range 14.5x - 26.6x) | | **19.41x** |

| Peer | Region | EV/EBITDA | Similarity |
|---|---|---:|---:|
| SKAN Group (SKAN.SW) | Switzerland | 47.0x | 0.60 |
| Midera Food Processing (MFP) | US | 24.1x | 0.55 |
| Vetropack (VETN.SW) | Switzerland | 5.1x | 0.52 |
| Elma Electronic (ELMN.SW) | Switzerland | 34.7x | 0.51 |
| Enerpac Tool Group (EPAC) | US | 15.1x | 0.48 |
| UFP Technologies (UFPT) | US | 24.3x | 0.47 |
| Schlatter Industries (STRN.SW) | Switzerland | 21.1x | 0.47 |
| Kadant (KAI) | US | 19.3x | 0.47 |

Without the description, the peers are found by financials and sector only
(Medartis, Elma, SKAN, Certara, PolyPeptide: similar size and margins, but
medtech and pharma services) and the result is 27.85x: the description
clearly gives more sensible peers (packaging, food processing, machinery).
With industry peers (81 Specialty Industrial Machinery companies) the result
is 17.34x. With `region_filter="Switzerland"`: 23.29x.

## Honest assessment

* **The real progress is the peer choice.** On the strictest test the
  similarity peers lower the error of the classic industry median by 10%
  (EV/EBITDA) and 19% (EV/Revenue). The ML adjustment on top adds 2% for
  EV/EBITDA and nothing (in MAE) for EV/Revenue.
* **Compared with iteration 1** on its own basis (today's TTM multiples):
  5.75x (old Ridge) -> 5.67x (similarity + Ridge) / 5.59x (similarity
  median). On the strict test, which iteration 1 never had, the new app model
  is 12% better than the industry median, the old approach (industry +
  Ridge) only 5%.
* **The errors stay large.** A typical (median) error of 3.6x on a typical
  multiple of 12-14x means the comps value is a range, not a point. Brand,
  moat, management, takeover speculation and market mood are not in the
  data.
* **Switzerland and Europe**: the strict test is a real out-of-sample test
  for them (no European or Swiss row is ever in training). The similarity
  model works there too (Europe 5.44x -> 4.47x, Switzerland 7.21x -> 6.73x);
  the industry + Ridge model does not (Switzerland 7.66x, worse than its
  median).
* **Gradient boosting** is always a little better than Ridge (EV/EBITDA
  6.24x vs 6.33x, EV/Revenue 1.67x vs 1.76x) but overfits more (much lower
  train error) and cannot be shown as a waterfall. We kept Ridge for the
  app, knowingly giving up 0.1x of accuracy for explainability.
* **Beta**: all methods are within 0.003 (0.194-0.197); the model is slightly
  better than iteration 1 (0.204), but single betas are so noisy that no
  model can predict them well.
* **Neural network**: no gain. On EV/EBITDA it is worse than Ridge (6.51x vs
  6.33x) and even than the plain similarity median; it overfits and transfers
  worst to Switzerland.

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
