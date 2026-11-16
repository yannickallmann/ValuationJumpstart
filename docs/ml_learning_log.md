# ML learning log

This log shows how the ML part of the app developed: what we tried, what the
numbers said, and what we decided. Old results are kept as they were (also in
`models/archive/iteration_1_snapshot/` and in `peer_models_report.json` under
`iteration_1_snapshot`). Details: [ml_growth_model.md](ml_growth_model.md)
(growth forecast) and [ml_peer_adjustment.md](ml_peer_adjustment.md) (peers,
multiples, beta).

Error measure: MAE = mean absolute error (pp = percentage points for growth,
x = turns of the multiple). "Closer" = share of companies for which the model
is closer to the actual value than the classic peer median.

## Summary

| # | Iteration | Change | Metric: before -> after | Decision |
|---|---|---|---|---|
| G1 | Growth model v1 | Gradient boosting on company history vs baselines | sector median 10.61 pp -> 8.61 pp (company split) | Use boosting (absolute error) |
| G1b | Growth: region / time confound | Ridge showed a -6.1 pp offset for Switzerland; 4 feature variants tested | best variant 8.56 pp, bias per region < 1 pp | No region feature, regional interest rate |
| G1c | Growth: minimum history | A test input with 1 year of revenue gave a 71% forecast | - | Require >= 2 years of revenue, else sector median + warning |
| D1 | Data: duplicate share classes | GOOG / GOOGL, RO.SW / ROP.SW, Lindt LISN with 4x wrong market cap | leakage between train and test, company = own peer | `is_primary_listing`; only primary listings used |
| D2 | Data: ML.PA market cap 0 | One bad value blocked the whole data update | - | Validation: single bad values = warnings |
| P1 | Peer models v1 (snapshot) | Industry median + Ridge adjustment, one date, 1,849 companies | EV/EBITDA 5.95x -> 5.75x, 54.9% closer; beta 0.210 -> 0.204 | Lesson: peer choice matters more than the adjustment |
| G2 | Growth: strict test | Company AND time split added | sector median 10.18 pp -> 9.43 pp (train 5.42 pp) | Keep variant (b); no clear winner otherwise |
| E | Evaluation | Company split and time split each leak one dimension | company split 5.49x vs strict 6.33x (same model) | Company + time split is the main test for everything |
| P2 | Panel data | One row per company and year (16,061 rows), EV/Revenue added | strict test: industry median 7.20x -> industry + Ridge 6.86x | Use the panel |
| D3 | TTM vs fiscal year | Panel model worse than the median on TTM multiples (6.21x vs 5.95x) | fiscal-year basis: 7.44x -> 7.03x | App uses EV / last fiscal-year EBITDA |
| D4 | Data filter | Drop vs keep 327 flagged rows | -12.1% vs -12.5% gain | Keep dropping |
| P3 | Description (text) | TF-IDF + SVD vs sentence embeddings, as features and for peers | similarity median 6.75x (no text) -> 6.48x (TF-IDF), 6.50x (embeddings) | TF-IDF + SVD |
| P4 | Similarity peers | Peers by description + financials, tuned weights and k | industry median 7.20x -> similarity + Ridge 6.33x, 57.2% closer | Default for EV/EBITDA, EV/Revenue, beta |
| P5 | Neural network | MLP vs Ridge vs gradient boosting, same splits | EV/EBITDA: Ridge 6.33x, boosting 6.22x, MLP 6.51x (train 3.87x); EV/Revenue: 1.76x / 1.65x / 1.71x | Not used: no gain, overfits, worst in Switzerland |
| S1 | Simplification: growth model | Code made shorter and linear (1,441 -> 1,053 lines): feature-variant comparison, squared-error boosting and company + time split removed from the code, tuning done with scikit-learn's `GridSearchCV` | identical: 8.58 pp company split, 9.39 pp time split, same forecasts | Old code in git commit `3d69140`; results stay in the docs |
| S2 | Simplification: peer models and data pipeline | Code restructured for readers with little programming experience: a "how to read this file" map in every file, duplicated functions merged, legacy fallbacks removed, plain Python instead of compact idioms. Nothing removed from the models or the evaluation | identical: every number of `peer_models_report.json`, 128 example results of `predict_peer`, all 9 pipeline tables | `ml/experiments.py` and the download code were adapted but not re-run |

## Chronological log

### Growth model v1 (revenue growth forecast)

**What we tried.** Forecast the average yearly revenue growth of the next 3
years from the company's history (16,000+ company-years, SEC history for the
US). Baselines: "last year's growth continues", "past 3-year CAGR
continues", "sector median". Models: Ridge and gradient boosting.

**Result.** Gradient boosting (absolute error) beat the best baseline (sector
median): MAE 8.61 pp vs 10.61 pp on companies the model had never seen.

**Problem found in the review.** The `region` feature was confounded with
time: European and Swiss companies only have the recent Yahoo years
(base years 2021-2022), so "region = Switzerland" also meant "post-COVID
years". The Ridge version showed a systematic offset of -6.1 pp for
Switzerland.

**What we did.** Tested 4 feature variants with both splits (with / without
region, regional vs US interest rate, no rate) and measured the bias per
region.

**Decision.** Variant (b) "no region feature, regional interest rate":
MAE 8.56 pp, bias per region below 1 pp. Also added a **minimum-history
rule** (at least 2 years of revenue, otherwise the sector median is returned
with a warning) after a test input with only 1 year gave a forecast of 71%.

### Data issues found during review that changed the ML

* **Duplicate share classes** (GOOG / GOOGL, RO.SW / ROP.SW; Lindt LISN /
  LISP with a 4x wrong market cap): the same company appeared twice. In a
  random train/test split one copy could be in training and the other in the
  test, which is **leakage** (the test looks better than it is), and a
  company could be its own peer. Fix: `is_primary_listing`, only the primary
  listing is used for training and as a peer.
* **ML.PA with market cap 0**: one bad value blocked the whole data update.
  The validation rule was relaxed: single bad values are warnings (the
  company is not usable for multiples), only systematic problems are errors.

### Peer models v1 (iteration 1, snapshot)

**What we tried.** Classic comps: median EV/EBITDA of the industry peers
(leave-one-out), plus a Ridge "adjustment" learned from how a company differs
from its peers (growth forecast, margin, size, debt, ...). Same for the
unlevered beta. Data: one snapshot (today's multiples), 1,849 companies.

**Result.** Small gain: EV/EBITDA MAE 5.75x vs 5.95x (peer median), 54.9%
of the companies closer than the peer median; beta 0.204 vs 0.210 (56.0%
closer). In Switzerland no gain (50.0% closer).

**Lesson.** The peer median alone is a strong baseline (much better than the
sector median), and the adjustment only explains a small part of the
differences: **choosing good peers matters more than the adjustment**. And
1,849 rows of one date is little data. This motivated the next iterations:
more data (the panel of all fiscal years), the business description as
information, and similarity peers.

### Growth model v2: the strictest test (company AND time)

**What we tried.** The growth model had been tested with a company split and a
time split separately. Each of them leaks one thing (the company split: the
market phase of the test years, through other companies; the time split: the
same companies before and after). We added a combined split: train on the
training companies' base years <= 2016, test on the **other** companies' base
years >= 2019 (6,595 training rows, 1,168 test rows).

**Result.** Gradient boosting 9.43 pp vs sector median 10.18 pp (company
split: 8.58 vs 10.61). The error rises by 0.85 pp: part of the company-split
advantage came from "knowing" the market phase. Train error 5.42 pp vs test
9.43 pp: boosting learns part of the training rows by heart, but still has
the lowest test error. Of the 4 feature variants, (d) "no interest rate" is
slightly better on this split (9.16 pp) but has a +5.6 pp bias for Swiss
companies.

**Decision.** Keep variant (b) (no region feature, regional interest rate):
the strict split does not clearly favour another variant. Details:
[ml_growth_model.md](ml_growth_model.md).

### Peer models, iteration 2: panel data

**What we tried.** One row per company and fiscal year instead of one date
(16,061 EV/EBITDA rows, 18,030 EV/Revenue rows); EV/Revenue as a second
target for loss-makers; gradient boosting with tuned settings; out-of-fold
growth forecasts as a feature.

**The evaluation lesson.** We first evaluated with a **company split**
(5 folds by company) and a **time split** (train <= 2018, test >= 2021)
separately, then realised that each leaks one dimension: the company split
lets the model learn the market mood of the test years from other companies,
the time split lets it recognise the same companies. Since then the main test
is the **company + time split**: train on the training companies' years
<= 2018, test on the other companies' years >= 2021, and **everything** that
is fitted (growth model with base years <= 2015, text model, scalers,
similarity weights and k, Ridge alpha, tree settings) uses only the training
part; hyperparameters are tuned with an inner cross-validation grouped by
company. Peer medians may use other companies' multiples of the same year
(market data an analyst has on the valuation date), never the company
itself or its other share class. We report the train error next to the test
error everywhere. The strict split keeps only about 36% of the rows for
training and 44% as test rows, and Europe / Switzerland are never in its
training.

**Result.** EV/EBITDA, main split: industry median 7.20x -> industry peers +
Ridge 6.86x (-4.7%; train 4.89x), gradient boosting 6.47x. The company split
would have shown 6.41x -> 5.99x: the same ranking, but too optimistic.

**Data finding: TTM vs fiscal year.** On today's multiples from
`companies.csv` (EV / TTM EBITDA), the panel model was worse than the plain
industry median (6.21x vs 5.95x). The TTM EBITDA often differs strongly from
the last fiscal year's (ratio 0.65-1.93 for 90% of the companies), and the
features are computed from fiscal years. With today's EV / last fiscal-year
EBITDA the model helps (7.44x -> 7.03x). **Decision:** the app uses the
fiscal-year multiple, the TTM multiple is shown for information.

**Data filter.** Dropping or keeping the 327 rows with a currency mismatch or
failed share-count check: the gain of the model is the same (-12.1% vs
-12.5% for EV/EBITDA). **Decision:** keep dropping them.

### Peer models, iteration 3: the business description

**What we tried.** Description -> 50 numbers with TF-IDF + SVD (word counts,
compressed), and alternatively with sentence embeddings (MiniLM, a small
neural network) + PCA. 12 numbers as Ridge features; the text model is
refitted on the training companies in every part of the strict split.

**Result (EV/EBITDA, main split).** As Ridge features: no gain (industry
peers + Ridge 6.86x with and without text). For finding peers: large gain
(similarity peer median 6.75x without text -> 6.48x with TF-IDF).
Embeddings: 6.50x / 6.37x vs TF-IDF 6.48x / 6.33x. EV/Revenue: 1.85x (no text) -> 1.76x (TF-IDF) vs 1.81x (embeddings).
Beta: peers by financials alone are worse than the industry median (0.227 vs
0.209); with the TF-IDF description 0.194, with embeddings 0.198.

**Decision.** TF-IDF + SVD (the rule was: embeddings only if > 3% better).
It is also small, fast and needs no neural network library in the app.

### Peer models, iteration 4: similarity peers

**What we tried.** Peers = the k companies with the smallest distance
w_text x (1 - cosine similarity) + (1 - w_text) x standardized financial
distance + sector penalty, tuned on the training rows (w_text, penalty, k in
{8, 10, 12, 15}).

**Result (main split).** EV/EBITDA: 7.20x (industry median) -> 6.48x
(similarity median) -> **6.33x** (similarity + Ridge), 57.2% closer than the
industry median. EV/Revenue: 2.18x -> 1.76x -> 1.76x. Beta (company split):
0.209 -> 0.196 -> 0.194. Chosen settings: EV/EBITDA text weight 0.5, k = 8;
EV/Revenue 0.25, k = 8; beta 0.75, k = 12; sector penalty 0 (the same in all
5 parts).

**Decision.** Similarity peers + Ridge as the default for all three; the
industry method stays selectable.

### Peer models, iteration 5: neural network

**What we tried.** sklearn `MLPRegressor` (1-2 hidden layers of 32-64
neurons, size and penalty tuned by inner cross-validation grouped by company,
early stopping) vs Ridge and gradient boosting on the same rows, features and
splits.

**Result (main split).** EV/EBITDA: MLP 6.51x (train 3.87x) vs Ridge 6.33x vs
boosting 6.22x vs similarity median 6.48x; Switzerland 7.38x (worst).
EV/Revenue: MLP 1.71x vs Ridge 1.76x vs boosting 1.65x. The inner
cross-validation always chose the smallest network with the strongest
penalty.

**Decision.** Not used. On noisy tabular data with a strong anchor (the peer
median), a flexible neural network overfits and gains nothing.

## What we learned

1. **Baselines first.** Every model was compared with simple rules (sector
   median, industry median, "growth continues"). Without them, an MAE of
   6.3x means nothing; with them we see that the industry median is already
   hard to beat.
2. **The peers matter more than the model.** Better peers (description +
   financials) gave -10% (EV/EBITDA) and -19% (EV/Revenue); the ML
   adjustment on top only -2% and 0%. Fancier models (gradient boosting,
   neural network) add a little more accuracy at the cost of
   explainability.
3. **How you test decides what you believe.** A random split leaks the
   company, a company split leaks the time, a time split leaks the company.
   Only the combined split (other companies AND later years, everything
   fitted on the training part) is honest, and it gives clearly worse
   numbers (6.33x instead of 5.49x for the same model). The ranking of the
   methods stayed the same, so our choices were not wrong, only too
   optimistic.
4. **Train error vs test error** shows overfitting: Ridge has almost the same
   error on training and test companies, gradient boosting and the neural
   network learn the training rows much better than new ones.
5. **Data definitions can matter more than models.** The TTM vs fiscal-year
   EBITDA mismatch turned a helpful model into a harmful one. Duplicate
   share classes created leakage. Always check that training and app use
   exactly the same definitions.
6. **Confounders hide in the data.** "Region = Switzerland" meant "recent
   years" in the growth data; the model learned the time, not the region.
7. **Simple can beat fancy.** TF-IDF beat neural sentence embeddings, and
   Ridge is within 0.1x of gradient boosting. For a student valuation app,
   explainability (the waterfall) was worth more than the last 1-2% of
   accuracy.
