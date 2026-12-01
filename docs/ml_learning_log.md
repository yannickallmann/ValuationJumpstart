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
| P6 | Learning the peer distance | (a) one tuned weight each for text, size, margin, growth, debt, sector and k; (b) gradient boosting on 340,000 company pairs predicts how different two multiples are ("metric learning"), with and without the company's own levels | EV/EBITDA similarity median: today 6.48x -> (a) 6.42x, (b) 6.61x / 6.56x | Not used: (a) only 1% better (rule: > 3%), (b) worse |
| P7 | Better text for the peers | Automatic search over the text settings (SVD 25/50/100/200 numbers or none, word filter max_df 0.1-0.9, word stems, letter pieces), an industry profile from a classifier, and a text-implied multiple as an extra Ridge feature | similarity median (same test setup): today's setting 6.51x -> automatic search 6.47x, industry profile 6.61x, everything combined 6.38x; similarity + Ridge 6.33x -> 6.32x with the text-implied multiple | Not used: each about 1%, combined 1.6%, below the 3% rule |
| S1 | Simplification: growth model | Code made shorter and linear (1,441 -> 1,053 lines): feature-variant comparison, squared-error boosting and company + time split removed from the code, tuning done with scikit-learn's `GridSearchCV` | identical: 8.58 pp company split, 9.39 pp time split, same forecasts | Old code in git commit `3d69140`; results stay in the docs |
| S2 | Simplification: peer models and data pipeline | Code restructured for readers with little programming experience: a "how to read this file" map in every file, duplicated functions merged, legacy fallbacks removed, plain Python instead of compact idioms. Nothing removed from the models or the evaluation | identical: every number of `peer_models_report.json`, 128 example results of `predict_peer`, all 9 pipeline tables | `ml/experiments.py` and the download code were adapted but not re-run |
| D5 | More companies: European mid and small caps + large US companies outside the S&P | Yahoo screener added: 2,245 -> 3,233 companies (Europe 540 -> 1,381, US 1,501 -> 1,648); risk-free rate by reporting currency; download fix for silently missing prices; all models retrained | growth company split 8.58 -> 7.80 pp, strictest 9.43 -> 9.54 pp (sector median 10.18 -> 10.49); EV/EBITDA similarity + Ridge 6.33x -> 5.99x (per region about the same: US 6.82x -> 6.96x, Europe 4.47x -> 4.61x, CH 6.73x -> 6.43x); EV/Revenue 1.76x -> 1.77x; beta 0.194 -> 0.205 | Same methods, same ranking; experiments of `ml/experiments.py` repeated, all decisions hold; Swiss growth forecast not better than the sector median |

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

### Peer models, iteration 6: learning the distance (22 Nov 2026)

**Question.** The distance behind the similarity peers is a fixed formula:
50% text, 50% the four figures (each counts the same), plus a sector penalty.
Can the model learn a better distance itself?

**What we tried** (EV/EBITDA, main split, 7,003 test rows, a one-off script
that is not part of the project; the text model and the standardization are
refitted without the test companies in every fold, as in the project):
* (a) **Learned weights**: one weight each for text, size, EBITDA margin,
  growth, net debt / EBITDA, other sector and the number of peers k, tuned on
  the training rows by trying one weight after the other (coordinate search).
* (b) **Learned distance ("metric learning")**: for 340,000 pairs of training
  companies (each with its 40 closest companies and 20 random ones), gradient
  boosting predicts |log multiple A - log multiple B| from how different the
  two are (text distance, the gap on each figure, other sector) and, in a
  first version, from the company's own levels. The peers are the companies
  with the smallest predicted gap.

**Result.** The setup reproduced today's number exactly (6.48x).

| Method | MAE | Median error | MAE in logs |
|---|---|---|---|
| Today's distance | 6.48x | 3.73x | 0.411 |
| (a) Learned weights | 6.42x | 3.68x | 0.407 |
| (b) Learned distance, with own levels | 6.61x | 3.89x | 0.420 |
| (b) Learned distance, without own levels | 6.56x | 3.75x | 0.417 |

The learned weights were similar in all 5 folds: debt counts 2 to 4 times
as much as size and margin, the text stays at 40-50%, and the same sector
adds almost nothing. The first learned distance relied mostly on the
company's OWN debt and margin: they say how spread out the multiples of such
a company are, but not which candidate is the better peer.

**Decision.** Not used. (a) is only 1% better (our rule: > 3%), (b) is worse.
The gap between two multiples is so noisy (median error 3.7x) that the pairs
teach little beyond "similar debt and a similar description", which the
simple formula already uses. The tuned 50/50 and k = 8 were chosen in every
fold.

### Peer models, iteration 7: better text (22 Nov 2026)

**Question.** Can the description part be improved without new data, and
can the settings be found automatically instead of by hand?

**What we tried** (EV/EBITDA, main split, one-off scripts that are not part
of the project; the text models are fitted only on the training companies):
* **Automatic search over the text settings.** For every fold, every
  variant gets its own text weight and k tuned on the training rows, and the
  variant with the smallest TRAINING error is chosen automatically. Variants:
  SVD to 25, 50, 100 or 200 numbers or no SVD at all; the word filter max_df
  (words in more than this share of descriptions are dropped) at 0.1, 0.25,
  0.5 or 0.9; words cut to their stem by simple suffix rules; TF-IDF of
  pieces of 3-5 letters instead of words (finds shared stems by itself).
* **Industry profile (idea 5).** A logistic regression predicts the Yahoo
  industry from the words; the description vector is the predicted
  probability of every industry (out-of-fold for the training companies).
* **Text-implied multiple (idea 4).** A Ridge regression on the words learns
  which words go with a high or low EV/EBITDA (relative to the same year,
  only training companies and years <= 2018). Its prediction minus the peer
  median became one more feature of the ML adjustment.

**Result.**

| Variant | Similarity peer median |
|---|---|
| Today's setting (50 numbers, max_df 0.5) in the same setup | 6.51x |
| Automatic search (chose 100 numbers, max_df 0.5 in 3 of 5 folds) | 6.47x |
| Best single variant on the TEST rows (100 numbers, max_df 0.1) | 6.41x |
| Word stems / letter pieces | 6.47x / 6.46x (no SVD) |
| Industry profile / words + profile | 6.61x / 6.47x |

The training errors of all word variants differ by less than 2%, so the
search cannot tell them apart reliably; the "best" variant on the test rows
would be picked by looking at the test data (overfitting the test). The
text-implied multiple correlates 0.38-0.48 with a company's real multiple,
but similarity peers + Ridge only went from 6.33x to 6.32x (industry peers +
Ridge 6.86x -> 6.80x): the similarity peers already share the description,
so the words add little that the peer median does not know.

**All together.** One automatic search over everything at once (text
variant, SVD size, word filter, text weight, one weight per figure, sector
penalty, k), changing one setting at a time on the training rows until
nothing improves: 6.48x -> 6.38x (-1.6%, median error 3.73x -> 3.72x).
The search chose almost the same in every fold: 100 numbers, text weight
0.5, k = 8, and debt weighted 2 to 8 times as much as size, margin and
growth. The small gains partly add up, but the total stays below 3%.

**Decision.** Not used: each change is within about 1%, all together 1.6%,
below the 3% rule.
Together with iteration 3 (MiniLM) and iteration 6 (learned distance): the
text representation is not the bottleneck; the remaining error is the
spread of multiples among similar companies.

### Data version of 23 Nov 2026: more companies, everything retrained

**Why.** Europe only had the STOXX 600 (large companies) while the US had
large, mid and small caps, so the data was skewed. And the S&P indices leave
out large US companies such as recent IPOs (SpaceX) and companies without
profits (Cloudflare). Both were added with Yahoo's stock screener (see
[data_pipeline.md](data_pipeline.md)): 3,233 companies instead of 2,245.
At the same time the risk-free rate (a growth feature and the DCF input)
became the yield of the company's reporting currency, with Swedish, Danish,
Norwegian and Polish yields added.

**A data bug found by looking at the results.** The first retraining had
fewer US EV/EBITDA rows than before (9,966 instead of 14,171) although no
US company was removed. Cause: Yahoo's parallel price download silently
skipped about 15% of the tickers (TSLA, UPS, ...), so 441 US companies had
no price history, no historic multiples and no beta. Fixed in the download
(retry one by one) and in the validation (the update now stops if fewer
than 90% of a region's companies have prices). Lesson: compare the row
counts before and after every data change, not only the errors.

**Results** (same code and tests as before):

| Model | Test | Old database | New database |
|---|---|---:|---:|
| Growth (boosting) | company split | 8.58 pp (sector median 10.61) | 7.80 pp (sector median 9.94) |
| Growth (boosting) | strictest (company + time) | 9.43 pp (sector median 10.18) | 9.54 pp (sector median 10.49) |
| EV/EBITDA, similarity + Ridge | company + time | 6.33x (US 6.82x / Europe 4.47x / CH 6.73x) | 5.99x (US 6.96x / Europe 4.61x / CH 6.43x) |
| EV/Revenue, similarity + Ridge | company + time | 1.76x | 1.77x |
| Unlevered beta, similarity + Ridge | company split | 0.194 | 0.205 |

**How to read it.** The test mix changed: European rows are only test rows
in the strict split, and there are now 3,795 of them instead of 1,436.
Their multiples are lower, so their errors in "turns" are smaller, which
lowers the overall EV/EBITDA error. Per region the errors stayed about the
same, and the ranking of all methods is unchanged, so no decision changes.
Growth: Europe looks worse (6.39 -> 9.70 pp) because the new mid and small
caps grow less steadily (the sector median got worse too, 8.14 -> 10.76);
the model still beats it without an offset. Switzerland is the weak spot:
with all 163 Swiss companies tested once (5-fold cross-validation) the model
is about as good as the sector median (12.2 vs 12.0 pp) and both forecast
about 5 pp too much.

**The comparison experiments, repeated** (`ml/experiments.py`, run of 24 Nov
2026, 1 h 54 min, main split, EV/EBITDA similarity + Ridge unless noted).
Every earlier decision holds on the new database:

| Experiment | Old database | New database | Decision |
|---|---|---|---|
| Data filter: flagged rows dropped vs kept | -12.1% vs -12.5% against the industry median | -13.1% vs -12.4% | keep dropping them |
| Text: none / TF-IDF / sentence embeddings | 6.62x / **6.33x** / 6.37x | 6.29x / **5.99x** / 6.04x | TF-IDF |
| Text for beta (company split) | 0.225 / **0.194** / 0.198 | 0.235 / **0.207** / 0.209 | TF-IDF |
| Neural network vs Ridge vs boosting vs similarity median | 6.51x / 6.33x / 6.22x / 6.48x | 6.18x / 5.98x / 5.94x / 6.11x | no neural network |
| Neural network in Switzerland (similarity / industry peers) | 7.38x / 8.86x | 6.77x / 7.22x | worst there on both |

Only one detail changed: for EV/Revenue the neural network is no longer a
bit better than Ridge (1.77x vs 1.76x; old 1.71x vs 1.76x). The one-off
tests of P6 and P7 (learned peer distance, better text settings) were
separate scripts and were not repeated; they gave less than the 3% our rule
asks for, and nothing in the new data suggests a bigger gain.

### 27 Nov 2026: retrained after data fixes (no change of method)

The data review found three data problems, fixed in the pipeline before
retraining (`python -m ml.train_all`, about 20 minutes):
* SEC revenue no longer takes the largest tag (it counted excise taxes and
  mixed gross and net revenue, e.g. BF-B +29%, TAP +17%); see
  `revenue_by_year()` in docs/data_pipeline.md.
* Lenders, brokers, insurers under other labels and investment holdings are
  now flagged as financial companies and left out of training; insurance
  brokers are no longer left out (430 flagged primary listings, was 323).
* Growth over a missing fiscal year is no longer counted as one-year growth.

Result: growth model on 17,053 rows of 2,688 companies (was 17,727 of
2,762). Time split test MAE 9.63 pp vs 10.69 pp for the sector median;
the 10%-90% range holds 79.0% of the test rows. Peer model: 18,171
EV/EBITDA company-years (was 18,678). The method and the chosen models stay
the same. The experiment numbers in this log, in docs/ml_growth_model.md
(strictest test 9.54 vs 10.49) and in docs/ml_peer_adjustment.md are from
the run on the data of 23 Nov; `python -m ml.experiments` (1 to 2 hours)
would refresh them.

### 30 Nov 2026: no more hidden fallback numbers

We searched the code for places where a missing value silently became a
typed-in number, and replaced them with the real value, a visible note or an
error:

* Debt and cash: Yahoo's summary said 0 debt for 18 companies whose balance
  sheet shows debt (e.g. Schindler 678m CHF, Saga 647m GBP, Rockwool 276m
  DKK). The balance sheet now wins. Companies with 0 debt: 57 -> 31. If
  neither source has a value we still assume 0, but mark it
  (`debt_or_cash_missing`, today only Antero Resources) and the Football
  Field tab says so. A missing value in the database now stops the
  valuation with an error instead of becoming 0.
* The strictest growth test (company AND time) is computed again at every
  training and saved in `models/growth_model_report.json`; the Growth tab
  reads it from there instead of two typed numbers.
* Company counts in the app texts are counted from the data.
* A missing exchange rate stays missing instead of becoming 1.0 (USD).

Retrained on the data of 30 Nov (3,243 companies): growth model on 17,057
rows of 2,689 companies; company split 8.35 pp vs 10.62 pp for the sector
median; time split 9.63 vs 10.68; strictest test 9.95 vs 11.27 (1,381 test
rows of 537 companies; the older 9.54 vs 10.49 came from `ml/experiments.py`
with its own variant settings); the 10%-90% range holds 81% of the test rows.
Peer model: 18,184 EV/EBITDA company-years.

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
   accuracy. Learning the peer distance itself (iteration 6) did
   not beat the simple 50/50 formula either, and neither did tuning the
   text model, word stems or an industry profile (iteration 7).
