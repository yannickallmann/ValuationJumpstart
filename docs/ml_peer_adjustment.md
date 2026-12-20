# ML model: peer median + ML adjustment (EV/EBITDA, EV/Revenue and beta)

A comparable companies ("comps") valuation applies the median multiple of similar listed
companies, the peers, to the company we value; the DCF beta is the peers' median unlevered beta,
relevered with the company's own debt. Our model keeps the peer median as the anchor and learns
two things on top of it:

1. **Which companies are good peers**: by default those with the most similar business
   description and financial profile ("similarity peers"), not just the same Yahoo industry.
2. **How far the company should sit above or below its peers**: a Ridge regression, trained on
   about 18,000 company-years, relates the multiple to growth, margin, size, debt and so on,
   each measured relative to the peers.

        adjusted multiple = peer median x ML adjustment     (EV/EBITDA, EV/Revenue)
        adjusted beta     = peer median + ML adjustment     (unlevered beta)

We use Ridge because its prediction is a sum of one part per feature, so the app can show the
adjustment as a waterfall (peer median -> growth -> profitability -> ... -> adjusted multiple)
whose steps add up exactly.

## Files

| File | Role |
|---|---|
| `ml/peer_groups.py` | Industry peer rule, multiple definitions and data filters, today's fiscal-year multiples, peer list |
| `ml/text_features.py` | Business description -> 50 numbers (TF-IDF + SVD) |
| `ml/similarity_peers.py` | Distance between companies and the k nearest peers |
| `ml/relative_features.py` | The feature row "company minus peer median", from the database or from a typed-in dict |
| `ml/panel.py` | The training data: one row per company and fiscal year, leave-one-out peer medians per year |
| `ml/train_peer_models.py` | Evaluation (three splits) and the final models; writes `models/peer_models_report.json` |
| `ml/predict_peer.py` | `adjusted_multiple(...)` and `adjusted_beta(...)` for the app |
| `ml/experiments.py` | Extra comparisons behind our choices; writes `models/ml_experiments_report.json` |
| `models/*_model.joblib`, `models/description_vectors.npz` | Ridge models (both peer methods), text model, description vectors |

## The two peer methods

Industry peers (`peer_method="industry"`): the same Yahoo industry if it has at least 8 usable
peers, else the same sector, else all companies. This is the classic analyst rule.

Similarity peers (`peer_method="similarity"`, the default for all three targets): the k
companies with the smallest distance

    distance = w_text x (1 - cosine similarity of the description vectors)
             + (1 - w_text) x financial distance
             + sector_penalty x (1 if the sector differs, else 0)

* Description vector: TF-IDF counts the words and word pairs of each Yahoo business
  description and weights rare words higher ("semiconductor" says more than "company"); a
  truncated SVD compresses the 30,000 word columns into 50 numbers.
* Financial distance: size (log revenue in USD), EBITDA margin, revenue growth and net debt /
  EBITDA, each standardized and clipped to +/- 3 standard deviations, scaled so that two random
  companies are about 1 apart, like the text distance.
* Weights and k are tuned on a grid by how close the leave-one-out peer median gets to the actual
  multiple:

| Target | Text weight | Sector penalty | k |
|---|---:|---:|---:|
| EV/EBITDA | 0.5 | 0 | 12 |
| EV/Revenue | 0.25 | 0 | 10 |
| Unlevered beta | 0.75 | 0 | 12 |

Once the description is known, the sector label adds nothing (penalty 0). For beta the
description weighs most: what a company sells drives its market risk more than its size or margin.
In both methods a company and its other share classes are never its own peers; only primary
listings are used, and financial companies are left out.

## The data: a panel of company-years

One row per company and fiscal year (`multiples_history.csv`; database of 20 Dec 2026 with 3,255
companies). US companies have SEC history back to 2007, European and Swiss companies only the
recent Yahoo years. Rows with a currency mismatch or a failed share-count check are dropped.

| Target | Rows | Companies | US / Europe / Switzerland | Years |
|---|---:|---:|---|---|
| log EV/EBITDA (EBITDA > 0) | 18,184 | 2,293 | 13,978 / 3,757 / 449 | 2007-2026 |
| log EV/Revenue (also loss-makers) | 20,254 | 2,391 | 15,842 / 3,931 / 481 | 2007-2026 |
| Unlevered beta (one value per company) | 2,624 | 2,624 | 1,350 / 1,116 / 158 | today |

* Peer median of a row: median multiple of the peers in the same fiscal year, without the
  company itself (leave-one-out), so its own multiple is never part of its "prediction".
* Target: log(multiple) - log(peer median), clipped to +/- 1.5 for training; for beta the
  plain difference, clipped to +/- 1.0. The evaluation uses the unclipped values.
* Basis: EV / EBITDA (revenue) of the fiscal year; for today the app uses today's EV / last
  fiscal-year EBITDA, the same basis as in training.

### Features

Every feature is "company minus peer median" of the same year and uses only data up to that
year. There is no share price among the features, so the model cannot read the answer from the
market value. Metrics are clipped to plausible ranges (`METRIC_LIMITS`); missing values are filled
with the training median plus a 0/1 "was missing" column.

| Feature | Meaning | Multiples | Beta |
|---|---|:-:|:-:|
| `predicted_growth` | Revenue growth forecast of our growth model (next 3 years, per year) | x | x |
| `revenue_growth_1y`, `revenue_cagr_3y` (`_2y` for multiples only) | Past revenue growth | x | x |
| `ebitda_margin`, `roa` | EBITDA / revenue, net income / total assets | x | x |
| `margin_change` | Change of the EBITDA margin vs the year before | x | |
| `log_revenue_usd` | Size (+1 = 10 times the peers' revenue) | x | x |
| `net_debt_to_ebitda` | (debt - cash) / EBITDA | x | x |
| `capex_pct_revenue` (`da_pct_revenue` for multiples only) | Capex (D&A) in % of revenue | x | x |
| `margin_volatility` | Swings of the EBITDA margin | x | x |
| `growth_volatility` | Swings of revenue growth | | x |
| `text_1` ... `text_12` | First 12 numbers of the description vector | x | x |
| `sector`, `region` | Categories (one 0/1 column each) | x | x |

## How we test

With many rows per company, information can leak into a test in two ways. The company leaks
if the model has seen the same company in other years: having learned that Nestlé 2015 traded 20%
above its peers, it finds Nestlé 2023 easy, while a private company has no such history. Time
leaks if the model has seen other companies in the test years: in 2021 almost all software
companies traded at very high multiples, which a model built in 2018 could not know.

| Split | Training rows | Test rows | What leaks |
|---|---|---|---|
| Company split (5 folds by company) | other companies, all years | held-out companies, all years | time |
| Time split | all companies, years <= 2018 | all companies, years >= 2021 | the company |
| **Company + time split (main)** | other companies, years <= 2018 | held-out companies, years >= 2021 | nothing |

All headline numbers and all choices (model, peer method, similarity settings, text
representation, hyperparameters) use the company + time split. 2019 and 2020 are a gap, because a
3-year growth target of 2018 ends in 2021. In each of the five parts, everything that is fitted
(text model, growth model, standardization, similarity settings, the Ridge penalty via an inner
3-fold cross-validation grouped by company) sees the training rows only. Each part trains on about
5,600 EV/EBITDA rows, all US; all European and Swiss rows are test rows, so their results show how
rules learned on US history transfer. The final app models are trained on all rows. Beta has one
value per company and no time dimension, so it is tested with the company split.

## Results (main test)

MAE = mean absolute error in turns of EBITDA or revenue ("x"); median AE = typical error;
"closer" = share of rows where the method beats the classic industry median; train MAE = error on
the rows the model learned from.

**EV/EBITDA**, company + time split, 9,420 test rows:

| Method | MAE | Median AE | Closer than industry median | Train MAE |
|---|---:|---:|---:|---:|
| Industry peer median | 6.81x | 4.11x | - | - |
| Industry peers + Ridge | 6.68x | 4.08x | 51.8% | 4.88x |
| Similarity peer median | 6.02x | 3.42x | 57.0% | - |
| **Similarity peers + Ridge (app)** | 5.90x | 3.36x | 57.7% | 4.58x |
| Similarity peers + gradient boosting | 5.84x | 3.33x | 58.2% | 3.92x |

**EV/Revenue**, company + time split, 10,406 test rows:

| Method | MAE | Median AE | Closer than industry median | Train MAE |
|---|---:|---:|---:|---:|
| Industry peer median | 2.12x | 1.10x | - | - |
| Industry peers + Ridge | 2.06x | 0.89x | 59.1% | 1.44x |
| Similarity peer median | 1.71x | 0.80x | 59.6% | - |
| **Similarity peers + Ridge (app)** | 1.70x | 0.75x | 60.9% | 1.19x |
| Similarity peers + gradient boosting | 1.67x | 0.73x | 61.7% | 0.89x |

**Unlevered beta**, company split, 2,624 companies:

| Method | MAE | Median AE | Closer than industry median | Train MAE |
|---|---:|---:|---:|---:|
| Industry peer median | 0.227 | 0.167 | - | - |
| Industry peers + Ridge | 0.216 | 0.161 | 55.2% | 0.212 |
| Similarity peer median | 0.211 | 0.157 | 54.9% | - |
| **Similarity peers + Ridge (app)** | 0.207 | 0.154 | 55.9% | 0.203 |
| Similarity peers + gradient boosting | 0.207 | 0.155 | 54.1% | 0.170 |

Most of the gain comes from the peers. For EV/EBITDA the similarity peers lower the error of the
industry median by 12% and Ridge adds about 2%; for EV/Revenue the peers give -19% and Ridge only
lowers the typical error. This holds per region (EV/EBITDA, app model vs industry median: US 6.79x
vs 7.70x, Europe 4.61x vs 5.58x, Switzerland 6.23x vs 6.71x), but in Switzerland Ridge makes
EV/Revenue slightly worse than the similarity median (2.20x vs 2.12x). Single betas are noisy, so
all beta methods are close together.

The gap between train and test error in the main split is mostly not overfitting: the training
years had lower and calmer multiples than 2021 to 2026, and an error in "turns" grows with the
multiple. In the company split Ridge has almost the same train and test error (5.35x vs 5.40x).
Gradient boosting is slightly better (by 0.06x and 0.03x) but fits the training rows much more
closely and has no waterfall, so we give up less than 0.1x of accuracy for explainability. The
secondary splits rank the methods the same way (EV/EBITDA, similarity + Ridge: company split
5.40x, time split 5.89x, main 5.90x).

## What the Ridge model learned

For EV/EBITDA (similarity peers, final model), forecast growth is by far the strongest driver:
+5 percentage points of forecast revenue growth vs the peers raise the multiple by about 11%.
Past growth adds almost nothing once the forecast is known. More debt goes with a higher multiple
(+5% per 1x net debt / EBITDA): EV includes the debt, and stable businesses can carry more of it.
A margin jump this year lowers the multiple (-3.5% per +5 pp), as the market does not expect the
new level to last; high D&A lowers it too (-4.6% per +5 pp). Size matters little with similarity
peers (-3% for 10 times the peers' revenue; -7% with industry peers, which differ more in size).
For EV/Revenue the EBITDA margin counts most (+12.5% per +5 pp). For beta all effects are small (at
most about 0.02 per step). All effects are listed in `coefficients_in_words` of the report.

## How the app uses it

* The Multiples tab (`ui/tab_multiples.py`) shows the peers (table and map), switches for
  the peer method and for EV/EBITDA vs EV/Revenue, the waterfall and the range. The user can
  change the peers or the description; the model then starts from the median of those peers.
* The football field (`valuation/market_bars.py`) shows adjusted multiple x last fiscal-year
  EBITDA, or EV/Revenue if EBITDA is not positive or unusually low.
* The DCF (`valuation/dcf.py`) relevers the adjusted unlevered beta with the company's own
  debt / equity for the CAPM.
* The range applies the 25% and 75% quantiles of the model's errors in the main test, so
  about half of the test companies lie inside it.

For a private company the app passes the typed-in figures (revenue history, EBITDA, capex,
net debt, ...) instead of a ticker. An optional English description is turned into a vector with
the saved text model, like those of the listed companies; without one, the peers are found by
financials only (with a warning). In the DCF a private company gets a total beta.

Example: Nestlé (NESN.SW), EV/EBITDA, data of 20 Dec 2026. The 12 similarity peers (Danone,
Starbucks, PepsiCo, Tyson Foods, Coca-Cola, Ahold Delhaize, ...) have a median of 12.7x. The model
adds +0.4x for the typical gap of Swiss consumer staples, -0.4x for lower growth, -0.3x for
profitability, +0.4x for more debt and small steps for the rest: adjusted 12.5x, range 9.3x to
17.3x. Nestlé actually trades at 15.4x. Brand strength and its status as a defensive stock are not in the data.

## Limitations

* Errors stay large. A typical error of about 3.4x on multiples of 12x to 14x means the comps
  value is a range, not a point. Brand, moat, management, takeover speculation and market mood
  are not in the data.
* Today's description is used for all years, only today's listed companies are in the data
  (survivorship), and Europe and Switzerland have only recent years, so the rules come mostly
  from US history.
* Shared denominator. The target and some features (margin change, debt / EBITDA) use the same
  EBITDA, so part of the "margin jump" effect is mechanical. It still fits the app, which uses the
  same definition.
* In the app the growth feature comes from the final growth model, which has seen the
  company's past, and with a region filter the adjustment is an approximation (the model was
  trained with peers from all regions).
* Odd-looking peers. Words and four figures sometimes find a different business model
  (Starbucks for Nestlé). The app shows the peer list so the user can judge and change it.
* Clipping and filling in missing values keeps rows but hides how unusual a company is, so the
  model can under-react to extreme cases.
* Data quality. EBITDA, debt, sectors and descriptions come from Yahoo Finance (US history from
  SEC); an error in EBITDA directly distorts the multiple.

## How we got here

The first version learned from one snapshot of today's multiples with industry peers and a plain
company split. The comparisons below (EV/EBITDA MAE, main test) come from
`models/ml_experiments_report.json` and one-off scripts and ran on earlier versions of the
database, so they differ a little from the tables above. Our rule: a more complex variant must
lower the error by more than 3%.

| What we tried | Result | Decision |
|---|---|---|
| Snapshot (one date, about 1,850 companies) -> panel of company-years | More data and EV/Revenue as a second target; the panel model fits fiscal-year multiples, not TTM multiples | Panel; app uses today's EV / last fiscal-year EBITDA |
| Company split and time split -> company + time split | Each single split leaks one dimension | Company + time split is the main test |
| Description as 12 Ridge features | Industry + Ridge 6.63x without text, 6.65x with text | Kept, but adds almost nothing |
| Similarity peers (description + financials) | EV/EBITDA similarity median 6.42x without text, 6.11x with text; similarity + Ridge 5.99x vs industry median 6.89x | Default for all three targets |
| Learned distance (tuned weight per figure; boosting on company pairs) | About 1% better, or worse than the fixed formula | Not used |
| Sentence embeddings (MiniLM) instead of TF-IDF + SVD | Slightly worse for all three targets (EV/EBITDA 6.04x vs 5.99x) | TF-IDF + SVD |
| Neural network (MLP) instead of Ridge | EV/EBITDA 6.18x vs Ridge 5.98x, worse than the similarity median alone; weak in Switzerland | Not used |
| Keep the rows with flagged market caps | -12.4% vs -13.1% gain over the industry median | Keep dropping them |

The main lesson is that **choosing the peers matters more than adjusting the median**. Better
peers cut the error by 12% to 19%, the ML adjustment by 0% to 2%. The second lesson is about
testing: how we split the data, and whether we compare on a TTM or a fiscal-year basis, changed
the conclusions more than the choice of model did. On noisy tabular data with a strong anchor, a
heavily penalized linear model was hard to beat, and a neural network only overfitted. The full
story is in [process_and_learnings.md](process_and_learnings.md).
