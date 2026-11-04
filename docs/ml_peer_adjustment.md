# ML model: peer median + ML adjustment (EV/EBITDA multiple and beta)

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

## 1. How the peers are chosen (`peer_groups.py`)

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

## 2. Features (`relative_features.py`)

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

## 3. Targets and models (`train_peer_models.py`)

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

## 4. Results (final database, Nov 2026, 5-fold cross-validation)

### EV/EBITDA multiple (1,849 companies)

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

### Unlevered beta (1,910 companies)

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

### What the Ridge model learned (in plain words)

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

## 5. Example waterfalls (final models)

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

## 6. Honest assessment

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

## 7. Limitations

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
