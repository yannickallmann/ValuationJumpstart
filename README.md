# Automatic Business Valuation

HSG Computer Science group project. A Streamlit app that builds a valuation
**football field** for a company: the value of the business according to
several methods, shown as horizontal bars next to each other.

Planned bars (all as Enterprise Value):

| Bar | Method |
|---|---|
| 52-week range | Share price range of the last year, converted to EV |
| Industry multiple | Median EV/EBITDA of the industry (25%–75% quartile range) |
| Adjusted multiple (ML) | Industry median adjusted for growth, margin and size, weights learned by ML |
| DCF | Discounted cash flows, range from a WACC / terminal growth sensitivity table |
| LBO | Maximum price a private equity investor can pay for a 20–25% IRR |

## Status

- [x] Data pipeline: about 2,250 listed companies (S&P 500/400/600, STOXX Europe 600, SPI), see [docs/data_pipeline.md](docs/data_pipeline.md)
- [x] Long annual history (10-15+ years) of the US companies from SEC EDGAR for ML training
- [x] Historic multiples (EV/EBITDA, EV/Revenue per company and fiscal year, split-adjusted) for ML training: `multiples_history.csv`
- [x] ML models: revenue growth forecast ([docs/ml_growth_model.md](docs/ml_growth_model.md)) and peer-adjusted EV/EBITDA, EV/Revenue and beta with similarity peers (business description + financials) trained on the multiples panel ([docs/ml_peer_adjustment.md](docs/ml_peer_adjustment.md)); retrain with `python -m ml.train_all`. How the models evolved: [docs/ml_learning_log.md](docs/ml_learning_log.md)
- [ ] DCF module
- [ ] LBO module
- [ ] Streamlit app + football field chart
- [ ] Deployment on Streamlit Community Cloud

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (Mac/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

## Data

The database lives in `data/current/` (CSV files, committed to GitHub so the
app works without downloading anything). To refresh it from Yahoo Finance,
SEC EDGAR (long history of US companies) and FRED:

```bash
python -m data_pipeline.update                 # everything, takes 1.5-2 hours (+15 min for SEC without cache)
python -m data_pipeline.update --limit 30      # quick test with 30 companies
```

New data only replaces `data/current/` if it passes all quality checks;
the previous version is kept in `data/backups/`. Details:
[docs/data_pipeline.md](docs/data_pipeline.md).

In Python code, read the data like this:

```python
from data_pipeline.load_data import load_companies, load_financials, load_financials_history, load_multiples_history

companies = load_companies()             # one row per company
financials = load_financials()           # annual statements from Yahoo (last 4-5 years)
history = load_financials_history()      # long history for ML: SEC (US, 10-15+ years) + Yahoo (others)
multiples = load_multiples_history()     # EV/EBITDA and EV/Revenue per company and fiscal year
```

`financials_history.csv` has a column `source` ("SEC" or "Yahoo"). SEC data
only exists for US companies; see the limitations in
[docs/data_pipeline.md](docs/data_pipeline.md). For training use only the
rows of `multiples_history.csv` with `usable_for_multiples` (EV/EBITDA) or
`usable_for_ev_revenue` (EV/Revenue, also for loss-making companies).

## Project structure

```
config.py              all settings (paths, delays, thresholds)
data_pipeline/         download + process + validate the data
data/current/          the live database (CSV)
data/tickers/          fallback list of all tickers
docs/                  documentation
```
