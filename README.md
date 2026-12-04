# Valuation Jumpstart

A Streamlit app that produces a first valuation draft for a company in a few
seconds. It collects the figures, lets our machine-learning models suggest the
revenue growth, the peer multiple and the beta, and brings several methods
together on one **football field**: the value of the business according to
each method, shown as horizontal bars side by side. The user then checks every
assumption and changes it where they know better.

HSG Computer Science group project, autumn 2026.

## What the app covers

About 3,200 listed companies from the US (S&P 500, 400 and 600 plus large
companies outside these indices), Europe (STOXX Europe 600 plus mid and small
caps) and Switzerland (SPI). Private companies can be valued as well: the user
types in the figures they have, and the app fills the gaps with figures of
listed companies in the same industry. A screener finds companies by their
reported figures.

The football field shows these bars, all as enterprise value:

| Bar | Method |
|---|---|
| 52-week trading range | Lowest and highest share price of the last year, converted to enterprise value |
| Analyst price targets | Lowest to highest 12-month price target of the analysts, converted the same way |
| Industry multiple | EV/EBITDA (or EV/Revenue) of the industry peers, 25% to 75% quartile |
| Adjusted multiple (ML) | The peer median, adjusted for how the company differs from its peers in growth, margin, size and debt |
| DCF | Discounted cash flows with the ML growth forecast; range from a WACC and terminal growth sensitivity |
| DCF with ML growth uncertainty | The same DCF with the low and high end of the growth forecast |
| LBO | The highest price a private-equity fund can pay for a 20% to 25% yearly return |

Financial companies (banks, insurers, lenders, investment holdings) are not
valued with these methods, because enterprise value does not mean much for
them; the app says so instead.

## Setup

You need Python 3.13. `requirements.txt` pins the package versions we tested
with, including scikit-learn 1.9.1, which the saved models in `models/` need.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (Mac/Linux: source .venv/bin/activate)
pip install -r requirements.txt
streamlit run app.py
```

The app opens in the browser. The first valuation takes about a minute,
because the database and the models are loaded once.

## Data and models

The database is a set of CSV files in `data/current/`, committed to the
repository, so the app works without downloading anything. It can be refreshed
from Yahoo Finance, SEC EDGAR, FRED and the IMF, either from the sidebar of the
app or on the command line:

```bash
python -m data_pipeline.update                 # partial update, reuses recent downloads: about 1 hour
python -m data_pipeline.update --force-refresh # full update: 4 to 6 hours
python -m ml.train_all                         # retrain all models: about 20 minutes
```

New data only replaces `data/current/` if it passes the quality checks; the
previous version is kept in `data/backups/`.

## Project structure

```
app.py                 the Streamlit app: start page, sidebar, the flow of screens
ui/                    one file per tab and screen, plus assumptions, styling, data loading
valuation/             the valuation methods behind the bars of the football field
ml/                    the ML models: growth forecast, peer multiples and beta
models/                the trained models and their test reports
data_pipeline/         download, process and check the data
data/current/          the live database (CSV)
config.py              settings (paths, thresholds)
docs/                  documentation
```

## Documentation

- [docs/streamlit_app.md](docs/streamlit_app.md): the app, its screens and design decisions
- [docs/valuation.md](docs/valuation.md): the valuation methods, formulas and default assumptions
- [docs/ml_growth_model.md](docs/ml_growth_model.md): the revenue growth forecast
- [docs/ml_peer_adjustment.md](docs/ml_peer_adjustment.md): peer selection and the ML-adjusted multiples and beta
- [docs/data_pipeline.md](docs/data_pipeline.md): data sources, processing rules and the files in `data/current/`
- [docs/process_and_learnings.md](docs/process_and_learnings.md): how we built the project and what we learned
- [docs/use_of_ai.md](docs/use_of_ai.md): how we used AI

The results are a first draft for learning purposes, not investment advice.
