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

- [x] Data pipeline: about 3,200 listed companies (S&P 500/400/600 plus large US companies outside the S&P from Yahoo's screener, STOXX Europe 600 plus European mid and small caps from the screener, SPI), see [docs/data_pipeline.md](docs/data_pipeline.md)
- [x] Long annual history (10-15+ years) of the US companies from SEC EDGAR for ML training
- [x] Historic multiples (EV/EBITDA, EV/Revenue per company and fiscal year, split-adjusted) for ML training: `multiples_history.csv`
- [x] ML models: revenue growth forecast ([docs/ml_growth_model.md](docs/ml_growth_model.md)) and peer-adjusted EV/EBITDA, EV/Revenue and beta with similarity peers (business description + financials) trained on the multiples panel ([docs/ml_peer_adjustment.md](docs/ml_peer_adjustment.md)); retrain with `python -m ml.train_all`. How the models evolved: [docs/ml_learning_log.md](docs/ml_learning_log.md)
- [x] Valuation modules: 52-week range, industry EV/EBITDA, ML-adjusted EV/EBITDA, DCF (with ML growth and a WACC x growth sensitivity), DCF with ML growth uncertainty, LBO (price for a 20-25% IRR); listed and private companies, see [docs/valuation.md](docs/valuation.md). Try it: `python -m valuation.football_field AAPL NESN.SW`
- [x] Streamlit app: football field chart, Overview, Growth, Multiples, DCF and LBO tabs, editable assumptions, see [docs/streamlit_app.md](docs/streamlit_app.md)
- [x] Private companies in the app: a form for the numbers, the rest is filled in from the industry medians
- [x] Screener: find companies by reported figures, with a switch and "at least" / "at most" limits for each criterion
- [ ] Deployment on Streamlit Community Cloud

## How we used AI

All code in this repository was generated with Claude Code (Anthropic). Our
group did not write the code by hand. What we did:

- we decided what the app should do and which methods and assumptions it uses
  (the valuation methods, the ML targets, the tests),
- we read all of the code and the documentation, checked that the results are
  correct and that everything works, and made sure we understand it,
- we had the code checked and simplified until we could follow it; results
  before and after each change were compared (see
  [docs/ml_learning_log.md](docs/ml_learning_log.md)).

We do not think it makes sense to type this code ourselves: with Claude we
could build much more in the same time than we could have alone (a data
pipeline for about 3,200 companies, two groups of ML models, five valuation methods
and the app). Using AI efficiently and checking its work is the way we expect
to work in the future, so this is the skill we practised in this project.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (Mac/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

Start the app (opens in the browser; the first company takes about a minute, because the database and the ML models are loaded once):

```bash
streamlit run app.py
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

The company logos are saved in `data/logos/` (one PNG per ticker, also
committed), so the app shows them without internet. The update downloads the
logos of new companies; to download only the logos:

```
python -m data_pipeline.logos            # only companies without a logo file
python -m data_pipeline.logos --again    # all logos again
```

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
app.py                 the Streamlit app (start page: title, sidebar, tabs)
ui/                    the parts of the app: one file per tab, sidebar, assumptions
config.py              all settings (paths, delays, thresholds)
data_pipeline/         download + process + validate the data
data/current/          the live database (CSV)
data/tickers/          fallback list of all tickers
data/logos/            the company logos (one PNG per ticker)
ml/                    machine learning: growth forecast, peer-adjusted multiple and beta
models/                the trained ML models
valuation/             the valuation methods (bars of the football field)
docs/                  documentation
```
