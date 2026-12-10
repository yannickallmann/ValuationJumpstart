# Valuation Jumpstart

A web app that produces a first valuation draft for a listed company in a few
seconds. Machine-learning models suggest the revenue growth, the peer multiple
and the beta; several valuation methods are then shown side by side on one
**football field** chart. Every assumption can be checked and changed.

HSG Computer Science group project, autumn 2026.

## Run the app

1. Install [Python 3.13](https://www.python.org/downloads/) and
   [Git](https://git-scm.com/downloads).
   On Windows, tick **"Add python.exe to PATH"** in the first Python installer
   screen.
2. Open a terminal (Windows: PowerShell; Mac: Terminal), paste the lines for
   your system and press Enter. They download the project, install the
   packages (a few minutes) and open the app in the browser.

**Windows**

```powershell
git clone https://github.com/yannickallmann/automatic-business-valuation.git
cd automatic-business-valuation
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m streamlit run app.py
```

**Mac / Linux**

```bash
git clone https://github.com/yannickallmann/automatic-business-valuation.git
cd automatic-business-valuation
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py
```

To open the app again later, open a terminal in the
`automatic-business-valuation` folder and run only the last line.
The data and the trained models are included, so no account or download is
needed. The first valuation takes about a minute while the data loads; after
that, each company takes a few seconds. A good first try: search for
**Apple** or **Microsoft** on the start page.

## What the app does

About 3,200 listed companies from the US, Europe and Switzerland, plus private
companies whose figures the user types in. A screener finds companies by their
reported figures. The football field shows these methods, all as enterprise
value:

| Bar | Method |
|---|---|
| 52-week trading range | Lowest and highest share price of the last year |
| Analyst price targets | Lowest to highest 12-month price target |
| Industry multiple | EV/EBITDA (or EV/Revenue) of the industry peers, 25% to 75% quartile |
| Adjusted multiple (ML) | The peer median, adjusted for differences in growth, margin, size and debt |
| DCF | Discounted cash flows with the ML growth forecast, with a WACC and terminal growth range |
| DCF with ML growth uncertainty | The same DCF with the low and high end of the growth forecast |
| LBO | The highest price a private-equity fund can pay for a 20% to 25% yearly return |

Financial companies (banks, insurers, lenders, holdings) are not valued with
these methods, because enterprise value does not mean much for them.

## How it is built

- **Data:** Yahoo Finance, SEC EDGAR, FRED and the IMF, cleaned into CSV files
  in `data/current/`. The app can refresh them from its sidebar (about 1 hour).
- **Machine learning:** a gradient-boosting model forecasts revenue growth from
  17,000 company-years; Ridge models adjust peer multiples and beta for how a
  company differs from its closest peers.
- **App:** Python and Streamlit.

```
app.py            the Streamlit app
ui/               the screens and tabs
valuation/        DCF, LBO, multiples and the football field
ml/               training and prediction of the ML models
models/           the trained models and their test reports
data_pipeline/    download, cleaning and quality checks of the data
data/current/     the database (CSV)
docs/             documentation
```

## Documentation

- [docs/streamlit_app.md](docs/streamlit_app.md): the app and its design decisions
- [docs/valuation.md](docs/valuation.md): valuation methods, formulas and default assumptions
- [docs/ml_growth_model.md](docs/ml_growth_model.md): the revenue growth forecast
- [docs/ml_peer_adjustment.md](docs/ml_peer_adjustment.md): peer selection and the ML-adjusted multiples and beta
- [docs/data_pipeline.md](docs/data_pipeline.md): data sources and processing rules
- [docs/process_and_learnings.md](docs/process_and_learnings.md): how we built it and what we learned

The results are a first draft for learning purposes, not investment advice.
Market data comes from Yahoo Finance via yfinance and is used for educational
purposes only.
