"""
data_pipeline - downloads, cleans, checks and saves the company data.

Steps (each step is one file):
    1. tickers.py   build the list of companies ("universe") from Wikipedia
    2. download.py  download raw data per company from Yahoo Finance
    3. macro.py     download interest rates (FRED) and currency (FX) rates
    4. process.py   clean the raw data and compute metrics -> CSV tables
                    (with beta.py: our own beta, history_multiples.py: historic multiples)
    5. validate.py  quality checks on the new tables
    update.py       runs all steps; only replaces data/current if all checks pass
    load_data.py    small helper functions to read data/current/*.csv

Run everything from the project folder with:
    python -m data_pipeline.update
"""
