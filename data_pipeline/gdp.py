# AI notice: Created with the assistance of Claude Code (Anthropic).
# Reviewed and adapted by the project team.
"""
gdp.py - economic growth (GDP) per region, as a yardstick for the revenue growth.

An analyst always asks: does the company grow faster or slower than the economy
it sells into? Revenue is measured in money of the day (it includes price
increases), so the fair comparison is NOMINAL GDP growth:

    nominal GDP growth = (1 + real GDP growth) x (1 + inflation) - 1

Source: the IMF World Economic Outlook (WEO), which has the past years AND the
IMF's forecasts for the next 5 years. We download it from DBnomics
(db.nomics.world, a free service that republishes IMF, OECD, ... data with a
simple API), because the IMF's own API often refuses automated requests.
We take the newest WEO edition DBnomics has.

The result is saved in data/gdp_growth.csv (one row per region and year):
    region               "US", "Switzerland", "Europe" (= European Union)
    year                 e.g. 2027
    real_gdp_growth      0.018 = 1.8%
    inflation            consumer prices, 0.021 = 2.1%
    nominal_gdp_growth   real growth plus inflation (formula above)
    is_forecast          True for the years the IMF forecasts
    source               e.g. "IMF World Economic Outlook, April 2025"

Run it alone (takes a few seconds):

    python -m data_pipeline.gdp

The "Update data" button of the app runs it too.
"""

from pathlib import Path

import pandas as pd
import requests

DBNOMICS_URL = "https://api.db.nomics.world/v22"
GDP_FILE = Path(__file__).resolve().parent.parent / "data" / "gdp_growth.csv"
TIMEOUT_SECONDS = 60
FIRST_YEAR = 2010

# Our region -> (IMF dataset: countries "WEO" or country groups "WEOAGG", IMF code).
# "Europe" in our database is mostly EU companies (plus UK, Norway, ...), so we use
# the European Union as its economy.
IMF_CODES = {
    "US": ("WEO", "USA"),
    "Switzerland": ("WEO", "CHE"),
    "Europe": ("WEOAGG", "998"),
}
# No "World": its inflation is pushed up by a few countries with very high inflation,
# so its nominal growth (6-9%) would be a misleading yardstick.

MONTH_NAMES = {"04": "April", "10": "October"}


def newest_weo_edition():
    """The newest WEO edition on DBnomics, e.g. "2025-04" (the IMF publishes in April and October)."""
    response = requests.get(f"{DBNOMICS_URL}/datasets/IMF?limit=500", timeout=TIMEOUT_SECONDS)
    response.raise_for_status()
    codes = []                                       # e.g. "WEO:2025-04" or "WEOAGG:2025-04"
    for dataset in response.json()["datasets"]["docs"]:
        codes.append(dataset["code"])
    editions = []
    for code in codes:
        if code.startswith("WEO:"):
            edition = code.split(":")[1]
            # Only editions that exist for the countries AND the country groups.
            if f"WEOAGG:{edition}" in codes:
                editions.append(edition)
    return max(editions)


def download_series(dataset, edition, imf_code, subject):
    """One IMF series as {year: value in %}. subject: "NGDP_RPCH" (real GDP growth) or
    "PCPIPCH" (inflation, consumer prices)."""
    url = f"{DBNOMICS_URL}/series/IMF/{dataset}:{edition}/{imf_code}.{subject}.pcent_change?observations=1"
    response = requests.get(url, timeout=TIMEOUT_SECONDS)
    response.raise_for_status()
    series = response.json()["series"]["docs"][0]
    values = {}
    for period, value in zip(series["period"], series["value"]):
        if value is not None and value != "NA":
            values[int(period)] = float(value)
    return values


def download_gdp_growth():
    """All regions and years as one table (see the top of the file)."""
    edition = newest_weo_edition()
    year, month = edition.split("-")
    source = f"IMF World Economic Outlook, {MONTH_NAMES.get(month, month)} {year}"
    # The IMF forecasts the year of the edition and the years after it.
    first_forecast_year = int(year)

    rows = []
    for region, (dataset, imf_code) in IMF_CODES.items():
        real_growth = download_series(dataset, edition, imf_code, "NGDP_RPCH")
        inflation = download_series(dataset, edition, imf_code, "PCPIPCH")
        for fiscal_year in sorted(real_growth):
            if fiscal_year < FIRST_YEAR or fiscal_year not in inflation:
                continue
            real = real_growth[fiscal_year] / 100          # the IMF gives percent
            prices = inflation[fiscal_year] / 100
            rows.append({
                "region": region,
                "year": fiscal_year,
                "real_gdp_growth": real,
                "inflation": prices,
                "nominal_gdp_growth": (1 + real) * (1 + prices) - 1,
                "is_forecast": fiscal_year >= first_forecast_year,
                "source": source,
            })
    return pd.DataFrame(rows)


def update_gdp_file():
    """Download and save data/gdp_growth.csv. Returns the number of rows."""
    table = download_gdp_growth()
    if table.empty:
        raise ValueError("The IMF data from DBnomics was empty.")
    table.to_csv(GDP_FILE, index=False)
    return len(table)


if __name__ == "__main__":
    print(f"{update_gdp_file()} rows saved in {GDP_FILE}")
