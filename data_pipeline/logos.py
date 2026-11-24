# AI notice: Created with the assistance of Claude Code (Anthropic).
# Reviewed and adapted by the project team.
"""
logos.py - downloads the logo of every company once and keeps it in the project.

The app shows the logo next to the company name and in the peer table. So the
app never has to go to the internet for it, every logo is saved as a small PNG
file in data/logos/ (one file per ticker, e.g. data/logos/AAPL.png) and
committed to GitHub like the rest of the database.

Source: a free service of Google that gives the icon of a website
("favicon"). The website of each company is in companies.csv. If a website
has no icon, Google answers with status 404 and we save nothing: the app then
shows the name without a logo.

Run it alone (about 2-5 minutes for all companies):

    python -m data_pipeline.logos            only the companies without a logo file
    python -m data_pipeline.logos --again    download all logos again

The "Update data" button of the app runs it too (only the missing ones).
"""

import argparse
import io
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlparse

import requests
from PIL import Image

from data_pipeline.load_data import load_companies

LOGOS_DIR = Path(__file__).resolve().parent.parent / "data" / "logos"
LOGO_SERVICE = "https://www.google.com/s2/favicons?sz=128&domain={domain}"
TIMEOUT_SECONDS = 10
PARALLEL_DOWNLOADS = 8          # a few at once, so all ~2,250 take minutes, not an hour


# Names Windows does not allow for files (also not with an extension, e.g.
# "CON.DE.png"). Tickers like CON (Continental) get a "_" in front.
WINDOWS_RESERVED = {"CON", "PRN", "AUX", "NUL",
                    *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}


def logo_file(ticker):
    """Where the logo of a company is saved, e.g. data/logos/AAPL.png
    (data/logos/_CON.DE.png for tickers with a name Windows does not allow)."""
    name = f"_{ticker}" if ticker.split(".")[0].upper() in WINDOWS_RESERVED else ticker
    return LOGOS_DIR / f"{name}.png"


def website_domain(website):
    """"https://www.apple.com/ch" -> "apple.com"; None if there is no website."""
    if not isinstance(website, str) or not website.strip():
        return None
    address = website.strip()
    if "://" not in address:
        address = "https://" + address
    domain = urlparse(address).netloc.lower()
    return domain.removeprefix("www.") or None


def download_logo(ticker, website):
    """Downloads one logo and saves it as PNG. Returns True if a logo was saved."""
    domain = website_domain(website)
    if domain is None:
        return False
    try:
        response = requests.get(LOGO_SERVICE.format(domain=domain), timeout=TIMEOUT_SECONDS)
    except requests.RequestException:
        return False
    if response.status_code != 200 or not response.content:
        return False                                  # 404 = the website has no icon
    try:
        image = Image.open(io.BytesIO(response.content))
        image.convert("RGBA").save(logo_file(ticker))  # always PNG, also if Google sent a JPEG
    except OSError:
        return False
    return True


def download_logos(again=False, progress=print):
    """Downloads the logos of all companies in companies.csv.

    again: False = only companies that have no logo file yet; True = all.
    Returns (number saved, number without a logo).
    """
    LOGOS_DIR.mkdir(parents=True, exist_ok=True)
    companies = load_companies()
    todo = [(row.ticker, row.website) for row in companies.itertuples()
            if again or not logo_file(row.ticker).exists()]
    progress(f"Logos: {len(companies) - len(todo)} already saved, downloading {len(todo)} ...")

    with ThreadPoolExecutor(max_workers=PARALLEL_DOWNLOADS) as pool:
        results = list(pool.map(lambda item: download_logo(*item), todo))

    saved = sum(results)
    missing = len(results) - saved
    progress(f"Logos: {saved} saved, {missing} companies have no logo (no website or no icon).")
    return saved, missing


def main():
    parser = argparse.ArgumentParser(description="Download the company logos into data/logos/.")
    parser.add_argument("--again", action="store_true", help="download all logos again, not only the missing ones")
    download_logos(again=parser.parse_args().again)


if __name__ == "__main__":
    main()
