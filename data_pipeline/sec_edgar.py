"""
sec_edgar.py - STEP 3 of the data pipeline: long annual history from SEC EDGAR.

Why do we need this?
    Yahoo Finance only gives the last 4-5 annual reports of a company. To
    train an ML model that forecasts revenue growth and cash flows (for the
    DCF), we want 10-15 years. US companies must file their annual report
    (form 10-K) with the SEC (the US stock market regulator), and since about
    2009-2011 the numbers in it are machine readable ("XBRL"). The SEC offers
    them for free on EDGAR, its filing database.

What this file does:
    1. Download the SEC list "ticker -> CIK". The CIK is the SEC's ID number
       of a company (e.g. Apple = 320193).
    2. For every US ticker download the "companyfacts" file of the company:
       https://data.sec.gov/api/xbrl/companyfacts/CIK0000320193.json
       It contains every number the company ever reported in XBRL.
    3. Keep only ANNUAL numbers from annual reports (10-K) and build one row
       per company and fiscal year with the SAME columns as financials.csv
       (see FINANCIAL_ITEMS in process.py), plus fiscal_year and source="SEC".
       All values are in US dollars.

Which SEC API and why (we measured both in Nov 2026):
    a. "companyfacts" (one file per company, used here): about 3-8 MB per
       company, but only ~0.3 MB over the internet (compressed), and 0.2-0.6
       seconds per request. ~1,500 US companies take about 10-15 minutes.
    b. "frames" (one file per XBRL tag and calendar year with ALL companies):
       fewer bytes, but the SEC sorts each number into a CALENDAR year. For a
       company whose fiscal year ends in June or September, the balance sheet
       of the CALENDAR year end (December) is a different date than the end of
       its fiscal year, so income statement and balance sheet would not fit
       together, and one failed request would leave a gap for ALL companies.
    We use companyfacts because it gives the exact fiscal years (the same
    years as Yahoo), and a failure only affects one company.

Cache (same idea as the Yahoo cache in download.py):
    The full companyfacts file is big, so we only keep the tags we need, from
    annual reports, in data/sec_cache/CIK<number>.json (about 1-3% of the
    size). A file younger than config.SEC_CACHE_MAX_AGE_DAYS is not
    downloaded again, so an interrupted run continues where it stopped.
    If a download fails but an older cache file exists, we use the old file.

Rules of the SEC (fair access): every request must say who we are
(config.SEC_USER_AGENT or the environment variable SEC_USER_AGENT, for example
"Your Name your.name@example.com"), and we must stay below 10 requests per
second. Without it, we download nothing from the SEC and use only the
cached files of the last update.

HOW TO READ THIS FILE
    Start at the bottom: download_sec_financials() is the main function. For
    every US ticker it does these steps:
    1. load_ticker_to_cik()      (once) the SEC list: ticker -> CIK number
    2. load_fresh_cache()        is there a young cache file? Then no download.
    3. download_company_facts()  otherwise download the company's file with
                                 sec_get_json(), keep only what we need
                                 (reduce_company_facts()) and save it in the cache
    4. build_rows()              turn the facts into one row per fiscal year.
                                 It uses annual_values() (income statement, cash
                                 flow), revenue_by_year() (the revenue rule),
                                 instant_values() (balance sheet),
                                 cover_page_shares() and total_debt_estimate().
    At the top of the file are the lists of XBRL tags for each of our columns.

Run it alone (for tests), e.g.:
    python -m data_pipeline.sec_edgar AAPL MSFT JNJ
"""

import json
import os
import logging
import sys
import time
from datetime import datetime

import numpy as np
import pandas as pd
import requests

import config
from data_pipeline import process
from data_pipeline.download import print_progress

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Which XBRL tag belongs to which of our columns.
#
# A "tag" (or "concept") is the name of a number in the official US
# accounting taxonomy ("us-gaap"), e.g. "NetIncomeLoss" = net income.
# Companies do not all use the same tag, and some changed their tag over the
# years (e.g. from "SalesRevenueNet" to "RevenueFromContractWithCustomer..."
# when a new revenue accounting rule started in 2018). So for each column we
# list several tags. The first tag that has a value is used - decided
# separately for EVERY company AND year, otherwise we would get gaps.
# Exception: revenue has its own, stricter rule (see revenue_by_year()).
# Checked on AAPL, MSFT, JNJ, BRK-B, JPM, AAON, CALM and WDFC.
# ---------------------------------------------------------------------------

# Revenue tags in our order of preference (used by revenue_by_year()).
# "Assessed tax" = taxes the company collects for the state, mainly excise
# taxes on alcohol, tobacco and fuel. Our revenue is revenue WITHOUT them (as
# in Yahoo), so the tag that includes them comes last.
REVENUE_EXCLUDING_TAX_TAG = "RevenueFromContractWithCustomerExcludingAssessedTax"
REVENUE_INCLUDING_TAX_TAG = "RevenueFromContractWithCustomerIncludingAssessedTax"
REVENUE_TAGS = [
    "Revenues",
    REVENUE_EXCLUDING_TAX_TAG,
    "SalesRevenueNet",
    "SalesRevenueGoodsNet",
    "SalesRevenueServicesNet",
    REVENUE_INCLUDING_TAX_TAG,
]
# A revenue tag below this share of another revenue tag of the same year is a
# sub-total, not the total revenue (Applied Industrial: "Revenues" = $20
# million, but sales = $2.5 billion).
REVENUE_SUBTOTAL_SHARE = 0.5
# Two revenue tags "agree" if they differ by at most 10% (see tags_agree()).
REVENUE_TAGS_AGREE_TOLERANCE = 0.10

# Income statement and cash flow statement: values for a whole year
# (a "duration" from the first to the last day of the fiscal year).
DURATION_ITEMS = {
    "revenue": REVENUE_TAGS,
    # EBIT = earnings before interest and taxes = operating income.
    "ebit": ["OperatingIncomeLoss"],
    # NetIncomeLoss = profit of the shareholders of the parent company.
    # ProfitLoss (fallback) also includes the profit of minority shareholders.
    "net_income": ["NetIncomeLoss", "ProfitLoss"],
    "pretax_income": [
        "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
        "IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAndIncomeLossFromEquityMethodInvestments",
    ],
    "tax_provision": ["IncomeTaxExpenseBenefit"],
    "interest_expense": ["InterestExpense", "InterestExpenseNonoperating", "InterestExpenseDebt"],
    # D&A = depreciation (wear of machines, buildings) + amortization
    # (intangible assets like patents). Not a cash cost, so it is added back
    # to get EBITDA. "Depreciation" alone (last choice) is a bit too small.
    "depreciation_amortization": [
        "DepreciationDepletionAndAmortization",
        "DepreciationAndAmortization",
        "DepreciationAmortizationAndAccretionNet",
        "Depreciation",
    ],
    # Capex = capital expenditure = money spent on new machines, buildings ...
    "capex": [
        "PaymentsToAcquirePropertyPlantAndEquipment",
        "PaymentsToAcquireProductiveAssets",
        "PaymentsToAcquireMachineryAndEquipment",
    ],
    "operating_cash_flow": [
        "NetCashProvidedByUsedInOperatingActivities",
        "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations",
    ],
    # Only few companies report the total change in working capital as one
    # number, so this column is mostly empty (see the comment in build_rows).
    "change_in_working_capital": ["IncreaseDecreaseInOperatingCapital"],
}

# Balance sheet: values on ONE day (an "instant"), the last day of the fiscal year.
INSTANT_ITEMS = {
    "cash": ["CashAndCashEquivalentsAtCarryingValue", "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents"],
    "total_equity": ["StockholdersEquity", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"],
    "total_assets": ["Assets"],
    # Minority interest (= noncontrolling interest): the part of subsidiaries
    # that belongs to other shareholders.
    "minority_interest": ["MinorityInterest"],
    "shares_outstanding": ["CommonStockSharesOutstanding"],  # unit "shares", not USD
    # Parts of the debt; combined to total_debt in total_debt_estimate().
    # ("CapitalLeaseObligations" tags also contain finance leases.)
    "debt_total": ["DebtLongtermAndShorttermCombinedAmount"],  # all debt in one number
    "debt_long_term_total": [  # long-term debt INCLUDING the part due within one year
        "LongTermDebt",
        "LongTermDebtAndCapitalLeaseObligationsIncludingCurrentMaturities",
    ],
    "debt_long_term_noncurrent": ["LongTermDebtNoncurrent", "LongTermDebtAndCapitalLeaseObligations"],
    "debt_long_term_current": ["LongTermDebtCurrent", "LongTermDebtAndCapitalLeaseObligationsCurrent"],
    "debt_current_total": ["DebtCurrent"],  # all debt due within one year
    "debt_short_term": ["ShortTermBorrowings", "CommercialPaper"],
}

# Fallback for the number of shares: the number on the cover page of the
# 10-K (in the "dei" taxonomy). It is counted a few weeks AFTER the fiscal
# year end, so it is only used if the balance sheet number is missing.
COVER_PAGE_SHARES_TAG = "EntityCommonStockSharesOutstanding"
COVER_PAGE_MAX_DAYS_AFTER_YEAR_END = 120

# All tags we keep in the cache (used to notice a cache made with an older tag list).
all_tags_set = {COVER_PAGE_SHARES_TAG}
for tags_of_column in list(DURATION_ITEMS.values()) + list(INSTANT_ITEMS.values()):
    for tag_name in tags_of_column:
        all_tags_set.add(tag_name)
ALL_TAGS = sorted(all_tags_set)

# Columns of the SEC table: the financials.csv columns + fiscal_year and source.
SEC_COLUMNS = process.FINANCIALS_HISTORY_COLUMNS

# Counters for the log: number of requests and downloaded megabytes.
download_stats = {"requests": 0, "megabytes": 0.0}


class SecDownloadError(Exception):
    """Our own kind of error: the SEC did not answer properly, even after all
    retries. (A "class ...(Exception)" is how Python defines a new error type.)"""


# ---------------------------------------------------------------------------
# Talking to the SEC server
# ---------------------------------------------------------------------------

def sec_get_json(session, url):
    """Download one JSON file from the SEC, politely.

    - waits config.SEC_DELAY_SECONDS before every request (max. 10 requests
      per second are allowed, we stay well below)
    - if the SEC says "too many requests" (429), "service unavailable" (503)
      or the connection fails, it waits longer and tries again ("backoff")
    Returns the JSON as Python dictionary, or None if the file does not exist
    (404 = the company has no XBRL data). Raises SecDownloadError otherwise.
    """
    last_problem = None
    for attempt, wait in enumerate([0] + config.SEC_RETRY_BACKOFF_SECONDS):
        if wait > 0:
            logger.warning("SEC: %s - waiting %d s before retry %d (%s)", last_problem, wait, attempt, url)
            time.sleep(wait)
        time.sleep(config.SEC_DELAY_SECONDS)
        try:
            response = session.get(url, timeout=config.SEC_TIMEOUT_SECONDS)
        except requests.RequestException as error:
            last_problem = f"connection error {error}"
            continue
        download_stats["requests"] += 1
        download_stats["megabytes"] += len(response.content) / 1e6
        if response.status_code == 200:
            try:
                return response.json()
            except ValueError:
                last_problem = "answer is not valid JSON (cut off?)"
                continue
        if response.status_code == 404:
            return None
        last_problem = f"HTTP {response.status_code}"
        # 403 can mean "you were too fast" at the SEC, so we retry it as well.
        if response.status_code not in (403, 429, 500, 502, 503, 504):
            break
    raise SecDownloadError(f"{url}: {last_problem}")


def file_age_days(path):
    """How many days ago a file was written."""
    return (time.time() - path.stat().st_mtime) / (24 * 3600)


def load_ticker_to_cik(session, force_refresh=False, offline=False):
    """Dictionary {ticker: CIK} of all companies listed in the US.

    The SEC writes share classes with a dash like Yahoo ("BRK-B"), so the
    Yahoo ticker can be looked up directly. The list is cached; if the
    download fails, an older cached list is used.
    """
    path = config.SEC_CACHE_DIR / "company_tickers.json"
    if offline and not path.exists():
        raise RuntimeError("No SEC contact is set and there is no cached SEC ticker list.")
    if offline:
        pass  # no contact set: we only use the cached list
    elif force_refresh or not path.exists() or file_age_days(path) >= config.SEC_CACHE_MAX_AGE_DAYS:
        try:
            data = sec_get_json(session, config.SEC_TICKER_LIST_URL)
            if data:
                config.SEC_CACHE_DIR.mkdir(parents=True, exist_ok=True)
                with open(path, "w", encoding="utf-8") as file:
                    json.dump(data, file)
        except SecDownloadError as error:
            if not path.exists():
                raise
            logger.warning("SEC ticker list download failed (%s), using the cached list", error)
    with open(path, "r", encoding="utf-8") as file:
        data = json.load(file)
    # The file looks like {"0": {"cik_str": 320193, "ticker": "AAPL", "title": "Apple Inc."}, ...}
    ticker_to_cik = {}
    for entry in data.values():
        ticker_to_cik[entry["ticker"].upper()] = int(entry["cik_str"])
    # Manual fixes (see config.py) replace the CIK of the list.
    for ticker, cik in config.SEC_CIK_OVERRIDES.items():
        ticker_to_cik[ticker] = cik
    return ticker_to_cik


# ---------------------------------------------------------------------------
# Cache of the (reduced) companyfacts files
# ---------------------------------------------------------------------------

def cache_file_path(cik):
    """Path of the cache file of one company."""
    return config.SEC_CACHE_DIR / f"CIK{cik:010d}.json"


def load_cached_facts(cik):
    """Read the cache file of one company (None if there is none or it is broken,
    e.g. because a run was stopped while the file was written)."""
    path = cache_file_path(cik)
    if not path.exists():
        return None
    try:
        with open(path, "r", encoding="utf-8") as file:
            return json.load(file)
    except ValueError:
        return None


def load_fresh_cache(cik):
    """The cached facts if the file is young enough AND was made with today's
    tag list (otherwise None, and we download again)."""
    path = cache_file_path(cik)
    if not path.exists() or file_age_days(path) >= config.SEC_CACHE_MAX_AGE_DAYS:
        return None
    cached = load_cached_facts(cik)
    if cached is None or cached.get("tags") != ALL_TAGS:
        return None
    return cached


def reduce_company_facts(company_facts, cik):
    """Keep only our tags and only numbers from annual reports.

    The SEC file looks like
        {"facts": {"us-gaap": {"Revenues": {"units": {"USD": [
            {"start": "2023-10-01", "end": "2024-09-28", "val": 391035000000,
             "form": "10-K", "filed": "2024-11-01", "fy": 2024, "fp": "FY", ...}, ...
    We store per tag and unit a list [start, end, value, filed]
    (start is "" for balance sheet values, which are on one day only).
    """
    reduced = {}
    for taxonomy_facts in (company_facts.get("facts") or {}).values():
        for tag, tag_data in taxonomy_facts.items():
            if tag not in ALL_TAGS:
                continue
            for unit, facts in (tag_data.get("units") or {}).items():
                if unit not in ("USD", "shares"):
                    continue
                kept = []
                for fact in facts:
                    if fact.get("form") in config.SEC_ANNUAL_FORMS and fact.get("val") is not None:
                        kept.append([fact.get("start", ""), fact["end"], fact["val"], fact.get("filed", "")])
                if kept:
                    if tag not in reduced:
                        reduced[tag] = {}
                    reduced[tag][unit] = kept
    return {
        "cik": cik,
        "entity_name": company_facts.get("entityName"),
        "fetched_at": datetime.now().isoformat(timespec="seconds"),
        "tags": ALL_TAGS,
        "facts": reduced,
    }


def download_company_facts(session, cik):
    """Download the facts of one company and save the reduced version in the cache.

    Returns (company, status). company is the reduced file (a dictionary
    with the numbers under "facts"). status is "downloaded", "no_data" (the SEC has
    no XBRL data for this company), "old_cache" (download failed, an older
    cache file is used) or "failed".
    """
    try:
        company_facts = sec_get_json(session, config.SEC_COMPANY_FACTS_URL.format(cik=cik))
    except SecDownloadError as error:
        logger.warning("SEC: download failed for CIK %d: %s", cik, error)
        old = load_cached_facts(cik)
        if old is not None:
            return old, "old_cache"
        return None, "failed"
    if company_facts is None:
        return None, "no_data"
    reduced = reduce_company_facts(company_facts, cik)
    config.SEC_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    with open(cache_file_path(cik), "w", encoding="utf-8") as file:
        json.dump(reduced, file)
    return reduced, "downloaded"


# ---------------------------------------------------------------------------
# From facts to one row per fiscal year
# ---------------------------------------------------------------------------

def days_between(start, end):
    """Number of days from start to end (dates as 'YYYY-MM-DD' text)."""
    return (pd.Timestamp(end) - pd.Timestamp(start)).days


def annual_values(facts, tag, unit="USD"):
    """{fiscal year end date: value} of one income statement / cash flow tag.

    Only periods of about one year count (config.SEC_MIN_DAYS_PER_YEAR to
    SEC_MAX_DAYS_PER_YEAR days; 52/53-week years have 364 or 371 days).
    Quarterly numbers inside a 10-K are skipped this way.
    The same year appears in several reports (each 10-K also shows the two
    previous years). If a number was changed later ("restated"), we take
    the value of the LATEST report.
    """
    values = {}
    filed_dates = {}
    for start, end, value, filed in (facts.get(tag) or {}).get(unit, []):
        if not start:
            continue
        if not (config.SEC_MIN_DAYS_PER_YEAR <= days_between(start, end) <= config.SEC_MAX_DAYS_PER_YEAR):
            continue
        if end not in values or filed >= filed_dates[end]:
            values[end] = float(value)
            filed_dates[end] = filed
    return values


def instant_values(facts, tag, unit="USD"):
    """{date: value} of one balance sheet tag (latest report wins, see annual_values)."""
    values = {}
    filed_dates = {}
    for start, end, value, filed in (facts.get(tag) or {}).get(unit, []):
        if start:
            continue
        if end not in values or filed >= filed_dates[end]:
            values[end] = float(value)
            filed_dates[end] = filed
    return values


def cover_page_shares(facts, year_end):
    """Shares from the 10-K cover page, counted shortly after the fiscal year end."""
    closest_shares = np.nan
    closest_days = None
    for date, value in instant_values(facts, COVER_PAGE_SHARES_TAG, "shares").items():
        days_after = days_between(year_end, date)
        if 0 <= days_after <= COVER_PAGE_MAX_DAYS_AFTER_YEAR_END:
            # Keep the number that was counted closest to the year end.
            if closest_days is None or days_after < closest_days:
                closest_shares = value
                closest_days = days_after
    return closest_shares


def add_up(*values):
    """Sum of the values that are not missing; NaN if all are missing."""
    total = 0
    found_one = False
    for value in values:
        if not process.is_missing(value):
            total = total + value
            found_one = True
    if not found_one:
        return np.nan
    return total


def total_debt_estimate(balance, year_end):
    """Total debt = long-term debt + debt due within one year (an approximation).

    Companies split their debt into different tags, so we try in this order:
      1. one number for all debt ("DebtLongtermAndShorttermCombinedAmount")
      2. long-term debt including the part due this year ("LongTermDebt")
         + short-term borrowings / commercial paper (short-term loans)
      3. long-term debt (non-current part) + "DebtCurrent" (all debt due
         within one year)
      4. long-term debt (non-current part) + current part of long-term debt
         + short-term borrowings
    Operating lease liabilities are NOT included (Yahoo's "Total Debt" often
    includes them), so SEC debt is often lower than Yahoo's.
    """
    # The value of each debt part on the year end date (NaN if not reported).
    all_debt = balance["debt_total"].get(year_end, np.nan)
    long_term_total = balance["debt_long_term_total"].get(year_end, np.nan)
    long_term_noncurrent = balance["debt_long_term_noncurrent"].get(year_end, np.nan)
    long_term_current = balance["debt_long_term_current"].get(year_end, np.nan)
    current_total = balance["debt_current_total"].get(year_end, np.nan)
    short_term = balance["debt_short_term"].get(year_end, np.nan)

    if not process.is_missing(all_debt):
        return all_debt
    if not process.is_missing(long_term_total):
        return add_up(long_term_total, short_term)
    if not process.is_missing(current_total):
        return add_up(long_term_noncurrent, current_total)
    return add_up(long_term_noncurrent, long_term_current, short_term)


def tags_agree(values, newer_tag, older_tag, change_date):
    """True if two revenue tags give about the same revenue (at most
    REVENUE_TAGS_AGREE_TOLERANCE apart) in the year closest to the change of
    tag (change_date = the oldest year that used newer_tag) among the years
    that have both tags. Also True if no year has both: then we cannot check.
    values: {tag: {fiscal year end: value}}."""
    closest_date = None
    closest_days = None
    for date in values[newer_tag]:
        if date in values[older_tag]:
            days = abs(days_between(change_date, date))
            if closest_days is None or days < closest_days:
                closest_date = date
                closest_days = days
    if closest_date is None:
        return True
    older_value = values[older_tag][closest_date]
    if older_value <= 0:
        return True
    difference = abs(values[newer_tag][closest_date] / older_value - 1)
    return difference <= REVENUE_TAGS_AGREE_TOLERANCE


def revenue_by_year(facts):
    """{fiscal year end: revenue} of one company, from its revenue tags.

    Companies tag their revenue in different ways, and some tags include
    things that are not revenue for us (excise taxes) or are only a part of
    the revenue. The rule, in 5 steps:
      1. Read every tag of REVENUE_TAGS (order of preference: "Revenues",
         then "...ExcludingAssessedTax", the older "SalesRevenue..." tags, and
         "...IncludingAssessedTax" (with excise taxes) last).
      2. Sub-totals: in each year, a tag that is below half of another
         revenue tag of that year is only a part of the revenue and is
         ignored. (We compare with the tags WITHOUT excise taxes, because for
         tobacco companies the excise taxes are more than half of the gross
         revenue.)
      3. Excise taxes: revenue without excise taxes can never be larger than
         revenue with them. If a company reports both and the "including"
         number is the smaller one, it mixed up the two tags (Molson Coors),
         so we use the smaller number.
      4. ONE main tag per company: the first tag (in the order above) that
         has a value in the newest year. It is used in every year in which it
         has a value. Only years without it take the first other tag that
         has a value. Like this, a company does not jump between tags with
         different definitions from year to year.
      5. No fake growth when the tag changes: going back in time, when the
         tag changes, the two tags must agree (at most 10% apart) in the
         year closest to the change that both tags report. If they do
         not, the older years measure something else (Brown-Forman before
         2017: revenue WITH excise taxes; Worthington before its 2023
         spin-off: the old, bigger company), so they get no revenue (they
         stay empty; the other columns of these years are kept).
    Before Nov 2026 we took the LARGEST of all tags, which counted excise
    taxes as revenue for e.g. Brown-Forman (+29% vs. Yahoo) and Molson Coors.
    """
    # Step 1: {tag: {fiscal year end: value}} for every revenue tag.
    values = {}
    all_dates = set()
    for tag in REVENUE_TAGS:
        values[tag] = annual_values(facts, tag)
        all_dates.update(values[tag].keys())
    all_dates = sorted(all_dates)

    # Step 2: per year, the tags that are not a sub-total: {date: {tag: value}}.
    valid = {}
    for date in all_dates:
        largest = 0.0
        for tag in REVENUE_TAGS:
            if tag != REVENUE_INCLUDING_TAX_TAG and date in values[tag]:
                largest = max(largest, values[tag][date])
        valid[date] = {}
        for tag in REVENUE_TAGS:
            if date not in values[tag]:
                continue
            if largest > 0 and values[tag][date] < REVENUE_SUBTOTAL_SHARE * largest:
                continue  # a sub-total
            valid[date][tag] = values[tag][date]

    # Step 3: "excluding tax" larger than "including tax"? Then the tags are mixed up.
    for date in all_dates:
        year = valid[date]
        if REVENUE_EXCLUDING_TAX_TAG in year and REVENUE_INCLUDING_TAX_TAG in year:
            if year[REVENUE_INCLUDING_TAX_TAG] < year[REVENUE_EXCLUDING_TAX_TAG]:
                year[REVENUE_EXCLUDING_TAX_TAG] = year[REVENUE_INCLUDING_TAX_TAG]
                values[REVENUE_EXCLUDING_TAX_TAG][date] = year[REVENUE_INCLUDING_TAX_TAG]

    # Step 4: the main tag = the first tag with a value in the newest year.
    main_tag = None
    for date in reversed(all_dates):
        if valid[date]:
            for tag in REVENUE_TAGS:
                if tag in valid[date]:
                    main_tag = tag
                    break
            break

    # Step 5: from the newest year back in time; stop where the tag changes
    # to a tag that does not agree with the newer one.
    revenue = {}
    newer_tag = None
    newer_date = None
    for date in reversed(all_dates):
        year = valid[date]
        if not year:
            continue
        if main_tag in year:
            tag = main_tag
        else:
            for candidate in REVENUE_TAGS:
                if candidate in year:
                    tag = candidate
                    break
        if newer_tag is not None and tag != newer_tag:
            if not tags_agree(values, newer_tag, tag, newer_date):
                break  # older years are not comparable: no revenue for them
        revenue[date] = year[tag]
        newer_tag = tag
        newer_date = date
    return revenue


def build_rows(ticker, facts):
    """Build the rows (one per fiscal year) of one company from its reduced facts."""
    # Step 1: income statement and cash flow items. For each column:
    # {fiscal year end: value}, combined from all tags of the column.
    # Revenue has its own rule (revenue_by_year); for all other columns the
    # FIRST tag that has a value wins, separately for every year.
    yearly = {}
    for column, tags in DURATION_ITEMS.items():
        if column == "revenue":
            yearly[column] = revenue_by_year(facts)
            continue
        combined = {}
        for tag in tags:
            for date, value in annual_values(facts, tag).items():
                if date not in combined:
                    combined[date] = value
        yearly[column] = combined

    # Step 2: balance sheet items. For each column: {date: value}.
    balance = {}
    for column, tags in INSTANT_ITEMS.items():
        unit = "USD"
        if column == "shares_outstanding":
            unit = "shares"
        combined = {}
        for tag in tags:
            for date, value in instant_values(facts, tag, unit).items():
                if date not in combined:
                    combined[date] = value
        balance[column] = combined

    # Step 3: every end date of a one-year period is the end of a fiscal year.
    year_ends = set()
    for values in yearly.values():
        year_ends.update(values.keys())

    # Step 4: one row per fiscal year.
    rows = []
    for year_end in sorted(year_ends):
        row = {
            "ticker": ticker,
            "fiscal_year": process.fiscal_year_from_end_date(year_end),
            "fiscal_year_end": year_end,
            "currency": "USD",
        }
        for column in DURATION_ITEMS:
            row[column] = yearly[column].get(year_end, np.nan)
        # Balance sheet values on the last day of the fiscal year.
        for column in ["cash", "total_equity", "total_assets", "minority_interest", "shares_outstanding"]:
            row[column] = balance[column].get(year_end, np.nan)
        if process.is_missing(row["shares_outstanding"]):
            row["shares_outstanding"] = cover_page_shares(facts, year_end)
        row["total_debt"] = total_debt_estimate(balance, year_end)

        # If there is no operating income tag (e.g. JNJ), EBIT = profit before
        # tax + interest expense (this is also how Yahoo computes its EBIT).
        if process.is_missing(row["ebit"]) and not process.is_missing(row["pretax_income"]):
            row["ebit"] = add_up(row["pretax_income"], row["interest_expense"])
        # Capex is a payment; we store it as a positive number (like financials.csv).
        if not process.is_missing(row["capex"]):
            row["capex"] = abs(row["capex"])
        # IncreaseDecreaseInOperatingCapital is POSITIVE when working capital
        # grew (cash was tied up). financials.csv uses the cash flow sign
        # (negative = cash tied up), so we flip the sign.
        if not process.is_missing(row["change_in_working_capital"]):
            row["change_in_working_capital"] = -row["change_in_working_capital"]
        # EBITDA = EBIT + depreciation & amortization (the SEC has no EBITDA tag).
        row["ebitda"] = row["ebit"] + row["depreciation_amortization"]
        # Free cash flow = operating cash flow - capex.
        row["free_cash_flow"] = row["operating_cash_flow"] - row["capex"]
        row["source"] = "SEC"

        # Skip years with (almost) nothing, e.g. a single old comparison number.
        if process.is_missing(row["revenue"]) and process.is_missing(row["net_income"]) and process.is_missing(row["total_assets"]):
            continue
        rows.append(row)

    table = pd.DataFrame(rows, columns=SEC_COLUMNS)
    # If a company changed its fiscal year end, two rows can get the same
    # fiscal_year: keep the later one.
    table = table.drop_duplicates(subset=["fiscal_year"], keep="last")
    return table


# ---------------------------------------------------------------------------
# Main function of this step
# ---------------------------------------------------------------------------

def download_sec_financials(tickers, force_refresh=False, progress=None):
    """Download and build the SEC annual history of the given US tickers.

    Returns (table, result):
        table   one row per ticker and fiscal year, columns SEC_COLUMNS
        result  dictionary with lists of tickers: downloaded, from_cache,
                old_cache (download failed, old cache used), no_cik (not in
                the SEC list), no_data (no XBRL data / no annual numbers),
                failed (download failed, nothing cached), and stopped_early
                (True if we stopped because the SEC kept refusing us)
    Raises an exception if not even the ticker list can be loaded; update.py
    catches it and uses the previous data instead.
    """
    if progress is None:
        progress = print_progress
    download_stats["requests"] = 0
    download_stats["megabytes"] = 0.0
    result = {
        "downloaded": [], "from_cache": [], "old_cache": [], "no_cik": [], "no_data": [],
        "failed": [], "stopped_early": False,
    }
    # A "session" keeps the connection open and sends our User-Agent (who we
    # are, required by the SEC) with every request.
    # Without a contact we may not download from the SEC. We then use only
    # the cached files in data/sec_cache/ (the SEC data of the last update).
    user_agent = os.environ.get("SEC_USER_AGENT", config.SEC_USER_AGENT)
    offline = user_agent == ""
    if offline:
        logger.warning("SEC_USER_AGENT is not set: using only the cached SEC files, no downloads")
    session = requests.Session()
    session.headers.update({"User-Agent": user_agent, "Accept-Encoding": "gzip, deflate"})

    # Step 1: the SEC list ticker -> CIK.
    ticker_to_cik = load_ticker_to_cik(session, force_refresh, offline)

    tables = []
    consecutive_failures = 0
    total = len(tickers)
    for position, ticker in enumerate(tickers):
        cik = ticker_to_cik.get(str(ticker).upper())
        if cik is None:
            result["no_cik"].append(ticker)
            continue

        # Steps 2 + 3: take the company's facts from the cache or download them.
        company = None
        if offline:
            company = load_cached_facts(cik)
            if company is None:
                result["failed"].append(ticker)
                continue
        elif not force_refresh:
            company = load_fresh_cache(cik)
        if company is not None:
            status = "cache"
        else:
            progress(f"SEC: downloading {ticker} ({position + 1}/{total})", position / max(total, 1))
            company, status = download_company_facts(session, cik)

        if status == "failed":
            result["failed"].append(ticker)
            consecutive_failures += 1
            # Many failures in a row: the SEC is down or blocks us. Stop and
            # keep what we have (the rest is marked as failed).
            if consecutive_failures >= config.SEC_MAX_CONSECUTIVE_FAILURES:
                logger.error("SEC: %d downloads in a row failed, stopping the SEC step", consecutive_failures)
                result["stopped_early"] = True
                result["failed"].extend(tickers[position + 1:])
                break
            continue
        consecutive_failures = 0
        if status == "no_data":
            result["no_data"].append(ticker)
            continue
        if status == "cache":
            result["from_cache"].append(ticker)
        elif status == "downloaded":
            result["downloaded"].append(ticker)
        else:  # status == "old_cache": download failed, older cache file used
            result["old_cache"].append(ticker)

        # Step 4: one row per fiscal year.
        company_table = build_rows(ticker, company["facts"])
        if company_table.empty:
            result["no_data"].append(ticker)
        else:
            tables.append(company_table)

    if tables:
        table = pd.concat(tables, ignore_index=True)
    else:
        table = pd.DataFrame(columns=SEC_COLUMNS)
    progress(
        f"SEC done: {len(result['downloaded'])} downloaded, {len(result['from_cache'])} from cache, "
        f"{len(result['no_cik'])} without CIK, {len(result['no_data'])} without data, "
        f"{len(result['failed'])} failed ({download_stats['requests']} requests, "
        f"{download_stats['megabytes']:.0f} MB)",
        1.0,
    )
    return table, result


if __name__ == "__main__":
    # Quick test from the command line: python -m data_pipeline.sec_edgar AAPL MSFT
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    test_tickers = sys.argv[1:] or ["AAPL", "MSFT", "JNJ"]
    sec_table, sec_result = download_sec_financials(test_tickers)
    for test_ticker, rows in sec_table.groupby("ticker"):
        years = rows.dropna(subset=["revenue"])["fiscal_year"]
        print(f"{test_ticker}: {len(rows)} years ({rows['fiscal_year'].min()}-{rows['fiscal_year'].max()}), "
              f"{len(years)} with revenue")
    for key, value in sec_result.items():
        if value:
            print(key, value)
