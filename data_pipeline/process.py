"""
process.py - STEP 5 of the data pipeline: turn raw data into clean tables.

Input:  the raw JSON files in data/raw_cache/ (from download.py), the raw
        monthly prices and the FX rates (from macro.py).
Output: the tables of our "database" (saved by update.py into data/staging/):

    companies.csv         one row per company: price, market cap, enterprise
                          value, revenue, EBITDA, margins, multiples, flags ...
    financials.csv        historic annual statements from Yahoo, one row per
                          company and fiscal year (usually the last 4-5 years)
    financials_history.csv  LONG annual history for training the ML
                          forecasting model: 10-15+ years from SEC EDGAR for
                          US companies (see sec_edgar.py), Yahoo rows for all
                          other companies. Column "source" says which.
    prices_monthly.csv    monthly share prices (last 20 years)
    splits.csv            stock splits (from the same Yahoo download as the prices)
    multiples_history.csv market cap, EV, EV/EBITDA and EV/Revenue at the end of
                          every fiscal year of financials_history.csv (more
                          training data for the multiple models, see
                          history_multiples.py)
    sector_multiples.csv  typical EV/EBITDA and EV/Revenue multiples per sector / industry
    index_prices_monthly.csv  monthly prices of the market indices (S&P 500,
                          SPI, STOXX Europe 600) used for our own beta
    sector_betas.csv      median unlevered beta per sector / industry

CURRENCIES - important!
    In companies.csv every money value of a row is in the company's REPORTING
    currency ("financial_currency"), the currency of its annual report.
    Example: Unilever (ULVR.L) trades in London in pence (GBp) but reports in
    EUR. Its price, 52-week high/low and market cap are therefore converted
    from GBp to EUR, so that market cap and debt can be added up correctly.
    The columns ending in _usd are converted to US dollars for comparisons.
    prices_monthly.csv stays in the TRADING currency (pence converted to GBP).

Missing values are written as empty cells (NaN). We never delete a company
because of missing data; instead we set flags (e.g. usable_for_multiples) so
the app can still show every company.
"""

import logging
import math

import numpy as np
import pandas as pd

import config
from data_pipeline import beta, download, history_multiples
from data_pipeline.macro import main_currency

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Which Yahoo row label belongs to which of our columns.
# For each column we list (statement, label) pairs; the first one that has a
# value is used. Labels were checked on AAPL, ULVR.L, NESN.SW and HSBA.L.
# ---------------------------------------------------------------------------

FINANCIAL_ITEMS = {
    "revenue": [("income_stmt", "Total Revenue"), ("income_stmt", "Operating Revenue")],
    "ebitda": [("income_stmt", "EBITDA"), ("income_stmt", "Normalized EBITDA")],
    "ebit": [("income_stmt", "EBIT"), ("income_stmt", "Operating Income")],
    "net_income": [("income_stmt", "Net Income"), ("income_stmt", "Net Income Common Stockholders")],
    "pretax_income": [("income_stmt", "Pretax Income")],
    "tax_provision": [("income_stmt", "Tax Provision")],
    "interest_expense": [("income_stmt", "Interest Expense"), ("income_stmt", "Interest Expense Non Operating")],
    "depreciation_amortization": [
        ("income_stmt", "Reconciled Depreciation"),
        ("cashflow", "Depreciation And Amortization"),
        ("cashflow", "Depreciation Amortization Depletion"),
    ],
    "capex": [("cashflow", "Capital Expenditure"), ("cashflow", "Purchase Of PPE")],
    "change_in_working_capital": [("cashflow", "Change In Working Capital")],
    "operating_cash_flow": [
        ("cashflow", "Operating Cash Flow"),
        ("cashflow", "Cash Flow From Continuing Operating Activities"),
    ],
    "free_cash_flow": [("cashflow", "Free Cash Flow")],
    "total_debt": [("balance_sheet", "Total Debt")],
    "cash": [
        ("balance_sheet", "Cash And Cash Equivalents"),
        ("balance_sheet", "Cash Cash Equivalents And Short Term Investments"),
        ("balance_sheet", "Cash Financial"),
    ],
    "total_equity": [
        ("balance_sheet", "Stockholders Equity"),
        ("balance_sheet", "Common Stock Equity"),
        ("balance_sheet", "Total Equity Gross Minority Interest"),
    ],
    "total_assets": [("balance_sheet", "Total Assets")],
    "minority_interest": [("balance_sheet", "Minority Interest")],
    "shares_outstanding": [("balance_sheet", "Ordinary Shares Number"), ("balance_sheet", "Share Issued")],
}

FINANCIALS_COLUMNS = ["ticker", "fiscal_year_end", "currency"] + list(FINANCIAL_ITEMS.keys())

# financials_history.csv has the same columns plus the fiscal year (a number,
# e.g. 2024) and the data source ("SEC" or "Yahoo").
FINANCIALS_HISTORY_COLUMNS = (
    ["ticker", "fiscal_year", "fiscal_year_end", "currency"] + list(FINANCIAL_ITEMS.keys()) + ["source"]
)


# ---------------------------------------------------------------------------
# Small helpers for numbers
# ---------------------------------------------------------------------------

def to_number(value):
    """Convert a value to a float; None, text or infinity become NaN."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return np.nan
    if math.isinf(number):
        return np.nan
    return number


def is_missing(value):
    """True if a value is None or NaN."""
    return value is None or (isinstance(value, float) and math.isnan(value))


def safe_divide(numerator, denominator):
    """numerator / denominator, but NaN instead of an error or infinity."""
    numerator = to_number(numerator)
    denominator = to_number(denominator)
    if is_missing(numerator) or is_missing(denominator) or denominator == 0:
        return np.nan
    return to_number(numerator / denominator)


def first_number(*values):
    """Return the first value that is a real number (not missing)."""
    for value in values:
        number = to_number(value)
        if not is_missing(number):
            return number
    return np.nan


# ---------------------------------------------------------------------------
# financials.csv: historic annual statements
# ---------------------------------------------------------------------------

def find_item(raw, fiscal_date, item_sources):
    """Look up one item (e.g. revenue) for one fiscal year, trying all labels."""
    for statement_name, label in item_sources:
        statement = raw.get(statement_name) or {}
        year_values = statement.get(fiscal_date) or {}
        value = to_number(year_values.get(label))
        if not is_missing(value):
            return value
    return np.nan


def build_financial_rows(raw):
    """Build the financials rows (one per fiscal year) of one company."""
    ticker = raw["ticker"]
    currency = raw["info"].get("financialCurrency") or raw["info"].get("currency")

    # All fiscal year end dates that appear in any of the three statements.
    fiscal_dates = set()
    for statement_name in ["income_stmt", "balance_sheet", "cashflow"]:
        fiscal_dates.update((raw.get(statement_name) or {}).keys())

    rows = []
    for fiscal_date in sorted(fiscal_dates):
        row = {"ticker": ticker, "fiscal_year_end": fiscal_date, "currency": currency}
        for column, item_sources in FINANCIAL_ITEMS.items():
            row[column] = find_item(raw, fiscal_date, item_sources)

        # Capex is negative in the cash flow statement (money going out).
        # We store it as a positive number = "money spent on investments".
        if not is_missing(row["capex"]):
            row["capex"] = abs(row["capex"])
        # EBITDA = EBIT + depreciation & amortization, if Yahoo has no EBITDA row.
        if is_missing(row["ebitda"]) and not is_missing(row["ebit"]) and not is_missing(row["depreciation_amortization"]):
            row["ebitda"] = row["ebit"] + row["depreciation_amortization"]
        # Free cash flow = operating cash flow - capex, if Yahoo has no FCF row.
        if is_missing(row["free_cash_flow"]) and not is_missing(row["operating_cash_flow"]) and not is_missing(row["capex"]):
            row["free_cash_flow"] = row["operating_cash_flow"] - row["capex"]

        # Skip years where Yahoo has (almost) nothing, e.g. an old empty column.
        if is_missing(row["revenue"]) and is_missing(row["net_income"]) and is_missing(row["total_assets"]):
            continue
        rows.append(row)
    return rows


def fiscal_year_from_end_date(end_date):
    """The fiscal year (e.g. 2024) of a fiscal year end date (e.g. "2024-09-28").

    Rule: the calendar year in which the fiscal year ends. Exception: some
    companies (often retailers) use "52/53-week years" that end on a weekday,
    e.g. on 2016-01-02. Such a year is really the year 2015, so a fiscal year
    ending in the first 7 days of January counts for the previous year.
    """
    date = pd.Timestamp(end_date)
    if date.month == 1 and date.day <= 7:
        return date.year - 1
    return date.year


# ---------------------------------------------------------------------------
# financials_history.csv: long history for ML training (SEC + Yahoo)
# ---------------------------------------------------------------------------

def build_financials_history(financials, sec_financials, companies):
    """Combine the SEC history of US companies with the Yahoo financials.

    financials:     the Yahoo financials table (financials.csv)
    sec_financials: the SEC table from sec_edgar.py (may be empty)
    companies:      companies.csv (to know which companies are in the US)

    A US company gets its SEC rows if the SEC has at least
    config.SEC_MIN_YEARS_WITH_REVENUE years with revenue. All other companies
    (Europe, Switzerland, and US companies the SEC could not cover) get their
    Yahoo rows. We never mix both sources for one company, because the two
    sources define some items a bit differently (e.g. total debt).
    """
    yahoo = financials.copy()
    yahoo["fiscal_year"] = [fiscal_year_from_end_date(date) for date in yahoo["fiscal_year_end"]]
    yahoo["source"] = "Yahoo"

    sec_tickers = set()
    if sec_financials is not None and not sec_financials.empty and not companies.empty:
        us_tickers = set(companies.loc[companies["region"] == "US", "ticker"])
        sec = sec_financials[sec_financials["ticker"].isin(us_tickers)]
        years_with_revenue = sec.dropna(subset=["revenue"]).groupby("ticker").size()
        sec_tickers = set(years_with_revenue[years_with_revenue >= config.SEC_MIN_YEARS_WITH_REVENUE].index)
        sec = sec[sec["ticker"].isin(sec_tickers)]
    else:
        sec = pd.DataFrame(columns=FINANCIALS_HISTORY_COLUMNS)

    yahoo = yahoo[~yahoo["ticker"].isin(sec_tickers)]
    tables = [table for table in [sec, yahoo] if not table.empty]
    if not tables:
        return pd.DataFrame(columns=FINANCIALS_HISTORY_COLUMNS)
    history = pd.concat(tables, ignore_index=True)[FINANCIALS_HISTORY_COLUMNS]
    history["fiscal_year"] = history["fiscal_year"].astype(int)
    # One row per company and fiscal year. Two rows with the same fiscal year
    # only happen if a company changed its fiscal year end: keep the later one.
    history = history.sort_values(["ticker", "fiscal_year", "fiscal_year_end"])
    history = history.drop_duplicates(subset=["ticker", "fiscal_year"], keep="last")
    return history.replace([np.inf, -np.inf], np.nan).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Metrics computed from the annual statements
# ---------------------------------------------------------------------------

def latest_value(years, column):
    """Most recent non-missing value of a column (years sorted old -> new)."""
    for row in reversed(years):
        if not is_missing(row.get(column)):
            return row[column]
    return np.nan


def revenue_growth(years):
    """Revenue growth of the last year and 3-year CAGR.

    CAGR (compound annual growth rate) = the average yearly growth rate:
    (revenue now / revenue 3 years ago) ^ (1/3) - 1
    """
    revenues = [row["revenue"] for row in years if not is_missing(row["revenue"])]
    growth_1y = np.nan
    cagr_3y = np.nan
    if len(revenues) >= 2 and revenues[-2] > 0:
        growth_1y = revenues[-1] / revenues[-2] - 1
    if len(revenues) >= 4 and revenues[-4] > 0 and revenues[-1] > 0:
        cagr_3y = (revenues[-1] / revenues[-4]) ** (1 / 3) - 1
    return growth_1y, cagr_3y


def average_ratio(years, numerator_column, denominator_column, sign=1):
    """Average of numerator / denominator over the last few years.

    Used for DCF inputs like "capex as % of revenue". An average over several
    years is more stable than a single year.
    """
    recent_years = years[-config.YEARS_FOR_AVERAGE_RATIOS:]
    ratios = []
    for row in recent_years:
        ratio = safe_divide(row.get(numerator_column), row.get(denominator_column))
        if not is_missing(ratio):
            ratios.append(sign * ratio)
    if not ratios:
        return np.nan
    return float(np.mean(ratios))


def effective_tax_rate(years):
    """Tax paid / profit before tax over the last years (only profitable years).

    Clipped to a realistic range, because one-off effects can give strange values.
    """
    recent_years = years[-config.YEARS_FOR_AVERAGE_RATIOS:]
    total_tax = 0.0
    total_pretax = 0.0
    for row in recent_years:
        if not is_missing(row["pretax_income"]) and not is_missing(row["tax_provision"]) and row["pretax_income"] > 0:
            total_tax += row["tax_provision"]
            total_pretax += row["pretax_income"]
    rate = safe_divide(total_tax, total_pretax)
    if is_missing(rate):
        return np.nan
    return min(max(rate, config.TAX_RATE_MIN), config.TAX_RATE_MAX)


# ---------------------------------------------------------------------------
# companies.csv: one row per company
# ---------------------------------------------------------------------------

def currency_factor(from_currency, to_currency, fx_rates):
    """How many units of to_currency one unit of from_currency is worth.

    We go through USD: from -> USD -> to.
    """
    if from_currency == to_currency:
        return 1.0
    from_usd = fx_rates.get(from_currency)
    to_usd = fx_rates.get(to_currency)
    if from_usd is None or to_usd is None or to_usd == 0:
        return np.nan
    return from_usd / to_usd


def is_bank_or_insurance(industry):
    """Banks and insurers are valued differently (debt and deposits are their
    "raw material", not financing), so EV/EBITDA makes no sense for them.

    Yahoo industries look like "Banks - Regional" or "Insurance - Life"; both
    belong to the sector "Financial Services".
    """
    text = str(industry or "").lower()
    return "bank" in text or "insurance" in text


def build_company_row(universe_row, raw, years, fx_rates):
    """Build the companies.csv row of one company."""
    info = raw["info"]

    # --- Currencies -------------------------------------------------------
    raw_trading_currency = info.get("currency") or "USD"
    trading_currency = main_currency(raw_trading_currency)  # GBp -> GBP
    financial_currency = info.get("financialCurrency") or trading_currency
    # Prices of small units (pence) must be divided by e.g. 100 to get pounds.
    minor_unit_divisor = 1
    if raw_trading_currency in config.MINOR_CURRENCY_UNITS:
        minor_unit_divisor = config.MINOR_CURRENCY_UNITS[raw_trading_currency][1]
    # Multiply a trading-currency value by this to get the reporting currency.
    to_financial = currency_factor(trading_currency, financial_currency, fx_rates)

    # --- Market data (trading currency -> reporting currency) -------------
    price_local = safe_divide(
        first_number(info.get("currentPrice"), info.get("regularMarketPrice"), info.get("previousClose")),
        minor_unit_divisor,
    )
    high_52w_local = safe_divide(info.get("fiftyTwoWeekHigh"), minor_unit_divisor)
    low_52w_local = safe_divide(info.get("fiftyTwoWeekLow"), minor_unit_divisor)
    shares = first_number(
        info.get("sharesOutstanding"), info.get("impliedSharesOutstanding"), latest_value(years, "shares_outstanding")
    )
    # Yahoo's marketCap is already in the main unit (GBP, not pence).
    # Yahoo sometimes reports a market cap of 0 (e.g. ML.PA): treat that as
    # missing and compute price x shares instead.
    yahoo_market_cap = to_number(info.get("marketCap"))
    if not is_missing(yahoo_market_cap) and yahoo_market_cap <= 0:
        yahoo_market_cap = np.nan
    market_cap_local = first_number(yahoo_market_cap, price_local * shares)
    if not is_missing(market_cap_local) and market_cap_local <= 0:
        market_cap_local = np.nan

    price = price_local * to_financial
    high_52w = high_52w_local * to_financial
    low_52w = low_52w_local * to_financial
    market_cap = market_cap_local * to_financial

    # --- Balance sheet items (already in reporting currency) --------------
    # If Yahoo has no debt / cash value we assume 0 (often: no debt at all).
    total_debt = first_number(info.get("totalDebt"), latest_value(years, "total_debt"), 0.0)
    cash = first_number(info.get("totalCash"), latest_value(years, "cash"), 0.0)
    minority_interest = first_number(latest_value(years, "minority_interest"), 0.0)

    # Enterprise Value (EV) = value of the whole business, for shareholders
    # AND lenders: market cap (equity) + debt - cash (cash could repay debt)
    # + minority interest (the part of subsidiaries owned by others, because
    # EBITDA includes 100% of those subsidiaries).
    # We compute EV ourselves because Yahoo's enterpriseValue mixes
    # currencies when trading and reporting currency differ.
    enterprise_value = market_cap + total_debt - cash + minority_interest

    # --- Income statement items (reporting currency) ---------------------
    # TTM = "trailing twelve months" = last four quarters.
    revenue_ttm = first_number(info.get("totalRevenue"), latest_value(years, "revenue"))
    ebitda_ttm = first_number(info.get("ebitda"), latest_value(years, "ebitda"))
    ebit = latest_value(years, "ebit")
    net_income = first_number(info.get("netIncomeToCommon"), latest_value(years, "net_income"))
    total_equity = latest_value(years, "total_equity")
    total_assets = latest_value(years, "total_assets")
    growth_1y, cagr_3y = revenue_growth(years)

    # --- Multiples --------------------------------------------------------
    # EV/EBITDA: how many years of EBITDA (operating profit before
    # depreciation) the whole business costs. Only meaningful if EBITDA > 0.
    ev_ebitda = safe_divide(enterprise_value, ebitda_ttm) if ebitda_ttm > 0 else np.nan
    ev_revenue = safe_divide(enterprise_value, revenue_ttm) if revenue_ttm > 0 else np.nan

    fx_to_usd = fx_rates.get(financial_currency, np.nan)
    sector = info.get("sector")
    industry = info.get("industry")

    row = {
        "ticker": raw["ticker"],
        "name": info.get("longName") or info.get("shortName") or universe_row.get("name"),
        "region": universe_row.get("region"),
        "country": info.get("country") or universe_row.get("country"),
        "exchange": info.get("fullExchangeName") or info.get("exchange"),
        "source_index": universe_row.get("source_index"),
        "index_sector": universe_row.get("index_sector"),
        "sector": sector,
        "industry": industry,
        "trading_currency": trading_currency,
        "financial_currency": financial_currency,
        "fx_to_usd": fx_to_usd,
        "price_local": price_local,
        "price": price,
        "high_52w": high_52w,
        "low_52w": low_52w,
        "shares_outstanding": shares,
        "market_cap": market_cap,
        "total_debt": total_debt,
        "cash": cash,
        "minority_interest": minority_interest,
        "enterprise_value": enterprise_value,
        "revenue_ttm": revenue_ttm,
        "ebitda_ttm": ebitda_ttm,
        "ebit": ebit,
        "net_income": net_income,
        "revenue_growth_1y": growth_1y,
        "revenue_cagr_3y": cagr_3y,
        "ebitda_margin": safe_divide(ebitda_ttm, revenue_ttm),
        "net_debt_to_ebitda": safe_divide(total_debt - cash, ebitda_ttm) if ebitda_ttm > 0 else np.nan,
        "debt_to_equity": safe_divide(total_debt, total_equity) if total_equity > 0 else np.nan,
        "roe": safe_divide(net_income, total_equity) if total_equity > 0 else np.nan,
        "roa": safe_divide(net_income, total_assets),
        "capex_pct_revenue": average_ratio(years, "capex", "revenue"),
        "da_pct_revenue": average_ratio(years, "depreciation_amortization", "revenue"),
        # In the cash flow statement a NEGATIVE change in working capital means
        # money was tied up (e.g. more inventory). We flip the sign so that a
        # positive value = investment in working capital (cash outflow), as in a DCF.
        "nwc_change_pct_revenue": average_ratio(years, "change_in_working_capital", "revenue", sign=-1),
        "tax_rate": effective_tax_rate(years),
        # Yahoo's beta (5y monthly vs. a local index). Our own betas
        # (beta_regression, beta_adjusted, ...) are added later by beta.py.
        "beta": to_number(info.get("beta")),
        "employees": to_number(info.get("fullTimeEmployees")),
        "ev_ebitda": ev_ebitda,
        "ev_revenue": ev_revenue,
        "market_cap_usd": market_cap * fx_to_usd,
        "enterprise_value_usd": enterprise_value * fx_to_usd,
        "revenue_usd": revenue_ttm * fx_to_usd,
        "business_summary": info.get("longBusinessSummary"),
        "website": info.get("website"),
        "data_date": str(raw.get("fetched_at", ""))[:10],
    }
    add_flags(row)
    return row


def add_flags(row):
    """Add the true/false quality flags to a company row.

    usable_for_multiples   EV/EBITDA can be used (positive EBITDA)
    usable_for_ev_revenue  EV/Revenue can be used. Needs only revenue > 0, so
                           it also covers loss-making companies (negative
                           EBITDA), e.g. young growth companies.
    """
    row["is_bank_or_insurance"] = is_bank_or_insurance(row["industry"])
    row["has_positive_ebitda"] = bool(row["ebitda_ttm"] > 0)
    ev_ebitda = row["ev_ebitda"]
    row["ev_ebitda_plausible"] = bool(not is_missing(ev_ebitda) and 0 < ev_ebitda <= config.EV_EBITDA_MAX)
    ev_revenue = row["ev_revenue"]
    row["ev_revenue_plausible"] = bool(not is_missing(ev_revenue) and 0 < ev_revenue <= config.EV_REVENUE_MAX)
    key_fields_present = (
        not is_missing(row["market_cap"])
        and row["market_cap"] > 0
        and not is_missing(row["enterprise_value"])
        and bool(row["sector"])
    )
    row["usable_for_multiples"] = bool(
        not row["is_bank_or_insurance"]
        and row["has_positive_ebitda"]
        and row["ev_ebitda_plausible"]
        and key_fields_present
    )
    row["usable_for_ev_revenue"] = bool(
        not row["is_bank_or_insurance"]
        and row["revenue_ttm"] > 0
        and row["ev_revenue_plausible"]
        and key_fields_present
    )


# ---------------------------------------------------------------------------
# sector_multiples.csv
# ---------------------------------------------------------------------------

SECTOR_MULTIPLES_COLUMNS = [
    "group_type", "sector", "industry", "region",
    "count", "ev_ebitda_median", "ev_ebitda_p25", "ev_ebitda_p75",
    "ev_revenue_count", "ev_revenue_median", "ev_revenue_p25", "ev_revenue_p75",
]


def summarize_group(group, group_type, sector, industry, region, min_count):
    """Median and quartiles of EV/EBITDA and EV/Revenue for one group of companies.

    EV/EBITDA uses the companies with usable_for_multiples, EV/Revenue the
    companies with usable_for_ev_revenue (more companies: also loss-making
    ones). count / ev_revenue_count = number of companies used. If a count is
    below min_count, the numbers of that multiple are left empty.
    Returns None if both counts are below min_count.
    """
    ebitda_values = group.loc[group["usable_for_multiples"] == True, "ev_ebitda"]
    revenue_values = group.loc[group["usable_for_ev_revenue"] == True, "ev_revenue"]
    if len(ebitda_values) < min_count and len(revenue_values) < min_count:
        return None
    row = {"group_type": group_type, "sector": sector, "industry": industry, "region": region}
    for prefix, values, count_column in [
        ("ev_ebitda", ebitda_values, "count"),
        ("ev_revenue", revenue_values, "ev_revenue_count"),
    ]:
        enough = len(values) >= min_count
        row[count_column] = len(values)
        row[f"{prefix}_median"] = values.median() if enough else np.nan
        row[f"{prefix}_p25"] = values.quantile(0.25) if enough else np.nan
        row[f"{prefix}_p75"] = values.quantile(0.75) if enough else np.nan
    return row


def build_sector_multiples(companies):
    """Typical multiples for: all companies, each sector, sector x region, each industry.

    EV/EBITDA: only companies with usable_for_multiples = True.
    EV/Revenue: only companies with usable_for_ev_revenue = True.
    Second share classes (is_primary_listing = False) are never used.
    Sector x region and industry groups need at least
    config.MIN_COMPANIES_PER_GROUP companies (sectors: at least 1).
    """
    usable = companies[(companies["usable_for_multiples"] == True) | (companies["usable_for_ev_revenue"] == True)]
    if "is_primary_listing" in usable.columns:
        usable = usable[usable["is_primary_listing"] == True]
    if usable.empty:
        return pd.DataFrame(columns=SECTOR_MULTIPLES_COLUMNS)
    minimum = config.MIN_COMPANIES_PER_GROUP
    rows = [summarize_group(usable, "all", "All", "All", "All", 1)]
    for sector, group in usable.groupby("sector"):
        rows.append(summarize_group(group, "sector", sector, "All", "All", 1))
    for (sector, region), group in usable.groupby(["sector", "region"]):
        rows.append(summarize_group(group, "sector_region", sector, "All", region, minimum))
    for (sector, industry), group in usable.groupby(["sector", "industry"]):
        rows.append(summarize_group(group, "industry", sector, industry, "All", minimum))
    return pd.DataFrame([row for row in rows if row is not None], columns=SECTOR_MULTIPLES_COLUMNS)


# ---------------------------------------------------------------------------
# prices_monthly.csv
# ---------------------------------------------------------------------------

def build_prices(raw_prices, companies, raw_currency_by_ticker):
    """Clean the monthly prices: keep known companies and convert pence to pounds."""
    columns = ["ticker", "date", "close", "adj_close", "currency"]
    if raw_prices is None or raw_prices.empty:
        return pd.DataFrame(columns=columns)
    prices = raw_prices[raw_prices["ticker"].isin(companies["ticker"])].copy()
    divisors = []
    currencies = []
    for ticker in prices["ticker"]:
        raw_currency = raw_currency_by_ticker.get(ticker, "USD")
        if raw_currency in config.MINOR_CURRENCY_UNITS:
            main, units = config.MINOR_CURRENCY_UNITS[raw_currency]
            divisors.append(units)
            currencies.append(main)
        else:
            divisors.append(1)
            currencies.append(raw_currency)
    prices["close"] = prices["close"] / divisors
    prices["adj_close"] = prices["adj_close"] / divisors
    prices["currency"] = currencies
    return prices[columns].sort_values(["ticker", "date"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Main function of this step
# ---------------------------------------------------------------------------

def build_index_prices(raw_index_prices):
    """Clean the monthly index prices (index_prices_monthly.csv).

    Index values are points, not money, so there is no currency conversion.
    """
    columns = ["region", "index_ticker", "date", "close", "adj_close"]
    if raw_index_prices is None or raw_index_prices.empty:
        return pd.DataFrame(columns=columns)
    return raw_index_prices[columns].sort_values(["region", "date"]).reset_index(drop=True)


def mark_primary_listings(companies):
    """Mark ONE main share class per company (column is_primary_listing).

    Some companies have two share classes in our list, e.g. Roche (RO.SW and
    ROP.SW), Alphabet (GOOG and GOOGL) or Lindt (LISN.SW and LISP.SW). They are
    the same business, so counting both would put the company twice into peer
    medians and ML training. We keep both rows (the app can show either), but
    only the main one is used for medians and models:
      1. the share class that is in more indices (e.g. also in the STOXX 600)
      2. if that is equal: the one with the larger market cap
    The second share class is also excluded from usable_for_multiples and
    usable_for_ev_revenue.
    """
    companies = companies.copy()
    companies["is_primary_listing"] = True
    index_count = companies["source_index"].fillna("").str.count(";") + 1
    for _, group in companies.groupby("name"):
        if len(group) < 2:
            continue
        ranking = pd.DataFrame({
            "index_count": index_count[group.index],
            "market_cap": group["market_cap"].fillna(0),
        }).sort_values(["index_count", "market_cap"], ascending=False)
        secondary = ranking.index[1:]
        companies.loc[secondary, "is_primary_listing"] = False
        companies.loc[secondary, "usable_for_multiples"] = False
        companies.loc[secondary, "usable_for_ev_revenue"] = False
    secondary_count = (~companies["is_primary_listing"]).sum()
    logger.info("%d second share classes marked (is_primary_listing = False)", secondary_count)
    return companies


def build_tables(universe, raw_prices, fx_table, sec_financials=None, raw_index_prices=None, raw_splits=None):
    """Build companies, financials, financials_history, prices_monthly, splits,
    multiples_history, sector_multiples, index_prices_monthly and sector_betas.

    universe:       the universe rows of the tickers we want (from tickers.py)
    raw_prices:     the raw monthly prices (from download.py)
    fx_table:       FX rates (from macro.py)
    sec_financials: long SEC history of US companies (from sec_edgar.py), or None
    raw_index_prices: monthly market index prices (from download.py), or None
                    (then all beta columns are empty)
    raw_splits:     stock splits (from download.py), or None (then the share
                    counts of multiples_history are only adjusted by the
                    "whole number jump" fallback, see history_multiples.py)
    Returns a dictionary {table name: DataFrame}.
    """
    fx_rates = dict(zip(fx_table["currency"], fx_table["usd_per_unit"]))
    company_rows = []
    financial_rows = []
    raw_currency_by_ticker = {}

    for _, universe_row in universe.iterrows():
        raw = download.load_cached_ticker(universe_row["ticker"])
        if raw is None or not download.has_useful_info(raw.get("info")):
            continue  # failed ticker: no data in the cache
        years = build_financial_rows(raw)
        financial_rows.extend(years)
        company_rows.append(build_company_row(universe_row, raw, years, fx_rates))
        raw_currency_by_ticker[raw["ticker"]] = raw["info"].get("currency") or "USD"

    companies = pd.DataFrame(company_rows)
    financials = pd.DataFrame(financial_rows, columns=FINANCIALS_COLUMNS)
    # Replace any infinity that slipped through by NaN.
    companies = companies.replace([np.inf, -np.inf], np.nan)
    financials = financials.replace([np.inf, -np.inf], np.nan)
    if not companies.empty:
        companies = mark_primary_listings(companies)

    prices_monthly = build_prices(raw_prices, companies, raw_currency_by_ticker)
    index_prices = build_index_prices(raw_index_prices)
    # Our own beta (see beta.py): needs the share prices and the index prices.
    if not companies.empty:
        companies = beta.add_beta_columns(companies, prices_monthly, index_prices)

    financials_history = build_financials_history(financials, sec_financials, companies)
    # Historic multiples (one row per company and fiscal year), see history_multiples.py.
    splits = history_multiples.build_splits(raw_splits, companies)
    multiples_history = history_multiples.build_multiples_history(
        financials_history, companies, prices_monthly, splits, fx_rates
    )

    return {
        "companies": companies,
        "financials": financials,
        "financials_history": financials_history,
        "prices_monthly": prices_monthly,
        "splits": splits,
        "multiples_history": multiples_history,
        "sector_multiples": build_sector_multiples(companies) if not companies.empty else pd.DataFrame(),
        "index_prices_monthly": index_prices,
        "sector_betas": beta.build_sector_betas(companies) if not companies.empty else pd.DataFrame(),
    }


def save_tables(tables, folder):
    """Save every table as <name>.csv in the given folder."""
    folder.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(folder / f"{name}.csv", index=False)
