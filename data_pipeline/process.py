# AI notice: Created with the assistance of Claude Code (Anthropic).
# Reviewed and adapted by the project team.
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

HOW TO READ THIS FILE
    Start at the bottom: build_tables() is the main function. It calls the
    functions above it in this order:
    1. build_financial_rows()     raw statements of one company -> rows of financials.csv
    2. build_company_row()        info + statements of one company -> its row of
                                  companies.csv (market cap, EV, multiples, flags)
    3. mark_primary_listings()    mark second share classes (e.g. GOOG / GOOGL)
    4. build_prices(), build_index_prices()   clean the monthly prices
    5. beta.add_beta_columns()    our own beta (see beta.py)
    6. build_financials_history() SEC history (US) + Yahoo rows (all others)
    7. history_multiples.build_splits() and build_multiples_history()
                                  historic multiples (see history_multiples.py)
    8. build_sector_multiples()   typical multiples per sector / industry
       beta.build_sector_betas()  typical beta per sector / industry
    At the top of the file are the list of Yahoo labels (FINANCIAL_ITEMS), the
    lists that decide which companies are financial companies (block
    "FINANCIAL COMPANIES", used by is_bank_or_insurance()) and small helpers
    for numbers (to_number, is_missing, safe_divide, first_number).
"""

import logging
import math

import numpy as np
import pandas as pd

import config
from data_pipeline import beta, download, history_multiples, load_data
from data_pipeline.macro import main_currency
from ml import growth_features as gf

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
# FINANCIAL COMPANIES (column is_bank_or_insurance), see is_bank_or_insurance()
#
# For banks, insurers, lenders and investment holdings, debt and deposits are
# their "raw material", not financing, and their EBITDA has no meaning. So we
# do not use EV/EBITDA, EV/Revenue or a DCF for them (they are valued with
# P/E, P/B and dividends). The column keeps its old name is_bank_or_insurance,
# but it means "financial company" in this wider sense.
#
# The rule, in this order:
#   1. a ticker in NOT_FINANCIAL_TICKERS    -> not financial
#   2. a ticker in FINANCIAL_TICKERS        -> financial
#   3. an industry in NOT_FINANCIAL_INDUSTRIES -> not financial
#   4. an industry in FINANCIAL_INDUSTRIES, or any other industry with
#      "bank" or "insurance" in its name ("Banks - Regional", "Insurance -
#      Life", ...)                          -> financial
#   5. everything else                      -> not financial
# Industries are Yahoo's industry names. Ticker lists checked in Nov 2026.
# ---------------------------------------------------------------------------

FINANCIAL_INDUSTRIES = {
    "Banks - Diversified": "banks",
    "Banks - Regional": "banks",
    "Mortgage Finance": "mortgage lenders and building societies",
    "Financial Conglomerates": "groups of banks, insurers and brokers",
    "REIT - Mortgage": "lend money for property and earn interest",
    "Credit Services": "consumer lenders and card issuers (payment companies: see NOT_FINANCIAL_TICKERS)",
}

NOT_FINANCIAL_INDUSTRIES = {
    "Insurance Brokers": "earn commissions and fees, carry no insurance risk: EV/EBITDA works",
}

# Companies of other industries (mostly "Capital Markets" and "Asset
# Management") that are clearly financial companies.
FINANCIAL_TICKERS = {
    # Brokers, market makers and banks under another industry name
    "IBKR": "online broker, balance sheet full of client money",
    "VIRT": "market maker, trades with its own balance sheet",
    "FLOW.AS": "market maker, trades with its own balance sheet",
    "SNEX": "broker-dealer and clearing house",
    "GS": "investment bank with a bank licence",
    "MS": "investment bank with a bank licence",
    "JEF": "investment bank with a trading balance sheet",
    "SCHW": "broker with a bank",
    "SF": "broker with a bank",
    "RJF": "broker with a bank",
    "FTK.DE": "online broker with a bank licence",
    "SAVE.ST": "online broker with a bank licence",
    "SQN.SW": "online broker with a bank licence",
    "XTB.WA": "online broker, balance sheet full of client money",
    "INVP.L": "Investec, a bank",
    "INVR.L": "Investec, a bank",
    "NTRS": "custody bank",
    "STT": "custody bank",
    "BAER.SW": "private bank",
    "VONN.SW": "private bank",
    "R4.MC": "bank",
    "RAT.L": "wealth manager with a bank licence",
    "KBCA.BR": "holding of shares of the bank KBC",
    # Insurers under another industry name
    "PFG": "life insurer and pension provider",
    "CRBG": "life insurer",
    "EQH": "life insurer",
    "LGEN.L": "life insurer",
    "MNG.L": "life insurer",
    "STJ.L": "wealth manager, its accounts contain the clients' insurance funds",
    "QLT.L": "wealth manager, its accounts contain the clients' insurance funds",
    # Lenders under another industry name
    "FIGR": "lender",
    "HASI": "lends to and invests in climate projects",
    "BUR.L": "litigation finance, invests in law suits",
    "ARCC": "business development company (a fund that lends)",
    "BXSL": "business development company (a fund that lends)",
    "MAIN": "business development company (a fund that lends)",
    "OBDC": "business development company (a fund that lends)",
    # Investment holdings and listed funds: valued on their net asset value
    "INVE-B.ST": "investment holding",
    "INDU-C.ST": "investment holding",
    "LATO-B.ST": "investment holding",
    "LUND-B.ST": "investment holding",
    "KINV-A.ST": "investment holding",
    "BURE.ST": "investment holding",
    "CRED-A.ST": "investment holding",
    "ORES.ST": "investment holding",
    "SVOL-A.ST": "investment holding",
    "NAVIGO-PREF.ST": "investment holding",
    "EXO.AS": "investment holding",
    "HAL.AS": "investment holding",
    "REINA.AS": "investment holding",
    "GBLB.BR": "investment holding",
    "SOF.BR": "investment holding",
    "BREB.BR": "investment holding",
    "GIMB.BR": "investment holding",
    "PEUG.PA": "investment holding",
    "MF.PA": "investment holding",
    "RF.PA": "investment holding",
    "FMONC.PA": "investment holding",
    "CBDG.PA": "investment holding",
    "TIP.MI": "investment holding",
    "PEHN.SW": "investment holding",
    "IPO.L": "investment holding",
    "3IN.L": "listed fund",
    "BHMG.L": "listed fund",
    "BIPS.L": "listed fund",
    "FGEN.L": "listed fund",
    "GCP.L": "listed fund",
    "HAN.L": "listed fund",
    "HFEL.L": "listed fund",
    "HVPE.L": "listed fund",
    "INPP.L": "listed fund",
    "MNTS.L": "listed fund",
    "RICA.L": "listed fund",
    "SYNC.L": "listed fund",
}

# Companies of a financial industry that are NOT financial companies.
NOT_FINANCIAL_TICKERS = {
    "V": "payment network, lends no money",
    "MA": "payment network, lends no money",
    "PYPL": "payments; loans are a small part of the business",
    "WU": "money transfer",
    "EDEN.PA": "meal vouchers and payment services",
    "HYQ.DE": "software platform for mortgage brokers",
    "MOL.MI": "online loan broker and outsourcing services",
    "EZPW": "pawn shops, valued like a retailer",
    "FCFS": "pawn shops, valued like a retailer",
}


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
    config.SEC_MIN_YEARS_WITH_REVENUE years with revenue and its newest SEC
    year is at most one year older than its newest Yahoo year. All other companies
    (Europe, Switzerland, and US companies the SEC could not cover) get their
    Yahoo rows. We never mix both sources for one company, because the two
    sources define some items a bit differently (e.g. total debt).
    """
    # Step 1: the Yahoo rows get the two extra columns of the history table.
    yahoo = financials.copy()
    yahoo["fiscal_year"] = [fiscal_year_from_end_date(date) for date in yahoo["fiscal_year_end"]]
    yahoo["source"] = "Yahoo"

    # Step 2: which US companies have enough SEC years? Keep their SEC rows.
    sec_tickers = set()
    if not sec_financials.empty and not companies.empty:
        us_tickers = set(companies.loc[companies["region"] == "US", "ticker"])
        sec = sec_financials[sec_financials["ticker"].isin(us_tickers)]
        years_with_revenue = sec.dropna(subset=["revenue"]).groupby("ticker").size()
        sec_tickers = set(years_with_revenue[years_with_revenue >= config.SEC_MIN_YEARS_WITH_REVENUE].index)

        # The SEC history must also be up to date. For some companies the SEC
        # revenue stops years ago (e.g. DTE Energy in 2017), because they changed
        # the tag they report revenue under. Their valuation would then start from
        # old figures, so they get their recent Yahoo rows instead. We allow one
        # year of difference (the SEC filing can come a little later than Yahoo).
        newest_sec_year = sec.dropna(subset=["revenue"]).groupby("ticker")["fiscal_year"].max()
        newest_yahoo_year = yahoo.dropna(subset=["revenue"]).groupby("ticker")["fiscal_year"].max()
        for ticker in list(sec_tickers):
            if ticker in newest_yahoo_year.index and newest_sec_year[ticker] < newest_yahoo_year[ticker] - 1:
                sec_tickers.remove(ticker)
        sec = sec[sec["ticker"].isin(sec_tickers)]
    else:
        sec = pd.DataFrame(columns=FINANCIALS_HISTORY_COLUMNS)

    # Step 3: all other companies keep their Yahoo rows. Put both parts together.
    yahoo = yahoo[~yahoo["ticker"].isin(sec_tickers)]
    tables = []
    if not sec.empty:
        tables.append(sec)
    if not yahoo.empty:
        tables.append(yahoo)
    if not tables:
        return pd.DataFrame(columns=FINANCIALS_HISTORY_COLUMNS)
    history = pd.concat(tables, ignore_index=True)[FINANCIALS_HISTORY_COLUMNS]
    history["fiscal_year"] = history["fiscal_year"].astype(int)

    # Step 4: one row per company and fiscal year. Two rows with the same fiscal year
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

    Only CONSECUTIVE fiscal years count: two fiscal year ends must be about
    one year apart (300-430 days, gf.is_consecutive, the same check as in the
    growth model). We start at the newest year with revenue and go back one
    year at a time; a missing year stops the walk. So:
      - growth_1y needs the year just before the newest one, otherwise NaN
        (before, a missing year made a 2-year growth look like 1 year).
      - cagr_3y needs 3 consecutive years before the newest one (4 years in
        a row), otherwise NaN.
    """
    # Step 1: the years with revenue, as (fiscal year end, revenue), old -> new.
    dated_revenues = []
    for row in years:
        if not is_missing(row["revenue"]):
            dated_revenues.append((pd.Timestamp(row["fiscal_year_end"]), row["revenue"]))

    # Step 2: walk back from the newest year as long as the years are consecutive.
    chain = []  # revenues, new -> old
    if dated_revenues:
        chain.append(dated_revenues[-1][1])
    position = len(dated_revenues) - 1
    while position > 0 and len(chain) < 4:
        later_date = dated_revenues[position][0]
        earlier_date, earlier_revenue = dated_revenues[position - 1]
        if not gf.is_consecutive(earlier_date, later_date):
            break
        chain.append(earlier_revenue)
        position = position - 1

    # Step 3: the growth rates.
    growth_1y = np.nan
    cagr_3y = np.nan
    if len(chain) >= 2 and chain[1] > 0:
        growth_1y = chain[0] / chain[1] - 1
    if len(chain) >= 4 and chain[3] > 0 and chain[0] > 0:
        cagr_3y = (chain[0] / chain[3]) ** (1 / 3) - 1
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
    """Income tax expense (tax_provision, from the income statement; not the
    tax actually paid in cash) / profit before tax over the last years (only
    profitable years).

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


def is_bank_or_insurance(industry, ticker=None):
    """True for a financial company: bank, insurer, lender, broker with a
    bank-like balance sheet or investment holding. EV/EBITDA, EV/Revenue and
    a DCF make no sense for them. The rule and the lists are in the block
    "FINANCIAL COMPANIES" at the top of this file.

    Without a ticker (e.g. a private company) only the industry counts.
    """
    if ticker in NOT_FINANCIAL_TICKERS:
        return False
    if ticker in FINANCIAL_TICKERS:
        return True
    industry_name = str(industry or "")
    if industry_name in NOT_FINANCIAL_INDUSTRIES:
        return False
    if industry_name in FINANCIAL_INDUSTRIES:
        return True
    text = industry_name.lower()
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
    # 1. Yahoo's summary value first, else the last balance sheet.
    # 2. Yahoo's summary sometimes says 0 although the balance sheet shows
    #    debt (Nov 2026: 18 companies, e.g. Schindler, Saga). Then the balance
    #    sheet wins.
    # 3. If neither has a value we assume 0 (usually: the company has no debt
    #    and Yahoo leaves the line out), and mark it in debt_or_cash_missing,
    #    so the app can tell the user.
    debt_from_summary = to_number(info.get("totalDebt"))
    debt_from_balance_sheet = to_number(latest_value(years, "total_debt"))
    if debt_from_summary == 0 and debt_from_balance_sheet > 0:
        debt_from_summary = np.nan
    cash_from_summary = to_number(info.get("totalCash"))
    cash_from_balance_sheet = to_number(latest_value(years, "cash"))
    if cash_from_summary == 0 and cash_from_balance_sheet > 0:
        cash_from_summary = np.nan
    total_debt = first_number(debt_from_summary, debt_from_balance_sheet)
    cash = first_number(cash_from_summary, cash_from_balance_sheet)
    debt_or_cash_missing = is_missing(total_debt) or is_missing(cash)
    if is_missing(total_debt):
        total_debt = 0.0
    if is_missing(cash):
        cash = 0.0
    # A missing minority interest is 0: most companies own all of their subsidiaries.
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
    ev_ebitda = np.nan
    if ebitda_ttm > 0:
        ev_ebitda = safe_divide(enterprise_value, ebitda_ttm)
    ev_revenue = np.nan
    if revenue_ttm > 0:
        ev_revenue = safe_divide(enterprise_value, revenue_ttm)

    # --- Ratios -----------------------------------------------------------
    # A ratio with a negative or zero denominator has no meaning (e.g. debt
    # divided by a NEGATIVE EBITDA), so it stays empty.
    net_debt_to_ebitda = np.nan
    if ebitda_ttm > 0:
        net_debt_to_ebitda = safe_divide(total_debt - cash, ebitda_ttm)
    debt_to_equity = np.nan
    roe = np.nan
    if total_equity > 0:
        debt_to_equity = safe_divide(total_debt, total_equity)
        roe = safe_divide(net_income, total_equity)

    fx_to_usd = fx_rates.get(financial_currency, np.nan)
    sector = info.get("sector")
    industry = info.get("industry")

    # --- Quality flags (true / false) -------------------------------------
    # usable_for_multiples   EV/EBITDA can be used (positive EBITDA)
    # usable_for_ev_revenue  EV/Revenue can be used. Needs only revenue > 0, so
    #                        it also covers loss-making companies (negative
    #                        EBITDA), e.g. young growth companies.
    bank_or_insurance = is_bank_or_insurance(industry, raw["ticker"])
    has_positive_ebitda = bool(ebitda_ttm > 0)
    ev_ebitda_plausible = bool(not is_missing(ev_ebitda) and 0 < ev_ebitda <= config.EV_EBITDA_MAX)
    ev_revenue_plausible = bool(not is_missing(ev_revenue) and 0 < ev_revenue <= config.EV_REVENUE_MAX)
    key_fields_present = (
        not is_missing(market_cap)
        and market_cap > 0
        and not is_missing(enterprise_value)
        and bool(sector)
    )
    usable_for_multiples = bool(
        not bank_or_insurance and has_positive_ebitda and ev_ebitda_plausible and key_fields_present
    )
    usable_for_ev_revenue = bool(
        not bank_or_insurance and revenue_ttm > 0 and ev_revenue_plausible and key_fields_present
    )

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
        "debt_or_cash_missing": debt_or_cash_missing,
        "minority_interest": minority_interest,
        "enterprise_value": enterprise_value,
        "revenue_ttm": revenue_ttm,
        "ebitda_ttm": ebitda_ttm,
        "ebit": ebit,
        "net_income": net_income,
        "revenue_growth_1y": growth_1y,
        "revenue_cagr_3y": cagr_3y,
        "ebitda_margin": safe_divide(ebitda_ttm, revenue_ttm),
        "net_debt_to_ebitda": net_debt_to_ebitda,
        "debt_to_equity": debt_to_equity,
        "roe": roe,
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
        "is_bank_or_insurance": bank_or_insurance,
        "has_positive_ebitda": has_positive_ebitda,
        "ev_ebitda_plausible": ev_ebitda_plausible,
        "ev_revenue_plausible": ev_revenue_plausible,
        "usable_for_multiples": usable_for_multiples,
        "usable_for_ev_revenue": usable_for_ev_revenue,
    }
    return row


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

    # EV/EBITDA: median and the quartiles (p25 = 25% of the companies are below).
    row["count"] = len(ebitda_values)
    if len(ebitda_values) >= min_count:
        row["ev_ebitda_median"] = ebitda_values.median()
        row["ev_ebitda_p25"] = ebitda_values.quantile(0.25)
        row["ev_ebitda_p75"] = ebitda_values.quantile(0.75)
    else:
        row["ev_ebitda_median"] = np.nan
        row["ev_ebitda_p25"] = np.nan
        row["ev_ebitda_p75"] = np.nan

    # EV/Revenue: the same.
    row["ev_revenue_count"] = len(revenue_values)
    if len(revenue_values) >= min_count:
        row["ev_revenue_median"] = revenue_values.median()
        row["ev_revenue_p25"] = revenue_values.quantile(0.25)
        row["ev_revenue_p75"] = revenue_values.quantile(0.75)
    else:
        row["ev_revenue_median"] = np.nan
        row["ev_revenue_p25"] = np.nan
        row["ev_revenue_p75"] = np.nan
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
    usable = usable[usable["is_primary_listing"] == True]
    if usable.empty:
        return pd.DataFrame(columns=SECTOR_MULTIPLES_COLUMNS)
    minimum = config.MIN_COMPANIES_PER_GROUP

    # summarize_group() gives None for a group that is too small.
    summaries = [summarize_group(usable, "all", "All", "All", "All", 1)]
    for sector, group in usable.groupby("sector"):
        summaries.append(summarize_group(group, "sector", sector, "All", "All", 1))
    for (sector, region), group in usable.groupby(["sector", "region"]):
        summaries.append(summarize_group(group, "sector_region", sector, "All", region, minimum))
    for (sector, industry), group in usable.groupby(["sector", "industry"]):
        summaries.append(summarize_group(group, "industry", sector, industry, "All", minimum))
    rows = []
    for summary in summaries:
        if summary is not None:
            rows.append(summary)
    return pd.DataFrame(rows, columns=SECTOR_MULTIPLES_COLUMNS)


# ---------------------------------------------------------------------------
# prices_monthly.csv and index_prices_monthly.csv
# ---------------------------------------------------------------------------

def build_prices(raw_prices, companies, raw_currency_by_ticker):
    """Clean the monthly prices: keep known companies and convert pence to pounds."""
    columns = ["ticker", "date", "close", "adj_close", "currency"]
    if raw_prices.empty:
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


def build_index_prices(raw_index_prices):
    """Clean the monthly index prices (index_prices_monthly.csv).

    Index values are points, not money, so there is no currency conversion.
    """
    columns = ["region", "index_ticker", "date", "close", "adj_close"]
    if raw_index_prices.empty:
        return pd.DataFrame(columns=columns)
    return raw_index_prices[columns].sort_values(["region", "date"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Second share classes
# ---------------------------------------------------------------------------

def mark_primary_listings(companies):
    """Mark ONE main share class per company (column is_primary_listing).

    Some companies have two share classes in our list, e.g. Roche (RO.SW and
    ROP.SW), Alphabet (GOOG and GOOGL) or Lindt (LISN.SW and LISP.SW). They are
    the same business, so counting both would put the company twice into peer
    medians and ML training. We keep both rows (the app can show either), but
    only the main one is used for medians and models:
      1. the share class with more entries in source_index, the list of
         sources that brought it into our universe (indices like the STOXX
         600, but also "Yahoo screener"), separated by ";"
      2. if that is equal: the one with the larger market cap
    The second share class is also excluded from usable_for_multiples and
    usable_for_ev_revenue.
    A company listed on two exchanges under slightly different names (e.g.
    "Amrize AG" in Zurich and "Amrize Ltd" in New York) is caught by its
    identical business description: load_data.mark_dual_listings().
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
    companies = load_data.mark_dual_listings(companies)
    secondary_count = (~companies["is_primary_listing"]).sum()
    logger.info("%d second share classes and second listings marked (is_primary_listing = False)", secondary_count)
    return companies


# ---------------------------------------------------------------------------
# Main function of this step
# ---------------------------------------------------------------------------

def build_tables(universe, raw_prices, fx_table, sec_financials, raw_index_prices, raw_splits):
    """Build companies, financials, financials_history, prices_monthly, splits,
    multiples_history, sector_multiples, index_prices_monthly and sector_betas.

    universe:       the universe rows of the tickers we want (from tickers.py)
    raw_prices:     the raw monthly prices (from download.py)
    fx_table:       FX rates (from macro.py)
    sec_financials: long SEC history of US companies (from sec_edgar.py);
                    may be an empty table
    raw_index_prices: monthly market index prices (from download.py); if the
                    table is empty, all beta columns are empty
    raw_splits:     stock splits (from download.py); if the table is empty,
                    the share counts of multiples_history are only adjusted by
                    the "whole number jump" fallback, see history_multiples.py
    Returns a dictionary {table name: DataFrame}.
    """
    # FX rates as a dictionary {currency: US dollars per unit}.
    fx_rates = {}
    for currency, usd_per_unit in zip(fx_table["currency"], fx_table["usd_per_unit"]):
        fx_rates[currency] = usd_per_unit

    # Steps 1 + 2: one company after the other, from its raw cache file.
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

    # Step 3: second share classes.
    if not companies.empty:
        companies = mark_primary_listings(companies)

    # Step 4: monthly prices of the shares and of the market indices.
    prices_monthly = build_prices(raw_prices, companies, raw_currency_by_ticker)
    index_prices = build_index_prices(raw_index_prices)

    # Step 5: our own beta (see beta.py): needs the share and the index prices.
    if not companies.empty:
        companies = beta.add_beta_columns(companies, prices_monthly, index_prices)

    # Step 6: long history of annual statements (SEC + Yahoo).
    financials_history = build_financials_history(financials, sec_financials, companies)

    # Step 7: historic multiples (one row per company and fiscal year).
    splits = history_multiples.build_splits(raw_splits, companies)
    multiples_history = history_multiples.build_multiples_history(
        financials_history, companies, prices_monthly, splits, fx_rates
    )

    # Step 8: typical multiples and betas per sector / industry.
    if not companies.empty:
        sector_multiples = build_sector_multiples(companies)
        sector_betas = beta.build_sector_betas(companies)
    else:
        sector_multiples = pd.DataFrame()
        sector_betas = pd.DataFrame()

    return {
        "companies": companies,
        "financials": financials,
        "financials_history": financials_history,
        "prices_monthly": prices_monthly,
        "splits": splits,
        "multiples_history": multiples_history,
        "sector_multiples": sector_multiples,
        "index_prices_monthly": index_prices,
        "sector_betas": sector_betas,
    }


def save_tables(tables, folder):
    """Save every table as <name>.csv in the given folder."""
    folder.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(folder / f"{name}.csv", index=False)
