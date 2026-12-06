# AI notice: Created with the assistance of Claude Code (Anthropic).
# Reviewed and adapted by the project team.
"""
history_multiples.py - historic multiples (used by process.py).

Builds two tables:

    splits.csv             one row per stock split: ticker, date, split_ratio
    multiples_history.csv  one row per company and fiscal year with the market
                           cap, enterprise value (EV), EV/EBITDA and EV/Revenue
                           AT THE END OF THAT FISCAL YEAR

Why? companies.csv has only TODAY's multiple of each company (~3,200 rows).
To train the multiple models we want many more examples: Apple's EV/EBITDA
at the end of 2012, 2013, ... 2025 are 14 extra rows, and the US companies
have up to 17 years of SEC statements (financials_history.csv).

HOW ONE ROW IS BUILT (example: Apple, fiscal year 2015, ended 2015-09-26)
    1. price = last monthly close of September 2015 (prices_monthly.csv)
    2. shares = shares_outstanding of the fiscal year (financials_history.csv),
       made comparable with today's prices (see "STOCK SPLITS" below)
    3. market cap = price x shares, converted from the trading currency into
       the currency of the statements with TODAY's FX rate
    4. EV = market cap + total debt - cash + minority interest of that year
       (missing debt / cash / minority interest = 0, like in companies.csv)
    5. EV/EBITDA (only if EBITDA > 0) and EV/Revenue (only if revenue > 0)

STOCK SPLITS (read this!)
    In a 4-for-1 split every share becomes 4 shares and the price falls to
    1/4. Yahoo's monthly "close" is ADJUSTED for all splits (Apple's close of
    April 2014 is 21 USD, the real price that day was about 600 USD before the
    7-for-1 split of June 2014 and the 4-for-1 split of August 2020). So we
    must express the old share counts in today's "split basis" too:
        shares_adjusted = shares_reported x product of the later splits
    Problem: the reported share counts are a MIX. The SEC value of a year is
    taken from the newest annual report that contains it, and companies
    restate the previous year's balance sheet after a split (Apple's 2013
    number comes from the 2014 report and is already x7). Yahoo's 4-5 years
    are usually already adjusted. So for every year we try all possibilities
    "the first k later splits are already included in the reported number"
    (k = 0, 1, 2, ...) and take the one closest to the share count of the
    next newer year (shares change only a little from one year to the next,
    splits change them by a factor of 2, 4, 10 ...). The newest year is
    compared with today's share count from companies.csv.
    Fallback for splits Yahoo does not know: a jump of the share count by
    almost exactly a typical split ratio (x2, x3, x10, ... or 1/2, 1/10) from
    one year to the next is treated as a split (config.SPLIT_GUESS_*). A jump
    by about x1,000 or x1,000,000 is a unit error in the SEC data (shares
    reported in thousands) and is corrected too (config.UNIT_ERROR_FACTORS).
    Check: the newest year's adjusted share count must be within 25% of
    today's share count, otherwise shares_check_ok = False (all rows of
    that company), e.g. if a company has two share classes.

CURRENCY
    SEC statements are in USD, Yahoo statements in the reporting currency
    (column currency). Prices are in the trading currency. If both differ
    (e.g. a UK company that reports in USD), the market cap is converted with
    TODAY's FX rate (we have no historic FX rates), which is only an
    approximation for old years: currency_mismatch = True.

HOW TO READ THIS FILE
    process.py calls build_splits() and then build_multiples_history().
    1. build_splits()              clean list of stock splits -> splits.csv
    2. adjust_shares_of_company()  put the share counts of all years of one
                                   company on today's split basis. It uses
                                   split_factor_candidates(), closest_candidate(),
                                   unit_error_factor() and guessed_split().
    3. price_at_fiscal_year_end()  the share price at the end of a fiscal year
    4. build_multiples_history()   the main function: for every company and
                                   fiscal year: shares (2) x price (3) = market
                                   cap -> EV -> multiples -> flags
"""

import logging
import math

import numpy as np
import pandas as pd

import config
from data_pipeline import process

logger = logging.getLogger(__name__)

SPLITS_COLUMNS = ["ticker", "date", "split_ratio"]

MULTIPLES_HISTORY_COLUMNS = [
    "ticker", "fiscal_year", "fiscal_year_end", "source", "region", "sector", "industry",
    "currency", "trading_currency", "currency_mismatch",
    "price_date", "price_local", "price",
    "shares_reported", "split_factor", "shares_adjusted", "shares_check_ok",
    "market_cap", "total_debt", "cash", "minority_interest", "enterprise_value",
    "revenue", "ebitda", "ev_ebitda", "ev_revenue", "market_cap_usd", "enterprise_value_usd",
    "is_bank_or_insurance", "is_primary_listing",
    "ev_ebitda_plausible", "ev_revenue_plausible", "usable_for_multiples", "usable_for_ev_revenue",
]


# ---------------------------------------------------------------------------
# splits.csv
# ---------------------------------------------------------------------------

def build_splits(raw_splits, companies):
    """Clean stock split table: only known companies, one row per split."""
    if raw_splits is None or raw_splits.empty or companies.empty:
        return pd.DataFrame(columns=SPLITS_COLUMNS)
    splits = raw_splits[raw_splits["ticker"].isin(companies["ticker"]) & (raw_splits["split_ratio"] > 0)]
    splits = splits[SPLITS_COLUMNS].drop_duplicates(subset=["ticker", "date"])
    return splits.sort_values(["ticker", "date"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Share counts: put all years on today's split basis
# ---------------------------------------------------------------------------

def split_factor_candidates(fiscal_year_end, ticker_splits):
    """All factors the reported share count of one year may still need.

    ticker_splits: list of (month, ratio) of one ticker, sorted by month.
    Every split from the month of the fiscal year end on may or may not be
    included already in the reported number (always the EARLIEST ones first,
    because a company restates its numbers for the splits that happened
    before the report was published). So the candidates are:
        k = 0: all later splits are missing (multiply by all of them)
        k = 1: the first later split is included (multiply by the others)
        ...
        k = n: all are included (factor 1)
    """
    fiscal_month = pd.Period(fiscal_year_end, freq="M")
    later_ratios = []
    for month, ratio in ticker_splits:
        if month >= fiscal_month:
            later_ratios.append(ratio)
    candidates = []
    for k in range(len(later_ratios) + 1):
        missing_ratios = later_ratios[k:]  # the splits that are not yet in the reported number
        if missing_ratios:
            candidates.append(float(np.prod(missing_ratios)))  # np.prod = multiply them all
        else:
            candidates.append(1.0)
    return candidates


def closest_candidate(shares, candidates, reference):
    """The candidate factor that brings shares closest to the reference count.

    "Closest" is measured as a ratio (log distance), so x2 too much and
    x0.5 too little are equally far away. Without reference: the first
    candidate (all later splits applied).
    """
    if reference is None or not reference > 0:
        return candidates[0]
    best_factor = candidates[0]
    best_distance = None
    for factor in candidates:
        distance = abs(math.log(shares * factor / reference))
        if best_distance is None or distance < best_distance:
            best_factor = factor
            best_distance = distance
    return best_factor


def unit_error_factor(newer_shares, older_shares):
    """1000 (or 1/1000, 1,000,000 ...) if the older count has a unit error, else 1.0.

    Example: 93,623 shares in one year and 82 million the next year: the
    first number was reported in thousands -> factor 1000.
    """
    ratio = newer_shares / older_shares
    for factor in config.UNIT_ERROR_FACTORS:
        if factor / 2 <= ratio <= factor * 2:
            return float(factor)
        if factor / 2 <= 1 / ratio <= factor * 2:
            return 1.0 / factor
    return 1.0


def guessed_split(newer_shares, older_shares):
    """Factor of a split Yahoo does not know, or 1.0 if the jump is no split.

    Example: 600 million shares in one year, 2,400 million the next year ->
    ratio 4.0 is a typical split ratio -> probably a 4-for-1 split -> 4.0.
    A "reverse split" (2,400 -> 600) gives 0.25.
    """
    ratio = newer_shares / older_shares
    for split in config.SPLIT_GUESS_RATIOS:
        if abs(ratio / split - 1) <= config.SPLIT_GUESS_TOLERANCE:
            return float(split)
        if abs((1 / ratio) / split - 1) <= config.SPLIT_GUESS_TOLERANCE:
            return 1.0 / split
    return 1.0


def adjust_shares_of_company(years, ticker_splits, todays_shares):
    """Split-adjusted share counts of one company.

    years:         table of one company (fiscal_year_end, shares_outstanding),
                   sorted from new to old
    ticker_splits: list of (month, ratio) of this company
    todays_shares: today's share count (reference for the newest year), or None
    Returns three things: the split factors and the adjusted shares (two
    lists in the order of years) and the number of guessed splits / unit
    errors.
    """
    factors = []
    adjusted = []
    newer_year_shares = None  # adjusted share count of the next newer year with shares
    newer_fiscal_year = None
    guessed = 0
    for fiscal_year, fiscal_year_end, shares in zip(
        years["fiscal_year"], years["fiscal_year_end"], years["shares_outstanding"]
    ):
        if pd.isna(shares) or shares <= 0:
            factors.append(np.nan)
            adjusted.append(np.nan)
            continue
        candidates = split_factor_candidates(fiscal_year_end, ticker_splits)
        # The newest year is compared with today's count, older years with
        # the next newer year.
        reference = newer_year_shares if newer_year_shares is not None else todays_shares
        factor = closest_candidate(shares, candidates, reference)
        # Fallback 1: unit error (shares in thousands), checked against any reference.
        if reference is not None and reference > 0:
            unit_factor = unit_error_factor(reference, shares * factor)
            if unit_factor != 1.0:
                factor = factor * unit_factor
                guessed += 1
        # Fallback 2: a jump by a typical split ratio compared with the
        # directly following fiscal year that the known splits do not
        # explain = a split Yahoo does not know. (Over a gap of several
        # years the share count can really change a lot, so we do not guess.)
        if newer_year_shares is not None and newer_fiscal_year - fiscal_year == 1:
            guess = guessed_split(newer_year_shares, shares * factor)
            if guess != 1.0:
                factor = factor * guess
                guessed += 1
        factors.append(factor)
        adjusted.append(shares * factor)
        newer_year_shares = shares * factor
        newer_fiscal_year = fiscal_year
    return factors, adjusted, guessed


# ---------------------------------------------------------------------------
# Share price at the fiscal year end
# ---------------------------------------------------------------------------

def price_at_fiscal_year_end(ticker_prices, fiscal_year_end):
    """Last monthly close on or before the month of the fiscal year end.

    ticker_prices: Series of closes indexed by month (pandas Period).
    The monthly price of a month is the close of its last trading day.
    Returns (month, price), or (None, NaN) if there is no price in the month
    of the fiscal year end or the HISTORY_PRICE_MAX_MONTHS_BACK months before.
    """
    if ticker_prices is None or ticker_prices.empty:
        return None, np.nan
    month = pd.Period(fiscal_year_end, freq="M")
    earlier = ticker_prices[ticker_prices.index <= month]
    if earlier.empty:
        return None, np.nan
    price_month = earlier.index[-1]
    if (month - price_month).n > config.HISTORY_PRICE_MAX_MONTHS_BACK:
        return None, np.nan
    return price_month, float(earlier.iloc[-1])


# ---------------------------------------------------------------------------
# multiples_history.csv
# ---------------------------------------------------------------------------

def build_multiples_history(history, companies, prices_monthly, splits, fx_rates):
    """One row per company and fiscal year with the multiples at the fiscal year end.

    history:        financials_history.csv
    companies:      companies.csv (sector, region, trading currency, flags,
                    today's share count)
    prices_monthly: prices_monthly.csv (trading currency, pence -> GBP)
    splits:         splits.csv
    fx_rates:       {currency: USD per unit} (today's rates)
    """
    if history.empty or companies.empty:
        return pd.DataFrame(columns=MULTIPLES_HISTORY_COLUMNS)
    company_by_ticker = companies.set_index("ticker")

    # Step 1: monthly closes per ticker, indexed by month.
    closes_by_ticker = {}
    for ticker, table in prices_monthly.groupby("ticker"):
        closes = pd.Series(table["close"].to_numpy(dtype=float), index=pd.PeriodIndex(table["date"], freq="M"))
        closes = closes[closes > 0]
        closes_by_ticker[ticker] = closes[~closes.index.duplicated(keep="last")].sort_index()

    # Step 2: splits per ticker: list of (month, ratio), sorted by month.
    splits_by_ticker = {}
    for ticker, table in splits.groupby("ticker"):
        months = pd.PeriodIndex(table["date"], freq="M")
        splits_by_ticker[ticker] = sorted(zip(months, table["split_ratio"].astype(float)))

    # Step 3: one company after the other.
    rows = []
    guessed_total = 0
    for ticker, years in history.groupby("ticker"):
        if ticker not in company_by_ticker.index:
            continue
        company = company_by_ticker.loc[ticker]
        years = years.sort_values("fiscal_year", ascending=False)  # new -> old
        trading_currency = company["trading_currency"]
        is_bank = process.is_bank_or_insurance(company["industry"], ticker)   # with the ticker lists
        is_primary_listing = bool(company["is_primary_listing"])
        has_sector = not pd.isna(company["sector"])

        # --- 3a. Today's share counts (the reference for the newest year) ---
        # Two numbers, because for companies with several share classes
        # Yahoo's shares_outstanding is sometimes only ONE class (Alphabet:
        # class A only), while market cap / price counts all shares.
        if company["price"] > 0:
            implied_shares = company["market_cap"] / company["price"]
        else:
            implied_shares = np.nan
        todays_counts = []
        for count in [implied_shares, company["shares_outstanding"]]:
            if not pd.isna(count) and count > 0:
                todays_counts.append(float(count))
        if todays_counts:
            reference = todays_counts[0]
        else:
            reference = None

        # --- 3b. Share counts of all years on today's split basis -----------
        factors, adjusted, guessed = adjust_shares_of_company(years, splits_by_ticker.get(ticker, []), reference)
        guessed_total += guessed

        # --- 3c. Check: the newest year with a share count must be within
        #         25% of one of today's counts (else e.g. two share classes) --
        newest = np.nan
        for shares_adjusted in adjusted:
            if not pd.isna(shares_adjusted):
                newest = shares_adjusted
                break
        shares_check_ok = False
        if not pd.isna(newest):
            for count in todays_counts:
                if abs(newest / count - 1) <= config.HISTORY_SHARES_MAX_DIFFERENCE:
                    shares_check_ok = True

        # --- 3d. One row per fiscal year -------------------------------------
        for (_, year), factor, shares_adjusted in zip(years.iterrows(), factors, adjusted):
            # Market cap = price at the fiscal year end x shares.
            price_month, price_local = price_at_fiscal_year_end(closes_by_ticker.get(ticker), year["fiscal_year_end"])
            if price_month is None:
                price_date = None
            else:
                price_date = str(price_month)
            currency = year["currency"]
            # Trading currency -> currency of the statements (today's FX rate).
            to_statement_currency = process.currency_factor(trading_currency, currency, fx_rates)
            price = price_local * to_statement_currency
            market_cap = price * shares_adjusted
            if not market_cap > 0:  # also true if the market cap is missing (NaN)
                market_cap = np.nan

            # EV = market cap + debt - cash + minority interest (missing = 0).
            total_debt = 0.0
            if not pd.isna(year["total_debt"]):
                total_debt = float(year["total_debt"])
            cash = 0.0
            if not pd.isna(year["cash"]):
                cash = float(year["cash"])
            minority_interest = 0.0
            if not pd.isna(year["minority_interest"]):
                minority_interest = float(year["minority_interest"])
            enterprise_value = market_cap + total_debt - cash + minority_interest

            # Multiples: only meaningful with a positive EBITDA / revenue.
            revenue = year["revenue"]
            ebitda = year["ebitda"]
            ev_ebitda = np.nan
            if ebitda > 0:
                ev_ebitda = enterprise_value / ebitda
            ev_revenue = np.nan
            if revenue > 0:
                ev_revenue = enterprise_value / revenue
            fx_to_usd = fx_rates.get(currency, np.nan)

            # Flags. usable_for_multiples (EV/EBITDA) and usable_for_ev_revenue
            # need ALL of: not a bank/insurer, main share class, share count
            # check ok, a market cap and EV, a sector, and a plausible
            # multiple. currency_mismatch is NOT excluded (it is only an
            # approximation); filter on it if you want.
            ev_ebitda_plausible = bool(not pd.isna(ev_ebitda) and 0 < ev_ebitda <= config.EV_EBITDA_MAX)
            ev_revenue_plausible = bool(not pd.isna(ev_revenue) and 0 < ev_revenue <= config.EV_REVENUE_MAX)
            basic_checks = bool(
                not is_bank
                and is_primary_listing
                and shares_check_ok
                and not pd.isna(market_cap)
                and not pd.isna(enterprise_value)
                and has_sector
            )

            row = {
                "ticker": ticker,
                "fiscal_year": int(year["fiscal_year"]),
                "fiscal_year_end": year["fiscal_year_end"],
                "source": year["source"],
                "region": company["region"],
                "sector": company["sector"],
                "industry": company["industry"],
                "currency": currency,
                "trading_currency": trading_currency,
                "currency_mismatch": bool(trading_currency != currency),
                "price_date": price_date,
                "price_local": price_local,
                "price": price,
                "shares_reported": year["shares_outstanding"],
                "split_factor": factor,
                "shares_adjusted": shares_adjusted,
                "shares_check_ok": shares_check_ok,
                "market_cap": market_cap,
                "total_debt": total_debt,
                "cash": cash,
                "minority_interest": minority_interest,
                "enterprise_value": enterprise_value,
                "revenue": revenue,
                "ebitda": ebitda,
                "ev_ebitda": ev_ebitda,
                "ev_revenue": ev_revenue,
                "market_cap_usd": market_cap * fx_to_usd,
                "enterprise_value_usd": enterprise_value * fx_to_usd,
                "is_bank_or_insurance": is_bank,
                "is_primary_listing": is_primary_listing,
                "ev_ebitda_plausible": ev_ebitda_plausible,
                "ev_revenue_plausible": ev_revenue_plausible,
                "usable_for_multiples": basic_checks and ev_ebitda_plausible,
                "usable_for_ev_revenue": basic_checks and ev_revenue_plausible,
            }
            rows.append(row)

    if guessed_total:
        logger.info(
            "multiples_history: %d share count jumps treated as unit errors or splits Yahoo does not know",
            guessed_total,
        )
    table = pd.DataFrame(rows, columns=MULTIPLES_HISTORY_COLUMNS)
    table = table.replace([np.inf, -np.inf], np.nan)
    return table.sort_values(["ticker", "fiscal_year"]).reset_index(drop=True)
