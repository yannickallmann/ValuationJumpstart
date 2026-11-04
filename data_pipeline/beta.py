"""
beta.py - our own beta calculation (used by process.py).

WHAT IS BETA?
    Beta says how strongly a share moves together with the market.
        beta = 1    the share moves like the market (market +10% -> share +10%)
        beta = 1.5  the share moves 50% MORE than the market (riskier)
        beta = 0.5  the share moves only half as much (defensive)
    In a DCF, beta is the input of the cost of equity (CAPM):
        cost of equity = risk-free rate + beta x market risk premium

HOW WE CALCULATE IT (regression beta)
    beta = Cov(share returns, market returns) / Var(market returns)
    - A "return" is the percentage change of the price from one month to the
      next, e.g. 100 -> 105 is +5%.
    - Cov (covariance) measures how much two series move together, Var
      (variance) how much one series moves around its average.
    - We use the last 60 monthly returns (5 years) of the share and of the
      market index of its region (S&P 500, SPI, STOXX Europe 600).
    - We use adj_close (adjusted for dividends and splits), so that a dividend
      payment is not mistaken for a price drop.
    - R-squared says how much of the share's movement the market explains
      (0 = nothing, 1 = everything). A low R-squared means the beta is noisy.

BLUME ADJUSTMENT
    Measured betas tend to move towards 1 over time (extreme betas are partly
    bad luck in the measurement period). So we use
        adjusted beta = 0.67 x raw beta + 0.33 x 1
    Bloomberg publishes the same "adjusted beta".

UNLEVERING AND RELEVERING (Hamada formula)
    A company's beta depends on its business risk AND on how much debt it has:
    shareholders of a company with a lot of debt carry more risk. To compare
    companies (or to use the industry beta for another company) we remove the
    effect of debt = "unlever" the beta:
        beta_unlevered = beta_levered / (1 + (1 - tax) x D/E)
    D/E = debt / equity at MARKET values (total debt / market cap). The factor
    (1 - tax) is there because interest is tax deductible.
    The app takes the median unlevered beta of the target's industry and puts
    the target's own debt back in = "relevers" it:
        beta_relevered = beta_unlevered x (1 + (1 - tax) x D/E of the target)
"""

import logging

import numpy as np
import pandas as pd

import config

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Beta math (small functions without any data tables)
# ---------------------------------------------------------------------------

def adjust_beta(raw_beta):
    """Blume adjustment: 0.67 x raw beta + 0.33 x 1 (NaN stays NaN)."""
    return config.BLUME_WEIGHT * raw_beta + (1 - config.BLUME_WEIGHT) * 1.0


def unlever_beta(levered_beta, debt_to_equity, tax_rate):
    """Remove the effect of debt from a beta (Hamada formula).

    beta_unlevered = beta_levered / (1 + (1 - tax) x D/E)
    debt_to_equity is debt / market cap. Returns NaN if an input is missing
    or D/E is negative.
    """
    if pd.isna(levered_beta) or pd.isna(debt_to_equity) or debt_to_equity < 0:
        return np.nan
    if pd.isna(tax_rate):
        tax_rate = config.DEFAULT_TAX_RATE
    return levered_beta / (1 + (1 - tax_rate) * debt_to_equity)


def relever_beta(unlevered_beta, debt_to_equity, tax_rate):
    """Put debt back into an unlevered beta (the opposite of unlever_beta).

    beta_relevered = beta_unlevered x (1 + (1 - tax) x D/E)
    Use the D/E and tax rate of the company you want to value.
    """
    if pd.isna(unlevered_beta) or pd.isna(debt_to_equity) or debt_to_equity < 0:
        return np.nan
    if pd.isna(tax_rate):
        tax_rate = config.DEFAULT_TAX_RATE
    return unlevered_beta * (1 + (1 - tax_rate) * debt_to_equity)


def calculate_beta(stock_returns, market_returns):
    """Regression beta of two return series that are aligned month by month.

    Both inputs are pandas Series indexed by month. Only months where BOTH
    have a return are used, and only the last config.BETA_MONTHS of them.
    Returns (beta, r_squared, months_used); beta and r_squared are NaN if
    there are fewer than config.BETA_MIN_MONTHS months.
    """
    both = pd.concat([stock_returns, market_returns], axis=1, join="inner").dropna()
    both = both.tail(config.BETA_MONTHS)
    months = len(both)
    if months < config.BETA_MIN_MONTHS:
        return np.nan, np.nan, months
    stock = both.iloc[:, 0].to_numpy()
    market = both.iloc[:, 1].to_numpy()
    market_variance = np.var(market, ddof=1)
    if market_variance == 0:
        return np.nan, np.nan, months
    covariance = np.cov(stock, market, ddof=1)[0, 1]
    beta = covariance / market_variance
    # R-squared of a one-variable regression = correlation squared.
    stock_std = np.std(stock, ddof=1)
    r_squared = np.nan if stock_std == 0 else float(np.corrcoef(stock, market)[0, 1] ** 2)
    return float(beta), r_squared, months


# ---------------------------------------------------------------------------
# From price tables to monthly returns
# ---------------------------------------------------------------------------

def monthly_returns(dates, adj_close):
    """Monthly returns of one price series.

    dates: dates like "2025-03-01" (monthly prices), adj_close: matching prices.
    The result is indexed by month ("2025-03"). If a month is missing in the
    price history, the returns of the month with the gap and the month after it
    are left out (NaN), because they would cover two months.
    """
    prices = pd.Series(np.asarray(adj_close, dtype=float), index=pd.PeriodIndex(pd.to_datetime(dates), freq="M"))
    prices = prices[~prices.index.duplicated(keep="last")].sort_index()
    prices = prices.where(prices > 0)  # a price of 0 or below is a data error
    if prices.empty:
        return prices
    prices = prices.reindex(pd.period_range(prices.index.min(), prices.index.max(), freq="M"))
    return prices.pct_change(fill_method=None)


def index_returns_by_region(index_prices):
    """Monthly returns of each market index: {region: Series}."""
    result = {}
    if index_prices is None or index_prices.empty:
        return result
    for region, table in index_prices.groupby("region"):
        returns = monthly_returns(table["date"], table["adj_close"]).dropna()
        if not returns.empty:
            result[region] = returns
    return result


# ---------------------------------------------------------------------------
# Beta of all companies
# ---------------------------------------------------------------------------

def build_betas(companies, prices, index_prices):
    """Calculate the regression beta of every company.

    companies:    companies.csv table (needs ticker and region)
    prices:       monthly share prices (ticker, date, adj_close)
    index_prices: monthly index prices (region, date, adj_close)
    Returns a table with one row per company and the columns
    ticker, beta_regression, beta_adjusted, beta_r_squared, beta_months.
    """
    index_returns = index_returns_by_region(index_prices)
    if not index_returns:
        logger.warning("No market index prices: beta_regression is empty for all companies")

    prices_by_ticker = {}
    if prices is not None and not prices.empty:
        prices_by_ticker = {ticker: table for ticker, table in prices.groupby("ticker")}

    rows = []
    too_extreme = 0
    for ticker, region in zip(companies["ticker"], companies["region"]):
        beta, r_squared, months = np.nan, np.nan, 0
        table = prices_by_ticker.get(ticker)
        market = index_returns.get(region)
        if table is not None and market is not None:
            stock = monthly_returns(table["date"], table["adj_close"])
            beta, r_squared, months = calculate_beta(stock, market)
            if not pd.isna(beta) and not (config.BETA_MIN <= beta <= config.BETA_MAX):
                too_extreme += 1
                beta, r_squared = np.nan, np.nan
        rows.append({
            "ticker": ticker,
            "beta_regression": beta,
            "beta_adjusted": adjust_beta(beta),
            "beta_r_squared": r_squared,
            "beta_months": months,
        })
    if too_extreme:
        logger.info(
            "Beta: %d companies had a beta outside %s..%s and got no beta_regression",
            too_extreme, config.BETA_MIN, config.BETA_MAX,
        )
    return pd.DataFrame(rows, columns=["ticker", "beta_regression", "beta_adjusted", "beta_r_squared", "beta_months"])


def add_beta_columns(companies, prices, index_prices):
    """Add the beta columns to the companies table (returns a new table).

    Columns: beta_regression, beta_adjusted, beta_r_squared, beta_months,
    debt_to_equity_market (total debt / market cap) and beta_unlevered
    (beta_adjusted without the effect of debt; NaN for banks and insurers,
    because their debt is their "raw material" and not financing).
    """
    companies = companies.copy()
    betas = build_betas(companies, prices, index_prices)
    for column in betas.columns[1:]:
        companies[column] = betas[column].to_numpy()

    market_cap = companies["market_cap"].where(companies["market_cap"] > 0)
    companies["debt_to_equity_market"] = companies["total_debt"] / market_cap

    unlevered = []
    for _, row in companies.iterrows():
        if row["is_bank_or_insurance"]:
            unlevered.append(np.nan)
        else:
            unlevered.append(unlever_beta(row["beta_adjusted"], row["debt_to_equity_market"], row["tax_rate"]))
    companies["beta_unlevered"] = unlevered
    return companies.replace([np.inf, -np.inf], np.nan)


# ---------------------------------------------------------------------------
# sector_betas.csv
# ---------------------------------------------------------------------------

def summarize_beta_group(group, group_type, sector, industry, region):
    """Median unlevered beta (and typical leverage) of one group of companies."""
    return {
        "group_type": group_type,
        "sector": sector,
        "industry": industry,
        "region": region,
        "beta_count": len(group),
        "median_beta_unlevered": group["beta_unlevered"].median(),
        "median_beta_adjusted": group["beta_adjusted"].median(),
        "median_debt_to_equity_market": group["debt_to_equity_market"].median(),
    }


def build_sector_betas(companies):
    """Median unlevered beta for: all companies, each sector, sector x region, each industry.

    Only companies with a beta_unlevered are used (so no banks/insurers and no
    companies without enough price history). Sector x region and industry
    groups need at least config.MIN_COMPANIES_PER_GROUP companies.
    The app relevers the median with the D/E of the company it values.
    """
    usable = companies[companies["beta_unlevered"].notna() & companies["sector"].notna()]
    # Count companies with two share classes only once (see process.mark_primary_listings).
    if "is_primary_listing" in usable.columns:
        usable = usable[usable["is_primary_listing"] == True]
    rows = []
    if usable.empty:
        return pd.DataFrame(columns=SECTOR_BETA_COLUMNS)
    rows.append(summarize_beta_group(usable, "all", "All", "All", "All"))
    for sector, group in usable.groupby("sector"):
        rows.append(summarize_beta_group(group, "sector", sector, "All", "All"))
    for (sector, region), group in usable.groupby(["sector", "region"]):
        if len(group) >= config.MIN_COMPANIES_PER_GROUP:
            rows.append(summarize_beta_group(group, "sector_region", sector, "All", region))
    for (sector, industry), group in usable.dropna(subset=["industry"]).groupby(["sector", "industry"]):
        if len(group) >= config.MIN_COMPANIES_PER_GROUP:
            rows.append(summarize_beta_group(group, "industry", sector, industry, "All"))
    return pd.DataFrame(rows, columns=SECTOR_BETA_COLUMNS)


SECTOR_BETA_COLUMNS = [
    "group_type", "sector", "industry", "region", "beta_count",
    "median_beta_unlevered", "median_beta_adjusted", "median_debt_to_equity_market",
]
