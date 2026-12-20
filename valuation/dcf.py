"""
dcf.py - Discounted Cash Flow (DCF) valuation.

THE IDEA
A business is worth the cash it will produce in the future, discounted to
today. Money later is worth less than money now (it could earn interest in the
meantime, and it is risky), so every future cash flow is divided by
(1 + WACC) ^ year.

    free cash flow (FCF) = EBITDA - taxes on EBIT - capex - increase in working capital
    EV = FCF_1 / (1+WACC)^1 + ... + FCF_5 / (1+WACC)^5 + TV / (1+WACC)^5

We forecast 5 years in detail (can be changed, see FORECAST_YEARS). Everything
after the last forecast year is the TERMINAL VALUE (TV), with the Gordon growth
formula (the cash flow grows forever at g):

    TV = FCF_last x (1 + g) / (WACC - g)

The discount rate is the WACC (weighted average cost of capital): what lenders
and shareholders together expect to earn, weighted by how much each provides.

    cost of equity = risk-free rate + beta x equity risk premium    (CAPM)
    WACC = E/(D+E) x cost of equity + D/(D+E) x cost of debt x (1 - tax rate)

Debt is cheaper after tax because interest reduces taxable profit.

TWO SAFEGUARDS (explained in detail next to their settings below)
1. TOTAL BETA for private companies. The CAPM beta only counts the risk an
   investor cannot diversify away. The owner of a private company usually has
   most of their money in that one company, so they carry ALL of its risk. For
   a private company we therefore use the "total beta" = beta / correlation
   with the market, which is higher.
2. A LIMIT ON THE TERMINAL VALUE. Most of a DCF value is the terminal value,
   and its formula divides by (WACC - g). When that gap is small the value
   explodes. We do not let the terminal value be worth more, as a multiple of
   EBITDA, than the most expensive quarter of the peers trades at today.

The ML part: revenue growth comes from the growth model (ml/predict_growth.py):
3-year growth for years 1-3, then a fade to the terminal growth in years 4-5
(how long the ML growth lasts and how long the fade takes can be changed, see
fade_growth_path).
The beta is the peer median unlevered beta adjusted by ML (ml/predict_peer.py),
relevered with the company's own debt / equity.

THE BARS
1. "DCF": the EV for WACC +/- 1 pp and terminal growth +/- 0.5 pp
   (sensitivity table). Bar = smallest to largest value, marker = base case.
2. "DCF with ML growth uncertainty": the same DCF with the low (10% quantile)
   and high (90% quantile) growth forecast of the ML model.

HOW TO READ THIS FILE
    run_dcf(inputs, assumptions) is the whole DCF in 8 numbered steps:
        1. the operating forecast           operating_forecast() -> forecast_cash_flows()
        2. the cost of equity (CAPM; total beta for a private company)
        3. the cost of debt
        4. the WACC
        5. discount the cash flows          present_value(), with the limit on the terminal value
        6. from EV to the value per share (equity bridge)
        7. cross-check: terminal value with an exit multiple
        8. sensitivity table (WACC x terminal growth) and ML growth range
    dcf_bars(inputs, assumptions) turns the result into the two football-field bars.
The LBO (lbo.py) uses operating_forecast() too, so both use the same forecast.
"""

import numpy as np

from data_pipeline.beta import relever_beta
from ml import predict_growth
from ml import predict_peer
from ml import relative_features as rf
from valuation import market_bars

# ---------------------------------------------------------------------------
# Assumptions (each can be overridden with the assumptions dict, same name in lower case)
# ---------------------------------------------------------------------------

# Extra return investors demand for holding shares instead of government
# bonds. 5.5% is a common long-run estimate for developed markets.
EQUITY_RISK_PREMIUM = 0.055

# Growth of the cash flows forever after year 5. About long-run inflation:
# no company can grow faster than the economy forever. The default is 2%, but
# never more than the risk-free rate of the company's currency (see
# operating_forecast): in Swiss francs (10-year yield about 0.6%) a nominal
# growth of 2% forever would be far above the economy's growth.
TERMINAL_GROWTH = 0.02

# Number of years we forecast in detail (the terminal value starts after them).
FORECAST_YEARS = 5

# For how many of these years the revenue grows at the ML forecast. The ML
# model forecasts the average growth of the next 3 years. In the remaining
# years the growth fades in equal steps to the terminal growth.
GROWTH_YEARS = 3

# The EBITDA margin of the forecast = average of the last 3 fiscal years
# (one good or bad year should not drive the whole valuation).
MARGIN_YEARS = 3

# Cost of debt if interest expense / debt is not available: risk-free rate
# plus a typical spread of an investment-grade company.
CREDIT_SPREAD = 0.015

# Interest expense / debt is a book value: it can be distorted (e.g. interest
# income netted, or debt raised late in the year). A company cannot borrow
# cheaper than its government, and above 15% the number is not plausible.
COST_OF_DEBT_MAX = 0.15

# The sensitivity table: changes of the WACC and of the terminal growth.
WACC_STEPS = [-0.01, -0.005, 0.0, 0.005, 0.01]
GROWTH_STEPS = [-0.005, -0.0025, 0.0, 0.0025, 0.005]

# The Gordon formula explodes when the WACC gets close to the growth rate
# (dividing by almost zero). We need at least this gap.
MIN_WACC_MINUS_GROWTH = 0.01

# TOTAL BETA (private companies only).
# Beta measures only the part of a company's risk that moves with the whole
# market. The rest ("company-specific risk": a lost customer, a failed product)
# does not count in the CAPM, because an investor who owns hundreds of shares
# hardly feels it: it averages out. That is true for the shareholders of a
# LISTED company. The owner of a PRIVATE company cannot spread the risk like
# that, so they need a return for the whole risk. Aswath Damodaran's "total
# beta" scales the beta up to the whole risk:
#
#     total beta = beta / correlation with the market
#
# The correlation says how much of the company's ups and downs come from the
# market (1 = all of it, 0 = none). Example: a beta of 0.8 and a correlation of
# 0.4 give a total beta of 2.0: the company is as risky, taken alone, as a
# share that moves twice as much as the market.
# Where do we get the correlation? From the peers: our beta calculation
# (data_pipeline/beta.py) stores the R-squared of every listed company
# (beta_r_squared = the share of its price swings explained by the market),
# and correlation = square root of R-squared. We take the median of the peers.
# Small companies have a low correlation, so their total beta is higher: the
# adjustment grows automatically for small companies, without a table.
# The floor keeps the factor at most 1 / 0.3 = 3.3: a private owner is rarely
# completely undiversified, and a single peer with R-squared near 0 would
# otherwise give an absurd beta.
MIN_MARKET_CORRELATION = 0.3

# LIMIT ON THE TERMINAL VALUE.
# The terminal value (TV) stands for all years after the forecast. We can
# express it as a multiple: TV / EBITDA of the last forecast year = "the
# EV/EBITDA the business would be sold for in that year". If the Gordon formula
# gives 40x while comparable companies trade at 8-15x today, the formula is
# promising a price nobody pays; this happens when WACC - g is small (low
# interest rates, low beta). So the terminal value is limited to
#     EBITDA of the last forecast year x 75% quartile of the peers' EV/EBITDA
# (the multiple of the most expensive quarter of the peers; the same peers as
# the industry multiple bar). The limit only cuts off the extreme cases: for
# most companies the Gordon value is below it and nothing changes. When it is
# used, the DCF shows a warning. It can be changed with the assumption
# "terminal_multiple_limit" (a very large number switches it off).
TERMINAL_MULTIPLE_LIMIT_QUARTILE = 0.75

# REINVESTMENT LIMITS. Capex and the change in working capital are taken from
# the company's last years (% of revenue) and then assumed FOREVER. One unusual
# period (a large acquisition of inventory, a new factory) would otherwise be
# carried into every future year and can make the value negative. In the long
# run a company cannot tie up ever more cash than it earns, so we limit them:
#   - the yearly change in working capital to -2% .. +3% of revenue,
#   - capex to at most 1.5 x depreciation (a company that grows slowly mostly
#     replaces what wears out).
# Values the user sets in the app are NOT limited.
NWC_CHANGE_MIN = -0.02
NWC_CHANGE_MAX = 0.03
CAPEX_MAX_TIMES_DEPRECIATION = 1.5


# ---------------------------------------------------------------------------
# Step 1: the operating forecast (also used by the LBO)
# ---------------------------------------------------------------------------

def forecast_cash_flows(base_revenue, growth_path, drivers):
    """Revenue, EBITDA, ..., free cash flow for each forecast year.

    drivers: dict with margin_path (the EBITDA margin of each year), da_pct_revenue,
    capex_pct_revenue, nwc_change_pct_revenue, tax_rate. Returns a list of dicts (one per year).
    """
    rows = []
    revenue = base_revenue
    margin_path = fit_path(drivers["margin_path"], len(growth_path))
    for year, growth in enumerate(growth_path, start=1):
        revenue = revenue * (1 + growth)
        ebitda = revenue * margin_path[year - 1]
        depreciation = revenue * drivers["da_pct_revenue"]
        ebit = ebitda - depreciation
        # Taxes on the operating profit (EBIT), as if the company had no debt:
        # the tax advantage of debt is already in the WACC. No tax on a loss.
        taxes = max(ebit, 0.0) * drivers["tax_rate"]
        capex = revenue * drivers["capex_pct_revenue"]
        # More sales usually need more inventory and receivables: money that
        # is tied up in the business (positive = cash going out).
        nwc_increase = revenue * drivers["nwc_change_pct_revenue"]
        free_cash_flow = ebitda - taxes - capex - nwc_increase
        rows.append({
            "year": year, "growth": growth, "revenue": revenue, "ebitda": ebitda,
            "ebitda_margin": margin_path[year - 1],
            "depreciation_amortization": depreciation, "ebit": ebit, "taxes": taxes,
            "capex": capex, "nwc_increase": nwc_increase, "free_cash_flow": free_cash_flow,
        })
    return rows


def fit_path(values, years):
    """A list of yearly values with exactly `years` entries: cut off, or made
    longer by repeating the last value. Example: [5%, 4%] for 4 years ->
    [5%, 4%, 4%, 4%]. Used for the paths the user sets year by year, which can be
    shorter than the forecast (e.g. the LBO holds the company 7 years)."""
    values = list(values)
    while len(values) < years:
        values.append(values[-1])
    return values[:years]


def fade_growth_path(start_growth, terminal_growth, forecast_years=FORECAST_YEARS, growth_years=GROWTH_YEARS):
    """The revenue growth of each forecast year: the way from today's growth to the terminal growth.

    Years 1 .. growth_years:      start_growth (the ML forecast)
    The remaining years:          equal steps towards terminal_growth. The step
                                  after the last forecast year would reach it,
                                  so there is no jump into the terminal value.
    Example with 15%, terminal 2%, 5 forecast years, 3 growth years:
        15%, 15%, 15%, 10.7%, 6.3%     (the next step would be 2%)
    High (or negative) growth rarely lasts: competitors catch up, markets
    mature, a crisis ends. A longer fade means the company keeps its
    advantage for longer, which raises the value of a fast-growing company.
    """
    path = []
    fade_years = forecast_years - growth_years
    for year in range(1, forecast_years + 1):
        if year <= growth_years:
            path.append(float(start_growth))
        else:
            step = (year - growth_years) / (fade_years + 1)
            path.append(float(start_growth + (terminal_growth - start_growth) * step))
    return path


def operating_forecast(inputs, assumptions=None):
    """The drivers, the ML growth forecast and the yearly forecast table.

    Returns {"base_revenue", "drivers", "limited", "average_margin", "growth_forecast",
    "growth_path", "start_growth", "forecast_years", "growth_years", "terminal_growth", "rows"}.
    """
    if assumptions is None:
        assumptions = {}

    # a) Terminal growth: 2%, capped at the risk-free rate. Both are "nominal"
    # rates in the same currency; the long-term government yield is a proxy for
    # the long-term nominal growth of that economy. Without the cap, a low-rate
    # currency gives WACC - g close to zero and an exploding terminal value.
    risk_free_rate = assumptions.get("risk_free_rate", inputs["risk_free_rate"])
    if "terminal_growth" in assumptions:
        terminal_growth = assumptions["terminal_growth"]
    else:
        terminal_growth = min(TERMINAL_GROWTH, risk_free_rate)

    # b) The EBITDA margin: average of the last 3 fiscal years.
    revenues = inputs["revenue_history"]
    ebitdas = inputs["ebitda_history"]
    margins = []
    for position in range(max(len(revenues) - MARGIN_YEARS, 0), len(revenues)):
        if revenues[position] > 0 and not np.isnan(ebitdas[position]):
            margins.append(ebitdas[position] / revenues[position])
    average_margin = sum(margins) / len(margins) if margins else np.nan

    # c) Capex and working capital of the company, kept inside the
    # REINVESTMENT LIMITS (see the top of the file). "limited" lists what was changed.
    limited = []
    depreciation_pct = assumptions.get("da_pct_revenue", inputs["da_pct_revenue"])
    capex_pct = inputs["capex_pct_revenue"]
    if capex_pct > CAPEX_MAX_TIMES_DEPRECIATION * depreciation_pct:
        limited.append(f"capex limited from {capex_pct:.1%} to "
                       f"{CAPEX_MAX_TIMES_DEPRECIATION * depreciation_pct:.1%} of revenue")
        capex_pct = CAPEX_MAX_TIMES_DEPRECIATION * depreciation_pct
    nwc_pct = inputs["nwc_change_pct_revenue"]
    if nwc_pct > NWC_CHANGE_MAX or nwc_pct < NWC_CHANGE_MIN:
        limited_nwc = min(max(nwc_pct, NWC_CHANGE_MIN), NWC_CHANGE_MAX)
        limited.append(f"increase in working capital limited from {nwc_pct:.1%} to {limited_nwc:.1%} of revenue")
        nwc_pct = limited_nwc

    # d) All drivers: the company's value unless the user changed it.
    drivers = {
        "ebitda_margin": assumptions.get("ebitda_margin", average_margin),
        "da_pct_revenue": depreciation_pct,
        "capex_pct_revenue": assumptions.get("capex_pct_revenue", capex_pct),
        "nwc_change_pct_revenue": assumptions.get("nwc_change_pct_revenue", nwc_pct),
        "tax_rate": assumptions.get("tax_rate", inputs["tax_rate"]),
    }
    if "capex_pct_revenue" in assumptions or "nwc_change_pct_revenue" in assumptions:
        limited = []            # the user decided: nothing to report

    # e) Revenue growth: the ML forecast for the first years, then a fade to the
    # terminal growth. Listed companies use exactly the inputs of the ML
    # training (growth_model_inputs). The user can change the starting growth,
    # the number of forecast years and how long the starting growth lasts, or
    # set the growth of every single year (assumption "growth_path", the
    # vertical sliders on the DCF and LBO tabs).
    growth_inputs = inputs.get("growth_model_inputs")
    if growth_inputs is None:
        growth_inputs = inputs
    growth_forecast = predict_growth.predict_growth(growth_inputs, terminal_growth)
    forecast_years = int(assumptions.get("forecast_years", FORECAST_YEARS))
    growth_years = min(int(assumptions.get("growth_years", GROWTH_YEARS)), forecast_years)
    start_growth = assumptions.get("start_growth", growth_forecast["growth_3y"])
    model_growth_path = fade_growth_path(start_growth, terminal_growth, forecast_years, growth_years)
    if "growth_path" in assumptions:
        growth_path = fit_path(assumptions["growth_path"], forecast_years)
    else:
        growth_path = model_growth_path

    # f) The EBITDA margin of every year: the same margin each year, unless the
    # user set the margin year by year (assumption "margin_path"). The margin of
    # the last year also stands for all years after it (terminal value).
    if "margin_path" in assumptions:
        drivers["margin_path"] = fit_path(assumptions["margin_path"], forecast_years)
    else:
        drivers["margin_path"] = fit_path([drivers["ebitda_margin"]], forecast_years)

    # g) The yearly table.
    base_revenue = revenues[-1]
    rows = forecast_cash_flows(base_revenue, growth_path, drivers)

    # h) Year 0 (the last fiscal year), the starting point of the yearly sliders.
    last_growth = np.nan
    if len(revenues) >= 2 and revenues[-2] > 0:
        last_growth = revenues[-1] / revenues[-2] - 1
    last_margin = np.nan
    if revenues[-1] > 0 and not np.isnan(ebitdas[-1]):
        last_margin = ebitdas[-1] / revenues[-1]
    return {
        "last_growth": last_growth,
        "last_margin": last_margin,
        "base_revenue": base_revenue,
        "drivers": drivers,
        "limited": limited,
        "average_margin": average_margin,
        "growth_forecast": growth_forecast,
        "growth_path": growth_path,
        "model_growth_path": model_growth_path,
        "start_growth": start_growth,
        "forecast_years": len(growth_path),
        "growth_years": growth_years,
        "terminal_growth": terminal_growth,
        "rows": rows,
    }


# ---------------------------------------------------------------------------
# Step 5: discounting (used for the base case, the table and the ML range)
# ---------------------------------------------------------------------------

def present_value(free_cash_flows, wacc, terminal_growth, highest_terminal_value=None):
    """EV = present value of the yearly cash flows + present value of the terminal value.

    highest_terminal_value: the LIMIT ON THE TERMINAL VALUE in money (see the
    settings at the top), or None for no limit.
    Returns a dict, or None if the WACC is too close to the growth rate.
    """
    if wacc - terminal_growth < MIN_WACC_MINUS_GROWTH:
        return None
    pv_cash_flows = 0.0
    for year, cash_flow in enumerate(free_cash_flows, start=1):
        pv_cash_flows = pv_cash_flows + cash_flow / (1 + wacc) ** year
    last_year = len(free_cash_flows)
    gordon_terminal_value = free_cash_flows[-1] * (1 + terminal_growth) / (wacc - terminal_growth)
    terminal_value = gordon_terminal_value
    if highest_terminal_value is not None and gordon_terminal_value > highest_terminal_value:
        terminal_value = highest_terminal_value
    pv_terminal_value = terminal_value / (1 + wacc) ** last_year
    return {
        "enterprise_value": pv_cash_flows + pv_terminal_value,
        "pv_cash_flows": pv_cash_flows,
        "terminal_value": terminal_value,
        "gordon_terminal_value": gordon_terminal_value,
        "terminal_value_limited": terminal_value < gordon_terminal_value,
        "pv_terminal_value": pv_terminal_value,
    }


# ---------------------------------------------------------------------------
# The whole DCF
# ---------------------------------------------------------------------------

def run_dcf(inputs, assumptions=None):
    """DCF of one company (inputs from valuation.inputs). Returns a dict with all
    intermediate numbers; result["error"] is a text if the DCF is not meaningful."""
    if assumptions is None:
        assumptions = {}
    warnings = []

    # --- 1. The operating forecast ------------------------------------------
    forecast = operating_forecast(inputs, assumptions)
    drivers = forecast["drivers"]
    terminal_growth = forecast["terminal_growth"]
    tax_rate = drivers["tax_rate"]
    result = {"forecast": forecast, "warnings": warnings}
    # The margin of the last forecast year also holds for all years after it (terminal value).
    last_margin = drivers["margin_path"][-1]
    if np.isnan(last_margin) or last_margin <= 0:
        result["error"] = ("The EBITDA margin is not positive. With this margin the company would never "
                           "produce cash, so we don't think a DCF makes sense here.")
        return result
    if forecast["growth_forecast"]["warning"]:
        warnings.append(forecast["growth_forecast"]["warning"])
    if forecast["limited"]:
        warnings.append("We don't assume that the unusual reinvestment of the last years goes on forever: "
                        + "; ".join(forecast["limited"]) + ".")

    # --- 2. Cost of equity (CAPM) ---------------------------------------------
    # Beta = how strongly the share moves with the market. We take the ML-
    # adjusted peer beta WITHOUT debt (unlevered) and add the company's own
    # debt back (relevering): more debt = riskier shares = higher beta.
    risk_free_rate = assumptions.get("risk_free_rate", inputs["risk_free_rate"])
    equity_risk_premium = assumptions.get("equity_risk_premium", EQUITY_RISK_PREMIUM)
    debt_to_equity = assumptions.get("debt_to_equity", inputs["debt_to_equity"])
    if inputs.get("is_listed"):
        beta_result = predict_peer.adjusted_beta(inputs["ticker"])
    else:
        beta_result = predict_peer.adjusted_beta(inputs=inputs)
    unlevered_beta = beta_result["adjusted"]
    if np.isnan(unlevered_beta):
        unlevered_beta = 1.0
        warnings.append("We found no peer beta for this company, so we use an unlevered beta of 1.0.")

    # Private company: total beta = beta / correlation with the market (see
    # TOTAL BETA at the top). The correlation is the square root of the
    # median R-squared of the peers' own beta calculations.
    market_correlation = None
    if not inputs.get("is_listed"):
        all_companies = rf.get_context()["companies"]
        peer_tickers = []
        for peer in beta_result["peers"]:
            peer_tickers.append(peer["ticker"])
        peer_r_squared = all_companies[all_companies["ticker"].isin(peer_tickers)]["beta_r_squared"].median()
        if not np.isnan(peer_r_squared):
            market_correlation = max(float(np.sqrt(peer_r_squared)), MIN_MARKET_CORRELATION)
            unlevered_beta = unlevered_beta / market_correlation
    unlevered_beta = assumptions.get("unlevered_beta", unlevered_beta)       # a beta typed in by the user wins
    beta = relever_beta(unlevered_beta, debt_to_equity, tax_rate)
    cost_of_equity = risk_free_rate + beta * equity_risk_premium

    # --- 3. Cost of debt ------------------------------------------------------
    interest = inputs.get("interest_expense")
    debt_for_interest = inputs.get("debt_for_interest")
    if interest is not None and debt_for_interest is not None and debt_for_interest > 0 and interest > 0:
        cost_of_debt = interest / debt_for_interest
        cost_of_debt_source = "interest expense / debt"
        cost_of_debt = min(max(cost_of_debt, risk_free_rate), COST_OF_DEBT_MAX)
    else:
        cost_of_debt = risk_free_rate + CREDIT_SPREAD
        cost_of_debt_source = "risk-free rate + credit spread (no interest data)"
    cost_of_debt = assumptions.get("cost_of_debt", cost_of_debt)

    # --- 4. WACC --------------------------------------------------------------
    # Weights from D/E (market values): D/(D+E) = (D/E) / (1 + D/E).
    weight_debt = debt_to_equity / (1 + debt_to_equity)
    weight_equity = 1 - weight_debt
    computed_wacc = weight_equity * cost_of_equity + weight_debt * cost_of_debt * (1 - tax_rate)
    # A WACC typed in by the user replaces the computed one (the parts above
    # then no longer change the discount rate; the DCF tab says so).
    wacc = assumptions.get("wacc", computed_wacc)
    result["wacc_parts"] = {
        "risk_free_rate": risk_free_rate,
        "equity_risk_premium": equity_risk_premium,
        "unlevered_beta": unlevered_beta,
        "peer_median_unlevered_beta": beta_result["peer_median"],
        "ml_adjusted_unlevered_beta": beta_result["adjusted"],
        "market_correlation": market_correlation,         # None for a listed company (no total beta)
        "debt_to_equity": debt_to_equity,
        "relevered_beta": beta,
        "cost_of_equity": cost_of_equity,
        "cost_of_debt": cost_of_debt,
        "cost_of_debt_source": cost_of_debt_source,
        "tax_rate": tax_rate,
        "weight_debt": weight_debt,
        "weight_equity": weight_equity,
        "computed_wacc": computed_wacc,               # from the parts above
        "wacc_from_user": "wacc" in assumptions,      # True if the user typed in an own WACC
        "wacc": wacc,                                 # the WACC the DCF uses
    }

    # --- 5. Discount the cash flows ---------------------------------------------
    cash_flows = []
    for row in forecast["rows"]:
        cash_flows.append(row["free_cash_flow"])

    # The limit on the terminal value (see the settings at the top): the
    # EBITDA of the last forecast year x the 75% quartile of the peers' EV/EBITDA.
    region_filter = assumptions.get("region_filter", market_bars.REGION_FILTER)
    # Own peers chosen on the Multiples tab (if any) are used here too, so the
    # limit always comes from the same peers as the industry multiple bar.
    peer_multiples = market_bars.industry_peer_multiples(inputs, "ev_ebitda", region_filter,
                                                         assumptions.get("peer_tickers"))
    last_ebitda = forecast["rows"][-1]["ebitda"]
    multiple_limit = assumptions.get("terminal_multiple_limit", peer_multiples["quartile_high"])
    if np.isnan(multiple_limit):
        multiple_limit = None                   # no peers: no limit
    highest_terminal_value = None
    if multiple_limit is not None:
        highest_terminal_value = multiple_limit * last_ebitda

    base = present_value(cash_flows, wacc, terminal_growth, highest_terminal_value)
    if base is None:
        result["error"] = (f"The WACC ({wacc:.1%}) minus the terminal growth ({terminal_growth:.1%}) is below "
                           f"{MIN_WACC_MINUS_GROWTH:.0%}, and there the terminal value formula breaks down. "
                           f"Try a lower terminal growth or a higher WACC.")
        return result
    enterprise_value = base["enterprise_value"]
    result.update(base)
    result["terminal_multiple_limit"] = multiple_limit
    if base["terminal_value_limited"]:
        warnings.append(f"The terminal value formula gives {base['gordon_terminal_value'] / last_ebitda:.1f}x the "
                        f"EBITDA of the last forecast year. That is more than the most expensive quarter of the "
                        f"peers trades at ({multiple_limit:.1f}x), so we limit it to {multiple_limit:.1f}x.")
    if enterprise_value <= 0:
        warnings.append("The DCF value is negative, because the forecast cash flows are negative.")

    # --- 6. Equity bridge: from EV to the value per share ----------------------
    # Shareholders get what is left after the lenders (net debt) and the
    # minority owners of subsidiaries.
    equity_value = enterprise_value - inputs["net_debt"] - inputs["minority_interest"]
    # Number of shares: market cap / price, like the 52-week bar (market_bars.py).
    # The share count in the database covers only one class for companies with
    # several share classes, so equity / that count would be far too high.
    shares = inputs.get("shares_outstanding")
    market_cap = inputs.get("market_cap")
    price = inputs.get("price")
    if market_cap is not None and price is not None and market_cap > 0 and price > 0:
        shares = market_cap / price
    result["equity_bridge"] = {
        "enterprise_value": enterprise_value,
        "minus_net_debt": inputs["net_debt"],
        "minus_minority_interest": inputs["minority_interest"],
        "equity_value": equity_value,
        "shares_outstanding": shares,
        "value_per_share": None,
        "price": price,
    }
    if shares is not None and shares > 0:
        result["equity_bridge"]["value_per_share"] = equity_value / shares

    # --- 7. Cross-check: terminal value with an exit multiple --------------------
    # Instead of "grows forever", assume the business is sold after the last forecast year at
    # the industry's EV/EBITDA. Shown for comparison, not used for the bar.
    exit_multiple = assumptions.get("exit_multiple", peer_multiples["median"])
    exit_terminal_value = last_ebitda * exit_multiple
    result["exit_multiple_check"] = {
        "exit_multiple": exit_multiple,
        "terminal_value": exit_terminal_value,
        "enterprise_value": base["pv_cash_flows"] + exit_terminal_value / (1 + wacc) ** forecast["forecast_years"],
        "implied_exit_multiple_of_gordon": base["gordon_terminal_value"] / last_ebitda,
    }

    # --- 8. Sensitivity table and ML growth range --------------------------------
    # a) WACC x terminal growth: rows = WACC, columns = growth.
    table = []
    for wacc_step in WACC_STEPS:
        table_row = []
        for growth_step in GROWTH_STEPS:
            value = present_value(cash_flows, wacc + wacc_step, terminal_growth + growth_step,
                                  highest_terminal_value)
            table_row.append(value["enterprise_value"] if value is not None else np.nan)
        table.append(table_row)
    result["sensitivity"] = {
        "waccs": [wacc + step for step in WACC_STEPS],
        "growths": [terminal_growth + step for step in GROWTH_STEPS],
        "enterprise_values": table,
    }

    # b) The same DCF with the low and the high growth forecast of the ML model.
    growth_forecast = forecast["growth_forecast"]
    growth_range = {}
    for case in ["growth_low", "growth_high"]:
        path = fade_growth_path(growth_forecast[case], terminal_growth, forecast["forecast_years"],
                                forecast["growth_years"])
        rows = forecast_cash_flows(forecast["base_revenue"], path, drivers)
        case_cash_flows = []
        for row in rows:
            case_cash_flows.append(row["free_cash_flow"])
        # The limit is the same multiple, applied to the EBITDA of this case's last year.
        case_limit = None
        if multiple_limit is not None:
            case_limit = multiple_limit * rows[-1]["ebitda"]
        case_value = present_value(case_cash_flows, wacc, terminal_growth, case_limit)
        growth_range[case] = {"growth_3y": growth_forecast[case], "path": path,
                              "enterprise_value": case_value["enterprise_value"]}
    result["ml_growth_range"] = growth_range
    return result


# ---------------------------------------------------------------------------
# The two football-field bars
# ---------------------------------------------------------------------------

def dcf_bars(inputs, assumptions=None):
    """[DCF bar, DCF-with-ML-growth-uncertainty bar], each a bar dict (see football_field)."""
    names = ["DCF (WACC +/- 1pp, growth +/- 0.5pp)", "DCF with ML growth uncertainty (10%-90%)"]
    result = run_dcf(inputs, assumptions)
    if "error" in result:
        return [market_bars.warning_bar(names[0], result["error"]),
                market_bars.warning_bar(names[1], result["error"])]
    warning = " ".join(result["warnings"]) or None

    # Bar 1: smallest to largest value of the sensitivity table.
    all_values = []
    for table_row in result["sensitivity"]["enterprise_values"]:
        for value in table_row:
            if not np.isnan(value):
                all_values.append(value)
    wacc = result["wacc_parts"]["wacc"]
    growth = result["forecast"]["terminal_growth"]
    explanation = (f"Base case: WACC {wacc:.1%}, terminal growth {growth:.1%}, revenue growth from our ML model. "
                   f"For the range we move the WACC by +/- 1 pp and the terminal growth by +/- 0.5 pp "
                   f"(the sensitivity table on the DCF tab).")
    sensitivity_bar = {"name": names[0], "low": min(all_values), "mid": result["enterprise_value"],
                       "high": max(all_values), "explanation": explanation, "details": result,
                       "warning": warning}

    # Bar 2: low and high growth forecast (min / max, because with negative
    # cash flows more growth can mean a LOWER value).
    low_value = result["ml_growth_range"]["growth_low"]["enterprise_value"]
    high_value = result["ml_growth_range"]["growth_high"]["enterprise_value"]
    growth_range = result["ml_growth_range"]
    explanation = (f"The same DCF, once with the low ({growth_range['growth_low']['growth_3y']:.1%}) and once "
                   f"with the high ({growth_range['growth_high']['growth_3y']:.1%}) 3-year growth forecast of "
                   f"our ML model (10% and 90% quantile).")
    # If the user typed an own growth rate, the base case (mid) can lie outside
    # the ML range: then the bar is stretched to include it.
    mid_value = result["enterprise_value"]
    growth_bar = {"name": names[1], "low": min(low_value, high_value, mid_value), "mid": mid_value,
                  "high": max(low_value, high_value, mid_value), "explanation": explanation,
                  "details": growth_range, "warning": warning}
    return [sensitivity_bar, growth_bar]
