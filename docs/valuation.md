# Valuation methods

The package `valuation/` computes the bars of the football field. Every bar is
a range (low, mid, high) of **enterprise value (EV)** in the company's reporting
currency. `football_field(ticker)` (or `football_field(inputs={...})` for a
private company, with an optional `assumptions` dict of own values) returns the
bars as dicts `{"name", "low", "mid", "high", "explanation", "details",
"warning"}`; `python -m valuation.football_field AAPL NESN.SW` prints them. A
bar that cannot be computed has no values and a warning that says why; a data
error in one method never stops the other bars.

| # | Bar | Low | Mid | High |
|---|---|---|---|---|
| 0 | 52-week trading range | EV at the 52-week low | EV today | EV at the 52-week high |
| 1 | Industry multiple | 25% quartile of the peers x base | median x base | 75% quartile x base |
| 2 | Adjusted multiple (ML) | low end of the 50% interval x base | ML-adjusted multiple x base | high end x base |
| 3 | DCF | smallest EV of the sensitivity table | base case | largest EV of the table |
| 4 | DCF with ML growth uncertainty | DCF at the 10% growth quantile | base case | DCF at the 90% quantile |
| 5 | LBO | highest price for a 25% IRR | 22.5% IRR | 20% IRR |
| 6 | Analyst price targets | lowest target | median target | highest target |

"Base" is the EBITDA of the last fiscal year, or its revenue when EV/Revenue is
used. Bars 0, 1, 2 and 6 are in `market_bars.py`, 3 and 4 in `dcf.py`, 5 in
`lbo.py`.

## Inputs (`inputs.py`)

All methods start from one dict per company. For a listed company
`inputs_from_database(ticker)` reads `companies.csv` (market data, debt, cash,
minority interest, 3-year ratios) and the last four fiscal years of
`financials_history.csv`: **the same rows the ML models use** (SEC filings for
US companies, Yahoo for the others), converted into the reporting currency. So
the DCF starts from the base year of the growth forecast, and the multiples are
applied to the EBITDA they were computed with. Missing debt or cash stops with
an error instead of a guessed zero.

A private company gives at least its name, region, sector, industry, revenue
and EBITDA of the latest year (up to three earlier years are optional), debt and cash. `complete_inputs()` fills the rest and lists it in
`inputs["filled_in"]`: D&A, capex, working-capital change, tax rate and
debt / equity from the **industry median** (sector if fewer than 8 companies
of the industry have a value; financial companies left out), a 25% tax rate if still
missing, the currency from the region, and the latest 10-year government yield
of the currency as risk-free rate.

## Market bars (`market_bars.py`)

**52-week range** (listed companies only), for the low, today's and the high price:

    EV = market cap x (price / today's price) + total debt - cash + minority interest

Scaling the market cap instead of using price x shares is also right for
companies with several share classes, where the share count covers one class.

**EV/EBITDA or EV/Revenue.** Both multiple bars use EV/EBITDA unless the EBITDA
of the last fiscal year is not positive or, for a listed company, the EBITDA of
the last twelve months is not positive or its own EV/EBITDA is above 100x
(EBITDA unusually low). Then both use EV/Revenue and say why. The rule is
fixed and does not follow the switch in the Multiples tab.

**Industry multiple.** Peers are the same industry if at least 8 companies
have a usable multiple, else the same sector; the company itself and financial companies are
excluded. The multiples are "EV today / value of the last fiscal year".

**ML-adjusted multiple.** The median of the most similar companies, adjusted
by the Ridge model for how the company differs from them. The range is the 25%
to 75% quantile of the model's test errors, a 50% prediction interval (see
[ml_peer_adjustment.md](ml_peer_adjustment.md)). Own peers from the Multiples
tab (`assumptions["peer_tickers"]`) replace the peers of both multiple bars.

**Analyst price targets.** The lowest, median and highest 12-month target from
Yahoo Finance (`data_pipeline/analysts.py`), turned into an EV like the
52-week range (target / price on the day of the targets). It is an outside
reference, not one of our methods: a target is a price in a year, not a value
today.

## DCF (`dcf.py`)

    FCF_t          = EBITDA_t - tax x max(EBIT_t, 0) - capex_t - increase in NWC_t
    beta           = unlevered beta x (1 + (1 - tax) x D/E)
    cost of equity = risk-free rate + beta x equity risk premium
    WACC           = E/(D+E) x cost of equity + D/(D+E) x cost of debt x (1 - tax)
    TV             = min( FCF_N x (1 + g) / (WACC - g) ,  EBITDA_N x cap multiple )
    EV             = sum of FCF_t / (1 + WACC)^t  +  TV / (1 + WACC)^N

Revenue grows at the ML forecast in the first years, then in equal steps
towards g (15% with g = 2% gives 15, 15, 15, 10.7, 6.3%). D&A, capex and NWC
change are constant shares of revenue. Growth and EBITDA margin can also be
set for every single year (`growth_path`, `margin_path`, the vertical sliders
in the app); the margin of the last forecast year then also holds for the
terminal value.

| Assumption | Default |
|---|---|
| Revenue growth | ML growth model, 3-year forecast |
| Forecast years / years at the ML growth | 5 / 3 (app: up to 15) |
| EBITDA margin | average of the last 3 fiscal years |
| D&A, capex, NWC change | company's 3-year average in % of revenue; capex at most 1.5 x D&A, NWC change between -2% and +3% |
| Tax rate | company's 3-year effective rate, else industry median, else 25% |
| Terminal growth g | 2%, at most the risk-free rate |
| Risk-free rate | latest 10-year government yield of the reporting currency (EUR: Germany) |
| Equity risk premium | 5.5% |
| Unlevered beta | ML-adjusted peer beta; private company: total beta; no peers: 1.0 |
| Debt / equity | market values today; private company: industry median |
| Cost of debt | interest expense / debt, between the risk-free rate and 15%; no data: risk-free + 1.5% |
| Terminal value cap | 75% quartile of the industry peers' EV/EBITDA |

Every default can be overridden in the `assumptions` dict (constant names in
lower case). Values set by the user are not limited.

**The two bars.** "DCF" covers WACC -1 to +1 pp and g -0.5 to +0.5 pp (a 5 x 5
table; cells with WACC - g below 1 pp are left out). "DCF with ML growth
uncertainty" reruns the DCF with the 10% and 90% growth quantiles.

**Safeguards.**

* **Terminal growth at most the risk-free rate.** The 10-year yield stands for
  the long-run nominal growth of that currency; in Swiss francs (about 0.5%) a
  2% growth forever would be implausible and push WACC - g towards zero.
* **Terminal value cap.** TV / EBITDA_N is the multiple at which the business
  would be sold in year N. It may not exceed what the most expensive quarter
  of the industry peers trades at. Most companies stay below; if the cap is
  used, the DCF shows a warning.
* **Reinvestment limits**, so one unusual year is not repeated forever.
* **Total beta** (private companies). Their owners cannot diversify and carry
  all of the risk. Total beta = beta / correlation with the market; the
  correlation is the square root of the peers' median R-squared from
  `data_pipeline/beta.py`, at least 0.3 (peer beta 0.8, correlation 0.4: 2.0).

**Own WACC.** A WACC typed into the app (`assumptions["wacc"]`) replaces the
computed one; beta, risk premium and the other parts then no longer move the
discount rate. A cross-check (not a bar) values the terminal value at the
industry median EV/EBITDA.

## LBO (`lbo.py`)

Built like a paper LBO in an interview:

    sources and uses   uses    = entry EV + transaction fees (2% of EV)
                       sources = debt (5 x EBITDA of the last fiscal year) + equity of the fund
                       (bought cash-free and debt-free: the old debt is repaid out of the price)
    each year          interest = debt at start of year x (risk-free rate + 4%)
                       taxes    = tax rate x max(EBIT - interest, 0)
                       FCF      = EBITDA - interest - taxes - capex - NWC increase
                       debt repaid = cash sweep x FCF (100% by default, can be set per year);
                       the rest stays as cash; a negative FCF is covered by cash, then borrowed
    exit               exit EV = exit multiple x EBITDA of the exit year (default: entry multiple)
                       equity out = exit EV - debt + cash
    returns            money multiple = equity out / equity in, IRR = multiple^(1/years) - 1
    value creation     equity out - equity in = EBITDA growth x entry multiple
                       + (exit multiple - entry multiple) x exit EBITDA
                       + (debt at entry - net debt at exit) - fees

The operating forecast is the DCF's, including the yearly growth and margins.
How fast the debt falls is a result of the cash flow and the cash sweep, not
an input: a scheduled repayment would change nothing while 100% of the cash
flow is swept anyway. A bisection (100 halvings between the debt and 100x
EBITDA) finds the highest entry EV for each target IRR. Debt multiple,
interest, fees, cash sweep (per year), holding period (3 to 10 years), target
IRRs and exit multiple can be changed. The LBO tab shows debt / EBITDA, net
debt / EBITDA and the interest cover for every year.

## Warnings and financial companies

| Case | Bars affected |
|---|---|
| Financial company (bank, insurer, lender, holding) | all (no values; "use P/E or P/B") |
| Private company | 52-week range, analyst targets |
| EBITDA not positive, or own EV/EBITDA above 100x | multiple bars switch to EV/Revenue; LBO not possible if fiscal-year EBITDA is not positive |
| Fewer than 8 peers | industry multiple |
| 3-year EBITDA margin not positive, or WACC - g below 1 pp | both DCF bars (no DCF) |
| Terminal value cap or reinvestment limit used | both DCF bars (values still shown) |
| 5x EBITDA of debt cannot reach the target IRR | LBO |

For financial companies debt and deposits are raw material, not financing, so EV
and EBITDA mean nothing; their valuation is outside the project.

**Example** (Nestle, CHF bn, data of 20 Dec 2026): 52-week range 237.8 to 285.9
(today 275.8), industry multiple 121.5 to 237.4, ML-adjusted 166.3 to 309.5,
DCF 254.5 to 278.5, DCF with ML growth 215.6 to 325.8, LBO 108.9 to 117.2,
analyst targets 242.2 to 314.2. The computed WACC is 3.0% (risk-free 0.5%), so
the Gordon terminal value would be 22.7x EBITDA; the cap of 13.3x holds in
almost every cell of the table, which keeps the DCF bar narrow.

## Known limitations

- The DCF tends to be below the market. With a WACC of 9 to 10% and 2% growth
  a Gordon terminal value is roughly 8x EBITDA, while the median company in our
  database trades at about 13x. We did not tune the assumptions to the market.
- In low-rate currencies the computed WACC is very low and the DCF rests on the
  cap; the own WACC is the way out.
- No size premium for small listed companies; NWC change in % of revenue, not
  of the revenue increase; the LBO has one debt tranche, no minimum cash and
  no dividends before the exit.

## How we got here

The first DCF added a size premium of 1 to 3% from a published table. We
replaced it with rules that need no hand-made table: the total beta for
private companies, whose owners cannot diversify, and the terminal value cap.
The cap, the limit of terminal growth to the risk-free rate and later the own
WACC all came from companies in low-rate currencies, where WACC - g was so
small that the terminal value implied far higher multiples than any peer
trades at. The analyst bar was added as an outside reference next to the
market's 52-week range, without mixing the analysts' view into our methods.
More in [process_and_learnings.md](process_and_learnings.md).
