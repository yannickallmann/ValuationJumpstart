# Valuation methods

The package `valuation/` computes the bars of the football field. Every bar is
a range (low, mid, high) of **Enterprise Value (EV)**, the value of the whole
business before debt, in the company's reporting currency.

```python
from valuation.football_field import football_field
bars = football_field("NESN.SW")                       # listed company
bars = football_field(inputs={...})                     # private company, see below
bars = football_field("NESN.SW", assumptions={"equity_risk_premium": 0.06, "terminal_growth": 0.01})
```

```bash
python -m valuation.football_field AAPL NESN.SW         # prints the bars
```

Each bar is a dict `{"name", "low", "mid", "high", "details", "warning"}`. A bar
that cannot be computed has `low = mid = high = None` and a `warning` text.

## Inputs (`inputs.py`)

One plain dict per company. For a listed company `inputs_from_database(ticker)`
reads `companies.csv` (market data, debt, cash, ratios) and
`financials_history.csv` (last 4 fiscal years, **the same rows as the ML
models**: SEC filings for US companies, Yahoo for the others). Using the same
rows keeps the base year of the DCF equal to the base year of the growth
forecast, and the EBITDA equal to the EBITDA the multiples were computed with.

A private company types in at least:

```python
{"name": "Example Machines AG", "sector": "Industrials",
 "industry": "Specialty Industrial Machinery", "region": "Switzerland",
 "revenue_history": [80e6, 90e6, 100e6], "ebitda_history": [12e6, 14e6, 15e6],
 "net_debt": 20e6}
```

`complete_inputs()` fills the rest: D&A, capex and working-capital change in %
of revenue, the tax rate and debt/equity from the **median of the industry**
(of the sector if the industry has fewer than 8 companies), the currency from
the region, and the risk-free rate. Everything filled in is listed in
`inputs["filled_in"]`.

## 52-week range (`market_bars.py`)

    EV = market cap x (price / today's price) + total debt - cash + minority interest

with the lowest, today's and the highest price of the last 52 weeks. At
today's price this is exactly the `enterprise_value` of `companies.csv`.
Scaling today's market cap (instead of price x shares) is correct also for
companies with several share classes, where the share count in the database
covers only one class. Listed companies only.

## EV/EBITDA or EV/Revenue? (`market_bars.choose_multiple`)

Both multiple bars use EV/EBITDA, unless it is not meaningful: the EBITDA of
the last fiscal year (or, for listed companies, of the last twelve months)
is not positive, or the company's own EV/EBITDA is above 100x (EBITDA
unusually low, e.g. write-downs). Then they use EV/Revenue with the revenue
of the last fiscal year, and the bar's warning says why.

## Industry EV/EBITDA (`market_bars.py`)

    EV = peer EV/EBITDA x EBITDA of the last fiscal year

Peers: same industry if there are at least 8 usable companies, else same
sector (`ml.peer_groups.select_peers`); the company itself is excluded.
Low / mid / high = 25% quartile / median / 75% quartile of the peer
multiples. The multiples are "EV today / EBITDA of the last fiscal year", so
they are applied to the company's last fiscal-year EBITDA.

## Adjusted EV/EBITDA, ML (`market_bars.py`)

    EV = (peer median x ML adjustment) x EBITDA of the last fiscal year

From `ml.predict_peer.adjusted_multiple`. Range: the 25%-75% band of the
model's test errors. See [ml_peer_adjustment.md](ml_peer_adjustment.md).

## DCF (`dcf.py`)

    revenue_t      = revenue_t-1 x (1 + growth_t)      growth: ML forecast (3 years), fade to g in years 4-5 (both adjustable)
    EBITDA_t       = revenue_t x EBITDA margin         margin: average of the last 3 fiscal years
    FCF_t          = EBITDA_t - tax rate x EBIT_t - capex_t - increase in NWC_t
    cost of equity = risk-free rate + beta x ERP        beta: ML-adjusted peer unlevered beta, relevered
    beta           = unlevered beta x (1 + (1 - tax) x D/E)
    WACC           = E/(D+E) x cost of equity + D/(D+E) x cost of debt x (1 - tax)
    TV             = FCF_5 x (1 + g) / (WACC - g)
    EV             = sum of FCF_t / (1 + WACC)^t  +  TV / (1 + WACC)^5
    equity value   = EV - net debt - minority interest

| Assumption | Default |
|---|---|
| Equity risk premium | 5.5% |
| Beta of a private company | total beta = ML-adjusted peer beta / correlation with the market (see below) |
| Highest terminal value | EBITDA of the last forecast year x 75% quartile of the peers' EV/EBITDA (see below) |
| Forecast years / years at the ML growth | 5 / 3; in the remaining years the growth fades in equal steps to g (sliders in the app, 5-15 forecast years) |
| Terminal growth g | 2%, but at most the risk-free rate of the currency |
| Risk-free rate | latest 10-year government yield of the reporting currency (USD, CHF, EUR = Germany, GBP), else of the region |
| Cost of debt | interest expense / debt (newest year with both), at least the risk-free rate, at most 15%; without data: risk-free rate + 1.5% |
| D&A, capex, NWC change | % of revenue, 3-year average of the company; capex at most 1.5 x D&A, NWC change between -2% and +3% of revenue (an unusual period is not assumed forever; values typed into the app are not limited) |

**Bar 1 "DCF"**: the EV for every combination of WACC -1, -0.5, 0, +0.5, +1 pp
and g -0.5, -0.25, 0, +0.25, +0.5 pp. Bar = smallest to largest value, mid =
base case. Combinations with WACC - g below 1 pp are left out.

**Bar 2 "DCF with ML growth uncertainty"**: the same DCF with the low (10%
quantile) and high (90% quantile) growth forecast of the ML model.

### Two safeguards

**1. Total beta (private companies only).** Beta only measures the risk that
moves with the whole market. The CAPM ignores the rest (a lost customer, a
failed product), because an investor who owns hundreds of shares hardly feels
it. The owner of a private company cannot spread the risk like that: most of
their money is in this one company, so they carry all of its risk and need a
return for all of it. The "total beta" (Aswath Damodaran) scales the beta up:

    total beta = beta / correlation with the market

The correlation says how much of a company's ups and downs come from the
market. We take it from the peers: `data_pipeline/beta.py` stores the
R-squared of every listed company's beta calculation, correlation = square
root of R-squared, and we use the median of the peers (at least 0.3). Example:
peer beta 0.8, correlation 0.4 -> total beta 2.0. Small companies have a low
correlation, so the adjustment is automatically larger for them. Listed
companies keep the normal beta: their shareholders can diversify.

**2. Limit on the terminal value.** The terminal value stands for all years
after the forecast, and its formula divides by (WACC - g). If that gap is
small (low interest rates, low beta), the value explodes. A simple test: divide
the terminal value by the EBITDA of the last forecast year. That is the
EV/EBITDA the business would have to be sold for in that year. If the formula
says 40x while similar companies trade at 8-15x, it promises a price nobody
pays. So the terminal value may be at most

    EBITDA of the last forecast year x 75% quartile of the peers' EV/EBITDA

(the multiple of the most expensive quarter of the industry peers). For most
companies the formula stays below the limit and nothing changes; when the
limit is used the DCF shows a warning and the DCF tab says so. The limit can
be changed in the sidebar ("Highest terminal value").

**Cross-check (not a bar)**: terminal value = EBITDA of year 5 x industry median
EV/EBITDA. The details also show which EV/EBITDA the Gordon terminal value
implies.

## LBO (`lbo.py`)

    debt at entry   = 5 x EBITDA of the last fiscal year
    equity at entry = entry EV - debt
    each year:        FCF = EBITDA - interest - tax x (EBIT - interest) - capex - increase in NWC
                      100% of FCF repays debt (cash sweep)
    exit (year 5):    exit EV = entry EV / EBITDA_0 x EBITDA_5   (exit multiple = entry multiple)
                      equity at exit = exit EV - remaining debt + cash
    IRR             = (equity at exit / equity at entry)^(1/5) - 1

The operating forecast is the one of the DCF. Interest rate on the LBO debt:
risk-free rate + 4%. For each target IRR, **bisection** finds the highest
entry EV that still gives this IRR (100 halvings between 5x and 100x EBITDA).
Bar: low = price for 25% IRR, mid = 22.5%, high = 20%.

## When a bar has a warning

| Case | Bars affected |
|---|---|
| Bank or insurer | all (EV methods are not meaningful, use P/E or P/B) |
| Private company | 52-week range |
| Last fiscal-year EBITDA not positive | LBO; the multiple bars switch to EV/Revenue (with a note) |
| EBITDA of the last twelve months not positive, or own EV / EBITDA above 100x | the multiple bars switch to EV/Revenue (with a note) |
| Average EBITDA margin of the last 3 years not positive | both DCF bars |
| WACC - g below 1 pp | both DCF bars |
| Company cannot carry 5x EBITDA of debt | LBO |
| Any other missing number | the bar of that method ("Could not be computed: ...") |

## Known limitations

- No size premium table: a first version added 1-3% to the cost of equity of
  small companies (published size premia, e.g. Kroll / Duff & Phelps). We
  replaced it on 16 Nov 2026 by the two safeguards above, which need no
  hand-made table: the total beta for private companies and the limit on the
  terminal value. A small LISTED company still gets the plain CAPM.
- The DCF is conservative compared with today's market: for 178 random
  companies the median DCF is about half of the market enterprise value. With
  a WACC around 9-10% and 2% terminal growth a DCF gives about 8x EBITDA; the
  market pays about 13.6x. We did not tune the assumptions to match the market.
- In low-rate currencies (CHF) the cost of equity can be very low (Nestle
  3.5%: risk-free 0.6% + beta 0.53 x 5.5%), which makes the DCF high and very
  sensitive to the WACC. The peer betas are measured against each region's
  own index.
- The FCF uses the working-capital change in % of revenue (not of the revenue
  increase), as in the data pipeline.
- The LBO has no transaction fees, no minimum cash and no dividends; interest
  is paid on the debt at the start of each year.

## Screener (`screener.py`)

Value investing: buy a good company for less than it is worth. The screener
values all non-financial companies once (`python -m valuation.screener`, about
30 minutes, result in `data/screener.csv`) and the app shows the table.

| Group | Measures |
|---|---|
| Cheap, classic ratios | P/E, EV/EBITDA, EV/Sales, P/B, free cash flow yield |
| Cheap, our models | DCF upside and ML multiple upside: value of the shares according to the model / market cap - 1 |
| Good (quality) | return on assets, EBITDA margin, net debt / EBITDA (low is good), ML revenue growth forecast |

Every measure is turned into a rank inside the sector (100 = cheapest or best
of the sector). **Value score** = average rank of the 7 cheapness measures,
**quality score** = average rank of the 4 quality measures. Ranks are used
because raw numbers cannot be compared across industries and because our DCF
is conservative for almost all companies (see the limitations above): the
question is which companies look best compared with similar ones, not whether
the DCF is above the price. A cheap company with a low quality score may be a
"value trap" (cheap for a reason). The table is a snapshot of the database and
a starting point for research, not investment advice.
