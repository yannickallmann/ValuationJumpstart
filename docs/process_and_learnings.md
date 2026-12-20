# Process and learnings

How we built Valuation Jumpstart and what we learned on the way. What each
part does today is in the other files of `docs/`.

## What we set out to build

The idea was a "football field" in one click: pick a listed company (or type
in the figures of a private one) and get a first valuation draft from several
methods side by side. Two parts were meant to go beyond a spreadsheet
template: a machine learning forecast of revenue growth, and peer multiples
that are chosen and adjusted with machine learning instead of taken as a
plain industry median. Everything runs on free data (Yahoo Finance, SEC
EDGAR, FRED, IMF) for US, European and Swiss companies.

## How we worked

**A first version end to end, then one part at a time.** We first built a
thin version of every layer: a data download, a simple growth model, a peer
median with a small adjustment, the valuation bars and an app with
placeholder tabs. Then we improved one part at a time. This showed early
where the weak spots were: the first peer model was barely better than the
industry median, which told us to work on the peers before the model.

**Every change checked by comparing results before and after.** For a new
model or a new data source we compared the test errors against the previous
version and against simple baselines. For changes that should not change any
result (clean-ups, rewriting the code to make it easier to read) the output
had to be identical: the pipeline tables rebuilt from the cache cell by cell,
the model reports and example predictions number by number.

**A fixed set of tests.** The models are always judged on the same strict
test (other companies and later years, see below) and against the same
baselines (sector median, industry median, "last growth continues"). For the
app we kept a fixed list of test companies, each a special case: Apple,
Nestle (low Swiss rates), Unilever (two currencies), PUMA (negative EBITDA),
UBS and JPMorgan (banks), Moderna (loss-making), Atlas Copco (several share
classes) and a company without financials. Every new page was run with all
of them, with Streamlit's test tool and in the browser.

**A rule against small gains.** A more complex method had to be at least 3%
better than the current one on the strict test to replace it. This kept
several interesting experiments out of the app (see the table at the end).

## Data

The first pipeline took everything from Yahoo Finance: the member lists of the
S&P 500/400/600, STOXX Europe 600 and SPI, and per company the profile and
the last four or five annual reports. That was enough for today's multiples
but far too short to train a growth model. We added the full annual history
of US companies from SEC EDGAR (median 17 years), our own beta (60 monthly
returns against the index of the company's region) and 20 years of monthly
prices, which made a historic multiple per company and fiscal year possible.

The universe was skewed: in Europe it only held the large companies of the
STOXX 600, while the US had large, mid and small caps, and the S&P indices
leave out large recent IPOs and companies without profits. We added both
groups with Yahoo's stock screener, which brought the database to about 3,200
companies (3,255 in the current version). At the same time the risk-free
rate became the bond yield of the company's reporting currency.

Data checks grew with every problem we found. Single bad values (a market cap
of 0 from Yahoo) are warnings instead of stopping the update. Duplicate share
classes and second listings are marked, so a company is never its own peer.
The update stops if fewer than 90% of a region's companies have prices,
after we found that Yahoo's bulk price download had silently skipped hundreds
of tickers.

## Machine learning

**Growth model.** Gradient boosting on the company's own figures (past
growth, margins, investment, debt, size, sector, interest rate) forecasts the
average yearly revenue growth of the next three years, with a 10% to 90%
range. An early version
used the region as a feature. Because European and Swiss companies only had
recent Yahoo years, "Switzerland" in fact meant "after COVID", and the model
showed a large offset for Swiss companies. We removed the region feature and
kept the interest rate as a feature (today the rate of the company's
reporting currency). A test input with one year of history gave
a forecast of 71%, so the model now needs at least two years of revenue and
otherwise returns the sector median with a warning. On the strict test it
beats the sector median by about 0.6 pp (10.01 pp against 10.62 pp), but not
for the few Swiss companies, which stay the weak spot.

**Peer models.** The first version took one snapshot of today's multiples
(about 1,850 companies) and adjusted the industry median with a Ridge
regression. The gain was small. Three changes made the difference. First,
panel data: one row per company and fiscal year (about 18,000 EV/EBITDA rows
today) instead of one date, plus EV/Revenue for loss-making companies.
Second, the business description as TF-IDF, compressed with SVD. As a
regression feature it added nothing, but for finding peers it helped a lot.
Third, similarity peers: the 10 to 12 companies closest (12 for EV/EBITDA) in a mix of description
and financial figures (size, margin, growth, debt), instead of the whole
industry. On the strict test the EV/EBITDA error fell from 6.81x (industry
median) to 6.02x (similarity peer median) and 5.90x (with the Ridge
adjustment). For the unlevered beta (one value per company, so only a company
split) the gain is small: 0.227 to 0.207.

**Why simple linear models stayed.** Gradient boosting is slightly more
accurate as the adjustment (5.84x instead of 5.90x), and we also tried a
neural network. We kept Ridge for the multiples because its adjustment can
be split into one bar per feature group, which the app shows as a waterfall
from the peer median to the adjusted multiple. A user can see why the model
moved the multiple and disagree with it. The growth model is the exception:
there boosting was clearly better than Ridge (8.45 pp against 9.69 pp on new
companies), so it stayed.

**A stricter test design.** At first we tested with a company split (the test
companies are not in training). Later we saw that this leaks the market
phase: other companies' rows from the same years tell the model whether
multiples were high or low then. A time split has the opposite leak, the same
companies appear before and after. The main test is now the combination:
train on some companies' years up to 2018, test on the other companies'
years from 2021, and fit everything (text model, scalers, peer weights, model
settings) on the training part only. The same Ridge model scores 5.40x on the
company split and 5.90x on the strict test. The ranking of the methods did
not change, so our choices held, but the first numbers were too optimistic.

## Valuation

The valuation package turns every method into a bar with a low, base and
high value: 52-week range, analyst price targets, industry multiple,
ML-adjusted multiple, DCF, DCF with the ML growth range, and LBO. Most of the
work went into safeguards that keep a mechanical DCF from producing absurd
values. Capex is limited to 1.5 times D&A and the change in working capital
to between -2% and +3% of revenue, so one unusual year is not assumed
forever. Terminal growth is at most the risk-free rate. The terminal value
may not imply more than the 75% quartile EV/EBITDA of the peers, because with
low Swiss rates the Gordon formula can promise prices nobody pays. A size
premium from a published table was replaced by a total beta for private
companies. When a method does not make sense (a bank, negative EBITDA, a
company that cannot carry the LBO debt) the bar is left out with a reason
instead of showing a number.

## The app

The app started as one page with a sidebar and six tabs, one file per tab,
with the Football Field first. It then grew into three paths: a listed
company, a private company typed in by hand, and a screener. Feedback on
these versions led to two larger redesigns. The first added a start page and
a guided flow instead of doing everything from the sidebar. The second made every path the same
three steps (company, assumptions, valuation): every assumption shows its
baseline and its source (ML model, company figures, peers or market
standard), each method tab has sliders for its key assumptions, and the
Football Field comes last. Smaller fixes came from using the app in the
browser, such as radio buttons that were hard to see in the dark theme, or a
server that kept showing old data after an update.

Before handing in, teammates reviewed the app code and an outside review
checked the data and models. Both found real bugs, not only style issues.
SEC revenue was taken from the largest of several revenue tags, which
sometimes included excise taxes or mixed gross and net revenue (Brown-Forman
was 29% too high). Some lenders, brokers and investment holdings were not
recognized as financial companies and were valued with EV multiples. And in
several places a missing value silently became a typed-in number: Yahoo's
summary showed zero debt for 18 companies whose balance sheet has debt, a
missing exchange rate became 1.0 and two test results in the app were typed
in by hand. Each of these now uses the real value, shows a note or stops
with an error, and the models were retrained on the corrected data.

## What we learned

**Leakage hides in the test design.** Duplicate share classes, a company
split that shares the market phase, a time split that shares the companies:
each made the results look better than they are. Only a test on other
companies and later years, with everything fitted on the training part, gave
numbers we trust. Confounders are the same problem in another form:
"Switzerland" meant "recent years" in the growth data, and only the error per
region showed it, not the overall error. We now report the training error
next to the test error, which also shows overfitting at a glance.

**Data quality matters more than model choice.** The largest gains came from
better peers and more data, not from better algorithms. Comparing EV with
the EBITDA of the last twelve months while the features came from fiscal
years turned a helpful model into a harmful one. A silent download gap
removed hundreds of companies without any error. Since then we compare row
counts before and after every data change, not only the errors.

**Baselines first.** An error of 6x EBITDA means nothing on its own. Against
the sector and industry median we saw that the industry median is already
hard to beat, and that choosing good peers (about 12% lower error) matters
far more than the adjustment on top (about 2%).

**Simple, explainable models are enough.** TF-IDF beat sentence embeddings,
Ridge is within a few hundredths of gradient boosting, and the neural network
was worse. For a tool an analyst has to defend, a waterfall that explains the
adjustment is worth more than the last percent of accuracy.

**Keep the app honest about uncertainty.** The growth forecast and the
adjusted multiple come with a range from their test errors, the test results
in the app are read from the model reports, and a missing number is shown as
missing. The DCF is conservative compared with the market, and we left it
that way rather than tuning the assumptions until the bars look right.

## What we tried and dropped

| Tried | Why we dropped it |
|---|---|
| Yahoo as the only source of history | Four or five years are too short to train a growth model; replaced by SEC EDGAR for the US |
| Region as a growth feature | Confounded with time; caused a large offset for Swiss companies |
| Peer model on a one-date snapshot | Too little data; replaced by the panel of all fiscal years |
| Multiples on the EBITDA of the last twelve months | Did not match the fiscal-year features; the model hurt instead of helping |
| Sentence embeddings for the description | Not better than TF-IDF (6.04x against 5.99x on an earlier version of the database) and needs a neural network library |
| Description words as regression features | No gain once the peers already share the description |
| Neural network for the adjustment | Worse than Ridge (6.18x against 5.98x, earlier database) and overfits |
| Learned peer distance (tuned weights, metric learning) | About 1% better at best, below our 3% rule |
| Tuned text settings, industry profile, text-implied multiple | About 1% each, 1.6% together, below our 3% rule |
| Gradient boosting for the peer adjustment | Barely more accurate, but no waterfall to explain it |
| Size premium table in the DCF | Replaced by a total beta for private companies and a limit on the terminal value |
| Screener ranked by our own value and quality scores | Hard to explain; replaced by filters on reported figures |
| Hidden fallback values (zero debt, exchange rate 1.0) | Wrong results without any warning; replaced by real values, notes or errors |
