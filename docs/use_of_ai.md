# Use of AI

We wrote the code of this project with Claude Code (Anthropic), an AI coding
assistant. Our group did not type the code by hand. This applies to the whole
repository, including the files that have no AI notice at the top.

## What we did ourselves

We decided what the app should do: which companies it covers, which valuation
methods it shows, what the ML models predict and how we test them, which
default assumptions are sensible and how the app should look and feel. Most of
these decisions came from finance knowledge, from teammates trying the app and
from feedback on earlier versions.

We read the code and the documentation, ran the app on many companies and
compared the results with what we expected from the annual reports and from
market data. When something looked wrong, we traced it back and had it fixed.
Several real problems were found this way, for example revenue figures taken
from the wrong SEC tag, financial companies that were valued like industrial
ones, and debt that was missing for some companies.

We asked for the code to be kept simple enough for us to follow: plain
step-by-step Python with comments, no clever shortcuts. Before and after
larger changes we compared the results, so that a cleaner version did not
quietly change a number.

## Why we worked this way

With an AI assistant we could build far more in the same time than we could
have alone: a data pipeline for about 3,200 companies, two groups of ML
models, several valuation methods and the app around them. Writing every line
ourselves would not have taught us much more about valuation or machine
learning. Deciding what to build, checking the output and understanding it
well enough to explain it did, and we expect to work this way after our
studies.

## Limits

The AI made mistakes, some of them hard to see, and it tends to accept data at
face value. Every number in the app should therefore be read as a first draft.
We are responsible for the content of this project, including the parts we
did not catch.
