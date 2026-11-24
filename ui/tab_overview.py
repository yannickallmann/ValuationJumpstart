# AI notice: Created with the assistance of Claude Code (Anthropic, Claude Opus 5.5).
# Reviewed and adapted by the project team.
"""
tab_overview.py - the "Overview" tab: who the company is and its key figures.

The user should see at a glance which company is valued and which numbers go
into the valuation, before looking at the results.

HOW TO READ THIS FILE
    render() draws the tab from top to bottom, in three framed boxes and a text:

    1. COMPANY: ticker, stock exchange, country, region, sector and industry,
       all as key figures (st.metric). Long sector and industry names wrap
       onto a second line (the small CSS block COMPANY_BOX_CSS),
    2. FINANCIALS of the last fiscal year: revenue, EBITDA, EBITDA margin,
       revenue growth. The last fiscal year is the basis of both ML models
       and of the multiples, so the overview shows the same numbers the
       valuation uses (not the "last twelve months" figures),
    3. MARKET figures of today: share price, market capitalisation, net debt
       and enterprise value,
    4. the BUSINESS DESCRIPTION as text, with a button "Edit description". The
       peer model reads this text to find similar companies, so a changed text
       can change the peers in the Multiples tab. Editing works in two steps:
       "Edit description" opens a text box, "Confirm" stores the new text
       (description_typed in ui/data.py), "Cancel" drops it.

Currencies: amounts are in the REPORTING currency of the company (the
currency of its annual report, e.g. EUR for Unilever), the share price in
the TRADING currency (as quoted on the stock exchange, e.g. GBP in London).
"""

import streamlit as st

from ui.data import (description_typed, edited_description, fiscal_year_figures, forget_description,
                     growth_forecast)
from ui.formatting import exchange_name, fmt_money, fmt_pct, is_number, plain_markdown
from ui.style import hint

# Key figures are made for short values and cut long ones with "...". In the
# Company box we let the value wrap onto a second line and make it a little
# smaller, so a name like "Drug Manufacturers - Specialty & Generic" stays readable.
# Only inside the box with the key "overview_company" (Streamlit gives it the
# CSS class "st-key-overview_company").
COMPANY_BOX_CSS = """
<style>
.st-key-overview_company [data-testid="stMetricValue"],
.st-key-overview_company [data-testid="stMetricValue"] * {
    white-space: normal !important; overflow: visible !important; text-overflow: clip !important;
    overflow-wrap: break-word; line-height: 1.3;
}
</style>
"""

PEERS_HELP = ("Our peer model reads this text to find companies with a similar business. Changing the "
              "description can change the peer selection on the Multiples tab.")


def render(company):
    """Fill the Overview tab. company: one row of companies.csv as a dict (see ui/pick_company.py).
    (No title: the name of the company is the title of the whole page, above the tabs.)"""
    show_company(company)
    show_financials(company)
    show_market(company)
    show_description(company)


# ---------------------------------------------------------------------------
# The parts of the tab
# ---------------------------------------------------------------------------

def show_company(company):
    """Box 1: ticker, stock exchange, country and region, then sector and industry."""
    st.markdown(COMPANY_BOX_CSS, unsafe_allow_html=True)
    with st.container(border=True, key="overview_company"):
        st.markdown("**Company**")
        col_ticker, col_exchange, col_country, col_region = st.columns(4)
        col_ticker.metric("Ticker", company["ticker"])
        col_exchange.metric("Stock exchange", exchange_name(company["exchange"]))
        col_country.metric("Country", company["country"])
        col_region.metric("Region", company["region"],
                          help="The region our models use for this company: US, Europe or Switzerland.")
        col_sector, col_industry = st.columns([1, 3])       # sector under ticker, industry from exchange on
        col_sector.metric("Sector", text_or_na(company["sector"]))
        col_industry.metric("Industry", text_or_na(company["industry"]),
                            help="A finer group inside the sector. The Multiples tab can use it to choose "
                                 "the peers.")


def show_financials(company):
    """Box 2: revenue, EBITDA, margin and growth of the last fiscal year (reporting currency)."""
    currency = company["financial_currency"]
    year, revenue, ebitda = fiscal_year_figures(company["ticker"])
    margin = ebitda / revenue if is_number(ebitda) and is_number(revenue) and revenue > 0 else None

    with st.container(border=True, key="overview_financials"):
        st.markdown(f"**Financials** (fiscal year {year or 'n/a'}, {currency})",
                    help="A fiscal year is named after the calendar year in which it ends. The last "
                         "fiscal year is the newest annual report in our data.")
        col_revenue, col_ebitda, col_margin, col_growth = st.columns(4)
        col_revenue.metric("Revenue", fmt_money(revenue))
        col_ebitda.metric("EBITDA", fmt_money(ebitda),
                          help="Earnings before interest, taxes, depreciation and amortisation. We use "
                               "it as the operating profit before investment costs.")
        col_margin.metric("EBITDA margin", fmt_pct(margin),
                          help="EBITDA / revenue: how much of each franc, dollar or euro of sales is "
                               "left as EBITDA.")
        col_growth.metric("Revenue growth", fmt_pct(revenue_growth(company["ticker"]), signed=True),
                          help="How much the revenue grew compared with the fiscal year before.")


def show_market(company):
    """Box 3: share price, market capitalisation, net debt and enterprise value of today."""
    currency = company["financial_currency"]
    net_debt = None
    if is_number(company["total_debt"]) or is_number(company["cash"]):
        # A missing debt or cash value counts as 0, unless both are missing.
        net_debt = ((company["total_debt"] if is_number(company["total_debt"]) else 0)
                    - (company["cash"] if is_number(company["cash"]) else 0))

    with st.container(border=True, key="overview_market"):
        st.markdown(f"**Market** (today, {currency}; share price in {company['trading_currency']})")
        col_price, col_cap, col_debt, col_ev = st.columns(4)
        price = company["price_local"]
        col_price.metric("Share price",
                         f"{company['trading_currency']} {price:,.2f}" if is_number(price) else "n/a",
                         help="The latest share price in our data, in the currency of the stock exchange.")
        col_cap.metric("Market cap", fmt_money(company["market_cap"]),
                       help="Market capitalisation = share price x number of shares, so what the "
                            "market pays for the equity.")
        col_debt.metric("Net debt", fmt_money(net_debt),
                        help="Debt minus cash. A negative number means the company has more cash than debt.")
        col_ev.metric("Enterprise value", fmt_money(company["enterprise_value"]),
                      help="The value of the whole business for shareholders and lenders: market cap "
                           "+ net debt + minority interests. We show every valuation method in our app "
                           "as enterprise value, so this is the number to compare them with.")


def show_description(company):
    """The business description: read-only text with an "Edit description" button.

    1. our description, or the user's own text if there is one,
    2. while editing: a text box with "Cancel" and "Confirm",
    3. otherwise: the text, the button "Edit description" and, if the user's
       own text is in use, a note with a button back to our text.
    """
    ticker = company["ticker"]
    text_key = f"description_{ticker}"              # the text box (read by description_typed)
    editing_key = f"description_editing_{ticker}"   # True while the text box is open

    # 1. Our text and the text shown.
    original = company.get("business_summary")
    if not isinstance(original, str):
        original = ""                       # no description in our database: the user can write one
    own_text = edited_description(ticker)
    shown = original
    if own_text is not None:
        shown = own_text

    st.markdown("**Business description**", help=PEERS_HELP)

    # 2. Editing: the text box starts with the text shown, high enough to show the
    #    whole text without scrolling (about 120 characters fit on one line of 21
    #    pixels; at most 420 pixels, longer texts scroll).
    if st.session_state.get(editing_key):
        if text_key not in st.session_state:
            st.session_state[text_key] = shown
        line_count = len(shown) // 120 + shown.count("\n") + 1
        height = min(max(21 * line_count + 24, 100), 420)
        st.text_area("Business description", key=text_key, height=height, label_visibility="collapsed")
        col_cancel, col_confirm, _ = st.columns([1, 1, 4])
        col_cancel.button("Cancel", key=f"description_cancel_{ticker}", width="stretch",
                          on_click=stop_editing, args=(ticker,))
        col_confirm.button("Confirm", key=f"description_confirm_{ticker}", type="primary", width="stretch",
                           help="Changing the business description might change the peer selection on "
                                "the Multiples tab.",
                           on_click=confirm_description, args=(ticker, original))
        return

    # 3. Read-only text, then the buttons.
    if shown.strip():
        st.markdown(plain_markdown(shown))
    else:
        hint("We have no description of this company. You can write one.")
    col_edit, col_note, col_reset = st.columns([2, 4, 2], vertical_alignment="center")
    col_edit.button("Edit description", key=f"description_edit_{ticker}", icon=":material/edit:",
                    help=PEERS_HELP, on_click=start_editing, args=(ticker,))
    if own_text is not None:
        with col_note:
            hint("You edited this description. The Multiples tab finds the peers with your text.")
        col_reset.button("Back to the original", key=f"description_reset_{ticker}", icon=":material/undo:",
                         type="tertiary", on_click=forget_description, args=(ticker,))


# ---------------------------------------------------------------------------
# The buttons of the description (Streamlit calls these before the next run)
# ---------------------------------------------------------------------------

def start_editing(ticker):
    """Button "Edit description": open the text box with the text shown now."""
    st.session_state[f"description_editing_{ticker}"] = True
    st.session_state.pop(f"description_{ticker}", None)     # filled again with the text shown


def stop_editing(ticker):
    """Button "Cancel": close the text box and drop what was typed."""
    st.session_state[f"description_editing_{ticker}"] = False
    st.session_state.pop(f"description_{ticker}", None)


def confirm_description(ticker, original):
    """Button "Confirm": store the typed text (an empty text means: back to ours), close the box."""
    if st.session_state.get(f"description_{ticker}", "").strip():
        description_typed(ticker, original)
    else:
        forget_description(ticker)
    st.session_state[f"description_editing_{ticker}"] = False


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def text_or_na(value):
    """A text from our database, or 'n/a' if it is missing."""
    if isinstance(value, str) and value.strip():
        return value
    return "n/a"


def revenue_growth(ticker):
    """Revenue growth of the last fiscal year compared with the year before (None if unknown).

    Uses the revenue history of the growth model (the same numbers as the
    chart in the Growth tab).
    """
    try:
        inputs, _ = growth_forecast(ticker)
    except ValueError:
        return None
    history = inputs["revenue_history"]
    if len(history) < 2 or not history[-2] > 0:
        return None
    return history[-1] / history[-2] - 1
