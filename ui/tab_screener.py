# AI notice: Created with the assistance of Claude Code (Anthropic, Claude Opus 5.5).
# Reviewed and adapted by the project team.
"""
tab_screener.py - the Screener page: find companies by their figures or by a description.

Everything here comes straight from our company database
(data/current/companies.csv, loaded with ui.data.load_companies). The figure
criteria are plain filters: no model and no score. The description search
reuses the text model of the peer finder (ml/text_features.py), see below.

HOW TO READ THIS FILE
    1. CRITERIA: one entry per criterion (label, unit, starting limits, help).
    2. PAGE_CSS: the look of this page only (cards, the big count).
    3. The numbers: screening_table(), name_filter(), criterion_filter() and
       description_similarity() are plain calculations without boxes on the
       page, so they are easy to test.
    4. The boxes: name_boxes(), description_boxes(), criterion_card(),
       banks_card(), result_count().
    5. The page: render() in numbered steps, then show_result() for the table
       and company_card() for the company the user clicked.

The page:
    1. title and one line
    2. name, region, sector, industry, and a description of the business
       ("we make chocolate and coffee")
    3. the criteria: one card per criterion with a switch (st.toggle) and an
       "at least" and an "at most" box. A switched-off criterion is ignored;
       its boxes stay, greyed out, so the limits are kept for later.
       All cards have the same size; a switched-on card is tinted indigo.
    4. the result: "128 companies match" in big, the button "Change columns",
       the table (click a column title to sort). Nothing is chosen at the
       start. A click on any cell of a row chooses that company: below the
       table a card shows its name, sector, industry and full business
       description, with the button "Value this company".
    5. at the very bottom, folded: "How the screener works"

Description search: every company description was turned into a vector of
50 numbers (TF-IDF + SVD, models/description_vectors.npz). The typed text is
turned into a vector the same way; the cosine similarity of two vectors
(1 = very similar texts, 0 = nothing in common) ranks the companies.

Banks and insurers: enterprise value (EV) and EBITDA mean little for them
(their debt is their raw material, not financing). So the four EV / EBITDA
criteria are empty for banks and insurers, and switching one of them on
leaves them out. All other criteria (P/E, P/B, ROE, ...) work for them.
The card "Leave out banks and insurers" removes them from the result.
"""

import html

import numpy as np
import pandas as pd
import streamlit as st

from ml import text_features
from ui.data import load_companies
from ui.style import ACCENT, GREY, LINE, TEXT, group_title, hint

# ---------------------------------------------------------------------------
# The criteria
# ---------------------------------------------------------------------------
# One entry per criterion:
#   key      name of the column in the screening table (see screening_table below)
#   group    the group it is shown in
#   label    what the user sees, with the unit in brackets. Short, so it fits on one
#            line of a card; the details go into help.
#   unit     "bn" (USD billions), "x" (a multiple), "pct" (typed in percent: 15 = 15%)
#            or "beta" (a plain number)
#   lowest   starting value of the "at least" box when switched on (None = no limit)
#   highest  starting value of the "at most" box (None = no limit)
#   step     the step of the - and + of the boxes
#   help     explanation shown at the (?) of the switch
CRITERIA = [
    # --- Size and valuation ---
    {"key": "market_cap_bn", "group": "Size and valuation", "label": "Market cap (USD bn)",
     "unit": "bn", "lowest": 10.0, "highest": None, "step": 1.0,
     "help": "Market value of all shares, converted to US dollars so that all companies can be compared."},
    {"key": "pe", "group": "Size and valuation", "label": "P/E (x)",
     "unit": "x", "lowest": None, "highest": 20.0, "step": 1.0,
     "help": "Market cap / net income of the last 12 months. Only for companies with a profit."},
    {"key": "pb", "group": "Size and valuation", "label": "P/B (x)",
     "unit": "x", "lowest": None, "highest": 3.0, "step": 0.5,
     "help": "Market cap / book equity. Only for companies with a positive book equity. "
             "The usual multiple for banks and insurers."},
    {"key": "ev_ebitda", "group": "Size and valuation", "label": "EV/EBITDA (x)",
     "unit": "x", "lowest": None, "highest": 12.0, "step": 1.0,
     "help": "Enterprise value / EBITDA of the last 12 months. Only for a positive EBITDA. "
             "Empty for banks and insurers."},
    {"key": "ev_revenue", "group": "Size and valuation", "label": "EV/Revenue (x)",
     "unit": "x", "lowest": None, "highest": 3.0, "step": 0.5,
     "help": "Enterprise value / revenue of the last 12 months. Empty for banks and insurers."},
    # --- Growth and profitability ---
    {"key": "growth_1y", "group": "Growth and profitability", "label": "Revenue growth 1y (%)",
     "unit": "pct", "lowest": 5.0, "highest": None, "step": 1.0,
     "help": "Revenue growth of the last year: revenue of the last fiscal year compared with the year before."},
    {"key": "growth_3y", "group": "Growth and profitability", "label": "Revenue growth 3y (%)",
     "unit": "pct", "lowest": 5.0, "highest": None, "step": 1.0,
     "help": "Average yearly revenue growth over the last 3 fiscal years (CAGR)."},
    {"key": "ebitda_margin", "group": "Growth and profitability", "label": "EBITDA margin (%)",
     "unit": "pct", "lowest": 15.0, "highest": None, "step": 1.0,
     "help": "EBITDA / revenue. Empty for banks and insurers."},
    {"key": "net_margin", "group": "Growth and profitability", "label": "Net margin (%)",
     "unit": "pct", "lowest": 10.0, "highest": None, "step": 1.0,
     "help": "Net income / revenue of the last 12 months."},
    {"key": "roe", "group": "Growth and profitability", "label": "ROE (%)",
     "unit": "pct", "lowest": 15.0, "highest": None, "step": 1.0,
     "help": "Return on equity: net income / book equity."},
    {"key": "roa", "group": "Growth and profitability", "label": "ROA (%)",
     "unit": "pct", "lowest": 5.0, "highest": None, "step": 1.0,
     "help": "Return on assets: net income / total assets."},
    # --- Debt, risk and share price ---
    {"key": "net_debt_ebitda", "group": "Debt, risk and share price", "label": "Net debt / EBITDA (x)",
     "unit": "x", "lowest": None, "highest": 3.0, "step": 0.5,
     "help": "(Debt - cash) / EBITDA. Below 0 means more cash than debt. Only for a positive EBITDA. "
             "Empty for banks and insurers."},
    {"key": "debt_equity", "group": "Debt, risk and share price", "label": "Debt / equity (x)",
     "unit": "x", "lowest": None, "highest": 1.5, "step": 0.5,
     "help": "Total debt / book equity (the equity of the balance sheet, not the market cap)."},
    {"key": "beta", "group": "Debt, risk and share price", "label": "Beta",
     "unit": "beta", "lowest": None, "highest": 1.0, "step": 0.1,
     "help": "How strongly the share moves with the market of its region (1 = like the market). "
             "Our own calculation from the last 5 years of monthly returns."},
    {"key": "below_high", "group": "Debt, risk and share price", "label": "Below 52w high (%)",
     "unit": "pct", "lowest": 20.0, "highest": None, "step": 5.0,
     "help": "How far the share price is below its highest price of the last 52 weeks. "
             "0 = at the high, 30 = 30% below it."},
]
GROUPS = ["Size and valuation", "Growth and profitability", "Debt, risk and share price"]

# The columns the user can choose for the result table (Ticker and Company are always shown).
# Text columns first, then every criterion. COLUMN_LABELS: column -> title in the table.
TEXT_COLUMNS = {"region": "Region", "sector": "Sector", "industry": "Industry"}
COLUMN_LABELS = dict(TEXT_COLUMNS)
CRITERION_OF = {}                                   # column -> its entry in CRITERIA
for criterion in CRITERIA:
    COLUMN_LABELS[criterion["key"]] = criterion["label"]
    CRITERION_OF[criterion["key"]] = criterion
DEFAULT_COLUMNS = ["region", "sector", "market_cap_bn", "pe", "ev_ebitda", "growth_1y"]

# How many of the most similar companies the description search shows at the start.
DEFAULT_MOST_SIMILAR = 25

# ---------------------------------------------------------------------------
# The look of this page (CSS). Every card is a st.container with a key that starts
# with "screen_card_"; Streamlit gives it the class "st-key-screen_card_...", which
# the rules below use, so they touch nothing outside this page.
# ---------------------------------------------------------------------------
PAGE_CSS = f"""
<style>
/* 1. The cards: all the same height (140 px fits a card with its two boxes in Streamlit 1.58 and
   1.67, so the banks card without boxes gets it too), the title always on one line (cut with
   "..." if too long). */
[class*="st-key-screen_card_"] {{ min-height: 140px; transition: background 0.15s, border-color 0.15s; }}
[class*="st-key-screen_card_"] [data-testid="stWidgetLabel"] p,
[class*="st-key-screen_card_"] [data-testid="stCheckbox"] p {{
    white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
}}
/* 2. A switched-on card (its switch is checked): a light indigo tint and frame. */
[class*="st-key-screen_card_"]:has(input[type="checkbox"]:checked) {{
    background: rgba(94, 106, 210, 0.08); border-color: rgba(94, 106, 210, 0.6) !important;
}}
/* 3. The share of companies with data, small at the top right of a card. */
.scr-coverage {{ display: block; text-align: right; white-space: nowrap; font-size: 0.75rem; color: {GREY}; cursor: help; line-height: 22px; }}
/* 4. A little air between the intro line and the first boxes. */
.st-key-screen_intro {{ margin-bottom: 8px; }}
/* 5. The card of the clicked company: a light indigo frame. */
.st-key-screen_chosen {{ background: rgba(94, 106, 210, 0.06); border-color: rgba(94, 106, 210, 0.6) !important; }}
.st-key-screen_chosen p {{ margin-bottom: 4px; }}
/* 6. The big count of the result. */
.scr-hero {{ margin: 24px 0 4px 0; }}
.scr-hero-line {{ display: flex; align-items: baseline; gap: 12px; flex-wrap: wrap; }}
.scr-hero-number {{ font-size: 3.4rem; font-weight: 600; color: {TEXT}; letter-spacing: -0.03em; line-height: 1; }}
.scr-hero-label {{ font-size: 1.15rem; font-weight: 500; color: {TEXT}; }}
.scr-hero-total {{ font-size: 0.9rem; color: {GREY}; }}
.scr-hero-bar {{ height: 3px; background: {LINE}; border-radius: 2px; margin-top: 12px; overflow: hidden; }}
.scr-hero-bar div {{ height: 100%; background: {ACCENT}; border-radius: 2px; transition: width 0.3s; }}
</style>
"""


# ---------------------------------------------------------------------------
# The numbers (plain calculations, no boxes on the page, so they are easy to test)
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def screening_table():
    """One row per company: the name filters and every criterion, in the unit the user sees.

    A figure that makes no sense (e.g. a P/E for a loss, an EV multiple for a
    bank) is left empty (NaN). A company with an empty value never passes a
    criterion that is switched on.
    """
    companies = load_companies()
    # Second share classes (e.g. GOOG next to GOOGL) would show the same company twice.
    companies = companies[companies["is_primary_listing"] == True].reset_index(drop=True)
    is_bank = companies["is_bank_or_insurance"] == True

    table = companies[["ticker", "name", "region", "sector", "industry"]].copy()
    table["is_bank"] = is_bank
    # For the card of the clicked company (not a column of the table).
    table["country"] = companies["country"]
    table["description"] = companies["business_summary"]

    # Market cap, price, net income and debt are all in the same currency (the
    # currency of the annual report), so the ratios below need no conversion.
    market_cap = companies["market_cap"]
    net_income = companies["net_income"]
    revenue = companies["revenue_ttm"].where(companies["revenue_ttm"] > 0)
    has_ebitda = companies["ebitda_ttm"] > 0

    table["market_cap_bn"] = companies["market_cap_usd"] / 1e9

    # P/E only for a profit.
    table["pe"] = market_cap / net_income.where(net_income > 0)

    # P/B: the database has no book equity column, but ROE = net income / book equity,
    # so book equity = net income / ROE (the same two numbers the ROE was made of).
    book_equity = net_income / companies["roe"].where(companies["roe"] != 0)
    table["pb"] = market_cap / book_equity.where(book_equity > 0)

    # EV multiples: not for banks and insurers, not for a negative EV or EBITDA.
    table["ev_ebitda"] = companies["ev_ebitda"].where(has_ebitda & ~is_bank & (companies["ev_ebitda"] > 0))
    table["ev_revenue"] = companies["ev_revenue"].where(~is_bank & (companies["ev_revenue"] > 0))

    # Percent figures are stored as decimals (0.15) and shown in percent (15).
    table["growth_1y"] = companies["revenue_growth_1y"] * 100
    table["growth_3y"] = companies["revenue_cagr_3y"] * 100
    table["ebitda_margin"] = companies["ebitda_margin"].where(~is_bank) * 100
    table["net_margin"] = net_income / revenue * 100
    table["roe"] = companies["roe"] * 100
    table["roa"] = companies["roa"] * 100

    table["net_debt_ebitda"] = companies["net_debt_to_ebitda"].where(has_ebitda & ~is_bank)
    table["debt_equity"] = companies["debt_to_equity"]
    table["beta"] = companies["beta_regression"]

    high = companies["high_52w"].where(companies["high_52w"] > 0)
    table["below_high"] = (1 - companies["price"] / high) * 100

    # Every figure as a plain float (an "object" column would sort like text in the table).
    for criterion in CRITERIA:
        table[criterion["key"]] = pd.to_numeric(table[criterion["key"]], errors="coerce").astype(float)
    return table


def name_filter(table, search, regions, sectors, industries, without_banks):
    """True/False per company: does it fit the name search, region, sector and industry?

    An empty search or list means "no filter".
    """
    keep = table["ticker"].notna()                  # start: every company passes
    if search.strip():
        text = search.strip().lower()
        keep &= (table["name"].str.lower().str.contains(text, regex=False, na=False)
                 | table["ticker"].str.lower().str.contains(text, regex=False, na=False))
    if regions:
        keep &= table["region"].isin(regions)
    if sectors:
        keep &= table["sector"].isin(sectors)
    if industries:
        keep &= table["industry"].isin(industries)
    if without_banks:
        keep &= ~table["is_bank"]
    return keep


def criterion_filter(values, lowest, highest):
    """True/False per company for one switched-on criterion. None = no limit on that side.

    A company without a value does not pass (we cannot say if it fits).
    """
    keep = values.notna()
    if lowest is not None:
        keep &= values >= lowest
    if highest is not None:
        keep &= values <= highest
    return keep


@st.cache_data(show_spinner=False)
def description_similarity(text):
    """How similar every company's description is to the typed text, in percent (0 to 100).

    Returns a Series (index = ticker), or None if the text model is missing or
    it knows none of the words of the text.

    We only reuse ml/text_features.py: description_vector() turns the text into
    the same 50 numbers as the companies (load_company_vectors()). All vectors
    have length 1, so the cosine similarity is simply the dot product (@).
    Cached, so the vectors are loaded and multiplied only once per text.
    """
    vector = text_features.description_vector(text)
    company_vectors = text_features.load_company_vectors()
    if vector is None or company_vectors is None:
        return None
    # A text with only unknown words gives a vector of zeros: similar to nothing.
    if np.abs(vector).sum() == 0:
        return None
    similarity = company_vectors.to_numpy() @ vector
    # Below 0 means "nothing in common" as well; we show it as 0%.
    similarity = np.clip(similarity, 0.0, 1.0) * 100
    return pd.Series(similarity, index=company_vectors.index)


# ---------------------------------------------------------------------------
# The boxes on the page
# ---------------------------------------------------------------------------

def number_format(criterion):
    """How a number is shown in the boxes and the table: '12.0x', '15.0%', '0.85', '10.0'."""
    if criterion["unit"] == "x":
        return "%.1fx"
    if criterion["unit"] == "pct":
        return "%.1f%%"
    if criterion["unit"] == "beta":
        return "%.2f"
    return "%.1f"


def name_boxes(table):
    """Search, region, sector and industry; returns the four choices (empty = all)."""
    col_search, col_region, col_sector, col_industry = st.columns(4)
    search = col_search.text_input("Name or ticker", "", placeholder="e.g. Nestle or NESN")
    regions = col_region.multiselect("Region", sorted(table["region"].dropna().unique()),
                                     placeholder="All regions")
    sectors = col_sector.multiselect("Sector", sorted(table["sector"].dropna().unique()),
                                     placeholder="All sectors")
    # Only the industries of the chosen sectors, so the list stays short.
    industries_to_choose = table["industry"]
    if sectors:
        industries_to_choose = table.loc[table["sector"].isin(sectors), "industry"]
    industries = col_industry.multiselect("Industry", sorted(industries_to_choose.dropna().unique()),
                                          placeholder="All industries")
    return search, regions, sectors, industries


def description_boxes():
    """The description search: the typed text and how many of the most similar companies to show."""
    col_text, col_count = st.columns([4, 1], vertical_alignment="bottom")
    description = col_text.text_input(
        "Describe the business", "", placeholder="e.g. we make chocolate and coffee",
        help="We compare your text with the business description of every company (the same text model "
             "as our peer finder) and rank the companies by similarity. Press Enter to search. "
             "Works with the criteria: we rank only the companies that pass them.")
    how_many = col_count.number_input("Show the most similar", min_value=5, max_value=500,
                                      value=DEFAULT_MOST_SIMILAR, step=5,
                                      disabled=not description.strip())
    return description.strip(), int(how_many)


def card_top(label, switch_key, help_text, share):
    """The top line of a card: the switch on the left, the small "100%" on the right.

    share: the share of companies with data for this card (0 to 1).
    Returns True if the switch is on.
    """
    col_switch, col_share = st.columns([5, 1], gap="small", vertical_alignment="center")
    is_on = col_switch.toggle(label, key=switch_key, help=help_text)
    # A plain HTML "title" is the text the browser shows when the mouse rests on the number.
    col_share.markdown(
        f'<span class="scr-coverage" title="Available for {share:.0%} of the companies in our database.">'
        f'{share:.0%}</span>', unsafe_allow_html=True)
    return is_on


def criterion_card(table, criterion):
    """One criterion: a switch, and an "at least" and an "at most" box.

    The boxes are always there; while the switch is off they are greyed out
    (disabled), so their numbers are kept and switching on again is one click.
    Returns True/False per company, or None if the criterion is switched off.
    """
    key = criterion["key"]
    share = table[key].notna().mean()
    with st.container(border=True, key=f"screen_card_{key}"):
        is_on = card_top(criterion["label"], f"screen_on_{key}", criterion["help"], share)
        # The boxes show plain numbers; the unit is in the label of the switch.
        box_format = "%.2f" if criterion["unit"] == "beta" else "%.1f"
        col_low, col_high = st.columns(2, gap="small")
        lowest = col_low.number_input("at least", value=criterion["lowest"], step=criterion["step"],
                                      format=box_format, key=f"screen_low_{key}",
                                      placeholder="no limit", disabled=not is_on)
        highest = col_high.number_input("at most", value=criterion["highest"], step=criterion["step"],
                                        format=box_format, key=f"screen_high_{key}",
                                        placeholder="no limit", disabled=not is_on)
    if not is_on:
        return None
    return criterion_filter(table[key], lowest, highest)


def banks_card(table):
    """The card "Leave out banks and insurers", in the same look as the criteria. Returns True if on."""
    bank_count = int(table["is_bank"].sum())
    with st.container(border=True, key="screen_card_banks"):
        is_on = card_top("Leave out banks and insurers", "screen_without_banks",
                         "EV/EBITDA, EV/Revenue, EBITDA margin and net debt / EBITDA are empty for banks and "
                         "insurers, so switching one of them on leaves them out anyway.",
                         table["is_bank"].notna().mean())
        hint(f"{bank_count:,} of our companies are banks or insurers ({bank_count / len(table):.0%}).")
    return is_on


def result_count(passing, total):
    """The big count of the result: "128 companies match", the total small next to it, and a thin bar."""
    share = 0
    if total:
        share = passing / total
    word = "companies match"
    if passing == 1:
        word = "company matches"
    st.markdown(
        f'<div class="scr-hero">'
        f'<div class="scr-hero-line">'
        f'<span class="scr-hero-number">{passing:,}</span>'
        f'<span class="scr-hero-label">{word}</span>'
        f'<span class="scr-hero-total">of {total:,} ({share:.0%}), updated as you change the criteria</span>'
        f'</div>'
        f'<div class="scr-hero-bar"><div style="width: {share * 100:.1f}%;"></div></div>'
        f'</div>', unsafe_allow_html=True)


def switch_all_off():
    """Button "Switch all off": every criterion is ignored again (the numbers in the boxes stay)."""
    for criterion in CRITERIA:
        st.session_state[f"screen_on_{criterion['key']}"] = False
    st.session_state["screen_without_banks"] = False


def open_company(ticker):
    """Called when "Value this company" is pressed: switch to the valuation of this company.

    st.session_state remembers values between two runs of the app; the
    app (app.py) then shows the "listed company" flow with this company chosen
    (the same three values as choose_company() in app.py sets, plus the screen).
    """
    st.session_state["screen"] = "listed"
    st.session_state["company_ticker"] = ticker
    st.session_state["listed_step"] = 2             # straight to the assumptions of this company


def how_it_works():
    """The folded explanation at the bottom of the page."""
    with st.expander("How the screener works"):
        st.markdown(
            "Since we already had the database, we added a simple screener on top of it. Switch on the "
            "criteria you care about and set the limits, for example EV/EBITDA at most 12x and a net margin "
            "of at least 10%. The list updates at once. A switched-off criterion keeps its limits (greyed "
            "out), so you can switch it on again later. The criteria only use the reported figures and "
            "market data of our database: there is no model and no score behind them.\n\n"
            "Percent figures are typed in percent (15 means 15%), multiples as x, the market cap in billions "
            "of US dollars. The small number at the top right of a card is the share of our companies that "
            "have data for it. A company without data for a criterion you switched on is left out. Banks and "
            "insurers have no EV/EBITDA, EV/Revenue, EBITDA margin or net debt / EBITDA, because enterprise "
            "value methods don't fit them; use P/E, P/B and ROE for them.\n\n"
            "The description search uses the text model of our peer finder: every business description is "
            "turned into 50 numbers (TF-IDF and SVD), and so is your text. The more two of them point in "
            "the same direction (cosine similarity), the more similar the business. It knows the words of "
            "the company descriptions, so use plain business words (\"chocolate\", \"electric cars\").")


# ---------------------------------------------------------------------------
# The page
# ---------------------------------------------------------------------------

def render():
    """Fill the Screener page."""
    st.markdown(PAGE_CSS, unsafe_allow_html=True)
    st.title("Stock screener")
    table = screening_table()

    # --- 1. One line (the details are folded away at the bottom of the page) -----------
    with st.container(key="screen_intro"):
        hint(f"Find companies in our database of {len(table):,} listed companies by their figures or by a "
             "description of their business. Click a company in the result to read what it does and to "
             "value it.")

    # --- 2. Which companies? (all optional: empty means all) ------------------------------
    search, regions, sectors, industries = name_boxes(table)
    description, how_many = description_boxes()

    # --- 3. The criteria: three cards per row. "Leave out banks and insurers" is the
    #        sixth card of the first group -------------------------------------------------
    active = []                                     # the criteria that are switched on
    keep = table["ticker"].notna()                  # start: every company passes
    without_banks = False
    with st.container(border=True):
        for group in GROUPS:
            group_title(group)
            columns = st.columns(3, gap="small")
            position = 0
            for criterion in CRITERIA:
                if criterion["group"] != group:
                    continue
                with columns[position % 3]:
                    passes = criterion_card(table, criterion)
                position += 1
                if passes is not None:
                    keep &= passes
                    active.append(criterion)
            if group == "Size and valuation":
                with columns[position % 3]:
                    without_banks = banks_card(table)
        anything_on = len(active) > 0 or without_banks
        st.button("Switch all off", on_click=switch_all_off, disabled=not anything_on)
    keep &= name_filter(table, search, regions, sectors, industries, without_banks)

    # --- 4. The description search: rank the companies that pass ----------------------
    found = table[keep].copy()
    passing = len(found)
    similarity = None
    if description:
        similarity = description_similarity(description)
        if similarity is None:
            st.warning("We don't know any word of this description. Try other business words, "
                       "e.g. \"chocolate\" or \"electric cars\".")
    if similarity is not None:
        found["similarity"] = found["ticker"].map(similarity)
        found = found.sort_values("similarity", ascending=False).head(how_many)
    else:
        found = found.sort_values("market_cap_bn", ascending=False)

    # --- 5. The result: the big count, "Change columns" at the top right, the table -----
    col_count, col_columns = st.columns([3, 1], vertical_alignment="bottom")
    with col_count:
        result_count(passing, len(table))
        if similarity is not None:
            hint(f"Showing the {len(found):,} most similar to your description.")
    with col_columns:
        with st.popover("Change columns", width="stretch"):
            chosen = st.multiselect("Columns", list(COLUMN_LABELS), default=DEFAULT_COLUMNS,
                                    format_func=COLUMN_LABELS.get, key="screen_columns",
                                    help="Choose the columns of the table. Switched-on criteria are "
                                         "always shown.")
    if found.empty:
        st.warning("No company matches. Try wider limits, or switch a criterion off.")
    else:
        show_result(found, active, chosen, similarity is not None)

    # --- 6. At the very bottom: how it works ------------------------------------------
    how_it_works()


def show_result(found, active, chosen, with_similarity):
    """The table of the matching companies and, below it, the card of the clicked company.

    chosen: the columns the user picked.
    """
    # 1. Which columns: the user's choice, plus every switched-on criterion
    #    (the user filters on it, so it should see it).
    columns = list(chosen)
    for criterion in active:
        if criterion["key"] not in columns:
            columns.append(criterion["key"])

    # 2. The table keeps the plain numbers; st.column_config only changes how they are
    #    shown ("12.3x", "15.0%"). So a click on a column title sorts by the number,
    #    not alphabetically.
    shown_columns = ["ticker", "name"]
    column_config = {"ticker": st.column_config.TextColumn("Ticker"),
                     "name": st.column_config.TextColumn("Company")}
    if with_similarity:
        shown_columns.append("similarity")
        column_config["similarity"] = st.column_config.NumberColumn(
            "Similarity (%)", format="%.0f%%",
            help="How similar the business description is to your text (cosine similarity).")
    for key in columns:
        shown_columns.append(key)
        if key in TEXT_COLUMNS:
            column_config[key] = st.column_config.TextColumn(TEXT_COLUMNS[key])
        else:
            criterion = CRITERION_OF[key]
            column_config[key] = st.column_config.NumberColumn(criterion["label"], help=criterion["help"],
                                                               format=number_format(criterion))
    shown = found[shown_columns].reset_index(drop=True)

    # 3. The table. "single-cell": a click on any cell chooses its row (the cell gets a
    #    blue frame). There is no marker column and nothing is chosen at the start.
    #    Streamlit then runs the page again and tells us the cell (row position, column).
    #    No key: when the table changes (other criteria), the click is forgotten.
    event = st.dataframe(shown, hide_index=True, width="stretch", height=460, column_config=column_config,
                         on_select="rerun", selection_mode="single-cell")
    st.caption("Click a column title to sort. Figures of the last 12 months or the last fiscal year, "
               "prices of the last update of our database.")

    # 4. Below the table: the clicked company, or a short line while nothing is clicked.
    position = None
    cells = event.selection.get("cells", [])
    if cells and cells[0][0] < len(shown):
        position = cells[0][0]
    if position is None:
        hint("Click a company in the table to read what it does and to value it.")
        return
    ticker = shown.iloc[position]["ticker"]
    company_card(found[found["ticker"] == ticker].iloc[0])


def company_card(row):
    """The card of the clicked company: name, sector and industry, the full business
    description and the button "Value this company". row: one row of the screening table."""
    name = html.escape(str(row["name"]))
    where = []
    for value in [row["sector"], row["industry"]]:
        if isinstance(value, str) and value:
            where.append(value)
    # The home country of the company (e.g. "Ireland" for a company of our Europe region).
    if isinstance(row["country"], str) and row["country"]:
        where.append(row["country"])
    else:
        where.append(row["region"])
    description = row["description"]
    if not isinstance(description, str) or not description.strip():
        description = "We have no business description for this company."
    # A "$" would start a formula in Streamlit's markdown, so it is escaped.
    description = description.strip().replace("$", "\\$")

    with st.container(border=True, key="screen_chosen"):
        col_name, col_button = st.columns([2, 1], vertical_alignment="center")
        with col_name:
            st.markdown(f"<p><b>{name}</b> ({html.escape(row['ticker'])})</p>", unsafe_allow_html=True)
            hint(html.escape(", ".join(where)))
        col_button.button("Value this company", type="primary", on_click=open_company, args=(row["ticker"],),
                          width="stretch", key="screen_value")
        st.markdown(description)
