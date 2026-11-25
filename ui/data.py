# AI notice: Created with the assistance of Claude Code (Anthropic, Claude Opus 5.5).
# Reviewed and adapted by the project team.
"""
data.py - loads the data and the model results the app needs, with caching.

Streamlit runs the whole app script again after every click (see app.py).
Without caching, the database would be read from disk again each time, which
makes the app slow. The decorator @st.cache_data remembers the result of a
function for each input: the first call (e.g. for "AAPL") computes it, every
later call with the same input gets the saved copy instantly.

The app itself computes nothing: every number comes from the other folders
(data_pipeline/, ml/, valuation/). This file is the one bridge to them.

HOW TO READ THIS FILE
    forget_old_results()      clears the cache when new data or models are on disk
    load_... / fiscal_year_   the database and the fiscal-year figures
    growth_forecast() ...     results of the ML growth model (Growth tab)
    peer_multiple() ...       results of the ML peer model (Multiples tab), the
                              user's own peers and own business description
    valuation_bars()          all bars of the football field (one call per company
                              and set of assumptions)
    default_assumptions()     the baselines of the assumptions (ui/assumptions.py)
    private_...               the same for a private company (typed-in figures)
"""

import json

import pandas as pd
import streamlit as st

import config
from data_pipeline import load_data
from data_pipeline.gdp import GDP_FILE
from ml import growth_features
from ml.peer_groups import fiscal_year_multiples
from ml.predict_growth import inputs_from_database, load_model, predict_growth
from ml.predict_peer import adjusted_multiple, load_bundle
from ml.train_peer_models import MULTIPLE_MODEL_FILE
from valuation import dcf, lbo, market_bars
from valuation import inputs as valuation_inputs
from valuation.football_field import football_field

# Reports of the last training runs (test errors etc.) of the two ML models.
GROWTH_REPORT_FILE = config.PROJECT_ROOT / "models" / "growth_model_report.json"
PEER_REPORT_FILE = config.PROJECT_ROOT / "models" / "peer_models_report.json"

# Files that change with every data update (metadata.json) or retraining (the
# two reports). If one of them changes, all cached results are out of date.
WATCHED_FILES = [config.CURRENT_DIR / "metadata.json", GROWTH_REPORT_FILE, PEER_REPORT_FILE]


def files_version():
    """The last change times of the watched files."""
    return tuple(path.stat().st_mtime if path.exists() else 0.0 for path in WATCHED_FILES)


@st.cache_data
def version_of_cached_results():
    """files_version() at the time the cached results were made. It is cached
    itself, so it is forgotten together with them."""
    return files_version()


def forget_old_results():
    """Forget all cached results if the data or the models changed on disk since
    they were made (e.g. an update or a retraining from the command line while
    the app was running). Without this, the app would show the old data until
    it is restarted. Called at the start of every run of app.py."""
    if version_of_cached_results() != files_version():
        st.cache_data.clear()


@st.cache_data(show_spinner="Loading the company database ...")
def load_companies():
    """All companies of the database (companies.csv), one row per company, sorted by name."""
    companies = load_data.load_companies()
    return companies.sort_values("name").reset_index(drop=True)


@st.cache_data(show_spinner="Loading the fiscal-year figures ...")
def load_fiscal_year_figures():
    """Revenue and EBITDA of the LAST FISCAL YEAR of every company, indexed by ticker.

    Uses fiscal_year_multiples of the peer model (ml/peer_groups.py), so the
    app shows exactly the figures the models work with: columns "revenue",
    "ebitda" (in the reporting currency of the company, the currency of
    enterprise_value) and "multiples_fiscal_year" (the year).
    """
    table = fiscal_year_multiples(
        load_data.load_companies(), load_data.load_multiples_history(), load_data.load_fx()
    )
    return table.set_index("ticker")


def fiscal_year_figures(ticker):
    """(fiscal year, revenue, EBITDA) of the last fiscal year of one company; None if missing."""
    table = load_fiscal_year_figures()
    if ticker not in table.index:
        return None, None, None
    row = table.loc[ticker]
    year = row["multiples_fiscal_year"]
    year = int(year) if pd.notna(year) else None        # NaN (missing) -> None
    return year, row["revenue"], row["ebitda"]


def company_label(company):
    """Text shown in the company list, e.g. "Apple Inc. (AAPL)"."""
    return f"{company['name']} ({company['ticker']})"


@st.cache_data(show_spinner="Forecasting revenue growth ...")
def growth_forecast(ticker):
    """Growth forecast of the ML growth model for a listed company.

    Returns (inputs, result):
        inputs: what the model gets (revenue_history oldest -> newest,
                base_fiscal_year, currency, ...), see ml/growth_features.py
        result: growth_3y, growth_low, growth_high, path, warning, ...,
                see ml/predict_growth.py
    Raises ValueError if the company has no usable revenue in the database.
    """
    inputs = inputs_from_database(ticker)
    return inputs, predict_growth(inputs)


@st.cache_data(show_spinner="Loading the fiscal-year dates ...")
def load_fiscal_year_ends():
    """The end date of the latest reported fiscal year of every company, as the growth
    model sees it (a dict ticker -> date). Same rows as inputs_from_database in
    ml/predict_growth.py: the SEC rows if a company has them, only years with revenue.

    The Growth tab needs the date to line up the analysts' "this fiscal year"
    with our years (e.g. Apple's fiscal year 2026 ended on 26 September 2026).
    """
    # 1. All yearly figures, sorted by date (oldest first).
    history = growth_features.prepare_history(growth_features.load_history())
    # 2. Companies with SEC rows keep only those, the others keep their Yahoo rows.
    sec_tickers = set(history.loc[history["source"] == "SEC", "ticker"])
    use_row = (history["source"] == "SEC") | ~history["ticker"].isin(sec_tickers)
    history = history[use_row & (history["revenue"] > 0)]
    # 3. The newest row of each company.
    newest = history.groupby("ticker").tail(1)
    return dict(zip(newest["ticker"], newest["fiscal_year_end"]))


def latest_fiscal_year_end(ticker):
    """End date (a pandas Timestamp) of the latest reported fiscal year of one company, or None."""
    return load_fiscal_year_ends().get(ticker)


@st.cache_data
def sector_growth(sector):
    """What companies of a sector really grew per year over 3 years, in the training
    data of the growth model: (10% quantile, median, 90% quantile), or None if the
    sector is unknown. Saved in the model file (models/growth_model.joblib)."""
    by_sector = load_model()["sector_growth"]
    if sector not in by_sector.index:
        return None
    low, middle, high = by_sector.loc[sector]
    return float(low), float(middle), float(high)


@st.cache_data
def load_growth_report():
    """The report of the last training run of the growth model (a dict)."""
    with open(GROWTH_REPORT_FILE, encoding="utf-8") as file:
        return json.load(file)


@st.cache_data
def load_gdp_growth():
    """Nominal GDP growth per region and year (IMF, data/gdp_growth.csv, made by
    data_pipeline/gdp.py), or None if the file does not exist yet."""
    if not GDP_FILE.exists():
        return None
    return pd.read_csv(GDP_FILE)


@st.cache_data(show_spinner="Finding peers and adjusting the multiple ...")
def peer_multiple(ticker, metric, peer_method, peer_tickers=None, description=None):
    """Peer median + ML-adjusted multiple for a listed company (ml/predict_peer.py).

    metric: "ev_ebitda" or "ev_revenue".
    peer_method: "similarity" (companies with a similar business description
    and financial profile) or "industry" (same industry, else same sector).
    peer_tickers: None (the model chooses the peers) or a tuple of tickers the
    user chose (see own_peers below). A tuple, not a list, so the cache can
    remember it.
    description: None (the description of our database) or the text the user
    wrote in the Overview tab (see edited_description below). The text is part
    of the inputs, so the cache keeps one result per text.
    Returns the result dict of adjusted_multiple: peer_median, adjusted,
    low, high, actual_multiple, peers, contributions, warnings, ...
    The first call takes a few seconds (the text model is loaded), later
    calls for the same inputs are instant.
    """
    if peer_tickers is not None:
        peer_tickers = list(peer_tickers)
    return adjusted_multiple(ticker, metric=metric, peer_method=peer_method, peer_tickers=peer_tickers,
                             description=description)


@st.cache_data(show_spinner="Finding peers and adjusting the multiple ...")
def private_peer_multiple(private_inputs, metric, peer_method, peer_tickers=None):
    """Like peer_multiple, for a private company: the inputs dict typed into the form
    (ui/private_company.py). The missing figures are filled in first (the same
    complete inputs the football field uses, e.g. the exchange rate to USD)."""
    if peer_tickers is not None:
        peer_tickers = list(peer_tickers)
    complete = valuation_inputs.complete_inputs(private_inputs)
    return adjusted_multiple(inputs=complete, metric=metric, peer_method=peer_method, peer_tickers=peer_tickers)


def own_peers(ticker):
    """The peers the user chose for this company in the Multiples tab (a list of
    tickers), or None if the user keeps the model's peers.

    They are stored in st.session_state["peers"][ticker]; a missing entry
    means "the model's peers".
    """
    chosen = st.session_state.get("peers", {}).get(ticker)
    if chosen is None:
        return None
    return list(chosen)


# ---------------------------------------------------------------------------
# The user's own business description (Overview tab)
# ---------------------------------------------------------------------------
# The user can rewrite the description of a listed company to see whether a
# better text gives better peers. The text is stored in
# st.session_state["descriptions"][ticker]; a missing entry means "our
# description". Only the Multiples tab uses it (the football field keeps ours).

def edited_description(ticker):
    """The description the user wrote for this company, or None if the user did not change ours."""
    if "descriptions" not in st.session_state:
        return None
    return st.session_state["descriptions"].get(ticker)


def description_typed(ticker, original):
    """Called when the user changed the text of the description box (Overview tab).
    original: our description, so a text that is the same again is not stored."""
    text = st.session_state[f"description_{ticker}"]
    if "descriptions" not in st.session_state:
        st.session_state["descriptions"] = {}
    if text.strip() == original.strip():
        st.session_state["descriptions"].pop(ticker, None)
    else:
        st.session_state["descriptions"][ticker] = text


def forget_description(ticker):
    """Button "Back to the original": forget the user's text. The box is removed
    from the memory too, so it is drawn again with our description."""
    if "descriptions" in st.session_state:
        st.session_state["descriptions"].pop(ticker, None)
    st.session_state.pop(f"description_{ticker}", None)


@st.cache_data
def similarity_settings(metric):
    """How the similarity search of the peer model is tuned (from the model file):
    {"text_weight": share of the business description in the distance,
     "sector_penalty": extra distance for another sector, "k": number of peers}."""
    bundle = load_bundle(MULTIPLE_MODEL_FILE, metric, "similarity")
    return dict(bundle["similarity_settings"])


@st.cache_data
def load_peer_report():
    """The report of the last training run of the peer models (a dict)."""
    with open(PEER_REPORT_FILE, encoding="utf-8") as file:
        return json.load(file)


# ---------------------------------------------------------------------------
# The valuation (valuation/): the bars of the football field, DCF and LBO
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def valuation_bars(ticker, assumptions, _progress):
    """All bars of the football field of a listed company (valuation/football_field.py).

    assumptions: dict with the values the user changed (empty dict = the
    defaults), see ui/assumptions.py.
    _progress: function that shows a text for each step while the user waits
    (app.py passes st.write). The underscore tells st.cache_data to ignore
    this argument when it checks whether it already knows the result.
    Returns (bars, error): bars is a list of dicts {"name", "low", "mid", "high",
    "explanation", "details", "warning"}; error is a text if the company cannot
    be valued at all (e.g. no revenue in the database), else None.
    The first call takes some seconds (the database and the ML models are
    loaded); later calls with the same ticker and assumptions are instant.
    show_spinner=False: no extra loading message here, because app.py already
    shows its own status box with the steps.
    """
    try:
        return football_field(ticker, assumptions=assumptions, progress=_progress), None
    except ValueError as error:
        return None, str(error)


@st.cache_data(show_spinner="Loading the database and the ML models (only the first time: about a minute) ...")
def default_assumptions(ticker):
    """The assumptions the valuation uses for this company when the user changes nothing.

    The assumptions window shows them as the starting values of its input boxes.
    Returns None for banks and insurers and for companies without revenue
    (there is nothing to edit for them).
    """
    try:
        inputs = valuation_inputs.complete_inputs(valuation_inputs.inputs_from_database(ticker))
    except ValueError:
        return None
    if inputs["is_bank_or_insurance"]:
        return None
    return assumption_defaults(inputs)


def assumption_defaults(inputs):
    """The default assumptions for completed inputs (listed or private company)."""
    forecast = dcf.operating_forecast(inputs)
    defaults = dict(forecast["drivers"])          # EBITDA margin, D&A, capex, NWC, tax rate
    defaults["terminal_growth"] = forecast["terminal_growth"]
    defaults["start_growth"] = forecast["start_growth"]           # the ML growth forecast
    defaults["forecast_years"] = dcf.FORECAST_YEARS
    # The limit on the terminal value: the 75% quartile of the peers' EV/EBITDA.
    defaults["terminal_multiple_limit"] = market_bars.industry_peer_multiples(inputs, "ev_ebitda")["quartile_high"]
    defaults["growth_years"] = dcf.GROWTH_YEARS
    defaults["equity_risk_premium"] = dcf.EQUITY_RISK_PREMIUM
    defaults["leverage_multiple"] = lbo.LEVERAGE_MULTIPLE
    defaults["target_irr_low_value"] = lbo.TARGET_IRR_LOW_VALUE
    defaults["target_irr_high_value"] = lbo.TARGET_IRR_HIGH_VALUE
    defaults["holding_years"] = lbo.HOLDING_YEARS
    # The beta of the DCF: the ML-adjusted peer beta (a total beta for a private company).
    result = dcf.run_dcf(inputs)
    if "wacc_parts" in result:
        defaults["unlevered_beta"] = result["wacc_parts"]["unlevered_beta"]
        defaults["cost_of_debt"] = result["wacc_parts"]["cost_of_debt"]
    # The rest of the discount rate and the LBO financing.
    defaults["risk_free_rate"] = inputs["risk_free_rate"]
    defaults["debt_to_equity"] = inputs["debt_to_equity"]
    defaults["lbo_interest_rate"] = inputs["risk_free_rate"] + lbo.DEBT_SPREAD
    defaults["cash_sweep"] = lbo.CASH_SWEEP
    defaults["lbo_exit_multiple"] = None          # None = the fund sells at the multiple it paid
    return defaults


# ---------------------------------------------------------------------------
# Private company (typed in by the user, see ui/private_company.py)
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def private_valuation_bars(private_inputs, assumptions, _progress):
    """Like valuation_bars, for the inputs dict of a private company. Returns (bars, error)."""
    try:
        return football_field(inputs=private_inputs, assumptions=assumptions, progress=_progress), None
    except ValueError as error:
        return None, str(error)


@st.cache_data(show_spinner="Loading the database and the ML models (only the first time: about a minute) ...")
def private_default_assumptions(private_inputs):
    """Like default_assumptions, for the inputs dict of a private company."""
    return assumption_defaults(valuation_inputs.complete_inputs(private_inputs))


@st.cache_data
def completed_private_inputs(private_inputs):
    """The inputs with everything that was filled in from the industry medians."""
    return valuation_inputs.complete_inputs(private_inputs)

