# AI notice: Created with the assistance of Claude Code (Anthropic, Claude Opus 5.5).
# Reviewed and adapted by the project team.
"""
tab_multiples.py - the "Multiples" tab: peer median and ML-adjusted peer multiple.

Uses the peer model of the project (ml/predict_peer.py, explained in
docs/ml_peer_adjustment.md). The idea of a "comps" valuation: similar listed
companies (the PEERS) are valued at a certain multiple (e.g. 15x EBITDA), so
our company is probably worth a similar multiple. The model keeps the peer
median as the anchor and adjusts it with a Ridge regression, depending on how
the company differs from its peers (growth, margin, size, debt, ...):

    ML-adjusted peer multiple = peer median x ML adjustment

Because Ridge is a linear formula, the adjustment can be split into one step
per group of features: the WATERFALL chart.

HOW TO READ THIS FILE
    render() builds the tab from top to bottom:
    1. THE PEERS: the switch "Similar companies / Same industry", the peer
       table and the buttons "Edit peers" / "Reset to the ML model's peers" /
       "Business descriptions" (show_peer_section). In edit mode the SAME
       table stays, only its "Use" ticks become clickable, and a company can
       be added. "Business descriptions" opens a small window with the full
       description of every peer (the table only has room for the start).
    2. THE MAP of the most similar companies (show_peer_map). It always shows
       the current peers, the peers the user added (green) and the model's
       peers the user removed (hollow circles).
    3. THE MULTIPLE: the switch EV/EBITDA / EV/Revenue, four key figures
       (peer median, ML-adjusted peer multiple, 50% prediction interval,
       market multiple today) and the waterfall.
    4. Folded boxes: why each peer was chosen (bars), what the ML did for
       this company, how the similar companies were found, how the model
       works in general.
    Then: saving the user's own peers, and small helpers.

THE 50% PREDICTION INTERVAL: in the test of the model (companies it had never
seen, in later years) the real multiple was between the 25% and the 75%
quantile of its errors for half of the companies. So it is a 50% interval,
not an 80% or 95% one (ml/train_peer_models.residual_quantiles).

OWN PEERS: the user's own list is stored in st.session_state["peers"][ticker]
(a list of tickers; no entry = the model's peers, see own_peers in
ui/data.py). app.py hands it to the valuation as assumptions["peer_tickers"],
so the two multiple bars of the football field use the same peers.
While editing, the list being edited is in st.session_state["peer_draft"]
(all rows of the table) and ["peer_draft_off"] (the unticked rows).

OWN DESCRIPTION: the user can rewrite the business description of a listed
company in the Overview tab (see edited_description in ui/data.py). This tab
then finds the peers with that text and says which peers came in and which
dropped out. Only this tab uses the text; the football field keeps our
description, unless the user clicks "Use these peers in the valuation" (they
then become the user's own peers). While the user has own peers, the text is
not used, so this tab and the football field always show the same peers.

The beta (also from this model) is shown later in the DCF tab, and the
conversion of the multiples into an enterprise value happens in the
Football Field tab, so it is done in one place for all methods.
"""

import textwrap

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ml import peer_groups, relative_features
from ui.data import (company_label, edited_description, forget_description, load_peer_report, own_peers,
                     peer_multiple, private_peer_multiple, similarity_settings)
from ui.formatting import fmt_multiple, fmt_pct, is_number
from ui.style import ACCENT, ACCENT_LIGHT, BLUE, BLUE_LIGHT, GREEN, GREY, RED, YELLOW, hint, style_chart

# The two switches: text shown to the user -> value for ml/predict_peer.py.
METRICS = {"EV/EBITDA": "ev_ebitda", "EV/Revenue": "ev_revenue"}
PEER_METHODS = {"Similar companies": "similarity", "Same industry": "industry"}

# Names of the methods in models/peer_models_report.json (for the explanation).
REPORT_NAMES = {
    "similarity": "Similarity peers + Ridge",
    "industry": "Industry peers + Ridge",
}
REPORT_BASELINE = "Baseline: industry peer median (LOO, same year)"

# A median of one or two companies says nothing: the user's list needs at least this many.
MIN_OWN_PEERS = 3

# More peers than this (e.g. a whole sector with "Same industry"): the map shows them
# without numbers, and the bars show only this many of the closest.
MAX_NUMBERED_PEERS = 30

PREDICTION_INTERVAL_HELP = (
    "How far off our model typically is. We tested it on companies it had never seen, in later "
    "years: for half of them the real multiple was inside this interval, for a quarter it was "
    "below and for a quarter above (25% and 75% quantile of the test errors). So it is a 50% "
    "interval, not an 80% or 95% one: those would be much wider.")


def render(company):
    """Fill the Multiples tab. company: the chosen company (dict, see ui/pick_company.py)."""
    st.subheader("Peer multiples (machine learning)")
    hint("What the market pays for similar companies (the peers), adjusted by our ML model to how "
         "this company differs from them.")

    ticker = company["ticker"]
    chosen_peers = own_peers(ticker)          # None = the model's peers
    editing = st.session_state.get("peer_edit") == ticker
    # The description the user wrote in the Overview tab (None = ours). Not used with own
    # peers, and a private company has its text in its inputs already.
    description = None
    if company.get("private_inputs") is None and chosen_peers is None:
        description = edited_description(ticker)

    # 1. Which multiple. Its switch sits further down (under the peers and the map),
    #    but the peers depend on it, so we read the last choice here.
    metric = METRICS.get(st.session_state.get("multiple_metric"), "ev_ebitda")

    # 2. The peer switch. A "segmented control" shows the options as joined
    #    buttons; required=True: one option is always chosen. With the user's
    #    own peers the switch has no effect, so we grey it out.
    col_peers, _ = st.columns(2)
    peers_label = col_peers.segmented_control(
        "Peers", list(PEER_METHODS), default="Similar companies", required=True, key="peer_method",
        disabled=chosen_peers is not None,
        help="Similar companies: the companies whose business description and figures are closest to "
             "this one (what our model uses). Same industry: the classic way, all companies of the same "
             "industry (or of the same sector, if the industry has fewer than 8 companies).",
    )
    peer_method = PEER_METHODS.get(peers_label, "similarity")       # safety net: the default

    # 3. The peer multiple with the peers shown (the user's own or the model's).
    try:
        if chosen_peers is None:
            result = multiple_for(company, metric, peer_method, None, description)
        else:
            # Own peers: the model's default method (the same as in the football
            # field), but the median and the adjustment use the user's peers.
            result = multiple_for(company, metric, None, tuple(chosen_peers))
    except ValueError as error:
        st.warning(f"We could not compute a peer multiple for this company: {error}")
        show_multiple_switch()            # so the user can still switch to the other multiple
        return

    # 4. What the model itself would pick (to mark the peers the user added or removed),
    #    and the similarity search of all companies (for the map and the similarity column).
    if chosen_peers is None:
        model_result = result
    else:
        model_result = multiple_for(company, metric, None)
    model_tickers = tickers_of(model_result["peers"])
    map_result = similarity_search(company, metric, description)
    distances, text_weight, has_description = distances_to_all(company, map_result, metric)

    # 5. The notes above the peers.
    show_warnings(result, metric)
    if chosen_peers is not None:
        show_own_peers_note(company, result, model_result)
    if description is not None:
        show_description_effect(company, result, metric, peer_method)

    # 6. The peers: table and buttons (the same table in edit mode).
    current, numbers = show_peer_section(company, result, metric, editing, distances)

    # 7. The map of the most similar companies, with the current peers.
    show_peer_map(company, map_result, distances, text_weight, has_description, current, numbers,
                  model_tickers, model_result["peer_method"], metric)

    # 8. The multiple: switch, key figures and waterfall.
    show_multiple_switch()
    if editing:
        hint("The figures below still use the peers from before your edit. Click Done to update them.")
    if result["peer_count"] == 0:
        st.warning("None of the peers has a usable multiple, so there is nothing to show. "
                   "Add other companies with \"Edit peers\" above.")
    else:
        show_key_figures(result)
        show_waterfall(result)

    # 9. The folded explanations.
    show_distance_bars(company, current, numbers, distances, text_weight, has_description)
    if result["peer_count"] > 0:
        show_ml_story(company, result, metric, chosen_peers is not None)
        show_similarity_story(company, result, metric, chosen_peers is not None)
    show_explanation(metric, result["peer_method"])


def multiple_for(company, metric, peer_method, peer_tickers=None, description=None):
    """The peer multiple of the company: from the database for a listed company, from
    the typed-in figures for a private one (its company dict has "private_inputs").
    description: None (our description) or the user's text (listed companies only)."""
    if company.get("private_inputs") is not None:
        return private_peer_multiple(company["private_inputs"], metric, peer_method, peer_tickers)
    return peer_multiple(company["ticker"], metric, peer_method, peer_tickers, description)


def similarity_search(company, metric, description):
    """The similarity search of the model (with the same description), or None if it fails.
    Its "similarity_map" has the text and the financial distance of every possible peer."""
    try:
        return multiple_for(company, metric, "similarity", None, description)
    except ValueError:
        return None


@st.cache_data(show_spinner=False)
def usable_peers(metric):
    """All companies that can be a peer for this multiple (the same list the model uses),
    one row per ticker, with the figures shown in the peer table.
    The multiple is today's enterprise value / the value of the last fiscal year."""
    context = relative_features.get_context()
    universe = peer_groups.peer_universe(context["companies"], metric)
    columns = ["ticker", "name", "region", "sector", "industry", metric, "ebitda_margin",
               "revenue_growth_1y", "revenue_usd", "business_summary"]
    columns = [column for column in columns if column in universe.columns]
    universe = universe[columns].drop_duplicates("ticker")
    return universe.set_index("ticker")


# ---------------------------------------------------------------------------
# 1. The peers
# ---------------------------------------------------------------------------

def show_warnings(result, metric):
    """Warnings of the model, plus a hint to switch to EV/Revenue for loss-makers."""
    for warning in result.get("warnings") or []:
        st.warning(warning)
    # Only when the model itself recommends EV/Revenue (negative EBITDA), not
    # e.g. for banks, where no EV multiple fits.
    # Careful: we recognise that warning by its words "EV/Revenue instead" (the text of
    # adjusted_multiple in ml/predict_peer.py). If that text is reworded there, this tip
    # silently disappears, so change both places together.
    if metric == "ev_ebitda" and any("EV/Revenue instead" in w for w in result.get("warnings") or []):
        st.info("Tip: switch to **EV/Revenue** below the map. It also works when the EBITDA is negative.")


def show_own_peers_note(company, result, model_result):
    """Says clearly that the user's own peers are used, and what the model suggested."""
    names = []
    for peer in model_result["peers"][:3]:
        names.append(peer["name"])
    text = (f"You use your own peers ({result['peer_count']} companies): median "
            f"{fmt_multiple(result['peer_median'])}, ML-adjusted peer multiple "
            f"{fmt_multiple(result['adjusted'])}. The ML model's peers ({', '.join(names)}, ...) give "
            f"{fmt_multiple(model_result['peer_median'])} and {fmt_multiple(model_result['adjusted'])}. "
            f"The football field uses your peers too.")
    if company.get("private_inputs") is None and edited_description(company["ticker"]) is not None:
        text += " Your own business description is not used while you use your own peers."
    st.info(text)


def show_description_effect(company, result, metric, peer_method):
    """Which peers the user's business description (Overview tab) brought in and which
    dropped out, compared with our description. Two buttons: back to our description,
    or keep these peers for the valuation."""
    original = multiple_for(company, metric, peer_method)          # with our description
    new_tickers = tickers_of(result["peers"])
    old_tickers = tickers_of(original["peers"])
    came_in = []
    for peer in result["peers"]:
        if peer["ticker"] not in old_tickers:
            came_in.append(peer["name"])
    dropped = []
    for peer in original["peers"]:
        if peer["ticker"] not in new_tickers:
            dropped.append(peer["name"])

    if came_in or dropped:
        text = (f"**With your description:** +{len(came_in)} new ({names_text(came_in)}), "
                f"{len(dropped)} dropped ({names_text(dropped)}).")
    else:
        text = "**With your description:** the same peers."
    # Compare the multiples as they are shown (one decimal), so we never write "14.9x instead of 14.9x".
    new_text = fmt_multiple(result["adjusted"])
    old_text = fmt_multiple(original["adjusted"])
    if new_text == old_text:
        text += f" ML-adjusted peer multiple unchanged at {new_text}."
    else:
        text += f" ML-adjusted peer multiple {new_text} instead of {old_text}."
    text += " Only this tab uses your text; the football field keeps our description."
    st.info(text)

    col_back, col_use = st.columns(2)
    col_back.button("Back to the original description", key="description_back", icon=":material/undo:",
                    on_click=forget_description, args=(company["ticker"],), width="stretch")
    if came_in or dropped:
        use = col_use.button("Use these peers in the valuation", key="description_peers_use", width="stretch",
                             help="They then also go into the two multiple bars of the football field, "
                                  "as your own peers (you can edit them below).")
        if use:
            save_own_peers(company, new_tickers, metric)
            st.rerun()


def show_peer_section(company, result, metric, editing, distances):
    """The peer table and its buttons. In edit mode the SAME table is shown (same
    columns, same look); only the "Use" ticks can be clicked, and a company can be added.

    Returns (current, numbers): the tickers of the peers in use right now (in edit
    mode: the ticked rows) and {ticker: row number}, for the map and the bars."""
    ticker = company["ticker"]
    universe = usable_peers(metric)

    # 1. The rows of the table: the peers of the result, or the list being edited.
    if editing:
        rows = list(st.session_state.get("peer_draft", []))
        unticked = list(st.session_state.get("peer_draft_off", []))
        round_number = st.session_state.get("peer_editor_round", 0)
        table_key = f"peer_editor_{ticker}_{round_number}"
        st.markdown("**Peers** (editing: untick a company to remove it, or add one below the table)",
                    help="Click Done to use your list here and in the two multiple bars of the football "
                         "field. The map below already shows your list.")
    else:
        rows = tickers_of(result["peers"])
        unticked = []
        table_key = f"peer_table_{ticker}"
        st.markdown(f"**Peers** ({result['peer_count']} companies, group: {result['peer_group']})",
                    help="Please check whether the peers make sense to you: our search sometimes picks a "
                         "company that uses similar words but does a different business. If so, click "
                         "Edit peers.")

    # 2. The table. A data editor in both modes, so it looks exactly the same.
    table = peer_table(rows, unticked, universe, distances, result["metric_name"], metric)
    edited = show_table(table, result["metric_name"], table_key, editing)
    current = []
    unticked_now = []
    for row in edited.to_dict("records"):
        if row["Use"]:
            current.append(row["Ticker"])
        else:
            unticked_now.append(row["Ticker"])
    numbers = {}
    for number, row_ticker in enumerate(rows, start=1):
        numbers[row_ticker] = number

    # 3. The buttons in one row: the main button on the left, then "Reset", then
    #    (in edit mode) the search box to add a company.
    #    A horizontal container puts each button only as wide as its text, so no text is cut.
    button_row = st.container(horizontal=True, vertical_alignment="bottom")
    col_main = button_row.container(width="content")
    col_reset = button_row.container(width="content")
    col_texts = button_row.container(width="content")
    col_pick = button_row.container(width="stretch")
    col_add = button_row.container(width="content")
    reset_help = "Forget your changes and use the peers our ML model picks."
    if not editing and own_peers(ticker) is None:
        reset_help = "You use the ML model's peers already."
    reset = col_reset.button("Reset to the ML model's peers", key="peer_reset", help=reset_help,
                             disabled=not editing and own_peers(ticker) is None)
    if reset:
        remove_own_peers(ticker)
        st.rerun()
    with col_texts:
        show_peer_descriptions(rows, universe)

    if not editing:
        if col_main.button("Edit peers", key="peer_edit_start", icon=":material/edit:"):
            start_editing(ticker, rows)
            st.rerun()
        return current, numbers

    done = col_main.button("Done", type="primary", key="peer_done", icon=":material/check:")
    # Add a company: a searchable list of all companies that can be a peer.
    labels = {}
    for row in universe.reset_index().sort_values("name").to_dict("records"):
        if row["ticker"] != ticker and row["ticker"] not in rows:
            labels[company_label(row)] = row["ticker"]
    new_label = col_pick.selectbox("Add a company", list(labels), index=None, label_visibility="collapsed",
                                   placeholder="Add a company: type a name or a ticker",
                                   key=f"peer_add_{ticker}_{round_number}")
    if col_add.button("+ Add", disabled=new_label is None, key="peer_add_button"):
        st.session_state["peer_draft"] = rows + [labels[new_label]]
        st.session_state["peer_draft_off"] = unticked_now
        st.session_state["peer_editor_round"] = round_number + 1
        st.rerun()

    if done and len(current) < MIN_OWN_PEERS:
        st.warning(f"Please keep at least {MIN_OWN_PEERS} peers. A median of one or two companies "
                   f"does not tell us much.")
    elif done:
        save_own_peers(company, current, metric)
        st.rerun()
    return current, numbers


def show_peer_descriptions(rows, universe):
    """Button "Business descriptions": a small window with the full business description
    of every peer of the table, with its number (as in the table and on the map),
    name and ticker. The table itself stays the same in view and edit mode."""
    with st.popover("Business descriptions", icon=":material/description:"):
        for number, peer_ticker in enumerate(rows, start=1):
            name = peer_ticker
            description = None
            if peer_ticker in universe.index:
                name = universe.loc[peer_ticker, "name"]
                description = universe.loc[peer_ticker].get("business_summary")
            st.markdown(f"**{number}. {name}** ({peer_ticker})")
            if isinstance(description, str) and description.strip():
                # A "$" would start a formula in Streamlit's markdown, so it is escaped.
                st.markdown(description.strip().replace("$", "\\$"))
            else:
                hint("We have no business description for this company.")


def peer_table(rows, unticked, universe, distances, metric_name, metric):
    """The peer table: one row per ticker, with a tick box "Use" and a row number "#"
    (the same number as on the map)."""
    lines = []
    for number, peer_ticker in enumerate(rows, start=1):
        line = {"Use": peer_ticker not in unticked, "#": number, "Company": peer_ticker,
                "Ticker": peer_ticker, "Business": None, "Region": None, "Industry": None,
                metric_name: None, "EBITDA margin": None, "Revenue growth (1y)": None,
                "Revenue (USD bn)": None, "Similarity": None}
        if peer_ticker in universe.index:
            info = universe.loc[peer_ticker]
            line["Company"] = info["name"]
            line["Business"] = short_text(info.get("business_summary"), 70)
            line["Region"] = info["region"]
            line["Industry"] = info["industry"]
            line[metric_name] = info[metric]
            line["EBITDA margin"] = info["ebitda_margin"]
            line["Revenue growth (1y)"] = info["revenue_growth_1y"]
            line["Revenue (USD bn)"] = info["revenue_usd"] / 1e9
        if peer_ticker in distances:
            line["Similarity"] = distances[peer_ticker]["similarity"]
        lines.append(line)
    columns = ["Use", "#", "Company", "Ticker", "Business", "Region", "Industry", metric_name,
               "EBITDA margin", "Revenue growth (1y)", "Revenue (USD bn)", "Similarity"]
    table = pd.DataFrame(lines, columns=columns)
    # Numbers as numbers (an empty cell would otherwise make the whole column text).
    for column in [metric_name, "EBITDA margin", "Revenue growth (1y)", "Revenue (USD bn)", "Similarity"]:
        table[column] = pd.to_numeric(table[column], errors="coerce")
    table["Use"] = table["Use"].astype(bool)
    return table


def show_table(table, metric_name, key, editing):
    """Show the peer table. Outside the edit mode nothing can be changed; in the edit
    mode only the "Use" column. Returns the table with the user's ticks."""
    disabled = True
    if editing:
        disabled = []
        for column in table.columns:
            if column != "Use":
                disabled.append(column)
    return st.data_editor(
        table,
        hide_index=True,
        width="stretch",
        key=key,
        disabled=disabled,
        column_config={
            "Use": st.column_config.CheckboxColumn(
                "Use", width="small", help="Click Edit peers, then untick a company to remove it."),
            "#": st.column_config.NumberColumn("#", width="small", format="%d",
                                               help="The number of the peer on the map."),
            "Business": st.column_config.TextColumn(
                "Business", width="medium",
                help="The start of the business description. Click \"Business descriptions\" below "
                     "the table to read all of it."),
            metric_name: st.column_config.NumberColumn(format="%.1fx"),
            "EBITDA margin": st.column_config.NumberColumn(format="percent"),
            "Revenue growth (1y)": st.column_config.NumberColumn(format="percent"),
            "Revenue (USD bn)": st.column_config.NumberColumn(format="%.1f"),
            "Similarity": st.column_config.ProgressColumn(
                "Similarity", min_value=0, max_value=1, format="%.2f",
                help="1 would mean the same description and the same figures."),
        },
    )


def start_editing(ticker, rows):
    """Switch to the edit mode, starting from the peers shown right now."""
    st.session_state["peer_edit"] = ticker
    st.session_state["peer_draft"] = list(rows)
    st.session_state["peer_draft_off"] = []
    # A new table key, so the table starts fresh with all ticks set.
    st.session_state["peer_editor_round"] = st.session_state.get("peer_editor_round", 0) + 1


# ---------------------------------------------------------------------------
# 2. The map of the most similar companies
# ---------------------------------------------------------------------------

def distances_to_all(company, map_result, metric):
    """The distance of every possible peer to the company, from the similarity search.

    Returns (distances, text_weight, has_description). distances is a dict
    {ticker: {"name", "text_distance", "financial_distance", "text_part",
    "financial_part", "sector_part", "similarity"}}, with the same formula as
    the model (ml/similarity_peers.combine):
        distance = text_weight x text distance + (1 - text_weight) x financial distance
                   + sector penalty (if another sector);   similarity = 1 - distance
    """
    distances = {}
    if map_result is None or not map_result.get("similarity_map"):
        return distances, 0.0, False
    settings = map_result.get("similarity_settings") or similarity_settings(metric)
    candidates = map_result["similarity_map"]
    sectors = usable_peers(metric)["sector"]

    # Without a description, only the figures count (as in the model).
    has_description = False
    for text_distance in candidates["text_distance"]:
        if text_distance > 0:
            has_description = True
    text_weight = settings["text_weight"]
    if not has_description:
        text_weight = 0.0

    for position, peer_ticker in enumerate(candidates["ticker"]):
        text_distance = candidates["text_distance"][position]
        financial_distance = candidates["financial_distance"][position]
        sector_part = 0.0
        if peer_ticker in sectors.index and sectors[peer_ticker] != company.get("sector"):
            sector_part = settings["sector_penalty"]
        text_part = text_weight * text_distance
        financial_part = (1 - text_weight) * financial_distance
        similarity = 1 - (text_part + financial_part + sector_part)
        distances[peer_ticker] = {
            "name": candidates["name"][position],
            "text_distance": text_distance,
            "financial_distance": financial_distance,
            "text_part": text_part,
            "financial_part": financial_part,
            "sector_part": sector_part,
            "similarity": min(1.0, max(0.0, similarity)),
        }
    return distances, text_weight, has_description


def show_peer_map(company, map_result, distances, text_weight, has_description, current, numbers,
                  model_tickers, model_method, metric):
    """Scatter of all possible peers (text distance, financial distance): the model's peers,
    the peers the user added and the model's peers the user removed.
    model_method: "similarity" or "industry" (how the model's peers were chosen)."""
    st.markdown("**The most similar companies on one map**",
                help="Each grey dot is a company of our database. Further left means a more similar "
                     "description, further down more similar figures. Filled circles are the peers in use "
                     "(the number is the row of the table), green ones you added yourself, hollow ones are "
                     "peers of our ML model that you removed. Every company below the dashed line was close "
                     "enough for the model. Move the mouse over a dot for details; double-click the map to "
                     "see all companies.")
    if not distances:
        hint("We could not compute the similarity of the companies, so there is no map.")
        return
    if not has_description:
        hint("The map needs a business description: without one, only the financial figures count.")
        return

    # 1. Sort the companies into four groups.
    universe = usable_peers(metric)
    kept_model, added, removed = [], [], []
    for peer_ticker in current:
        if peer_ticker in model_tickers:
            kept_model.append(peer_ticker)
        else:
            added.append(peer_ticker)
    for peer_ticker in model_tickers:
        if peer_ticker not in current:
            removed.append(peer_ticker)
    highlighted = kept_model + added + removed
    not_on_map = []
    for peer_ticker in current:
        if peer_ticker not in distances:
            not_on_map.append(peer_ticker)

    # 2. The other companies: small grey dots.
    other_x, other_y, other_hover = [], [], []
    for peer_ticker, info in distances.items():
        if peer_ticker in highlighted:
            continue
        other_x.append(info["text_distance"])
        other_y.append(info["financial_distance"])
        industry = universe.loc[peer_ticker, "industry"] if peer_ticker in universe.index else None
        other_hover.append(f"{info['name']} ({peer_ticker})<br>{industry or ''}<br>"
                           f"Similarity {info['similarity']:.2f}")
    figure = go.Figure()
    figure.add_scatter(x=other_x, y=other_y, mode="markers", name="Other companies",
                       marker={"color": GREY, "size": 5, "opacity": 0.4},
                       customdata=other_hover, hovertemplate="%{customdata}<extra></extra>")

    # 3. The peers: numbered like the rows of the table.
    if model_method == "industry":
        model_name, model_role = "Same-industry peers", "Peer of the same industry"
    else:
        model_name, model_role = "Peers of our ML model", "Chosen by our ML model"
    add_peer_points(figure, kept_model, model_name, model_role, distances,
                    numbers, universe, {"color": ACCENT, "size": 18}, "white")
    add_peer_points(figure, added, "Added by you", "Added by you", distances, numbers, universe,
                    {"color": GREEN, "size": 18}, "white")
    add_peer_points(figure, removed, "Removed by you", "Peer of our ML model, removed by you", distances,
                    numbers, universe,
                    {"color": ACCENT_LIGHT, "size": 18, "symbol": "circle-open", "line": {"width": 2}},
                    ACCENT_LIGHT)
    figure.add_scatter(x=[0], y=[0], mode="markers", name=company["name"],
                       marker={"color": YELLOW, "size": 14, "symbol": "star"},
                       hovertemplate=company["name"] + "<extra></extra>")

    # 4. The dashed line: all points with the same distance as the furthest peer of the
    #    similarity search, text_weight x text distance + (1 - text_weight) x financial
    #    distance = furthest.
    #    The sector penalty is left out: the map has only two axes (description and
    #    figures). With the current models the penalty is 0, so the line is exact; if a
    #    retraining chooses a penalty above 0, the line is only an approximation.
    model_peers = map_result["peers"]
    furthest = 0.0
    for peer in model_peers:
        if is_number(peer.get("text_part")) and is_number(peer.get("financial_part")):
            furthest = max(furthest, peer["text_part"] + peer["financial_part"])
    x_max, y_max = 0.1, 0.1                # the furthest company of all, on both axes
    for info in distances.values():
        x_max = max(x_max, info["text_distance"])
        y_max = max(y_max, info["financial_distance"])
    x_cut = furthest / text_weight if text_weight > 0 else x_max         # where the line meets the x axis
    y_cut = furthest / (1 - text_weight) if text_weight < 1 else y_max    # where it meets the y axis
    if 0 < text_weight < 1 and furthest > 0:
        figure.add_scatter(x=[0, x_cut], y=[y_cut, 0], mode="lines", name="How far the model went",
                           line={"color": ACCENT_LIGHT, "dash": "dash", "width": 1.5}, hoverinfo="skip")

    # 5. We zoom in on the corner around the line, but far enough to show every peer.
    #    A double-click on the map shows all companies.
    x_show = 1.8 * x_cut
    y_show = 1.8 * y_cut
    for peer_ticker in highlighted:
        if peer_ticker in distances:
            x_show = max(x_show, distances[peer_ticker]["text_distance"] * 1.1)
            y_show = max(y_show, distances[peer_ticker]["financial_distance"] * 1.1)
    figure.update_layout(height=540, xaxis_title="Text distance (description, 0 = same words)",
                         yaxis_title="Financial distance (figures, 0 = same figures)",
                         xaxis={"range": [-0.03, min(x_max, x_show) * 1.03]},
                         yaxis={"range": [-0.03, min(y_max, y_show) * 1.03]},
                         legend={"orientation": "h", "y": 1.02, "yanchor": "bottom", "x": 0})
    st.plotly_chart(style_chart(figure), width="stretch")
    if not_on_map:
        hint(f"Not on the map (no usable {map_result['metric_name']}): {', '.join(not_on_map)}.")


def add_peer_points(figure, tickers, legend_name, role, distances, numbers, universe, marker, number_colour):
    """One group of peers on the map: numbered circles with a hover text."""
    x_values, y_values, labels, hover_texts = [], [], [], []
    for peer_ticker in tickers:
        if peer_ticker not in distances:
            continue
        info = distances[peer_ticker]
        x_values.append(info["text_distance"])
        y_values.append(info["financial_distance"])
        number = numbers.get(peer_ticker)
        labels.append(str(number) if number is not None else "")
        hover_texts.append(peer_hover(peer_ticker, number, info, universe, role))
    if not x_values:
        return
    # A large group (e.g. a whole sector): smaller circles without numbers, so the map stays readable.
    if len(x_values) > MAX_NUMBERED_PEERS:
        marker = dict(marker)
        marker["size"] = 9
        labels = None
    figure.add_scatter(x=x_values, y=y_values, mode="markers+text", name=legend_name, marker=marker,
                       text=labels, textposition="middle center",
                       textfont={"size": 10, "color": number_colour},
                       customdata=hover_texts, hovertemplate="%{customdata}<extra></extra>")


def peer_hover(peer_ticker, number, info, universe, role):
    """The mouse-over text of a peer on the map: name, sector / industry, the start of its
    business description, its similarity and its role (model's peer, added, removed)."""
    title = f"<b>{info['name']}</b> ({peer_ticker})"
    if number is not None:
        title = f"<b>{number}. {info['name']}</b> ({peer_ticker})"
    lines = [title]
    if peer_ticker in universe.index:
        row = universe.loc[peer_ticker]
        lines.append(f"{row['sector']} / {row['industry']}")
        summary = short_text(row.get("business_summary"), 220)
        if summary:
            for part in textwrap.wrap(summary, 60):
                lines.append(part)
    lines.append(f"Similarity {info['similarity']:.2f} (description distance {info['text_distance']:.2f}, "
                 f"figures distance {info['financial_distance']:.2f})")
    lines.append(f"<i>{role}</i>")
    return "<br>".join(lines)


def show_distance_bars(company, current, numbers, distances, text_weight, has_description):
    """Folded box: stacked bars, description part + figures part (+ sector part) = distance
    of each peer in use. A shorter bar is a closer peer."""
    peers = []
    for peer_ticker in current:
        if peer_ticker in distances:
            peers.append(peer_ticker)
    if not peers:
        return
    # A large group (e.g. a whole sector): only the closest ones, closest first.
    left_out = 0
    if len(peers) > MAX_NUMBERED_PEERS:
        pairs = []
        for peer_ticker in peers:
            pairs.append((1 - distances[peer_ticker]["similarity"], peer_ticker))
        peers = []
        for _, peer_ticker in sorted(pairs)[:MAX_NUMBERED_PEERS]:
            peers.append(peer_ticker)
        left_out = len(pairs) - MAX_NUMBERED_PEERS
    with st.expander("Why each peer was chosen"):
        if left_out:
            hint(f"The {MAX_NUMBERED_PEERS} closest of the {MAX_NUMBERED_PEERS + left_out} peers.")
        if has_description:
            hint(f"The distance to {company['name']}: {text_weight:.0%} from the business description, "
                 f"{1 - text_weight:.0%} from the financial figures. A shorter bar is a closer peer.")
        else:
            hint(f"The distance to {company['name']} from the financial figures (there is no business "
                 f"description). A shorter bar is a closer peer.")
        # The same numbers as in the table and on the map.
        names, text_parts, financial_parts, sector_parts = [], [], [], []
        for peer_ticker in peers:
            info = distances[peer_ticker]
            names.append(f"{numbers.get(peer_ticker, '')}. {info['name'][:34]}")
            text_parts.append(info["text_part"])
            financial_parts.append(info["financial_part"])
            sector_parts.append(info["sector_part"])

        figure = go.Figure()
        if has_description:
            figure.add_bar(y=names, x=text_parts, orientation="h", name="Business description",
                           marker_color=ACCENT, hovertemplate="%{y}<br>Description: %{x:.2f}<extra></extra>")
        figure.add_bar(y=names, x=financial_parts, orientation="h", name="Financial figures",
                       marker_color=BLUE_LIGHT, hovertemplate="%{y}<br>Figures: %{x:.2f}<extra></extra>")
        if max(sector_parts) > 0:
            figure.add_bar(y=names, x=sector_parts, orientation="h", name="Other sector", marker_color=GREY,
                           hovertemplate="%{y}<br>Other sector: %{x:.2f}<extra></extra>")
        figure.update_layout(barmode="stack", height=110 + 34 * len(peers),
                             xaxis_title="Distance to the company (0 = twin)",
                             yaxis={"autorange": "reversed"},       # the first row of the table on top
                             legend={"orientation": "h", "y": 1.02, "yanchor": "bottom", "x": 0,
                                     "traceorder": "normal"})
        st.plotly_chart(style_chart(figure), width="stretch")


# ---------------------------------------------------------------------------
# 3. The multiple: switch, key figures and waterfall
# ---------------------------------------------------------------------------

def show_multiple_switch():
    """The switch EV/EBITDA / EV/Revenue (read at the top of render())."""
    col_metric, _ = st.columns(2)
    col_metric.segmented_control(
        "Multiple", list(METRICS), default="EV/EBITDA", required=True, key="multiple_metric",
        help="EV/EBITDA: enterprise value per unit of EBITDA. EV/Revenue: per unit of revenue; it also "
             "works for companies with a negative EBITDA.",
    )


def show_key_figures(result):
    """Peer median, ML-adjusted peer multiple, its 50% prediction interval and the market multiple of today."""
    col_median, col_adjusted, col_interval, col_market = st.columns(4)
    col_median.metric("Peer median", fmt_multiple(result["peer_median"]),
                      help=f"The middle value of the {result['metric_name']} of the {result['peer_count']} peers.")
    change = None
    if is_number(result["adjusted"]) and is_number(result["peer_median"]) and result["peer_median"]:
        change = result["adjusted"] / result["peer_median"] - 1
    col_adjusted.metric("ML-adjusted peer multiple", fmt_multiple(result["adjusted"]),
                        delta=f"{change:+.1%} vs peers" if change is not None else None,
                        delta_color="off",
                        help="The peer median after our model adjusted it to this company.")
    col_interval.metric("50% prediction interval", f"{fmt_multiple(result['low'])} to {fmt_multiple(result['high'])}",
                        help=PREDICTION_INTERVAL_HELP)
    market_text = fmt_multiple(result.get("actual_multiple"))
    if not is_number(result.get("actual_multiple")):
        market_text = "none"                    # a private company has no share price
    col_market.metric("Market multiple today", market_text,
                      help=f"The {result['metric_name']} the stock market pays for this company today "
                           f"({result.get('basis', '')}).")


def show_waterfall(result):
    """Waterfall chart: from the peer median, step by step, to the ML-adjusted peer multiple."""
    st.markdown("**From the peer median to the ML-adjusted peer multiple**",
                help="Green bars push the multiple up, red bars pull it down. Move the mouse over a bar to "
                     "see what is behind it, or open \"How did the ML adjust the multiple\" below.")
    steps = result["contributions"]                  # [(text, change in x), ...]
    labels = ["Peer median"] + [short_label(text) for text, _ in steps] + ["ML-adjusted<br>peer multiple"]
    values = [result["peer_median"]] + [value for _, value in steps] + [result["adjusted"]]
    measures = ["absolute"] + ["relative"] * len(steps) + ["total"]
    # The mouse-over text of each bar: what it is and its size.
    hover = [f"Median of the {result['peer_count']} peers: {fmt_multiple(result['peer_median'])}"]
    for text, change in steps:
        hover.append(f"{text}: {change:+.2f}x")
    hover.append(f"Peer median + all steps: {fmt_multiple(result['adjusted'])}")

    figure = go.Figure(go.Waterfall(
        x=labels, y=values, measure=measures,
        # Numbers only on the start and the end; the size of each step shows on mouse-over.
        text=[fmt_multiple(values[0])] + [""] * len(steps) + [fmt_multiple(values[-1])],
        textposition="outside",
        customdata=hover,
        hovertemplate="%{customdata}<extra></extra>",
        increasing={"marker": {"color": GREEN}},
        decreasing={"marker": {"color": RED}},
        totals={"marker": {"color": BLUE}},
    ))
    figure.update_layout(yaxis_title=f"{result['metric_name']} (x)", margin={"t": 30},
                         height=420, showlegend=False)
    st.plotly_chart(style_chart(figure), width="stretch")


# ---------------------------------------------------------------------------
# 4. The folded explanations
# ---------------------------------------------------------------------------

def show_ml_story(company, result, metric, uses_own_peers):
    """Folded box: what the ML did for THIS company, step by step with its real numbers."""
    name = company["name"]
    peer_median, adjusted = result["peer_median"], result["adjusted"]
    with st.expander(f"How did the ML adjust the multiple for {name}?"):
        lines = [f"We start from the middle value of the {result['metric_name']} of the "
                 f"{result['peer_count']} peers: **{fmt_multiple(peer_median)}**. Then our model looks at "
                 f"how {name} differs from these peers, one group of figures after the other:", ""]
        for text, change in result["contributions"]:
            lines.append("- " + step_sentence(text, change, result))
        lines.append("")
        if is_number(adjusted) and peer_median:
            change = adjusted / peer_median - 1
            lines.append(f"All steps together give the ML-adjusted peer multiple of **{fmt_multiple(adjusted)}**, "
                         f"which is {fmt_pct(abs(change))} {'above' if change >= 0 else 'below'} the peer "
                         f"median. Because the model is a linear formula, the steps add up exactly (that is "
                         f"the waterfall chart above).")
        if is_number(result.get("actual_multiple")):
            lines.append(f"For comparison: the stock market pays **{fmt_multiple(result['actual_multiple'])}** "
                         f"for {name} today.")
        lines.append("")
        lines.append(test_result_text(metric, result["peer_method"], result.get("region")))
        if uses_own_peers:
            lines.append("")
            lines.append("Note: we tested the model with the peers it picks itself. With your own peers "
                         "the adjustment works the same way, but the test result above applies only "
                         "roughly.")
        st.markdown("\n".join(lines))


def show_similarity_story(company, result, metric, uses_own_peers):
    """Folded box: how the peers of THIS company were found, with the top 3 peers."""
    name = company["name"]
    metrics = result.get("company_metrics") or {}
    own_revenue = 10 ** metrics["log_revenue_usd"] if is_number(metrics.get("log_revenue_usd")) else None
    own_margin = metrics.get("ebitda_margin")

    with st.expander("How were the similar companies found?"):
        lines = []
        if uses_own_peers:
            lines.append(f"You picked these peers yourself. We still compute how similar each one is to "
                         f"{name}, the same way our model does it, so you can see how close they are.")
            lines.append("")
        if result["peer_method"] == "similarity":
            settings = similarity_settings(metric)
            text_share = settings["text_weight"]
            if settings["sector_penalty"] > 0:
                sector_text = (f"A company from another sector is pushed a bit further away (penalty "
                               f"{settings['sector_penalty']:.2f}).")
            else:
                sector_text = "The sector itself plays no extra role, only the description and the figures."
            lines.append(
                f"To find the peers of {name}, we measure for every company in our database how far away "
                f"it is. The distance has two parts: the **business description** (a text model turns each "
                f"description into numbers, and we compare these) counts {text_share:.0%}, and the "
                f"**financial figures** (size, EBITDA margin, growth and debt) count {1 - text_share:.0%}. "
                f"{sector_text} The model then takes the {settings['k']} closest companies. We tuned these "
                f"settings so that the peer median comes as close as possible to the real multiples in "
                f"the past."
            )
            lines.append("")
            lines.append(f"{name} itself: sector {company.get('sector')}, industry {company.get('industry')}, "
                         f"revenue {fmt_usd(own_revenue)}, EBITDA margin {fmt_pct(own_margin)}.")
            lines.append("")
            lines.append("The three closest peers:")
            lines.append("")
            for peer in result["peers"][:3]:
                lines.append("- " + peer_sentence(peer, company, own_revenue, own_margin))
            lines.append("")
            lines.append("Similarity = 1 minus the distance, so 1 would be a twin. Text similarity only "
                         "compares the descriptions.")
        else:
            lines.append(
                f"With \"Same industry\" we do it the classic way: all companies of the industry "
                f"{company.get('industry')}. If there are fewer than 8 of them, we take the whole sector "
                f"{company.get('sector')} instead. Here the group is: {result['peer_group']} "
                f"({result['peer_count']} companies). The similarity in the table and the map still show "
                f"how close each of them is. Switch to \"Similar companies\" to see the peers our model "
                f"would pick."
            )
        st.markdown("\n".join(lines))


def show_explanation(metric, peer_method):
    """Short explanation of the model in general, with its test results (folded away)."""
    results = load_peer_report().get(metric, {}).get("company_time_split", {})
    model = results.get(REPORT_NAMES[peer_method], {}).get("overall", {})
    baseline = results.get(REPORT_BASELINE, {}).get("overall", {})
    closer = model.get("closer_than_industry_median_pct")          # in percent, e.g. 57.2
    closer_share = closer / 100 if is_number(closer) else None

    with st.expander("How does the model work in general?"):
        # The test results below are read from the report, so they stay correct after a
        # retraining. Only "about 18,700 company-years" is typed in: the EV/EBITDA rows of
        # the training run (models/peer_models_report.json, "ev_ebitda" -> "rows": 18,678).
        # Please update it when the models are retrained on new data.
        st.markdown(
            f"""
**The peers.** "Similar companies" are the companies whose business
description and financial figures (size, margin, growth, debt) are closest to
the company we value. "Same industry" is the classic choice: all companies of
the same industry.

**The adjustment.** We trained a Ridge regression (a linear formula) on about
18,700 company-years. It learned how far a company's multiple usually sits
above or below its peer median, depending on how the company differs from its
peers: the growth forecast of our growth model, past growth, profitability,
size, debt, investment, risk and the business description. It does not use the
share price, so it also works for private companies.

**How good it is.** We tested it on companies the model had never seen, in
years after its training period. The average error was
**{fmt_multiple(model.get('mae'))}**, against **{fmt_multiple(baseline.get('mae'))}**
for the classic industry median. The adjusted multiple was closer to the real
one than the industry median for **{fmt_pct(closer_share)}** of the companies
(50% would mean no better than the classic way). Most of the gain comes from
choosing better peers. Things like brand, moat or market mood are not in our
data, so the errors stay large, and that is why we always show the 50%
prediction interval: in the test, half of the real multiples were inside it.

Details: `docs/ml_peer_adjustment.md`.
"""
        )


# ---------------------------------------------------------------------------
# Own peers: saving and removing
# ---------------------------------------------------------------------------

def save_own_peers(company, kept, metric):
    """Store the user's list in st.session_state["peers"][ticker] and leave the edit mode.

    If the list is exactly the model's own list, nothing is stored (the model's
    peers stay in use)."""
    ticker = company["ticker"]
    if "peers" not in st.session_state:
        st.session_state["peers"] = {}
    model_peers = tickers_of(multiple_for(company, metric, None)["peers"])
    if set(kept) == set(model_peers):
        st.session_state["peers"].pop(ticker, None)
    else:
        st.session_state["peers"][ticker] = list(kept)
    st.session_state["peer_edit"] = None


def remove_own_peers(ticker):
    """Forget the user's list: the model's peers are used again."""
    if "peers" not in st.session_state:
        st.session_state["peers"] = {}
    st.session_state["peers"].pop(ticker, None)
    st.session_state["peer_edit"] = None


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def tickers_of(peers):
    """The tickers of a peer list (list of dicts), in the same order."""
    tickers = []
    for peer in peers:
        tickers.append(peer["ticker"])
    return tickers


def short_text(text, length):
    """The start of a text, cut after a whole word, e.g. 'Apple Inc. designs, manufactures ...'.
    None if there is no text."""
    if not isinstance(text, str) or not text.strip():
        return None
    text = text.strip()
    if len(text) <= length:
        return text
    return text[:length].rsplit(" ", 1)[0] + " ..."


def short_label(text):
    """Short bar name for the waterfall, e.g. 'growth: lower forecast ...' -> 'Growth'."""
    if text.startswith("typical gap"):
        return "Sector / region"
    if text.startswith("business description"):
        return "Business description"
    return text.split(":")[0].strip().capitalize()


def moved_text(change):
    """How a step changed the multiple, e.g. 'This lowered the multiple by 0.82x.'"""
    if abs(change) < 0.01:
        return "This hardly changed the multiple."
    direction = "raised" if change > 0 else "lowered"
    return f"This {direction} the multiple by **{abs(change):.2f}x**."


def step_sentence(text, change, result):
    """One step of the waterfall as a sentence, with the real numbers of the model."""
    if text.startswith("typical gap"):
        return (f"**Sector and region.** Companies of the sector {result.get('sector')} (region "
                f"{result.get('region') or 'unknown'}) usually trade a bit "
                f"{'above' if change > 0 else 'below'} the median of their peers. {moved_text(change)}")
    if text.startswith("business description"):
        return (f"**Business description.** Our text model compares the description of the company "
                f"with those of the peers, and the model learned which kinds of business the market "
                f"pays more for. {moved_text(change)}")
    label, details = text.split(":", 1)
    details = details.strip().replace("; ", ", ")
    return f"**{label.capitalize()}.** Compared with its peers: {details}. {moved_text(change)}"


def peer_sentence(peer, company, own_revenue, own_margin):
    """One of the top peers: its similarity and what it has in common with the company."""
    common = []
    if peer.get("industry") == company.get("industry"):
        common.append(f"same industry ({peer.get('industry')})")
    elif peer.get("sector") == company.get("sector"):
        common.append(f"same sector, other industry ({peer.get('industry')})")
    else:
        common.append(f"other sector ({peer.get('sector')})")
    revenue = peer.get("revenue_usd")
    if is_number(revenue) and own_revenue:
        size = "similar size" if 0.5 <= revenue / own_revenue <= 2 else "different size"
        common.append(f"{size} (revenue {fmt_usd(revenue)})")
    margin = peer.get("ebitda_margin")
    if is_number(margin) and is_number(own_margin):
        level = "similar" if abs(margin - own_margin) < 0.05 else "different"
        common.append(f"{level} EBITDA margin ({fmt_pct(margin)})")
    text_similarity = peer.get("text_similarity")
    text_part = f", text similarity {text_similarity:.2f}" if is_number(text_similarity) else ""
    similarity = peer.get("similarity")
    similarity_part = f"similarity {similarity:.2f}" if is_number(similarity) else "similarity n/a"
    return f"**{peer['name']}** ({similarity_part}{text_part}): {', '.join(common)}."


def test_result_text(metric, peer_method, region):
    """The test result of the model (from models/peer_models_report.json) as a short text."""
    results = load_peer_report().get(metric, {}).get("company_time_split", {})
    model = results.get(REPORT_NAMES[peer_method], {})
    baseline = results.get(REPORT_BASELINE, {})
    overall, base_overall = model.get("overall", {}), baseline.get("overall", {})
    text = (f"**How good is this?** In our strictest test (companies the model had never seen, in years "
            f"after its training) the adjusted multiple was off by **{fmt_multiple(overall.get('mae'))}** "
            f"on average, the classic industry median by {fmt_multiple(base_overall.get('mae'))}.")
    if region in model and region in baseline:
        text += (f" For companies of the region {region} it was {fmt_multiple(model[region].get('mae'))} against "
                 f"{fmt_multiple(baseline[region].get('mae'))}.")
    return text


def names_text(names):
    """At most 4 company names as text, e.g. 'Mondelez, Kroger, ...' ('none' for an empty list)."""
    if not names:
        return "none"
    text = ", ".join(names[:4])
    if len(names) > 4:
        text += ", ..."
    return text


def fmt_usd(value):
    """Revenue in USD as text, e.g. 'USD 110.3 bn' ('n/a' if missing)."""
    if not is_number(value):
        return "n/a"
    if value >= 1e9:
        return f"USD {value / 1e9:,.1f} bn"
    return f"USD {value / 1e6:,.0f} m"
