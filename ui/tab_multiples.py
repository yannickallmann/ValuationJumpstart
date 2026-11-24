# AI notice: Created with the assistance of Claude Code (Anthropic, Claude Opus 5.5).
# Reviewed and adapted by the project team.
"""
tab_multiples.py - the "Multiples (ML)" tab: peer median and ML-adjusted multiple.

Uses the peer model of the project (ml/predict_peer.py, explained in
docs/ml_peer_adjustment.md). The idea of a "comps" valuation: similar listed
companies (the PEERS) are valued at a certain multiple (e.g. 15x EBITDA), so
our company is probably worth a similar multiple. The model keeps the peer
median as the anchor and adjusts it with a Ridge regression, depending on how
the company differs from its peers (growth, margin, size, debt, ...):

    adjusted multiple = peer median x ML adjustment

Because Ridge is a linear formula, the adjustment can be split into one step
per group of features: the WATERFALL chart.

The tab shows:
    1. two switches: the multiple (EV/EBITDA or EV/Revenue) and the peers
       (similar companies or same industry),
    2. four key figures: peer median, ML-adjusted multiple, its range, and
       the multiple the market pays today (listed companies),
    3. the waterfall from the peer median to the adjusted multiple,
    4. the peer list, with a button "Edit peers": the user can remove peers
       and add other companies (see "Own peers" below),
    5. three folded boxes: what the ML did for this company, how the similar
       companies were found, and how the model works in general.

OWN PEERS: the user's own list is stored in st.session_state["peers"][ticker]
(a list of tickers; no entry = the model's peers, see own_peers in
ui/data.py). app.py hands it to the valuation as assumptions["peer_tickers"],
so the two multiple bars of the football field use the same peers.

The beta (also from this model) is shown later in the DCF tab, and the
conversion of the multiples into an enterprise value happens in the
Football Field tab, so it is done in one place for all methods.
"""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ui.data import (company_label, company_logo, load_companies, load_peer_report, own_peers, peer_multiple,
                     private_peer_multiple, similarity_settings)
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


def render(company):
    """Fill the Multiples tab. company: the chosen company (dict, see ui/pick_company.py)."""
    st.subheader("Peer multiples (machine learning)")
    hint("We look at what the stock market pays for companies that are similar to this one (the peers), "
         "and then our ML model adjusts that multiple to how this company differs from them.")

    ticker = company["ticker"]
    chosen_peers = own_peers(ticker)          # None = the model's peers

    # 1. The two switches, next to each other. A "segmented control" shows the
    #    options as joined buttons; the chosen one is filled with colour, so it
    #    is easy to see in the light and in the dark theme.
    col_metric, col_peers = st.columns(2)
    # required=True: one option is always chosen (clicking it again does not
    # deselect it).
    metric_label = col_metric.segmented_control(
        "Multiple", list(METRICS), default="EV/EBITDA", required=True, key="multiple_metric",
    )
    # With the user's own peers, the switch has no effect, so we grey it out.
    peers_label = col_peers.segmented_control(
        "Peers", list(PEER_METHODS), default="Similar companies", required=True, key="peer_method",
        disabled=chosen_peers is not None,
        help="Similar companies: the companies whose business description and figures are closest to "
             "this one (what our model uses). Same industry: the classic way, all companies of the same "
             "industry (or of the same sector, if the industry has fewer than 8 companies).",
    )
    # Safety net: if nothing is chosen anyway, use the defaults.
    metric = METRICS.get(metric_label, "ev_ebitda")
    peer_method = PEER_METHODS.get(peers_label, "similarity")

    try:
        if chosen_peers is None:
            result = multiple_for(company, metric, peer_method)
        else:
            # Own peers: the model's default method (the same as in the football
            # field), but the median and the adjustment use the user's peers.
            result = multiple_for(company, metric, None, tuple(chosen_peers))
    except ValueError as error:
        st.warning(f"We could not compute a peer multiple for this company: {error}")
        return

    show_warnings(result, metric)
    if chosen_peers is not None:
        show_own_peers_note(company, metric, result)
    if result["peer_count"] == 0:
        st.warning("None of the peers has a usable multiple, so there is nothing to show. "
                   "Add other companies with \"Edit peers\" below.")
    else:
        show_key_figures(result)
        show_waterfall(result)

    if st.session_state.get("peer_edit") == ticker:
        edit_peers(company, result, metric)
    else:
        show_peers(company, result, metric)
        if result["peer_count"] > 0:
            show_peer_choice(company, result, metric)

    if result["peer_count"] > 0:
        show_ml_story(company, result, metric, chosen_peers is not None)
        show_similarity_story(company, result, metric, chosen_peers is not None)
    show_explanation(metric, result["peer_method"])


def multiple_for(company, metric, peer_method, peer_tickers=None):
    """The peer multiple of the company: from the database for a listed company, from
    the typed-in figures for a private one (its company dict has "private_inputs")."""
    if company.get("private_inputs") is not None:
        return private_peer_multiple(company["private_inputs"], metric, peer_method, peer_tickers)
    return peer_multiple(company["ticker"], metric, peer_method, peer_tickers)


# ---------------------------------------------------------------------------
# The parts of the tab
# ---------------------------------------------------------------------------

def show_warnings(result, metric):
    """Warnings of the model, plus a hint to switch to EV/Revenue for loss-makers."""
    for warning in result.get("warnings") or []:
        st.warning(warning)
    # Only when the model itself recommends EV/Revenue (negative EBITDA), not
    # e.g. for banks, where no EV multiple fits.
    if metric == "ev_ebitda" and any("EV/Revenue instead" in w for w in result.get("warnings") or []):
        st.info("Tip: switch to **EV/Revenue** above. It also works when the EBITDA is negative.")


def show_own_peers_note(company, metric, result):
    """Says clearly that the user's own peers are used, and what the model suggested."""
    model = multiple_for(company, metric, None)          # the model's own peers, for comparison
    names = ", ".join(peer["name"] for peer in model["peers"][:3])
    st.info(
        f"You are using your own peers ({result['peer_count']} companies). "
        f"The model's suggestion was {model['peer_count']} companies ({names}, ...) with a median of "
        f"{fmt_multiple(model['peer_median'])} and an adjusted multiple of {fmt_multiple(model['adjusted'])}. "
        f"With your peers we get a median of {fmt_multiple(result['peer_median'])} and an adjusted "
        f"multiple of {fmt_multiple(result['adjusted'])}. The football field uses your peers, too."
    )


def show_key_figures(result):
    """Peer median, ML-adjusted multiple, its range and the market multiple of today."""
    col_median, col_adjusted, col_range, col_market = st.columns(4)
    col_median.metric("Peer median", fmt_multiple(result["peer_median"]),
                      help=f"The middle value of the {result['metric_name']} of the {result['peer_count']} peers.")
    change = None
    if is_number(result["adjusted"]) and is_number(result["peer_median"]) and result["peer_median"]:
        change = result["adjusted"] / result["peer_median"] - 1
    col_adjusted.metric("ML-adjusted", fmt_multiple(result["adjusted"]),
                        delta=f"{change:+.1%} vs peers" if change is not None else None,
                        delta_color="off",
                        help="The peer median after our model adjusted it to this company.")
    col_range.metric("Range", f"{fmt_multiple(result['low'])} to {fmt_multiple(result['high'])}",
                     help="How far off our model typically was in its test: about half of the companies "
                          "were inside this range (25% to 75% quantile of the errors).")
    market_text = fmt_multiple(result.get("actual_multiple"))
    if not is_number(result.get("actual_multiple")):
        market_text = "none"                    # a private company has no share price
    col_market.metric("Market today", market_text,
                      help=f"The {result['metric_name']} the stock market pays for this company today "
                           f"({result.get('basis', '')}).")


def show_waterfall(result):
    """Waterfall chart: from the peer median, step by step, to the adjusted multiple."""
    st.markdown("**From the peer median to the adjusted multiple**")
    steps = result["contributions"]                  # [(text, change in x), ...]
    labels = ["Peer median"] + [short_label(text) for text, _ in steps] + ["ML-adjusted"]
    values = [result["peer_median"]] + [value for _, value in steps] + [result["adjusted"]]
    measures = ["absolute"] + ["relative"] * len(steps) + ["total"]
    hover = ([f"Median of the {result['peer_count']} peers"] + [text for text, _ in steps]
             + ["Peer median + all steps"])

    figure = go.Figure(go.Waterfall(
        x=labels, y=values, measure=measures,
        text=([fmt_multiple(values[0])] + [f"{v:+.2f}x" for v in values[1:-1]]
              + [fmt_multiple(values[-1])]),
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
    hint("Green bars push the multiple up, red bars pull it down. Move the mouse over a bar to see "
         "what is behind it, or open \"How did the ML adjust the multiple\" below.")


def show_peers(company, result, metric):
    """The peer list as a table, so the user can judge whether the peers make sense,
    with the buttons to edit the list."""
    st.markdown(f"**Peers** ({result['peer_count']} companies, group: {result['peer_group']})")
    table = pd.DataFrame(result["peers"])
    if "ticker" in table:
        table["logo"] = [company_logo(peer_ticker) for peer_ticker in table["ticker"]]
    columns = {
        "logo": "",
        "name": "Company",
        "ticker": "Ticker",
        "region": "Region",
        "industry": "Industry",
        metric: result["metric_name"],
        "ebitda_margin": "EBITDA margin",
        "revenue_growth_1y": "Revenue growth (1y)",
        "revenue_usd": "Revenue (USD bn)",
    }
    has_similarity = "similarity" in table and table["similarity"].notna().any()
    if has_similarity:
        columns = {**columns, "similarity": "Similarity"}
    table = table[[c for c in columns if c in table]].rename(columns=columns)
    if "Revenue (USD bn)" in table:
        table["Revenue (USD bn)"] = table["Revenue (USD bn)"] / 1e9

    st.dataframe(
        table,
        hide_index=True,
        width="stretch",
        column_config={
            "": st.column_config.ImageColumn(width="small"),          # the logo
            result["metric_name"]: st.column_config.NumberColumn(format="%.1fx"),
            "EBITDA margin": st.column_config.NumberColumn(format="percent"),
            "Revenue growth (1y)": st.column_config.NumberColumn(format="percent"),
            "Revenue (USD bn)": st.column_config.NumberColumn(format="%.1f"),
            "Similarity": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f"),
        },
    )
    if has_similarity:
        hint("Similarity: 1 would mean the same description and the same figures. Our search sometimes "
             "picks a company that uses similar words but does a different business, so please check "
             "whether the peers make sense to you. If not, you can change them.")

    # The buttons: edit the list, and (if the user has an own list) go back.
    ticker = company["ticker"]
    col_edit, col_back, _ = st.columns([1, 2, 3])
    if col_edit.button("Edit peers", key="peer_edit_start"):
        st.session_state["peer_edit"] = ticker
        # Start from the peers shown right now.
        st.session_state["peer_draft"] = [peer["ticker"] for peer in result["peers"]]
        st.session_state["peer_editor_round"] = st.session_state.get("peer_editor_round", 0) + 1
        st.rerun()
    if own_peers(ticker) is not None:
        if col_back.button("Back to the model's peers", key="peer_back"):
            remove_own_peers(ticker)
            st.rerun()


def show_peer_choice(company, result, metric):
    """Two charts that show WHY the similarity search chose these peers:
    1. per peer, how its distance splits into the description part and the figures part,
    2. a map of all possible peers: text distance against financial distance."""
    peers = [peer for peer in result["peers"] if is_number(peer.get("text_part"))]
    if result["peer_method"] != "similarity" or not peers:
        return
    peers = sorted(peers, key=lambda peer: peer.get("distance", 0))       # closest first
    settings = result.get("similarity_settings") or similarity_settings(metric)
    text_weight = settings["text_weight"]
    has_description = any(peer["text_distance"] > 0 for peer in peers)
    if not has_description:
        text_weight = 0.0         # without a description, only the figures count

    st.markdown("**Why these peers? Description against figures**")
    hint(f"Every company gets a distance to {company['name']}: {text_weight:.0%} comes from the business "
         f"description and {1 - text_weight:.0%} from the financial figures. A shorter bar means a closer "
         f"peer. Move the mouse over a bar to see which figures are close and which are not.")
    show_distance_bars(peers)

    # The map needs both distances, so we only show it when there is a description.
    if result.get("similarity_map") and has_description:
        st.markdown("**All possible peers on one map**")
        hint("Each grey dot is a company of our database. Further left means a more similar description, "
             "further down means more similar figures. The model takes the companies closest to the star "
             "in the bottom left corner. The dashed line shows how far it went: every company below the "
             "line was close enough. Its slope shows the trade-off: a weaker description can be made up "
             "by closer figures. The numbers are the same as in the bars above. We zoom in on the corner, "
             "a double-click on the map shows all companies.")
        show_similarity_map(company, result["similarity_map"], peers, text_weight)


def show_distance_bars(peers):
    """Stacked horizontal bars: text part + financial part (+ sector part) = distance of each peer."""
    # The same numbers as on the map: 1 = the closest peer.
    names = [f"{number}. {peer['name'][:34]}" for number, peer in enumerate(peers, start=1)]
    hover_texts = [distance_hover(peer) for peer in peers]
    figure = go.Figure()
    figure.add_bar(y=names, x=[peer["text_part"] for peer in peers], orientation="h",
                   name="Business description", marker_color=ACCENT,
                   hovertext=hover_texts, hoverinfo="text")
    figure.add_bar(y=names, x=[peer["financial_part"] for peer in peers], orientation="h",
                   name="Financial figures", marker_color=BLUE_LIGHT,
                   hovertext=hover_texts, hoverinfo="text")
    if any(peer.get("sector_part", 0) > 0 for peer in peers):
        figure.add_bar(y=names, x=[peer.get("sector_part", 0) for peer in peers], orientation="h",
                       name="Other sector", marker_color=GREY,
                       hovertext=hover_texts, hoverinfo="text")
    figure.update_layout(barmode="stack", height=110 + 34 * len(peers),
                         xaxis_title="Distance to the company (0 = twin)",
                         yaxis={"autorange": "reversed"},       # the closest peer on top
                         legend={"orientation": "h", "y": 1.02, "yanchor": "bottom", "x": 0,
                                 "traceorder": "normal"})
    st.plotly_chart(style_chart(figure), width="stretch")


def distance_hover(peer):
    """The hover text of one peer: both distances and the gap on each financial figure."""
    lines = [f"<b>{peer['name']}</b>",
             f"Similarity {peer.get('similarity', 0):.2f} (distance {peer.get('distance', 0):.3f})",
             f"Description: text distance {peer['text_distance']:.2f}, counts {peer['text_part']:.3f}",
             f"Figures: financial distance {peer['financial_distance']:.2f}, counts {peer['financial_part']:.3f}"]
    if peer.get("sector_part", 0) > 0:
        lines.append(f"Other sector: counts {peer['sector_part']:.3f}")
    lines.append("Gap on each figure (in standard deviations, 0 = the same):")
    figure_names = {"gap_log_revenue_usd": "Size (revenue)", "gap_ebitda_margin": "EBITDA margin",
                    "gap_growth": "Revenue growth", "gap_net_debt_to_ebitda": "Net debt / EBITDA"}
    for column, label in figure_names.items():
        if is_number(peer.get(column)):
            lines.append(f"   {label}: {peer[column]:.1f}")
    return "<br>".join(lines)


def show_similarity_map(company, similarity_map, peers, text_weight):
    """Scatter of all candidates (text distance, financial distance), the peers highlighted."""
    candidates = pd.DataFrame(similarity_map)
    peer_tickers = {peer["ticker"] for peer in peers}
    others = candidates[~candidates["ticker"].isin(peer_tickers)]

    figure = go.Figure()
    figure.add_scatter(x=others["text_distance"], y=others["financial_distance"], mode="markers",
                       name="Other companies", marker={"color": GREY, "size": 5, "opacity": 0.4},
                       text=others["name"],
                       hovertemplate="%{text}<br>text %{x:.2f}, figures %{y:.2f}<extra></extra>")
    # The chosen peers, numbered like in the bar chart above (1 = the closest).
    figure.add_scatter(x=[peer["text_distance"] for peer in peers],
                       y=[peer["financial_distance"] for peer in peers], mode="markers+text",
                       name="Chosen peers", marker={"color": ACCENT, "size": 16},
                       text=[str(number) for number in range(1, len(peers) + 1)],
                       textposition="middle center", textfont={"size": 10, "color": "white"},
                       customdata=[peer["name"] for peer in peers],
                       hovertemplate="%{text}. %{customdata}<br>text %{x:.2f}, figures %{y:.2f}"
                                     "<extra></extra>")
    figure.add_scatter(x=[0], y=[0], mode="markers", name=company["name"],
                       marker={"color": YELLOW, "size": 14, "symbol": "star"},
                       hovertemplate=company["name"] + "<extra></extra>")

    # The dashed line: all points with the same distance as the furthest chosen peer,
    # text_weight x text distance + (1 - text_weight) x financial distance = furthest.
    furthest = max(peer["text_part"] + peer["financial_part"] for peer in peers)
    x_max = float(candidates["text_distance"].max())
    y_max = float(candidates["financial_distance"].max())
    x_cut = furthest / text_weight if text_weight > 0 else x_max         # where the line meets the x axis
    y_cut = furthest / (1 - text_weight) if text_weight < 1 else y_max    # where it meets the y axis
    if 0 < text_weight < 1:
        figure.add_scatter(x=[0, x_cut], y=[y_cut, 0], mode="lines", name="How far the model went",
                           line={"color": ACCENT_LIGHT, "dash": "dash", "width": 1.5}, hoverinfo="skip")

    # We zoom in on the corner around the line. A double-click on the map shows all companies.
    figure.update_layout(height=540, xaxis_title="Text distance (description, 0 = same words)",
                         yaxis_title="Financial distance (figures, 0 = same figures)",
                         xaxis={"range": [-0.03, min(x_max, 1.8 * x_cut) * 1.03]},
                         yaxis={"range": [-0.03, min(y_max, 1.8 * y_cut) * 1.03]},
                         legend={"orientation": "h", "y": 1.02, "yanchor": "bottom", "x": 0})
    st.plotly_chart(style_chart(figure), width="stretch")


def edit_peers(company, result, metric):
    """Edit mode: untick peers to remove them, search a company and add it, then "Done"."""
    ticker = company["ticker"]
    st.markdown("**Edit the peers**")
    hint("Untick a company to remove it, or search for a company below and add it. When you are happy "
         "with the list, click Done. The peer median, the ML-adjusted multiple and the two multiple bars "
         "of the football field then use your peers.")

    draft = st.session_state.get("peer_draft", [])
    companies = load_companies().set_index("ticker")
    round_number = st.session_state.get("peer_editor_round", 0)

    # The list being edited: one row per peer, with a tick box "Use".
    rows = []
    for peer_ticker in draft:
        if peer_ticker in companies.index:
            info = companies.loc[peer_ticker]
            rows.append({"Use": True, "Company": info["name"], "Ticker": peer_ticker,
                         "Region": info["region"], "Industry": info["industry"]})
        else:
            rows.append({"Use": True, "Company": peer_ticker, "Ticker": peer_ticker,
                         "Region": None, "Industry": None})
    table = pd.DataFrame(rows, columns=["Use", "Company", "Ticker", "Region", "Industry"])
    # A new key after each "+ Add", so the table starts fresh with the new list.
    edited = st.data_editor(
        table, hide_index=True, width="stretch", key=f"peer_editor_{ticker}_{round_number}",
        disabled=["Company", "Ticker", "Region", "Industry"],
        column_config={"Use": st.column_config.CheckboxColumn("Use", help="Untick to remove this peer.")},
    )
    kept = [row["Ticker"] for row in edited.to_dict("records") if row["Use"]]

    # Add a company: a searchable list of all companies in the database.
    labels = {}
    for row in load_companies().to_dict("records"):
        if row["ticker"] != ticker and row["ticker"] not in kept:
            labels[company_label(row)] = row["ticker"]
    col_pick, col_add = st.columns([4, 1], vertical_alignment="bottom")
    new_label = col_pick.selectbox("Add a company", list(labels), index=None,
                                   placeholder="Type a name or a ticker",
                                   key=f"peer_add_{ticker}_{round_number}")
    if col_add.button("+ Add", disabled=new_label is None, key="peer_add_button"):
        st.session_state["peer_draft"] = kept + [labels[new_label]]
        st.session_state["peer_editor_round"] = round_number + 1
        st.rerun()

    col_done, col_back, _ = st.columns([1, 2, 3])
    done = col_done.button("Done", type="primary", key="peer_done")
    back = col_back.button("Back to the model's peers", key="peer_back_edit")
    if done and len(kept) < MIN_OWN_PEERS:
        st.warning(f"Please keep at least {MIN_OWN_PEERS} peers. A median of one or two companies "
                   f"does not tell us much.")
    elif done:
        save_own_peers(company, kept, metric)
        st.rerun()
    if back:
        remove_own_peers(ticker)
        st.rerun()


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
            lines.append(f"All steps together give **{fmt_multiple(adjusted)}**, which is "
                         f"{fmt_pct(abs(change))} {'above' if change >= 0 else 'below'} the peer median. "
                         f"Because the model is a linear formula, the steps add up exactly (that is the "
                         f"waterfall chart above).")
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
                f"({result['peer_count']} companies). Switch to \"Similar companies\" to see the peers "
                f"our model would pick."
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
data, so the errors stay large, and that is why we always show the range.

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
    model_peers = [peer["ticker"] for peer in multiple_for(company, metric, None)["peers"]]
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


def fmt_usd(value):
    """Revenue in USD as text, e.g. 'USD 110.3 bn' ('n/a' if missing)."""
    if not is_number(value):
        return "n/a"
    if value >= 1e9:
        return f"USD {value / 1e9:,.1f} bn"
    return f"USD {value / 1e6:,.0f} m"
