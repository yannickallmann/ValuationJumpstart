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
    4. the peer list, so the user can judge whether the peers make sense,
    5. a short explanation of the model with its test results (folded away).

The beta (also from this model) is shown later in the DCF tab, and the
conversion of the multiples into an enterprise value happens in the
Football Field tab, so it is done in one place for all methods.
"""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ui.data import load_peer_report, peer_multiple

# The two switches: text shown to the user -> value for ml/predict_peer.py.
METRICS = {"EV/EBITDA": "ev_ebitda", "EV/Revenue": "ev_revenue"}
PEER_METHODS = {"Similar companies": "similarity", "Same industry": "industry"}

# Names of the methods in models/peer_models_report.json (for the explanation).
REPORT_NAMES = {
    "similarity": "Similarity peers + Ridge",
    "industry": "Industry peers + Ridge",
}
REPORT_BASELINE = "Baseline: industry peer median (LOO, same year)"


def render(company):
    """Fill the Multiples tab. company: the chosen company (dict, see ui/sidebar.py)."""
    st.subheader("Peer multiples (machine learning)")
    st.caption("Median multiple of comparable companies, adjusted to this company by ML.")

    # 1. The two switches, next to each other. A "segmented control" shows the
    #    options as joined buttons; the chosen one is filled with colour, so it
    #    is easy to see in the light and in the dark theme.
    col_metric, col_peers = st.columns(2)
    # required=True: one option is always chosen (clicking it again does not
    # deselect it).
    metric_label = col_metric.segmented_control(
        "Multiple", list(METRICS), default="EV/EBITDA", required=True, key="multiple_metric",
    )
    peers_label = col_peers.segmented_control(
        "Peers", list(PEER_METHODS), default="Similar companies", required=True, key="peer_method",
        help="Similar companies: the companies whose business description and financial "
             "profile are closest. Same industry: all companies of the same industry "
             "(or of the same sector if the industry has fewer than 8 companies).",
    )
    # Safety net: if nothing is chosen anyway, use the defaults.
    metric = METRICS.get(metric_label, "ev_ebitda")
    peer_method = PEER_METHODS.get(peers_label, "similarity")

    try:
        result = peer_multiple(company["ticker"], metric, peer_method)
    except ValueError as error:
        st.warning(f"No peer multiple possible: {error}")
        return

    show_warnings(result, metric)
    show_key_figures(result)
    show_waterfall(result)
    show_peers(result, metric, peer_method)
    show_explanation(metric, peer_method)


# ---------------------------------------------------------------------------
# The parts of the tab
# ---------------------------------------------------------------------------

def show_warnings(result, metric):
    """Warnings of the model, plus a hint to switch to EV/Revenue for loss-makers."""
    for warning in result.get("warnings") or []:
        st.warning(warning)
    # Only when the model itself recommends EV/Revenue (negative EBITDA), not
    # e.g. for banks, where no EV multiple fits.
    if metric == "ev_ebitda" and any("ev_revenue" in w for w in result.get("warnings") or []):
        st.info("Tip: switch to **EV/Revenue** above. It also works for companies with a "
                "negative EBITDA.")


def show_key_figures(result):
    """Peer median, ML-adjusted multiple, its range and the market multiple of today."""
    col_median, col_adjusted, col_range, col_market = st.columns(4)
    col_median.metric("Peer median", fmt_x(result["peer_median"]),
                      help=f"Median {result['metric_name']} of the {result['peer_count']} peers.")
    change = None
    if is_number(result["adjusted"]) and is_number(result["peer_median"]) and result["peer_median"]:
        change = result["adjusted"] / result["peer_median"] - 1
    col_adjusted.metric("ML-adjusted", fmt_x(result["adjusted"]),
                        delta=f"{change:+.1%} vs peers" if change is not None else None,
                        delta_color="off")
    col_range.metric("Range", f"{fmt_x(result['low'])} - {fmt_x(result['high'])}",
                     help="Typical error of the model in its test: about half of the companies "
                          "lie inside this range (25%-75% quantile of the errors).")
    col_market.metric("Market today", fmt_x(result.get("actual_multiple")),
                      help=f"The {result['metric_name']} the stock market pays today "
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
        text=[fmt_x(values[0])] + [f"{v:+.2f}x" for v in values[1:-1]] + [fmt_x(values[-1])],
        textposition="outside",
        customdata=hover,
        hovertemplate="%{customdata}<extra></extra>",
        increasing={"marker": {"color": "#2ca02c"}},
        decreasing={"marker": {"color": "#d62728"}},
        totals={"marker": {"color": "#1f77b4"}},
    ))
    figure.update_layout(yaxis_title=f"{result['metric_name']} (x)", margin={"t": 30},
                         height=420, showlegend=False)
    st.plotly_chart(figure, width="stretch")
    st.caption("Green = this difference to the peers raises the multiple, red = lowers it. "
               "Move the mouse over a bar for the details.")


def show_peers(result, metric, peer_method):
    """The peer list as a table, so the user can judge whether the peers make sense."""
    st.markdown(f"**Peers** ({result['peer_count']} companies, group: {result['peer_group']})")
    table = pd.DataFrame(result["peers"])
    columns = {
        "name": "Company",
        "ticker": "Ticker",
        "region": "Region",
        "industry": "Industry",
        metric: result["metric_name"],
        "ebitda_margin": "EBITDA margin",
        "revenue_growth_1y": "Revenue growth (1y)",
        "revenue_usd": "Revenue (USD bn)",
    }
    if peer_method == "similarity" and "similarity" in table:
        columns = {**columns, "similarity": "Similarity"}
    table = table[[c for c in columns if c in table]].rename(columns=columns)
    if "Revenue (USD bn)" in table:
        table["Revenue (USD bn)"] = table["Revenue (USD bn)"] / 1e9

    st.dataframe(
        table,
        hide_index=True,
        width="stretch",
        column_config={
            result["metric_name"]: st.column_config.NumberColumn(format="%.1fx"),
            "EBITDA margin": st.column_config.NumberColumn(format="percent"),
            "Revenue growth (1y)": st.column_config.NumberColumn(format="percent"),
            "Revenue (USD bn)": st.column_config.NumberColumn(format="%.1f"),
            "Similarity": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f"),
        },
    )
    if peer_method == "similarity":
        st.caption("Similarity: 1 = identical description and financial profile. The search "
                   "sometimes finds companies with similar words but a different business; "
                   "check whether the peers make sense.")


def show_explanation(metric, peer_method):
    """Short explanation of the model with its test results (folded away)."""
    results = load_peer_report().get(metric, {}).get("company_time_split", {})
    model = results.get(REPORT_NAMES[peer_method], {}).get("overall", {})
    baseline = results.get(REPORT_BASELINE, {}).get("overall", {})

    with st.expander("How does the model work?"):
        st.markdown(
            f"""
**The peers.** "Similar companies" are the 8 companies whose business
description (turned into numbers with a text model) and financial profile
(size, margin, growth, ...) are closest to this company. "Same industry" is
the classic choice: all companies of the same industry.

**The adjustment.** A Ridge regression (a linear formula) learned from about
16,000 company-years how far a company's multiple sits above or below its
peer median, depending on how it differs from its peers (growth forecast of
our growth model, past growth, profitability, size, debt, investment, risk,
business description). It uses no share price, so it also works for private
companies.

**How good it is.** Tested on companies the model had never seen, in years
after its training period: average error **{fmt_x(model.get('mae'))}**, compared
with **{fmt_x(baseline.get('mae'))}** for the classic industry median. The adjusted
multiple is closer to the real one than the industry median for
**{fmt_pct(model.get('closer_than_industry_median_pct'))}** of the companies (50% would be
no better than the classic method). Most of the gain comes from choosing
better peers; brand, moat and market mood are not in the data, so the
errors stay large and the range matters.

Details: `docs/ml_peer_adjustment.md`.
"""
        )


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def short_label(text):
    """Short bar name for the waterfall, e.g. 'growth: lower forecast ...' -> 'Growth'."""
    if text.startswith("typical gap"):
        return "Sector / region"
    return text.split(":")[0].strip().capitalize()


def is_number(value):
    """True for a real number; False for None and NaN ("not a number" = missing in pandas)."""
    return value is not None and not pd.isna(value)


def fmt_x(value):
    """A multiple as text, e.g. 18.52 -> '18.5x' ('n/a' if missing)."""
    return f"{value:.1f}x" if is_number(value) else "n/a"


def fmt_pct(value):
    """A share in percent as text, e.g. 57.2 -> '57.2%' ('n/a' if missing)."""
    return f"{value:.1f}%" if is_number(value) else "n/a"
