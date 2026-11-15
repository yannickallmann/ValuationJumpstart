# AI notice: Created with the assistance of Claude Code (Anthropic, Claude Opus 5.5).
# Reviewed and adapted by the project team.
"""
tab_multiples.py - the "Multiples (ML)" tab: peer median and ML-adjusted multiple.

Uses the peer model of the project (ml/predict_peer.py, explained in
docs/ml_peer_adjustment.md): the median EV/EBITDA of similar companies (the
peers), adjusted by a Ridge regression. The adjustment is shown as a
waterfall, and the peer list is shown so the user can judge the peers.
"""

import streamlit as st


def render(company):
    """Fill the Multiples tab (placeholder until the company input exists).

    company: the chosen company (dict, see ui/sidebar.py); not used yet.
    """
    st.subheader("Peer multiples (machine learning)")
    st.caption("Median multiple of similar companies, adjusted to the company by ML.")
    st.info("Under construction: the peer multiples and the waterfall will appear here.")
