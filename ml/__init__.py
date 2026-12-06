# AI notice: Created with the assistance of Claude Code (Anthropic).
# Reviewed and adapted by the project team.
"""
ml - the machine learning part of the project.

There are two groups of models. Read the files in this order.

A. THE GROWTH MODEL: forecasts the revenue growth of the next 3 years (for the DCF)

    1. train_growth_model.py   start here: train_and_save() is the whole story in
                               7 numbered steps (data, split, baselines, models,
                               forecast range, explanation, saving)
    2. growth_features.py      how a company's financial history becomes the
                               numbers ("features") the model learns from
    3. predict_growth.py       loads the saved model and makes the forecast for
                               one company (listed or private)

B. THE PEER MODELS: adjust the peer median multiple (EV/EBITDA, EV/Revenue) and
   the peer median beta for how a company differs from its peers

    1. peer_groups.py          who can be a peer; the classic rule "same
                               industry, else same sector"
    2. text_features.py        the business description as numbers (TF-IDF + SVD)
    3. similarity_peers.py     the second peer method: the most similar companies
                               by description and financials
    4. relative_features.py    the metrics of a company and how it differs from
                               its peers (= the features of the peer models)
    5. panel.py                the training table: one row per company and fiscal
                               year with its peers, features and target
    6. train_peer_models.py    trains and tests the models; train_and_save() at
                               the bottom is the whole run
    7. predict_peer.py         adjusted_multiple() / adjusted_beta() for one
                               company, with the waterfall and the peer list

    experiments.py             extra tests behind our choices (data filters, text
                               representations, a neural network); not needed
                               to run the app
    train_all.py               trains A and then B (B needs A's forecasts)

The same idea appears in A and in B: ONE function computes the features, and
both the training and the prediction call it (make_feature_row), so the two can
never disagree.

Explanations in plain English: docs/ml_growth_model.md,
docs/ml_peer_adjustment.md and docs/process_and_learnings.md.
"""
