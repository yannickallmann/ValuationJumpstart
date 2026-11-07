"""
ml - machine learning part of the project.

growth_features.py     turns a company's financial history into the numbers
                       ("features") the model looks at, and builds the
                       training table
train_growth_model.py  trains and evaluates the revenue growth model and saves
                       it to models/growth_model.joblib
predict_growth.py      loads the saved model and forecasts the revenue growth
                       of one company (listed or private)

peer_groups.py         classic peers: same industry (else sector), and which
                       companies are usable for EV/EBITDA, EV/Revenue and beta
similarity_peers.py    similarity peers: the k most similar companies by business
                       description and financials
text_features.py       the business description as numbers (TF-IDF + SVD)
relative_features.py   the metrics of every company and fiscal year and how a
                       company differs from its peers (the features of the
                       peer models), shared by training and app
panel.py               the training panel: every company x fiscal year with its
                       multiple, leave-one-out peer median (same year) and
                       out-of-fold growth forecast
train_peer_models.py   trains and evaluates the adjusted EV/EBITDA, EV/Revenue
                       and beta models (peer median + ML adjustment)
predict_peer.py        adjusted_multiple() / adjusted_beta() for one company,
                       with the waterfall and the peer list
experiments.py         the extra tests behind the choices (data filters, text
                       representations, neural network)
train_all.py           trains everything in the right order (growth model first)

See docs/ml_growth_model.md, docs/ml_peer_adjustment.md and docs/ml_learning_log.md
for an explanation in plain English.
"""
