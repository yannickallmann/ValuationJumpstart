"""
ml - machine learning part of the project.

growth_features.py     turns a company's financial history into the numbers
                       ("features") the model looks at, and builds the
                       training table
train_growth_model.py  trains and evaluates the revenue growth model and saves
                       it to models/growth_model.joblib
predict_growth.py      loads the saved model and forecasts the revenue growth
                       of one company (listed or private)

peer_groups.py         which companies are the peers of a company (industry,
                       else sector), leave-one-out peer medians
relative_features.py   how a company differs from its peers (the features of
                       the peer models), shared by training and app
train_peer_models.py   trains and evaluates the adjusted EV/EBITDA multiple and
                       adjusted beta models (peer median + ML adjustment)
predict_peer.py        adjusted_multiple() / adjusted_beta() for one company,
                       with the waterfall and the peer list
train_all.py           trains everything in the right order (growth model first)

See docs/ml_growth_model.md and docs/ml_peer_adjustment.md for an explanation
in plain English.
"""
