# AI notice: Created with the assistance of Claude Code (Anthropic).
# Reviewed and adapted by the project team.
"""
train_all.py - trains ALL ML models in the right order (the app's "Retrain model" button).

    1. the revenue growth model (ml.train_growth_model), about 2 minutes
    2. the peer models (ml.train_peer_models), about 15 minutes:
       the text model, then the adjusted EV/EBITDA, EV/Revenue and beta models.
       They use the growth forecast of every company as a feature, so they must
       be trained AFTER the growth model.

Usage in the app:

    from ml.train_all import train_all
    report = train_all(progress=show_progress)      # show_progress(message, fraction 0..1)

From the command line (in the project folder):

    python -m ml.train_all
"""

import time

from ml import predict_growth, relative_features, train_growth_model, train_peer_models

# Share of the whole run that the growth model takes (for the progress bar).
GROWTH_SHARE = 0.15


def train_all(progress=None):
    """Train the growth model, then the peer models. Returns {"growth": report, "peer": report}."""
    if progress is None:
        progress = train_peer_models.print_progress
    started = time.time()

    # Each training reports its own progress from 0 to 1. These two functions
    # translate that into the progress of the whole run.
    def growth_progress(message, fraction):
        progress(message, GROWTH_SHARE * fraction)

    def peer_progress(message, fraction):
        progress(message, GROWTH_SHARE + (1 - GROWTH_SHARE) * fraction)

    progress("Step 1 of 2: growth model", 0.0)
    growth_report = train_growth_model.train_and_save(progress=growth_progress)

    # The peer models must use the NEW growth model: forget the old one and the
    # data that was loaded with it.
    predict_growth.reload_model()
    relative_features.clear_context()

    progress("Step 2 of 2: text model and peer models (multiples and beta)", GROWTH_SHARE)
    peer_report = train_peer_models.train_and_save(progress=peer_progress)
    relative_features.clear_context()

    progress(f"All models trained in {time.time() - started:.0f} s", 1.0)
    return {"growth": growth_report, "peer": peer_report}


if __name__ == "__main__":
    reports = train_all()
    train_growth_model.print_report(reports["growth"])
    train_peer_models.print_report(reports["peer"])
