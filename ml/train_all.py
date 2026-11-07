"""
train_all.py - trains ALL ML models in the right order (the app's "Retrain model" button).

    1. the revenue growth model (ml.train_growth_model)
    2. the peer models (ml.train_peer_models):
       - the text model (TF-IDF + SVD of the business descriptions, ml.text_features)
       - adjusted EV/EBITDA and EV/Revenue multiples (panel of all fiscal years)
         and adjusted beta, each with industry peers and with similarity peers.
       They use the growth forecast of every company as a feature, so they must
       be trained AFTER the growth model.

Usage in the app:

    from ml.train_all import train_all
    report = train_all(progress=lambda message, fraction: bar.progress(fraction, text=message))

From the command line (in the project folder), takes about 10 minutes:

    python -m ml.train_all
"""

import sys
import time

from ml import predict_growth, relative_features, train_growth_model, train_peer_models


def no_progress(message, fraction):
    """Default progress function: print the message."""
    print(f"[{fraction:4.0%}] {message}", flush=True)


def part_of(progress, start, end):
    """A progress function for one step that reports into the range start..end of the whole run."""
    return lambda message, fraction: progress(message, start + (end - start) * fraction)


def train_all(progress=None):
    """Train the growth model, then the peer models. Returns {"growth": report, "peer": report}."""
    progress = progress or no_progress
    started = time.time()

    progress("Step 1 of 2: growth model", 0.0)
    growth_report = train_growth_model.train_and_save(progress=part_of(progress, 0.0, 0.3))

    # The peer models must use the NEW growth model: forget the old one and the
    # growth forecasts computed with it.
    predict_growth.reload_model()
    relative_features.clear_context()

    progress("Step 2 of 2: text model and peer models (multiples and beta)", 0.3)
    peer_report = train_peer_models.train_and_save(progress=part_of(progress, 0.3, 1.0))
    relative_features.clear_context()

    progress(f"All models trained in {time.time() - started:.0f} s", 1.0)
    return {"growth": growth_report, "peer": peer_report}


if __name__ == "__main__":
    reports = train_all()
    train_growth_model.print_report(reports["growth"])
    train_peer_models.print_report(reports["peer"])
    sys.exit(0)
