"""
train_all.py - trains ALL ML models in the right order (the app's "Retrain model" button).

    1. the revenue growth model (ml.train_growth_model)
    2. the peer models (ml.train_peer_models): adjusted EV/EBITDA multiple and
       adjusted beta. They use the growth forecast of every company as a
       feature, so they must be trained AFTER the growth model.

Usage in the app:

    from ml.train_all import train_all
    report = train_all(progress=lambda message, fraction: bar.progress(fraction, text=message))

From the command line (in the project folder):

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
    """Train the growth model, then the two peer models. Returns {"growth": report, "peer": report}."""
    progress = progress or no_progress
    started = time.time()

    progress("Step 1 of 2: growth model", 0.0)
    growth_report = train_growth_model.train_and_save(progress=part_of(progress, 0.0, 0.6))

    # The peer models must use the NEW growth model: forget the old one and the
    # growth forecasts computed with it.
    predict_growth.reload_model()
    relative_features.clear_context()

    progress("Step 2 of 2: peer models (adjusted multiple and beta)", 0.6)
    peer_report = train_peer_models.train_and_save(progress=part_of(progress, 0.6, 1.0))

    progress(f"All models trained in {time.time() - started:.0f} s", 1.0)
    return {"growth": growth_report, "peer": peer_report}


if __name__ == "__main__":
    reports = train_all()
    train_growth_model.print_report(reports["growth"])
    train_peer_models.print_report(reports["peer"])
    sys.exit(0)
