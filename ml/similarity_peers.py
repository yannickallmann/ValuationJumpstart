"""
similarity_peers.py - find the most SIMILAR companies as peers (instead of "same industry").

The classic peer rule (peer_groups.py) takes all companies of the same Yahoo
industry. But an industry like "Specialty Industrial Machinery" contains very
different businesses, and some good peers sit in another industry. Here we
measure for every pair of companies how DIFFERENT they are (a "distance") and
take the k companies with the smallest distance (the "k nearest neighbours"):

    distance = w_text x (1 - cosine similarity of the description vectors)
             + (1 - w_text) x financial distance
             + sector_penalty x (1 if the sectors differ, else 0)

* Cosine similarity of the description vectors (text_features.py): 1 = the
  descriptions use the same kind of words, 0 = nothing in common.
* Financial distance: the companies are compared on size (log revenue in USD),
  EBITDA margin, revenue growth and debt (net debt / EBITDA). Each of these is
  first STANDARDIZED: (value - average) / standard deviation, so that all four
  have the same scale ("1 = one standard deviation apart"). The distance is the
  usual straight-line (Euclidean) distance, scaled so that two random
  companies are about 1 apart, like the text distance.
* The sector penalty (a "same sector bonus") makes companies of another sector
  look further away. With a large penalty (1.0) only same-sector companies are
  chosen if there are enough of them.

The weights (w_text, sector_penalty) and the number of peers k are TUNED: we
try all combinations of the grid below and keep the one whose peer median is
closest to the actual multiple of the company (leave-one-out, in logs), see
train_peer_models.py and docs/ml_peer_adjustment.md (stage D).
"""

import warnings

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

# The financial metrics the companies are compared on (from relative_features).
# "growth" = revenue_cagr_3y, or revenue_growth_1y if the 3-year value is missing.
SIMILARITY_METRICS = ["log_revenue_usd", "ebitda_margin", "growth", "net_debt_to_ebitda"]

# Standardized values are clipped to +/- this many standard deviations, so one
# extreme value does not dominate the distance.
Z_LIMIT = 3.0

# The grid we tune over.
TEXT_WEIGHTS = [0.0, 0.25, 0.5, 0.75, 1.0]
SECTOR_PENALTIES = [0.0, 0.1, 0.25, 1.0]
K_VALUES = [8, 10, 12, 15]

# Settings used if nothing was tuned (e.g. no model file yet).
DEFAULT_SETTINGS = {"text_weight": 0.5, "sector_penalty": 0.25, "k": 10}


def all_settings():
    """Every (text_weight, sector_penalty) combination of the grid (k is handled separately)."""
    return [{"text_weight": w, "sector_penalty": p} for w in TEXT_WEIGHTS for p in SECTOR_PENALTIES]


# ---------------------------------------------------------------------------
# The parts of the distance
# ---------------------------------------------------------------------------

def similarity_financials(metrics):
    """The financial metrics used for the distance (DataFrame with SIMILARITY_METRICS).

    metrics: DataFrame (or dict of arrays) with the columns of relative_features.
    """
    metrics = pd.DataFrame(metrics)
    table = pd.DataFrame(index=metrics.index)
    table["log_revenue_usd"] = metrics["log_revenue_usd"]
    table["ebitda_margin"] = metrics["ebitda_margin"]
    table["growth"] = metrics["revenue_cagr_3y"].fillna(metrics["revenue_growth_1y"])
    table["net_debt_to_ebitda"] = metrics["net_debt_to_ebitda"]
    return table.astype(float)


def standardization(financials):
    """Average and standard deviation of every column (the "stats" of standardize)."""
    values = np.asarray(financials, dtype=float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)    # a column may be all missing
        mean = np.nanmean(values, axis=0)
        std = np.nanstd(values, axis=0)
    std[~(std > 0)] = 1.0
    return {"mean": np.nan_to_num(mean), "std": std}


def standardize(financials, stats):
    """(value - average) / standard deviation, clipped to +/- Z_LIMIT. Missing -> 0 (= average)."""
    z = (np.asarray(financials, dtype=float) - stats["mean"]) / stats["std"]
    return np.nan_to_num(np.clip(z, -Z_LIMIT, Z_LIMIT))


def text_distance(vectors_a, vectors_b):
    """1 - cosine similarity of every pair (rows of a x rows of b). Vectors must have length 1."""
    return 1.0 - np.asarray(vectors_a) @ np.asarray(vectors_b).T


def financial_distance(z_a, z_b):
    """Euclidean distance of standardized values, scaled so that random pairs are about 1 apart.

    Two independent standardized values differ by sqrt(2) standard deviations
    on average (in the squared sense), hence the division by sqrt(2 x number of metrics).
    """
    z_a, z_b = np.asarray(z_a, dtype=float), np.asarray(z_b, dtype=float)
    squared = (np.sum(z_a ** 2, axis=1)[:, None] + np.sum(z_b ** 2, axis=1)[None, :] - 2 * z_a @ z_b.T)
    return np.sqrt(np.maximum(squared, 0.0) / (2 * z_a.shape[1]))


def distance_parts(vectors_a, z_a, sectors_a, vectors_b, z_b, sectors_b):
    """The three parts of the distance for every pair: (text, financial, different sector 0/1)."""
    different = (np.asarray(sectors_a, dtype=object)[:, None]
                 != np.asarray(sectors_b, dtype=object)[None, :]).astype(float)
    return text_distance(vectors_a, vectors_b), financial_distance(z_a, z_b), different


def combine(parts, settings):
    """The total distance from its parts and the weights (see the formula at the top)."""
    text, financial, different = parts
    w = settings["text_weight"]
    return w * text + (1 - w) * financial + settings["sector_penalty"] * different


# ---------------------------------------------------------------------------
# Nearest neighbours
# ---------------------------------------------------------------------------

def nearest(distances, k):
    """Positions of the k smallest distances of every row, sorted from the nearest.

    Excluded candidates (e.g. the company itself) must have distance = infinity.
    """
    k = min(k, distances.shape[1])
    part = np.argpartition(distances, k - 1, axis=1)[:, :k]
    order = np.take_along_axis(distances, part, axis=1).argsort(axis=1)
    return np.take_along_axis(part, order, axis=1)


def loo_neighbours(parts, settings, k, exclude=None):
    """k nearest peers of every company of a group of companies, WITHOUT the company itself.

    parts: distance_parts of the group with itself (square matrices).
    exclude: optional square True/False matrix of further pairs that must not
    be peers (e.g. two share classes of the same company).
    Returns an array (companies x k) of positions, nearest first.
    """
    distances = combine(parts, settings)
    np.fill_diagonal(distances, np.inf)
    if exclude is not None:
        distances[exclude] = np.inf
    return nearest(distances, k)


def find_peers(company_vector, company_z, company_sector, candidate_vectors, candidate_z,
               candidate_sectors, settings, k=None):
    """The k most similar candidates for ONE company (used by the app).

    company_vector: description vector (length 1) or None if there is no description
    company_z:      standardized financials of the company (standardize)
    Returns (positions of the peers, nearest first; their total distance; their
    text similarity). Without a description, only the financial distance and
    the sector penalty are used (text weight 0).
    """
    k = k or settings["k"]
    if company_vector is None:
        settings = dict(settings, text_weight=0.0)
        company_vector = np.zeros(np.asarray(candidate_vectors).shape[1])
    parts = distance_parts(np.asarray(company_vector)[None, :], np.asarray(company_z)[None, :],
                           [company_sector], candidate_vectors, candidate_z, candidate_sectors)
    distances = combine(parts, settings)[0]
    positions = nearest(distances[None, :], k)[0]
    return positions, distances[positions], 1.0 - parts[0][0][positions]
