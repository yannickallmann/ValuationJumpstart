# AI notice: Created with the assistance of Claude Code (Anthropic).
# Reviewed and adapted by the project team.
"""
text_features.py - the business description of a company as numbers.

Every company in companies.csv has a short business description from Yahoo
(column business_summary), e.g. "Nestle S.A. operates as a food and beverage
company. It offers baby foods, cereals, coffee, pet food, ...". Two companies
with similar descriptions usually do similar business, so the description
helps to find good peers (similarity_peers.py) and is also a feature of the
peer models.

A model cannot read text, so we turn every description into a VECTOR (a list
of numbers) in two steps:

1. TF-IDF ("term frequency - inverse document frequency"): one number per word
   (and per pair of words, e.g. "pet food"). The number is high if the word is
   frequent in THIS description but rare in the other descriptions. Words like
   "company" or "products" appear everywhere and get a low weight, words like
   "semiconductor" or "chocolate" get a high weight. Result: ~20,000 numbers
   per company, almost all zero.
2. Truncated SVD (singular value decomposition, also called "latent semantic
   analysis"): compresses the ~20,000 numbers into VECTOR_DIMS (50) numbers.
   Words that often appear together ("bank", "loans", "deposits") end up in
   the same dimensions, so two descriptions can be similar even if they use
   different words. The vector is then scaled to length 1, so the COSINE
   SIMILARITY of two companies is simply the dot product of their vectors
   (1 = same direction = very similar texts, 0 = nothing in common).

The peer models only use the first FEATURE_DIMS (12) of the 50 dimensions as
features (the dimensions are sorted by importance), the peer finder uses all 50.

Why TF-IDF + SVD and not a modern "sentence embedding" (a neural network that
turns text into a vector, e.g. all-MiniLM-L6-v2)? We tested both (see
docs/ml_peer_adjustment.md, "How we got here"). TF-IDF + SVD only needs scikit-learn,
is small (a few MB), fast, and works on Streamlit Community Cloud and for the
description of a private company typed into the app.

Note: the description is today's text; for the training rows of older years
we use the same text (a company's business changes slowly, but this is an
approximation).

Files (written by train_and_save):
    models/text_model.joblib          the fitted TF-IDF vectorizer and SVD
    models/description_vectors.npz    the 50-number vector of every company
"""

import re

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

import config

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

MODELS_DIR = config.PROJECT_ROOT / "models"
TEXT_MODEL_FILE = MODELS_DIR / "text_model.joblib"
VECTORS_FILE = MODELS_DIR / "description_vectors.npz"

# Length of the description vector (used by the peer finder).
VECTOR_DIMS = 50

# How many of the dimensions are used as features of the peer models.
FEATURE_DIMS = 12

RANDOM_SEED = 42

# Sentences about the head office or the founding year say nothing about the
# business, but would make all companies from the same city look "similar".
BOILERPLATE = re.compile(r"(headquartered|founded in|was founded|incorporated in|"
                         r"was incorporated|formerly known as|changed its name)", re.IGNORECASE)

# The sentence-transformers model of the comparison experiment (not used by the app).
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# Loaded files, kept in memory: {path: (file change time, content)}.
_cache = {}


# ---------------------------------------------------------------------------
# Cleaning the text
# ---------------------------------------------------------------------------

def clean_description(text):
    """The description without the 'headquartered in ... / founded in ...' sentences."""
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return ""
    sentences = re.split(r"(?<=[.!?])\s+", str(text))
    return " ".join(s for s in sentences if not BOILERPLATE.search(s)).strip()


# ---------------------------------------------------------------------------
# Fit and use the TF-IDF + SVD model
# ---------------------------------------------------------------------------

def fit_text_model(descriptions):
    """Fit the TF-IDF vectorizer and the SVD on a list of descriptions. Returns a dict.

    Settings of the TF-IDF:
      stop_words="english"  leave out words like "the", "and", "of"
      ngram_range=(1, 2)    single words and pairs of words ("pet food")
      min_df=2              a word must appear in at least 2 descriptions
                            (removes company names and typos)
      max_df=0.5            words in more than half of all descriptions are useless
      sublinear_tf=True     a word used 10 times is not 10 times as important
    """
    texts = [clean_description(text) for text in descriptions]
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=2, max_df=0.5,
                                 sublinear_tf=True, max_features=30000,
                                 token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z]+\b")
    words = vectorizer.fit_transform(texts)
    svd = TruncatedSVD(n_components=VECTOR_DIMS, random_state=RANDOM_SEED).fit(words)
    return {"vectorizer": vectorizer, "svd": svd, "vector_dims": VECTOR_DIMS,
            "explained_variance": float(svd.explained_variance_ratio_.sum())}


def normalize_rows(vectors):
    """Scale every row to length 1 (rows of zeros stay zero: no description)."""
    vectors = np.asarray(vectors, dtype=float)
    length = np.linalg.norm(vectors, axis=1, keepdims=True)
    return np.divide(vectors, length, out=np.zeros_like(vectors), where=length > 0)


def transform_texts(model, descriptions):
    """Descriptions -> description vectors (one row of VECTOR_DIMS numbers per text, length 1).

    An empty description gives a row of zeros (cosine similarity 0 to everybody).
    """
    texts = [clean_description(text) for text in descriptions]
    vectors = model["svd"].transform(model["vectorizer"].transform(texts))
    vectors[[len(text) == 0 for text in texts]] = 0.0
    return normalize_rows(vectors)


def feature_part(vectors):
    """The first FEATURE_DIMS dimensions of description vectors (the text features of the models).

    Missing vectors (rows of zeros or NaN) become NaN, so the model treats them
    as missing.
    """
    vectors = np.asarray(vectors, dtype=float)
    part = vectors[:, :FEATURE_DIMS].copy()
    empty = ~np.isfinite(vectors).all(axis=1) | (np.abs(np.nan_to_num(vectors)).sum(axis=1) == 0)
    part[empty] = np.nan
    return part


def tfidf_vectors(companies, train_tickers=None):
    """Description vectors of ALL companies from a model fitted only on the
    descriptions of train_tickers (all companies if None).

    Used by the strict evaluation: the text model must not have seen the
    descriptions of the test companies. Returns a DataFrame (index = ticker).
    """
    descriptions = companies["business_summary"]
    fit_on = descriptions if train_tickers is None else descriptions[companies["ticker"].isin(train_tickers)]
    model = fit_text_model(fit_on.tolist())
    return pd.DataFrame(transform_texts(model, descriptions.tolist()),
                        index=companies["ticker"].astype(str).to_numpy())


# ---------------------------------------------------------------------------
# Saving and loading
# ---------------------------------------------------------------------------

def train_and_save(companies):
    """Fit the text model on the descriptions of all companies and save model + vectors.

    Fitting on all descriptions does not use any multiple or beta (only the
    texts), so it does not leak the target into the evaluation.
    Returns a small report dict.
    """
    descriptions = companies["business_summary"].tolist()
    model = fit_text_model(descriptions)
    vectors = transform_texts(model, descriptions)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, TEXT_MODEL_FILE, compress=3)
    np.savez_compressed(VECTORS_FILE, tickers=companies["ticker"].astype(str).to_numpy().astype("U"),
                        vectors=vectors.astype(np.float32))
    _cache.clear()
    return {"companies": int(len(companies)),
            "with_description": int(sum(len(clean_description(t)) > 0 for t in descriptions)),
            "vocabulary": int(len(model["vectorizer"].vocabulary_)),
            "vector_dims": VECTOR_DIMS, "feature_dims": FEATURE_DIMS,
            "svd_explained_variance": round(model["explained_variance"], 3)}


def cached_load(path, loader):
    """Load a file only once (and again if it changed). None if it does not exist."""
    if not path.exists():
        return None
    changed = path.stat().st_mtime
    if path not in _cache or _cache[path][0] != changed:
        _cache[path] = (changed, loader(path))
    return _cache[path][1]


def load_text_model():
    """The saved TF-IDF + SVD model (None if not trained yet)."""
    return cached_load(TEXT_MODEL_FILE, joblib.load)


def load_company_vectors():
    """The saved description vectors: DataFrame (index = ticker, VECTOR_DIMS columns) or None."""
    def read(path):
        data = np.load(path, allow_pickle=False)
        return pd.DataFrame(data["vectors"].astype(float), index=data["tickers"].astype(str))
    return cached_load(VECTORS_FILE, read)


def description_vector(text):
    """The description vector of ONE text (e.g. typed in for a private company), or None."""
    model = load_text_model()
    if model is None or not clean_description(text):
        return None
    return transform_texts(model, [text])[0]


# ---------------------------------------------------------------------------
# Comparison experiment: sentence embeddings (not used by the app)
# ---------------------------------------------------------------------------

def embed_texts(descriptions):
    """Sentence embeddings of the descriptions with all-MiniLM-L6-v2 (384 numbers, length 1).

    A sentence embedding is made by a neural network that was trained on
    millions of sentence pairs to put texts with the same meaning close
    together. Needs the package sentence-transformers (and PyTorch); returns
    None if it is not installed.
    """
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        return None
    model = SentenceTransformer(EMBEDDING_MODEL_NAME, device="cpu")
    texts = [clean_description(text) or "unknown" for text in descriptions]
    vectors = model.encode(texts, batch_size=64, show_progress_bar=False, normalize_embeddings=True)
    vectors = np.asarray(vectors, dtype=float)
    vectors[[not clean_description(text) for text in descriptions]] = 0.0
    return vectors
