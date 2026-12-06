# AI notice: Created with the assistance of Claude Code (Anthropic).
# Reviewed and adapted by the project team.
"""
experiments.py - the extra tests behind the choices of the peer models.

train_peer_models.py trains the CHOSEN setup. This file repeats the evaluation
with other setups, to show WHY they were chosen (see docs/process_and_learnings.md):

    data_filter   rows with a currency mismatch or a failed share count check
                  (multiples_history.csv) left out (chosen) or kept
    text          no text features / TF-IDF + SVD (chosen) / sentence embeddings
                  (all-MiniLM-L6-v2, a small neural network, needs sentence-transformers)
    mlp           a neural network (sklearn MLPRegressor) on all features
                  incl. the peer median, compared with Ridge and gradient boosting

All experiments use the evaluation of train_peer_models.evaluate_kind: the MAIN
split is the company + time split (other companies AND later years; the text
model, the growth model, the similarity weights and all hyperparameters are
fitted on the training companies' years <= 2018 only). To save time, gradient
boosting uses fixed settings in the data_filter and text experiments (it is
tuned in train_peer_models.py and in the mlp experiment).
The results are saved in models/ml_experiments_report.json.

Run from the project folder (after python -m ml.train_all), about 1-2 hours:

    python -m ml.experiments                 # all experiments
    python -m ml.experiments text mlp        # only some
"""

import json
import sys
import time
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from ml import panel
from ml import text_features as tf
from ml import train_peer_models as tp

EXPERIMENTS_FILE = tp.MODELS_DIR / "ml_experiments_report.json"
EMBEDDINGS_FILE = tp.MODELS_DIR / "description_embeddings.npz"
MULTIPLES = ["ev_ebitda", "ev_revenue"]


def log(message):
    """Print a message with the time."""
    print(f"{datetime.now():%H:%M:%S} {message}", flush=True)


def short(result):
    """The key numbers of one evaluation per split and method: test MAE (overall and per
    region), MAE in logs, % closer than the industry median, train MAE."""
    out = {}
    for split in ["company_time_split", "cv", "time_split", "snapshot", "snapshot_ttm"]:
        if split not in result:
            continue
        out[split] = {method: {"mae": values["overall"]["mae"],
                               "mae_log": values["overall"].get("mae_log"),
                               "median_ae": values["overall"]["median_ae"],
                               "closer_pct": values["overall"]["closer_than_industry_median_pct"],
                               "train_mae": values["overall"].get("train_mae"),
                               **{f"mae_{r}": values[r]["mae"] for r in tp.REGIONS if r in values},
                               "rows": values["overall"]["rows"]}
                      for method, values in result[split].items()}
        if f"{split}_settings" in result:
            out[f"{split}_settings"] = result[f"{split}_settings"]
        if f"{split}_rows" in result:
            out[f"{split}_rows"] = result[f"{split}_rows"]
    return out


# ---------------------------------------------------------------------------
# Text representations
# ---------------------------------------------------------------------------

def raw_embeddings(companies):
    """Sentence embeddings (384 numbers) of all descriptions, DataFrame (index = ticker), or
    None if sentence-transformers is not installed. Cached in models/description_embeddings.npz."""
    if EMBEDDINGS_FILE.exists():
        data = np.load(EMBEDDINGS_FILE, allow_pickle=False)
        raw = pd.DataFrame(data["vectors"].astype(float), index=data["tickers"].astype(str))
        return raw.reindex(companies["ticker"].astype(str))
    started = time.time()
    vectors = tf.embed_texts(companies["business_summary"].tolist())
    if vectors is None:
        return None
    log(f"embeddings of {len(vectors)} descriptions computed in {time.time() - started:.0f} s (CPU)")
    np.savez_compressed(EMBEDDINGS_FILE, tickers=companies["ticker"].astype(str).to_numpy().astype("U"),
                        vectors=vectors.astype(np.float16))
    return pd.DataFrame(vectors, index=companies["ticker"].astype(str).to_numpy())


def embedding_factory(raw):
    """function(train_tickers) -> embeddings reduced with PCA to 50 dimensions, PCA fitted
    on the training companies only (None = all companies).

    PCA = principal component analysis: like the SVD of the TF-IDF, it finds the
    directions in which the vectors differ most and keeps the 50 most important
    ones, so the embeddings can be used exactly like the TF-IDF + SVD vectors.
    """
    values = np.nan_to_num(raw.to_numpy(dtype=float))
    has_text = np.abs(values).sum(axis=1) > 0

    def vectors(train_tickers):
        fit_rows = has_text if train_tickers is None else has_text & raw.index.isin(list(train_tickers))
        pca = PCA(n_components=tf.VECTOR_DIMS, random_state=tf.RANDOM_SEED).fit(values[fit_rows])
        reduced = np.zeros((len(values), tf.VECTOR_DIMS))
        reduced[has_text] = pca.transform(values[has_text])
        return pd.DataFrame(tf.normalize_rows(reduced), index=raw.index)
    return vectors


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run(which=("data_filter", "text", "mlp")):
    """Run the experiments and save models/ml_experiments_report.json. Returns the report."""
    started = time.time()
    report = {}
    if EXPERIMENTS_FILE.exists():
        with open(EXPERIMENTS_FILE, encoding="utf-8") as file:
            report = json.load(file)          # keep the results of experiments not run now
    report["run_at"] = datetime.now().isoformat(timespec="seconds")
    sources = tp.prepare_sources(lambda message, fraction: log(message))
    tfidf = tp.text_vector_factory(sources)
    say = lambda message: log(f"    {message}") if "preparing" in message else None

    if "data_filter" in which:
        log("Experiment: data filter (currency mismatch / failed share check)")
        report["data_filter"] = {}
        for target in MULTIPLES:
            for drop in [True, False]:
                rows = panel.panel_rows(sources, target, sources["vectors"], drop_flagged=drop)
                log(f"  {target}, drop flagged rows = {drop}: {len(rows)} rows")
                result = tp.evaluate_kind(rows, sources, tfidf, "multiple", tune_boosting=False,
                                          splits_to_run=("company_time_split", "cv"), progress=say)["result"]
                report["data_filter"][f"{target}_drop_{drop}"] = short(result)
        save(report, started)

    if "text" in which:
        log("Experiment: text representations")
        variants = {"no_text": lambda train: None, "tfidf_svd": tfidf}
        raw = raw_embeddings(sources["companies"])
        if raw is not None:
            variants["sentence_embeddings"] = embedding_factory(raw)
        report["text"] = {}
        for target in MULTIPLES:
            rows = panel.panel_rows(sources, target, sources["vectors"])
            for name, factory in variants.items():
                log(f"  {target}: {name}")
                result = tp.evaluate_kind(rows, sources, factory, "multiple", with_text=name != "no_text",
                                          tune_boosting=False, splits_to_run=("company_time_split", "cv"),
                                          progress=say)["result"]
                report["text"][f"{target}_{name}"] = dict(short(result),
                                                          similarity_settings=result["similarity_settings_all_rows"])
                save(report, started)
        rows = panel.beta_rows(sources, sources["vectors"])
        for name, factory in variants.items():
            log(f"  beta: {name}")
            result = tp.evaluate_kind(rows, sources, factory, "beta", with_text=name != "no_text",
                                      tune_boosting=False)["result"]
            report["text"][f"beta_{name}"] = dict(short(result),
                                                  similarity_settings=result["similarity_settings_all_rows"])
        save(report, started)

    if "mlp" in which:
        log("Experiment: neural network (MLP) vs Ridge vs gradient boosting, all with log(peer median)")
        report["mlp"] = {}
        for target in MULTIPLES:
            rows = panel.panel_rows(sources, target, sources["vectors"])
            log(f"  {target}")
            result = tp.evaluate_kind(rows, sources, tfidf, "multiple", models=("ridge", "boosting", "mlp"),
                                      splits_to_run=("company_time_split",), extra_numeric=("log_peer_median",),
                                      progress=say)["result"]
            report["mlp"][target] = short(result)
            save(report, started)
    return report


def save(report, started):
    """Write the report (after every experiment, so nothing is lost if a later one fails)."""
    report["duration_seconds"] = round(time.time() - started, 1)
    with open(EXPERIMENTS_FILE, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=2, default=lambda v: v.tolist() if hasattr(v, "tolist") else str(v))
    log(f"Saved {EXPERIMENTS_FILE}")


if __name__ == "__main__":
    run(tuple(sys.argv[1:]) or ("data_filter", "text", "mlp"))
    sys.exit(0)
