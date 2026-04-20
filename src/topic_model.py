"""
topic_model.py — BERTopic pipeline with seed topic injection.
Supports three modes: unseeded, seeded, seeded+merged.
Handles corporate SSL proxies transparently.
"""
from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
# Ensure repo root is on sys.path regardless of how this file is invoked
_repo_root = str(_Path(__file__).resolve().parents[1])
if _repo_root not in _sys.path:
    _sys.path.insert(0, _repo_root)
import pickle, time
from pathlib import Path
from typing import Optional, Tuple
import numpy as np
import pandas as pd

from bertopic import BERTopic
from bertopic.representation import KeyBERTInspired
from sentence_transformers import SentenceTransformer
from umap import UMAP
from hdbscan import HDBSCAN
from sklearn.feature_extraction.text import CountVectorizer

from src.utils import (
    load_config, detect_device, seed_list_for_berttopic,
    topic_names_from_seeds, seed_metadata, processed_path, ROOT,
    apply_ssl_workaround, get_model_path,
)
from src.preprocess import preprocess, load_raw

# Apply SSL workaround at module load (handles corporate proxies / ZScaler)
_ssl_msg = apply_ssl_workaround()


# ── cache paths ───────────────────────────────────────────────────────────────
def _cache_dir() -> Path:
    d = processed_path() / "models"
    d.mkdir(parents=True, exist_ok=True)
    return d

def _model_path(mode: str) -> Path:
    return _cache_dir() / f"berttopic_{mode}.pkl"

def _results_path(mode: str) -> Path:
    return processed_path() / f"topics_{mode}.csv"


# ── build sub-components ──────────────────────────────────────────────────────
def _build_components(cfg: dict) -> Tuple:
    device = detect_device()
    model_path = get_model_path(cfg["embedding"]["model_name"])

    print(f"  Device:     {device}")
    print(f"  SSL status: {_ssl_msg}")
    print(f"  Model:      {model_path}")

    embedding_model = SentenceTransformer(model_path, device=device)

    umap_model = UMAP(
        n_neighbors  = cfg["umap"]["n_neighbors"],
        n_components = cfg["umap"]["n_components"],
        min_dist     = cfg["umap"]["min_dist"],
        metric       = cfg["umap"]["metric"],
        random_state = cfg["umap"]["random_state"],
        low_memory   = cfg["umap"]["low_memory"],
    )
    hdbscan_model = HDBSCAN(
        min_cluster_size         = cfg["hdbscan"]["min_cluster_size"],
        min_samples              = cfg["hdbscan"]["min_samples"],
        metric                   = cfg["hdbscan"]["metric"],
        cluster_selection_method = cfg["hdbscan"]["cluster_selection_method"],
        prediction_data          = cfg["hdbscan"]["prediction_data"],
    )
    vectorizer = CountVectorizer(
        ngram_range  = tuple(cfg["vectorizer"]["ngram_range"]),
        stop_words   = cfg["vectorizer"]["stop_words"],
        min_df       = cfg["vectorizer"]["min_df"],
        max_features = cfg["vectorizer"]["max_features"],
    )
    return embedding_model, umap_model, hdbscan_model, vectorizer


# ── fit one model ─────────────────────────────────────────────────────────────
def fit_model(
    docs: list[str],
    mode: str = "seeded",
    cfg: Optional[dict] = None,
    force_refit: bool = False,
) -> Tuple[BERTopic, list[int], np.ndarray]:
    """
    Fit BERTopic.

    Args:
        docs        : list of clean text strings
        mode        : 'unseeded' | 'seeded' | 'seeded_merged'
        cfg         : config dict (loads from YAML if None)
        force_refit : ignore cached model and refit

    Returns:
        (model, topics, probs)
    """
    assert mode in ("unseeded", "seeded", "seeded_merged"), f"Unknown mode: {mode}"
    cache = _model_path(mode)

    if cache.exists() and not force_refit:
        print(f"  Loading cached [{mode}] model ...")
        with open(cache, "rb") as fh:
            data = pickle.load(fh)
        return data["model"], data["topics"], data["probs"]

    if cfg is None:
        cfg = load_config()

    print(f"\n  Fitting BERTopic [{mode}] on {len(docs)} documents ...")
    t0 = time.time()

    emb_model, umap_model, hdbscan_model, vectorizer = _build_components(cfg)

    kwargs: dict = dict(
        embedding_model      = emb_model,
        umap_model           = umap_model,
        hdbscan_model        = hdbscan_model,
        vectorizer_model     = vectorizer,
        representation_model = KeyBERTInspired(),
        top_n_words          = cfg["topic_model"]["top_n_words"],
        calculate_probabilities = cfg["topic_model"]["calculate_probabilities"],
        verbose              = True,
    )

    if mode in ("seeded", "seeded_merged"):
        seeds = seed_list_for_berttopic(ROOT / "seeds" / "hr_topics.yaml")
        kwargs["seed_topic_list"] = seeds
        print(f"  Injected {len(seeds)} seed topics")

    model = BERTopic(**kwargs)
    topics, probs = model.fit_transform(docs)

    if mode == "seeded_merged":
        groups = _find_merge_candidates(model)
        if groups:
            print(f"  Merging {len(groups)} topic groups ...")
            for group in groups:
                try:
                    model.merge_topics(docs, group)
                except Exception as e:
                    print(f"    Merge warning: {e}")
            topics, probs = model.transform(docs)

    elapsed = time.time() - t0
    print(f"  Done in {elapsed:.1f}s | {len(set(topics))} topics found")

    with open(cache, "wb") as fh:
        pickle.dump({"model": model, "topics": topics, "probs": probs}, fh)

    return model, topics, probs


def _find_merge_candidates(model: BERTopic, threshold: float = 0.85) -> list[list[int]]:
    """Find topic clusters with high word overlap — merge candidates."""
    try:
        info = model.get_topic_info()
        topic_ids = [t for t in info["Topic"].tolist() if t != -1]
        groups: list[list[int]] = []
        used: set[int] = set()
        for i, t1 in enumerate(topic_ids):
            if t1 in used:
                continue
            group = [t1]
            w1 = {w for w, _ in (model.get_topic(t1) or [])}
            for t2 in topic_ids[i+1:]:
                if t2 in used:
                    continue
                w2 = {w for w, _ in (model.get_topic(t2) or [])}
                overlap = len(w1 & w2) / max(len(w1 | w2), 1)
                if overlap >= threshold:
                    group.append(t2)
            if len(group) > 1:
                groups.append(group)
                used.update(group)
        return groups
    except Exception:
        return []


# ── 2D UMAP for scatter visualisation ────────────────────────────────────────
def build_2d_embeddings(
    model: BERTopic,
    docs: list[str],
    cfg: Optional[dict] = None,
) -> np.ndarray:
    if cfg is None:
        cfg = load_config()
    v = cfg["visualization"]
    embeddings = model._extract_embeddings(docs)
    return UMAP(
        n_neighbors  = v["umap_2d_neighbors"],
        n_components = 2,
        min_dist     = v["umap_2d_min_dist"],
        metric       = "cosine",
        random_state = 42,
    ).fit_transform(embeddings)


# ── save labelled results ─────────────────────────────────────────────────────
def save_results(
    df: pd.DataFrame,
    topics: list[int],
    probs: np.ndarray,
    model: BERTopic,
    mode: str,
    embeddings_2d: Optional[np.ndarray] = None,
) -> pd.DataFrame:
    out = df.copy()
    out["topic_id"]   = topics
    out["topic_prob"] = probs.max(axis=1) if probs.ndim > 1 else probs

    topic_info = model.get_topic_info()
    label_map  = dict(zip(topic_info["Topic"], topic_info["Name"]))
    out["topic_label"] = out["topic_id"].map(label_map).fillna("Outlier")

    seed_names = topic_names_from_seeds()
    out["seed_topic"] = out["topic_id"].apply(
        lambda t: seed_names[t] if 0 <= t < len(seed_names) else (
            "outlier" if t == -1 else f"discovered_{t}"
        )
    )
    if embeddings_2d is not None:
        out["x"] = embeddings_2d[:, 0]
        out["y"] = embeddings_2d[:, 1]

    # Aliases so the Streamlit dashboard finds expected column names
    out["confidence"] = out["topic_prob"]
    out["channel"]    = out["channel_type"]

    path = _results_path(mode)
    out.to_csv(path, index=False)
    try:
        label = path.relative_to(ROOT)
    except ValueError:
        label = path
    print(f"  Results saved -> {label}")
    return out


# ── run all three modes ───────────────────────────────────────────────────────
def run_all_modes(force_refit: bool = False) -> dict[str, pd.DataFrame]:
    cfg  = load_config()
    df   = preprocess(load_raw())
    docs = df["text_clean"].tolist()
    results = {}

    for mode in ("unseeded", "seeded", "seeded_merged"):
        print(f"\n{'='*60}\n  Mode: {mode}\n{'='*60}")
        model, topics, probs = fit_model(docs, mode=mode, cfg=cfg, force_refit=force_refit)
        try:
            emb2d = build_2d_embeddings(model, docs, cfg)
        except Exception as e:
            print(f"  2D embedding skipped: {e}")
            emb2d = None
        results[mode] = save_results(df, topics, probs, model, mode, emb2d)

    return results


if __name__ == "__main__":
    import sys
    run_all_modes(force_refit="--force" in sys.argv)
