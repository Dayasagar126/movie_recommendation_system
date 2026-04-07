# ==============================================================================
#  recommender.py  —  Three-Stage Recommendation Pipeline
#
#  Stage 1 (Rank 1) : Popularity-based   → genre-level popular movies
#  Stage 2 (Rank 2) : Two-Tower model    → cosine similarity + popularity penalty
#  Stage 3 (Rank 3) : Community clusters → exploration via K-Means
# ==============================================================================

import os
import warnings
from typing import List, Dict, Any, Optional, Tuple

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.cluster import KMeans
from sklearn.preprocessing import normalize

from config import (
    TWO_TOWER_MODEL_PATH,
    LAMBDA,
    PERCENTILE_THRESHOLD,
    RANK1_TOP_N,
    RANK2_TOP_N,
    RANK3_TOP_N,
    N_CLUSTERS,
)
from data_loader import encode_texts, get_movie_embeddings

warnings.filterwarnings("ignore")


# ──────────────────────────────────────────────────────────────────────────────
#  Two-Tower Model Loader
# ──────────────────────────────────────────────────────────────────────────────

@st.cache_resource(show_spinner="🤖 Loading Two-Tower model …")
def load_two_tower_model(path: str = TWO_TOWER_MODEL_PATH):
    """
    Load the user's trained Two-Tower model.
    Supports PyTorch (.pt/.pth), Keras (.h5), and pickle (.pkl).
    Returns None and falls back to pure-BERT cosine similarity if unavailable.
    """
    if not os.path.exists(path):
        st.info(
            f"ℹ️  Two-Tower model not found at `{path}`.  "
            "Falling back to BERT cosine similarity for Rank 2.",
            icon="ℹ️",
        )
        return None

    ext = os.path.splitext(path)[1].lower()
    try:
        if ext in (".pt", ".pth"):
            import torch
            model = torch.load(path, map_location="cpu")
            model.eval()
            return ("torch", model)

        elif ext == ".h5":
            import tensorflow as tf
            model = tf.keras.models.load_model(path)
            return ("keras", model)

        elif ext == ".pkl":
            import pickle
            with open(path, "rb") as f:
                model = pickle.load(f)
            return ("pickle", model)

        else:
            st.warning(f"Unsupported model format: {ext}")
            return None

    except Exception as exc:
        st.error(f"Failed to load Two-Tower model: {exc}")
        return None


def _two_tower_score(model_bundle, user_vec: np.ndarray, movie_vec: np.ndarray) -> float:
    """
    Compute similarity score using the Two-Tower model.
    Falls back to cosine similarity if model is unavailable.
    """
    if model_bundle is None:
        # Fallback: plain cosine similarity
        return float(cosine_similarity(user_vec.reshape(1, -1), movie_vec.reshape(1, -1))[0][0])

    model_type, model = model_bundle
    try:
        if model_type == "torch":
            import torch
            uv = torch.tensor(user_vec, dtype=torch.float32).unsqueeze(0)
            mv = torch.tensor(movie_vec, dtype=torch.float32).unsqueeze(0)
            with torch.no_grad():
                score = model(uv, mv)
            return float(score.squeeze().item())

        elif model_type == "keras":
            uv = user_vec.reshape(1, -1).astype(np.float32)
            mv = movie_vec.reshape(1, -1).astype(np.float32)
            score = model.predict([uv, mv], verbose=0)
            return float(score[0][0])

        elif model_type == "pickle":
            # Assume sklearn-style predict or a callable
            if callable(model):
                return float(model(user_vec, movie_vec))
            uv = user_vec.reshape(1, -1)
            mv = movie_vec.reshape(1, -1)
            combined = np.concatenate([uv, mv], axis=1)
            return float(model.predict(combined)[0])

    except Exception:
        # Robust fallback
        return float(cosine_similarity(user_vec.reshape(1, -1), movie_vec.reshape(1, -1))[0][0])

    return 0.0


# ──────────────────────────────────────────────────────────────────────────────
#  User Embedding
# ──────────────────────────────────────────────────────────────────────────────

def build_user_vector(watched_movies: List[Dict[str, Any]]) -> np.ndarray:
    """
    Encode all watched movies into a single dense user preference vector.
    Uses BERT to encode each movie's text-blob, then averages them (mean pooling).
    """
    if not watched_movies:
        return np.zeros(384)

    texts = [
        f"{m.get('title', '')}. Genre: {m.get('genre', '')}. {m.get('overview', '')}"
        for m in watched_movies
    ]
    vecs = encode_texts(texts)
    user_vec = normalize(vecs.mean(axis=0, keepdims=True))[0]
    return user_vec


# ──────────────────────────────────────────────────────────────────────────────
#  Rank 1 — Popularity-Based Recommendation
# ──────────────────────────────────────────────────────────────────────────────

def rank1_popular(
    df: pd.DataFrame,
    genre: str = "All",
    watched_ids: set = None,
    top_n: int = RANK1_TOP_N,
) -> pd.DataFrame:
    """
    Return the most-watched movies, optionally filtered by genre.
    Excludes already-watched movies for logged-in users.
    """
    watched_ids = watched_ids or set()
    pool = df.copy()

    if genre != "All":
        pool = pool[pool["genre"].str.contains(genre, case=False, na=False)]

    pool = pool[~pool["movie_id"].isin(watched_ids)]
    pool = pool.sort_values("watch_count", ascending=False).head(top_n)
    return pool.reset_index(drop=True)


# ──────────────────────────────────────────────────────────────────────────────
#  Rank 2 — Personalised (Two-Tower + Popularity Penalty)
# ──────────────────────────────────────────────────────────────────────────────

def rank2_personalised(
    df: pd.DataFrame,
    user_vec: np.ndarray,
    movie_embeddings: np.ndarray,
    watched_ids: set = None,
    top_n: int = RANK2_TOP_N,
    lmbda: float = LAMBDA,
) -> pd.DataFrame:
    """
    Two-Tower-based personalised recommendations with popularity-bias correction.

    Score_final = CosineSim(U, M) − λ · max(log(1 + P))
    where P is the movie's watch count (normalised).
    """
    watched_ids = watched_ids or set()
    model_bundle = load_two_tower_model()

    # Filter out already-watched movies
    pool = df[~df["movie_id"].isin(watched_ids)].copy()
    if pool.empty:
        return pool

    pool = pool.reset_index(drop=True)
    pool_embeddings = movie_embeddings[pool.index]

    # Compute similarity scores
    if model_bundle is None:
        # Vectorised cosine similarity (fast)
        sims = cosine_similarity(user_vec.reshape(1, -1), pool_embeddings)[0]
    else:
        # Use the Two-Tower model (one movie at a time)
        sims = np.array([
            _two_tower_score(model_bundle, user_vec, pool_embeddings[i])
            for i in range(len(pool))
        ])

    # Popularity penalty:  S_final = S_sim - λ * log(1 + P_normalised)
    popularity_penalty = lmbda * np.log1p(pool["log_popularity"].values)
    final_scores = sims - popularity_penalty

    pool["sim_score"]    = sims
    pool["final_score"]  = final_scores
    pool["rec_reason"]   = "Personalised for you based on your watch history"

    return (
        pool
        .sort_values("final_score", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )


# ──────────────────────────────────────────────────────────────────────────────
#  Rank 3 — Community Exploration (K-Means Clustering)
# ──────────────────────────────────────────────────────────────────────────────

@st.cache_data(show_spinner="🔬 Building community clusters …", ttl=1800)
def _build_clusters(
    embeddings_tuple: tuple,       # tuple for hashability
    n_clusters: int = N_CLUSTERS,
) -> np.ndarray:
    """Fit K-Means on movie embeddings and return cluster labels."""
    embeddings = np.array(embeddings_tuple)
    n_clusters = min(n_clusters, len(embeddings) - 1)
    km = KMeans(n_clusters=n_clusters, random_state=42, n_init="auto")
    return km.fit_predict(embeddings)


def rank3_explore(
    df: pd.DataFrame,
    user_vec: np.ndarray,
    movie_embeddings: np.ndarray,
    watched_ids: set = None,
    rank2_ids: set = None,
    top_n: int = RANK3_TOP_N,
    percentile: float = PERCENTILE_THRESHOLD,
) -> pd.DataFrame:
    """
    Community-based exploration recommendations.

    1. Cluster all movies with K-Means.
    2. Find the cluster most aligned with the user vector.
    3. Select movies whose similarity score is BELOW the 50th-percentile
       (already-popular ones are in Rank 2 — we want novelty here).
    4. Score by cluster popularity with a popularity penalty.
    """
    watched_ids = watched_ids or set()
    rank2_ids   = rank2_ids or set()
    exclude_ids = watched_ids | rank2_ids

    pool = df[~df["movie_id"].isin(exclude_ids)].copy()
    if len(pool) < 5:
        return pool

    pool = pool.reset_index(drop=True)
    pool_embeddings = movie_embeddings[pool.index]

    # ── Step 1: Cosine similarity to user ────────────────────────────────────
    sims = cosine_similarity(user_vec.reshape(1, -1), pool_embeddings)[0]
    pool["sim_score"] = sims

    # ── Step 2: Keep only LESS similar movies (below percentile threshold) ───
    threshold = float(np.percentile(sims, percentile))
    exploratory = pool[pool["sim_score"] < threshold].copy()
    if exploratory.empty:
        exploratory = pool  # fallback: use full pool

    # ── Step 3: Assign cluster labels ────────────────────────────────────────
    all_emb_tuple = tuple(map(tuple, movie_embeddings))
    cluster_labels = _build_clusters(all_emb_tuple, N_CLUSTERS)

    # Find the user's closest cluster (via user_vec similarity to each cluster centroid)
    # Approximate: use the cluster with most sim-matching movies
    pool_indices   = exploratory.index.tolist()
    pool_clusters  = cluster_labels[pool_indices] if len(cluster_labels) > max(pool_indices, default=0) else np.zeros(len(pool_indices), dtype=int)
    exploratory["cluster"] = pool_clusters

    # Find dominant cluster for this user
    sims_in_pool = exploratory["sim_score"].values
    if len(sims_in_pool) > 0:
        best_cluster = exploratory.loc[
            exploratory["sim_score"].idxmax(), "cluster"
        ]
    else:
        best_cluster = 0

    cluster_pool = exploratory[exploratory["cluster"] == best_cluster].copy()
    if cluster_pool.empty:
        cluster_pool = exploratory.copy()

    # ── Step 4: Cluster scoring with popularity penalty ──────────────────────
    # Score_cluster(m) = (cluster_watch_fraction) * 1/(1 + log(1 + P_m))
    cluster_size = max(len(cluster_pool), 1)
    cluster_pool["cluster_score"] = (
        cluster_pool["watch_count"] / cluster_pool["watch_count"].sum().clip(1)
    ) / (1 + np.log1p(cluster_pool["log_popularity"].values))

    cluster_pool["rec_reason"] = (
        "Discovered from community of viewers with similar taste"
    )

    return (
        cluster_pool
        .sort_values("cluster_score", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )


# ──────────────────────────────────────────────────────────────────────────────
#  Prompt-Based Search
# ──────────────────────────────────────────────────────────────────────────────

def prompt_search(
    df: pd.DataFrame,
    movie_embeddings: np.ndarray,
    prompt: str,
    genre_filter: str = "All",
    top_n: int = 10,
    lmbda: float = LAMBDA,
) -> pd.DataFrame:
    """
    Encode the user's natural-language prompt with BERT and return the most
    semantically similar movies, with optional genre filter + popularity penalty.
    """
    if not prompt.strip():
        return pd.DataFrame()

    query_vec = encode_texts([prompt])[0]
    query_vec = normalize(query_vec.reshape(1, -1))[0]

    pool = df.copy()
    if genre_filter != "All":
        pool = pool[pool["genre"].str.contains(genre_filter, case=False, na=False)]

    if pool.empty:
        return pool

    pool = pool.reset_index(drop=True)
    pool_embeddings = movie_embeddings[pool.index]

    sims = cosine_similarity(query_vec.reshape(1, -1), pool_embeddings)[0]
    penalty = lmbda * np.log1p(pool["log_popularity"].values)
    final_scores = sims - penalty

    pool["sim_score"]   = sims
    pool["final_score"] = final_scores
    pool["rec_reason"]  = f'Matched to your prompt: "{prompt[:60]}…"' if len(prompt) > 60 else f'Matched to: "{prompt}"'

    return (
        pool
        .sort_values("final_score", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )


# ──────────────────────────────────────────────────────────────────────────────
#  Full Pipeline Orchestrator
# ──────────────────────────────────────────────────────────────────────────────

def full_pipeline(
    df: pd.DataFrame,
    movie_embeddings: np.ndarray,
    watched_movies: List[Dict[str, Any]],
    watched_ids: set,
    genre: str = "All",
) -> Dict[str, pd.DataFrame]:
    """
    Run the complete 3-stage pipeline and return results keyed by stage name.

    Returns:
        {
          "rank1": DataFrame,  # always present
          "rank2": DataFrame,  # only if len(watched) >= MIN_WATCHED_FOR_RANK2
          "rank3": DataFrame,  # only if len(watched) >= MIN_WATCHED_FOR_RANK2
          "user_vec": np.ndarray,
        }
    """
    from config import MIN_WATCHED_FOR_RANK2

    results = {}

    # ── Rank 1 (always available) ─────────────────────────────────────────────
    results["rank1"] = rank1_popular(df, genre=genre, watched_ids=watched_ids)

    # ── Rank 2 & 3 (require watch history) ───────────────────────────────────
    if len(watched_movies) >= MIN_WATCHED_FOR_RANK2:
        user_vec = build_user_vector(watched_movies)
        results["user_vec"] = user_vec

        r2 = rank2_personalised(df, user_vec, movie_embeddings, watched_ids=watched_ids)
        results["rank2"] = r2

        rank2_ids = set(r2["movie_id"].tolist())
        results["rank3"] = rank3_explore(
            df, user_vec, movie_embeddings,
            watched_ids=watched_ids,
            rank2_ids=rank2_ids,
        )
    else:
        results["rank2"] = pd.DataFrame()
        results["rank3"] = pd.DataFrame()
        results["user_vec"] = np.zeros(384)

    return results
