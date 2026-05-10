# ============================================================
# content_based_filtering.py
# Implementasi metode Content-Based Filtering
# ============================================================

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from config import TOP_N_RECOMMENDATIONS


def build_cbf_model(track_catalog: pd.DataFrame) -> Dict:
    if track_catalog.empty:
        return {
            "vectorizer": None,
            "item_matrix": None,
            "track_catalog": track_catalog.copy(),
            "track_keys": [],
            "track_index": {}
        }

    vectorizer = TfidfVectorizer(
        token_pattern=r"(?u)\b\w+\b",
        min_df=1
    )

    item_matrix = vectorizer.fit_transform(track_catalog["content_text"].fillna("unknown"))

    track_keys = track_catalog["track_key"].tolist()
    track_index = {track_key: idx for idx, track_key in enumerate(track_keys)}

    return {
        "vectorizer": vectorizer,
        "item_matrix": item_matrix,
        "track_catalog": track_catalog.copy(),
        "track_keys": track_keys,
        "track_index": track_index
    }


def fill_with_popular(
    current_recs: List[Tuple[str, float]],
    seen_items: set,
    popularity_list: List[str],
    top_n: int
) -> List[Tuple[str, float]]:
    used = {item for item, _ in current_recs}

    for item in popularity_list:
        if item in seen_items or item in used:
            continue

        current_recs.append((item, 0.0))
        used.add(item)

        if len(current_recs) >= top_n:
            break

    return current_recs


def recommend_cbf(
    username: str,
    interactions_df: pd.DataFrame,
    cbf_model: Dict,
    popularity_list: List[str],
    top_n: int = TOP_N_RECOMMENDATIONS
) -> List[Tuple[str, float]]:
    user_hist = interactions_df[interactions_df["username"] == username].copy()

    if user_hist.empty:
        return fill_with_popular([], set(), popularity_list, top_n)

    track_index = cbf_model["track_index"]
    item_matrix = cbf_model["item_matrix"]
    track_keys = cbf_model["track_keys"]

    if item_matrix is None or len(track_keys) == 0:
        seen = set(user_hist["track_key"].tolist())
        return fill_with_popular([], seen, popularity_list, top_n)

    seen_items = set(user_hist["track_key"].tolist())

    valid_hist = user_hist[user_hist["track_key"].isin(track_index.keys())].copy()
    if valid_hist.empty:
        return fill_with_popular([], seen_items, popularity_list, top_n)

    hist_indices = [track_index[item] for item in valid_hist["track_key"].tolist()]
    weights = valid_hist["interaction_count"].to_numpy().reshape(-1, 1)

    weighted_history_matrix = item_matrix[hist_indices].multiply(weights)
    profile_vector = np.asarray(weighted_history_matrix.sum(axis=0))

    if profile_vector.ndim == 1:
        profile_vector = profile_vector.reshape(1, -1)

    similarity_scores = cosine_similarity(profile_vector, item_matrix).ravel()

    for seen_item in seen_items:
        if seen_item in track_index:
            similarity_scores[track_index[seen_item]] = -np.inf

    ranked_indices = np.argsort(similarity_scores)[::-1]

    recs = []
    for idx in ranked_indices:
        item = track_keys[idx]
        score = float(similarity_scores[idx])

        if item in seen_items:
            continue

        recs.append((item, score))

        if len(recs) >= top_n:
            break

    recs = fill_with_popular(recs, seen_items, popularity_list, top_n)
    return recs[:top_n]
