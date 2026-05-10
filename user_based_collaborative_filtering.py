# ============================================================
# user_based_collaborative_filtering.py
# Implementasi metode User-Based Collaborative Filtering
# ============================================================

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

from config import TOP_K_NEIGHBORS, TOP_N_RECOMMENDATIONS
from content_based_filtering import fill_with_popular


def build_ubcf_model(interactions_df: pd.DataFrame) -> Dict:
    if interactions_df.empty:
        return {
            "pivot": pd.DataFrame(),
            "user_similarity": pd.DataFrame()
        }

    pivot = interactions_df.pivot_table(
        index="username",
        columns="track_key",
        values="interaction_count",
        aggfunc="sum",
        fill_value=0
    )

    if pivot.shape[0] == 0:
        return {
            "pivot": pivot,
            "user_similarity": pd.DataFrame()
        }

    sim_matrix = cosine_similarity(pivot.values)
    sim_df = pd.DataFrame(sim_matrix, index=pivot.index, columns=pivot.index)

    return {
        "pivot": pivot,
        "user_similarity": sim_df
    }


def recommend_ubcf(
    username: str,
    ubcf_model: Dict,
    popularity_list: List[str],
    top_n: int = TOP_N_RECOMMENDATIONS,
    top_k_neighbors: int = TOP_K_NEIGHBORS
) -> List[Tuple[str, float]]:
    pivot = ubcf_model["pivot"]
    user_similarity = ubcf_model["user_similarity"]

    if pivot.empty or username not in pivot.index:
        return fill_with_popular([], set(), popularity_list, top_n)

    user_vector = pivot.loc[username]
    seen_items = set(user_vector[user_vector > 0].index.tolist())

    sims = user_similarity.loc[username].drop(username, errors="ignore")
    sims = sims[sims > 0].sort_values(ascending=False)

    if sims.empty:
        return fill_with_popular([], seen_items, popularity_list, top_n)

    neighbors = sims.head(top_k_neighbors)
    neighbor_matrix = pivot.loc[neighbors.index]

    weighted_scores = (
        neighbor_matrix.mul(neighbors, axis=0).sum(axis=0)
        / (np.abs(neighbors).sum() + 1e-12)
    )

    if weighted_scores.empty:
        return fill_with_popular([], seen_items, popularity_list, top_n)

    weighted_scores.loc[list(seen_items)] = -np.inf
    ranked = weighted_scores.sort_values(ascending=False)

    recs = []
    for item, score in ranked.items():
        if item in seen_items:
            continue

        recs.append((item, float(score)))

        if len(recs) >= top_n:
            break

    recs = fill_with_popular(recs, seen_items, popularity_list, top_n)
    return recs[:top_n]
