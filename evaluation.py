# ============================================================
# evaluation.py
# Split data, metrik evaluasi, waktu eksekusi, dan memory usage
# ============================================================

import math
import time
import tracemalloc
from typing import Dict, List, Tuple

import pandas as pd

from config import TOP_K_NEIGHBORS, TOP_N_RECOMMENDATIONS
from content_based_filtering import build_cbf_model, recommend_cbf
from data_preparation import build_popularity_list, build_user_item_interactions
from user_based_collaborative_filtering import build_ubcf_model, recommend_ubcf
from utils import extract_metadata_from_track_key, safe_meta_value


def build_train_test_split(raw_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    train_parts = []
    test_rows = []

    if raw_df.empty:
        return raw_df.copy(), pd.DataFrame(columns=["username", "test_item"])

    for username, user_df in raw_df.groupby("username"):
        user_df = user_df.sort_values("listened_at").copy()
        unique_items_in_order = list(dict.fromkeys(user_df["track_key"].tolist()))

        # Minimal harus punya >= 2 item unik agar bisa train-test
        if len(unique_items_in_order) < 2:
            continue

        test_item = unique_items_in_order[-1]
        train_df = user_df[user_df["track_key"] != test_item].copy()

        if train_df["track_key"].nunique() < 1:
            continue

        train_parts.append(train_df)
        test_rows.append({
            "username": username,
            "test_item": test_item
        })

    train_raw = pd.concat(train_parts, ignore_index=True) if train_parts else pd.DataFrame(columns=raw_df.columns)
    test_df = pd.DataFrame(test_rows)

    return train_raw, test_df


def compute_ranking_metrics(test_item: str, recommendations: List[str], top_n: int) -> Dict:
    hit = int(test_item in recommendations)
    precision = hit / top_n
    recall = float(hit)

    if hit:
        rank = recommendations.index(test_item) + 1
        ndcg = 1 / math.log2(rank + 1)
        mrr = 1 / rank
    else:
        rank = None
        ndcg = 0.0
        mrr = 0.0

    return {
        "hit_rate_at_n": hit,
        "precision_at_n": precision,
        "recall_at_n": recall,
        "ndcg_at_n": ndcg,
        "mrr_at_n": mrr,
        "found_rank": rank
    }


def recommendation_rows_to_df(
    algorithm_name: str,
    username: str,
    recs: List[Tuple[str, float]],
    track_catalog_lookup: Dict[str, dict]
) -> List[dict]:
    rows = []

    for rank, (track_key, score) in enumerate(recs, start=1):
        meta = track_catalog_lookup.get(track_key, {})

        track_name = safe_meta_value(meta.get("track_name", ""))
        artist_name = safe_meta_value(meta.get("artist_name", ""))
        release_name = safe_meta_value(meta.get("release_name", ""))
        recording_mbid = safe_meta_value(meta.get("recording_mbid", ""))

        if not track_name:
            fallback_track, fallback_artist = extract_metadata_from_track_key(track_key)
            track_name = fallback_track

            if not artist_name:
                artist_name = fallback_artist

        rows.append({
            "algorithm": algorithm_name,
            "username": username,
            "rank": rank,
            "track_key": track_key,
            "score": score,
            "track_name": track_name,
            "artist_name": artist_name,
            "release_name": release_name,
            "recording_mbid": recording_mbid
        })

    return rows


def evaluate_methods(raw_df: pd.DataFrame, track_catalog: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_raw, test_df = build_train_test_split(raw_df)

    if test_df.empty:
        raise ValueError("Tidak ada user yang bisa dievaluasi. Minimal tiap user harus punya >= 2 lagu unik.")

    train_interactions = build_user_item_interactions(train_raw)
    popularity_list = build_popularity_list(train_interactions)
    track_catalog_lookup = track_catalog.set_index("track_key").to_dict(orient="index")

    eval_rows = []
    rec_rows = []
    memory_usage = {}

    # Evaluasi Content-Based Filtering
    print("\n=== EVALUASI CBF ===")
    tracemalloc.start()
    t0 = time.perf_counter()

    cbf_model = build_cbf_model(track_catalog)

    for row in test_df.itertuples(index=False):
        recs = recommend_cbf(
            username=row.username,
            interactions_df=train_interactions,
            cbf_model=cbf_model,
            popularity_list=popularity_list,
            top_n=TOP_N_RECOMMENDATIONS
        )

        rec_items = [item for item, _ in recs]
        metrics = compute_ranking_metrics(row.test_item, rec_items, TOP_N_RECOMMENDATIONS)

        eval_rows.append({
            "algorithm": "Content-Based Filtering",
            "username": row.username,
            "test_item": row.test_item,
            **metrics
        })

        rec_rows.extend(
            recommendation_rows_to_df(
                algorithm_name="Content-Based Filtering",
                username=row.username,
                recs=recs,
                track_catalog_lookup=track_catalog_lookup
            )
        )

    cbf_time = time.perf_counter() - t0
    _, cbf_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    memory_usage["Content-Based Filtering"] = cbf_peak / (1024 * 1024)
    del cbf_model

    # Evaluasi User-Based Collaborative Filtering
    print("=== EVALUASI UBCF ===")
    tracemalloc.start()
    t1 = time.perf_counter()

    ubcf_model = build_ubcf_model(train_interactions)

    for row in test_df.itertuples(index=False):
        recs = recommend_ubcf(
            username=row.username,
            ubcf_model=ubcf_model,
            popularity_list=popularity_list,
            top_n=TOP_N_RECOMMENDATIONS,
            top_k_neighbors=TOP_K_NEIGHBORS
        )

        rec_items = [item for item, _ in recs]
        metrics = compute_ranking_metrics(row.test_item, rec_items, TOP_N_RECOMMENDATIONS)

        eval_rows.append({
            "algorithm": "User-Based Collaborative Filtering",
            "username": row.username,
            "test_item": row.test_item,
            **metrics
        })

        rec_rows.extend(
            recommendation_rows_to_df(
                algorithm_name="User-Based Collaborative Filtering",
                username=row.username,
                recs=recs,
                track_catalog_lookup=track_catalog_lookup
            )
        )

    ubcf_time = time.perf_counter() - t1
    _, ubcf_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    memory_usage["User-Based Collaborative Filtering"] = ubcf_peak / (1024 * 1024)
    del ubcf_model

    eval_df = pd.DataFrame(eval_rows)
    rec_df = pd.DataFrame(rec_rows)

    summary_rows = []

    for algorithm in eval_df["algorithm"].unique():
        part = eval_df[eval_df["algorithm"] == algorithm]
        exec_time = cbf_time if algorithm == "Content-Based Filtering" else ubcf_time

        summary_rows.append({
            "algorithm": algorithm,
            "users_evaluated": len(part),
            "hit_rate_at_n_mean": part["hit_rate_at_n"].mean(),
            "precision_at_n_mean": part["precision_at_n"].mean(),
            "recall_at_n_mean": part["recall_at_n"].mean(),
            "ndcg_at_n_mean": part["ndcg_at_n"].mean(),
            "mrr_at_n_mean": part["mrr_at_n"].mean(),
            "execution_time_sec": exec_time,
            "memory_usage_mb": memory_usage.get(algorithm, 0.0)
        })

    summary_df = pd.DataFrame(summary_rows)

    return eval_df, rec_df, summary_df, test_df
