# ============================================================
# final_recommendation.py
# Generate rekomendasi final untuk seluruh user
# ============================================================

from typing import List, Tuple

import pandas as pd

from config import TOP_K_NEIGHBORS, TOP_N_RECOMMENDATIONS
from content_based_filtering import build_cbf_model, recommend_cbf
from data_preparation import build_popularity_list
from evaluation import recommendation_rows_to_df
from user_based_collaborative_filtering import build_ubcf_model, recommend_ubcf


def generate_final_recommendations(
    interactions_df: pd.DataFrame,
    track_catalog: pd.DataFrame,
    usernames: List[str]
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    popularity_list = build_popularity_list(interactions_df)
    track_catalog_lookup = track_catalog.set_index("track_key").to_dict(orient="index")

    cbf_model = build_cbf_model(track_catalog)
    ubcf_model = build_ubcf_model(interactions_df)

    cbf_rows = []
    ubcf_rows = []

    print("\n=== GENERATE REKOMENDASI FINAL ===")
    for i, username in enumerate(usernames, start=1):
        print(f"[{i}/{len(usernames)}] user: {username}")

        cbf_recs = recommend_cbf(
            username=username,
            interactions_df=interactions_df,
            cbf_model=cbf_model,
            popularity_list=popularity_list,
            top_n=TOP_N_RECOMMENDATIONS
        )

        ubcf_recs = recommend_ubcf(
            username=username,
            ubcf_model=ubcf_model,
            popularity_list=popularity_list,
            top_n=TOP_N_RECOMMENDATIONS,
            top_k_neighbors=TOP_K_NEIGHBORS
        )

        cbf_rows.extend(
            recommendation_rows_to_df(
                algorithm_name="Content-Based Filtering",
                username=username,
                recs=cbf_recs,
                track_catalog_lookup=track_catalog_lookup
            )
        )

        ubcf_rows.extend(
            recommendation_rows_to_df(
                algorithm_name="User-Based Collaborative Filtering",
                username=username,
                recs=ubcf_recs,
                track_catalog_lookup=track_catalog_lookup
            )
        )

    return pd.DataFrame(cbf_rows), pd.DataFrame(ubcf_rows)
