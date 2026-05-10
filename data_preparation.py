# ============================================================
# data_preparation.py
# Pengambilan data, preprocessing, katalog lagu, interaksi user-item,
# dan dummy user untuk eksperimen.
# ============================================================

import time
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

from config import LISTEN_COUNT_PER_USER, RANDOM_SEED, REQUEST_DELAY
from utils import (
    build_content_text,
    detect_username_column,
    extract_metadata_from_track_key,
    last_non_empty,
    make_track_key,
    safe_get,
    safe_meta_value,
)


def fetch_user_listens(username: str, count: int = LISTEN_COUNT_PER_USER) -> List[dict]:
    data = safe_get(f"/user/{username}/listens", params={"count": count})
    if not data:
        return []

    payload = data.get("payload", {})
    listens = payload.get("listens", [])
    return listens if isinstance(listens, list) else []


def parse_listen_item(username: str, item: dict) -> Optional[dict]:
    track_metadata = item.get("track_metadata", {}) or {}
    additional_info = track_metadata.get("additional_info", {}) or {}

    track_name = track_metadata.get("track_name")
    artist_name = track_metadata.get("artist_name")
    release_name = track_metadata.get("release_name")

    recording_mbid = (
        additional_info.get("recording_mbid")
        or track_metadata.get("recording_mbid")
        or item.get("recording_mbid")
    )

    listened_at = item.get("listened_at") or 0

    track_key = make_track_key(track_name, artist_name, recording_mbid)
    if not track_key:
        return None

    return {
        "username": username,
        "track_key": track_key,
        "track_name": track_name if track_name else "",
        "artist_name": artist_name if artist_name else "",
        "release_name": release_name if release_name else "",
        "recording_mbid": recording_mbid if recording_mbid else "",
        "listened_at": int(listened_at) if str(listened_at).isdigit() else 0,
    }


def load_usernames(csv_path: str) -> List[str]:
    df = pd.read_csv(csv_path)
    username_col = detect_username_column(df)

    usernames = (
        df[username_col]
        .dropna()
        .astype(str)
        .str.strip()
        .tolist()
    )

    usernames = [u for u in usernames if u]
    usernames = list(dict.fromkeys(usernames))
    return usernames


def build_raw_listens_dataset(usernames: List[str]) -> pd.DataFrame:
    rows = []

    print("=== AMBIL DATA LISTEN DARI API ===")
    for i, username in enumerate(usernames, start=1):
        print(f"[{i}/{len(usernames)}] ambil listen user: {username}")
        listens = fetch_user_listens(username, LISTEN_COUNT_PER_USER)

        for item in listens:
            parsed = parse_listen_item(username, item)
            if parsed:
                rows.append(parsed)

        time.sleep(REQUEST_DELAY)

    df = pd.DataFrame(rows)

    if df.empty:
        return pd.DataFrame(columns=[
            "username", "track_key", "track_name", "artist_name",
            "release_name", "recording_mbid", "listened_at"
        ])

    df = df.drop_duplicates()
    df = df.sort_values(["username", "listened_at"]).reset_index(drop=True)
    return df


def build_track_catalog(raw_df: pd.DataFrame) -> pd.DataFrame:
    if raw_df.empty:
        return pd.DataFrame(columns=[
            "track_key", "track_name", "artist_name", "release_name",
            "recording_mbid", "tags_text", "content_text"
        ])

    sorted_df = raw_df.sort_values("listened_at").copy()

    catalog = (
        sorted_df
        .groupby("track_key", as_index=False)
        .agg({
            "track_name": last_non_empty,
            "artist_name": last_non_empty,
            "release_name": last_non_empty,
            "recording_mbid": last_non_empty
        })
    )

    fixed_rows = []
    for row in catalog.itertuples(index=False):
        row_dict = row._asdict()

        track_name = safe_meta_value(row_dict.get("track_name", ""))
        artist_name = safe_meta_value(row_dict.get("artist_name", ""))

        if not track_name:
            fallback_track, fallback_artist = extract_metadata_from_track_key(row_dict["track_key"])
            row_dict["track_name"] = fallback_track
            if not artist_name:
                row_dict["artist_name"] = fallback_artist

        fixed_rows.append(row_dict)

    catalog = pd.DataFrame(fixed_rows)

    catalog["tags_text"] = ""
    catalog["content_text"] = catalog.apply(build_content_text, axis=1)

    return catalog


def build_user_item_interactions(raw_df: pd.DataFrame) -> pd.DataFrame:
    if raw_df.empty:
        return pd.DataFrame(columns=["username", "track_key", "interaction_count"])

    interactions = (
        raw_df.groupby(["username", "track_key"], as_index=False)
        .size()
        .rename(columns={"size": "interaction_count"})
    )

    return interactions


def build_popularity_list(interactions_df: pd.DataFrame) -> List[str]:
    if interactions_df.empty:
        return []

    popularity = (
        interactions_df.groupby("track_key", as_index=False)["interaction_count"]
        .sum()
        .sort_values("interaction_count", ascending=False)
    )

    return popularity["track_key"].tolist()


def build_dataset_summary(
    raw_df: pd.DataFrame,
    interactions_df: pd.DataFrame,
    track_catalog: pd.DataFrame,
    test_df: pd.DataFrame,
    use_dummy_users: bool,
    num_dummy_users: int,
    top_n_recommendations: int,
    top_k_neighbors: int,
) -> pd.DataFrame:
    summary = {
        "total_users": raw_df["username"].nunique(),
        "total_raw_listens": len(raw_df),
        "total_unique_tracks": raw_df["track_key"].nunique(),
        "total_user_item_interactions": len(interactions_df),
        "total_tracks_in_catalog": len(track_catalog),
        "total_users_evaluated": len(test_df),
        "empty_track_name_in_catalog": int((track_catalog["track_name"].fillna("").str.strip() == "").sum()),
        "empty_artist_name_in_catalog": int((track_catalog["artist_name"].fillna("").str.strip() == "").sum()),
        "use_dummy_users": use_dummy_users,
        "num_dummy_users": num_dummy_users if use_dummy_users else 0,
        "top_n_recommendations": top_n_recommendations,
        "top_k_neighbors": top_k_neighbors
    }

    return pd.DataFrame([summary])


def generate_dummy_users(raw_df: pd.DataFrame, num_dummy: int = 70) -> pd.DataFrame:
    if raw_df.empty:
        return raw_df

    print("\n=== GENERATE DUMMY USERS ===")

    rng = np.random.default_rng(RANDOM_SEED)

    track_lookup_df = (
        raw_df
        .sort_values("listened_at")
        .groupby("track_key", as_index=False)
        .agg({
            "track_name": last_non_empty,
            "artist_name": last_non_empty,
            "release_name": last_non_empty,
            "recording_mbid": last_non_empty
        })
    )

    track_lookup = track_lookup_df.set_index("track_key").to_dict(orient="index")

    users = raw_df["username"].dropna().unique().tolist()
    all_tracks = raw_df["track_key"].dropna().unique().tolist()

    dummy_rows = []

    for i in range(num_dummy):
        dummy_user = f"dummy_user_{i + 1}"

        base_user = rng.choice(users)
        base_data = raw_df[raw_df["username"] == base_user].copy()

        if base_data.empty:
            continue

        sample_size = max(5, int(len(base_data) * 0.5))
        sample_size = min(sample_size, len(base_data))

        sampled = base_data.sample(
            n=sample_size,
            replace=False,
            random_state=RANDOM_SEED + i
        )

        for _, row in sampled.iterrows():
            new_row = row.to_dict()
            new_row["username"] = dummy_user
            new_row["listened_at"] = int(row.get("listened_at", int(time.time()))) + i
            dummy_rows.append(new_row)

        if len(all_tracks) > 5:
            random_tracks = rng.choice(all_tracks, size=5, replace=False)

            for track in random_tracks:
                meta = track_lookup.get(track, {})

                dummy_rows.append({
                    "username": dummy_user,
                    "track_key": track,
                    "track_name": meta.get("track_name", ""),
                    "artist_name": meta.get("artist_name", ""),
                    "release_name": meta.get("release_name", ""),
                    "recording_mbid": meta.get("recording_mbid", ""),
                    "listened_at": int(time.time()) + i
                })

    dummy_df = pd.DataFrame(dummy_rows)

    combined_df = pd.concat([raw_df, dummy_df], ignore_index=True)
    combined_df = combined_df.drop_duplicates()
    combined_df = combined_df.sort_values(["username", "listened_at"]).reset_index(drop=True)

    print(f"Jumlah user setelah dummy: {combined_df['username'].nunique()}")
    print(f"Total data setelah dummy: {len(combined_df)}")

    return combined_df
