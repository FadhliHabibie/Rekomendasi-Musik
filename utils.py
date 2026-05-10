# ============================================================
# utils.py
# Fungsi utilitas umum
# ============================================================

import re
import time
from typing import Optional, Tuple

import pandas as pd
import requests

from config import (
    BASE_URL,
    HEADERS,
    REQUEST_RETRIES,
    REQUEST_TIMEOUT,
    SESSION,
)


def clean_text(value) -> str:
    if pd.isna(value) or value is None:
        return ""
    text = str(value).strip().lower()
    text = re.sub(r"\s+", " ", text)
    return text


def safe_meta_value(value) -> str:
    if pd.isna(value) or value is None:
        return ""
    value = str(value).strip()
    if value.lower() in ["nan", "none", "null"]:
        return ""
    return value


def normalize_for_key(value) -> str:
    text = clean_text(value)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def extract_metadata_from_track_key(track_key: str) -> Tuple[str, str]:
    """
    Mengambil fallback track_name dan artist_name dari track_key jika metadata kosong.
    Berlaku untuk track_key dengan format:
    text::track_name||artist_name
    """
    if not isinstance(track_key, str):
        return "", ""

    if track_key.startswith("text::"):
        value = track_key.replace("text::", "", 1)
        parts = value.split("||")

        track_name = parts[0].strip() if len(parts) > 0 else ""
        artist_name = parts[1].strip() if len(parts) > 1 else ""

        return track_name, artist_name

    return track_key, ""


def safe_get(endpoint: str, params: Optional[dict] = None) -> Optional[dict]:
    url = f"{BASE_URL}{endpoint}"

    for attempt in range(REQUEST_RETRIES):
        try:
            response = SESSION.get(
                url,
                headers=HEADERS,
                params=params,
                timeout=REQUEST_TIMEOUT
            )

            if response.status_code == 200:
                return response.json()

            if response.status_code in (204, 404):
                return None

        except requests.RequestException:
            pass

        time.sleep((attempt + 1) * 0.8)

    return None


def detect_username_column(df: pd.DataFrame) -> str:
    for col in df.columns:
        c = str(col).strip().lower()
        if c in ["username", "user", "user_name"]:
            return col
    return df.columns[0]


def make_track_key(track_name: str, artist_name: str, recording_mbid: Optional[str] = None) -> Optional[str]:
    mbid = clean_text(recording_mbid)
    if mbid:
        return f"mbid::{mbid}"

    t = normalize_for_key(track_name)
    a = normalize_for_key(artist_name)

    if not t and not a:
        return None

    return f"text::{t}||{a}"


def build_content_text(row: pd.Series) -> str:
    parts = [
        clean_text(row.get("track_name", "")),
        clean_text(row.get("artist_name", "")),
        clean_text(row.get("release_name", "")),
        clean_text(row.get("tags_text", "")),
    ]
    text = " ".join([p for p in parts if p])
    text = re.sub(r"\s+", " ", text).strip()
    return text if text else "unknown"


def last_non_empty(series):
    values = (
        series
        .dropna()
        .astype(str)
        .str.strip()
    )
    values = values[values != ""]
    return values.iloc[-1] if len(values) > 0 else ""
