"""
Music Recommendation Simulator GUI v12 - Dua Mode
------------------------------------------------
GUI tambahan untuk demo presentasi UAS Strategi Algoritma.

Mode 1 - Eksperimen Utama:
- Mengikuti alur laporan dan main.py.
- Membaca output resmi dari folder output/.
- Menampilkan dataset_summary.csv, comparison_results.csv, grafik metrik,
  file output, dan rekomendasi final per user.

Mode 2 - Simulasi Bebas:
- User memilih lagu sendiri hanya dari MusicBrainz API.
- Hasil mode ini adalah demo interaktif, bukan nilai evaluasi resmi laporan.
- Sistem memakai dummy interaction kecil khusus simulasi agar UBCF tetap bisa didemokan.

Cara menjalankan:
1. Jalankan main.py terlebih dahulu sampai folder output/ terisi.
2. Install library:
   pip install -r requirements.txt
   pip install streamlit
3. Jalankan GUI:
   streamlit run simulator_gui_streamlit.py
"""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
import streamlit as st

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    SKLEARN_AVAILABLE = True
except Exception:
    SKLEARN_AVAILABLE = False


# ============================================================
# Konfigurasi file project
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "output"

TRACK_FILE = OUTPUT_DIR / "track_catalog.csv"
INTERACTION_FILE = OUTPUT_DIR / "user_item_interactions.csv"
COMPARISON_FILE = OUTPUT_DIR / "comparison_results.csv"
DATASET_SUMMARY_FILE = OUTPUT_DIR / "dataset_summary.csv"
REC_CBF_FILE = OUTPUT_DIR / "recommendations_content_based_filtering.csv"
REC_UBCF_FILE = OUTPUT_DIR / "recommendations_user_based_collaborative_filtering.csv"
EVAL_USER_FILE = OUTPUT_DIR / "evaluation_user_level.csv"
TRAIN_TEST_FILE = OUTPUT_DIR / "train_test_targets.csv"

TOP_N_RECOMMENDATIONS = 10
TOP_K_NEIGHBORS = 5
MIN_RECOMMENDED_SONGS = 3
MAX_SELECTED_SONGS = 5

MUSICBRAINZ_RECORDING_URL = "https://musicbrainz.org/ws/2/recording/"
LISTENBRAINZ_POPULARITY_RECORDING_URL = "https://api.listenbrainz.org/1/popularity/recording"
MUSICBRAINZ_HEADERS = {
    "User-Agent": "UAS-Strategi-Algoritma-Simulator/1.0 (academic-demo)"
}
LISTENBRAINZ_HEADERS = {
    "User-Agent": "UAS-Strategi-Algoritma-Simulator/1.0 (academic-demo)",
    "Content-Type": "application/json",
}


# ============================================================
# Helper umum
# ============================================================

def read_csv_safe(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception:
        return pd.DataFrame()


def normalize_col(text: str) -> str:
    return str(text).strip().lower().replace(" ", "_").replace("-", "_")


def find_col(df: pd.DataFrame, names: List[str]) -> Optional[str]:
    if df.empty:
        return None
    normalized = {normalize_col(col): col for col in df.columns}
    for name in names:
        key = normalize_col(name)
        if key in normalized:
            return normalized[key]
    return None


def safe_text(value, default: str = "") -> str:
    if value is None:
        return default
    try:
        if pd.isna(value):
            return default
    except Exception:
        pass
    text = str(value).strip()
    if text.lower() in {"nan", "none", "null"}:
        return default
    return text


def safe_float(value, default: float = 0.0) -> float:
    try:
        if pd.isna(value):
            return default
        return float(value)
    except Exception:
        return default


def clean_text(value) -> str:
    text = safe_text(value).lower()
    text = re.sub(r"\s+", " ", text).strip()
    return text


def normalize_for_key(value) -> str:
    text = clean_text(value)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def make_track_key(track: str, artist: str, recording_mbid: str = "") -> str:
    mbid = clean_text(recording_mbid)
    if mbid:
        return f"mbid::{mbid}"
    track_norm = normalize_for_key(track)
    artist_norm = normalize_for_key(artist)
    return f"text::{track_norm}||{artist_norm}"


def make_match_key(track: str, artist: str) -> str:
    return f"{normalize_for_key(track)}||{normalize_for_key(artist)}"


def make_title_key(track: str) -> str:
    """Kunci judul yang lebih ketat untuk mencegah duplikasi versi live/remix/cover."""
    text = safe_text(track).lower()
    text = re.sub(r"\([^)]*\)", " ", text)
    text = re.sub(r"\[[^]]*\]", " ", text)
    text = re.sub(r"\s[-–—:]\s.*$", " ", text)
    text = normalize_for_key(text)
    version_words = [
        "live", "remaster", "remastered", "acoustic", "demo", "karaoke", "instrumental",
        "instr", "edit", "version", "mix", "remix", "bootleg", "radio", "session",
        "cover", "tribute", "extended", "club", "dub", "mono", "stereo", "take",
        "part", "pt", "feat", "featuring", "with",
    ]
    text = re.sub(r"\b(" + "|".join(version_words) + r")\b", " ", text)
    text = re.sub(r"\b\d+\b", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def make_artist_key(artist: str) -> str:
    return normalize_for_key(artist)


def primary_artist_name(artist: str) -> str:
    """Ambil nama artist utama agar kolom artist_name tidak terlalu panjang/ngawur."""
    text = safe_text(artist, "Unknown Artist")
    lower_text = text.lower()
    for sep in [",", ";", " feat. ", " feat ", " ft. ", " ft ", " featuring ", " with ", " x ", " & "]:
        if sep in lower_text:
            parts = re.split(re.escape(sep), text, maxsplit=1, flags=re.IGNORECASE)
            if parts and safe_text(parts[0]):
                return safe_text(parts[0])
    return text


def selected_artist_keys_from_df(selected_df: pd.DataFrame) -> set:
    if selected_df is None or selected_df.empty or "artist_name" not in selected_df.columns:
        return set()
    return set(selected_df["artist_name"].dropna().astype(str).apply(primary_artist_name).apply(make_artist_key).tolist())


def artist_matches_any(artist_value: str, selected_artist_keys: set) -> bool:
    if not selected_artist_keys:
        return True
    artist_key = make_artist_key(primary_artist_name(artist_value))
    if not artist_key:
        return False
    for selected_key in selected_artist_keys:
        if not selected_key:
            continue
        if artist_key == selected_key or selected_key in artist_key or artist_key in selected_key:
            return True
    return False

def lucene_quote(value: str) -> str:
    text = safe_text(value).replace('\\', ' ').replace('"', ' ')
    text = re.sub(r"\s+", " ", text).strip()
    return f'"{text}"' if text else '""'


def parse_title_artist_query(keyword: str) -> Tuple[str, str]:
    """
    Membaca pola pencarian umum seperti:
    - I Wanna Be Yours - Arctic Monkeys
    - I Wanna Be Yours by Arctic Monkeys
    - I Wanna Be Yours — Arctic Monkeys
    Jika tidak ada pemisah, semua dianggap judul.
    """
    query = safe_text(keyword)
    if not query:
        return "", ""

    patterns = [r"\s+by\s+", r"\s+-\s+", r"\s+—\s+", r"\s+–\s+"]
    for pattern in patterns:
        parts = re.split(pattern, query, maxsplit=1, flags=re.IGNORECASE)
        if len(parts) == 2 and safe_text(parts[0]) and safe_text(parts[1]):
            return safe_text(parts[0]), safe_text(parts[1])
    return query, ""


def bad_version_penalty_text(track: str, release: str, artist: str = "") -> int:
    """Penalti supaya rekomendasi tidak didominasi live, karaoke, remix, tribute, kompilasi, atau cover."""
    text = f"{track} {release} {artist}".lower()
    bad_words = [
        "live", "karaoke", "instrumental", "instr", "remix", "mix", "remastered", "remaster",
        "tribute", "cover", "version", "edit", "radio edit", "acoustic", "demo", "bootleg",
        "festival", "bbc", "session", "the voice", "x factor", "idol", "various artists",
        "compilation", "greatest hits", "best albums", "retrospective", "retrospectives",
        "quiet storm", "extended", "club mix", "dj", "mashup", "mash",
    ]
    penalty = sum(1 for word in bad_words if word in text)
    if len(safe_text(track)) > 60:
        penalty += 1
    return penalty

def rank_musicbrainz_results(df: pd.DataFrame, title_query: str = "", artist_hint: str = "") -> pd.DataFrame:
    if df.empty:
        return df

    result = add_common_song_columns(df, "MusicBrainz API").copy()
    title_key = make_title_key(title_query)
    artist_key = make_artist_key(artist_hint)

    def score_row(row: pd.Series) -> float:
        track = safe_text(row.get("track_name"))
        artist = safe_text(row.get("artist_name"))
        release = safe_text(row.get("release_name"))
        mb_score = safe_float(row.get("musicbrainz_score"), 0.0)
        listen_count = safe_float(row.get("total_listen_count"), 0.0)
        user_count = safe_float(row.get("total_user_count"), 0.0)
        score = mb_score / 100.0

        # MusicBrainz tidak menyediakan ranking popularitas streaming.
        # Karena itu hasil MusicBrainz diranking ulang memakai popularity dari ListenBrainz
        # agar versi yang banyak didengar, misalnya Arctic Monkeys untuk I Wanna Be Yours, lebih naik.
        if listen_count > 0:
            score += np.log10(listen_count + 1) * 3.5
        if user_count > 0:
            score += np.log10(user_count + 1) * 2.0

        row_title_key = make_title_key(track)
        row_artist_key = make_artist_key(artist)

        if title_key and row_title_key == title_key:
            score += 8.0
        elif title_key and title_key in row_title_key:
            score += 3.0

        if artist_key and (artist_key == row_artist_key or artist_key in row_artist_key or row_artist_key in artist_key):
            score += 10.0

        penalty = bad_version_penalty_text(track, release, artist)
        score -= penalty * 4.0

        # Album/rilis pendek biasanya lebih mendekati rilisan utama daripada kompilasi panjang.
        if release and len(release) <= 35 and penalty == 0:
            score += 0.8
        if safe_text(row.get("first_release_date")):
            score += 0.2
        return score

    result["search_rank_score"] = result.apply(score_row, axis=1)
    result = result.sort_values(["search_rank_score", "total_user_count", "total_listen_count", "musicbrainz_score"], ascending=False)

    # Tampilkan satu kandidat terbaik untuk satu judul agar user tidak pusing melihat banyak cover/judul sama.
    result = result.drop_duplicates(subset=["title_key"]).reset_index(drop=True)
    return result


def build_content_text(track: str, artist: str, release: str = "", extra: str = "") -> str:
    parts = [clean_text(track), clean_text(artist), clean_text(release), clean_text(extra)]
    text = " ".join([p for p in parts if p]).strip()
    return text if text else "unknown"


def display_seconds(value: float) -> str:
    if value < 0.001:
        return f"{value * 1000:.3f} ms"
    return f"{value:.4f} s"


def make_song_label(row: pd.Series) -> str:
    track = safe_text(row.get("track_name"), "Unknown Track")
    artist = safe_text(row.get("artist_name"), "Unknown Artist")
    release = safe_text(row.get("release_name"), "")
    source = safe_text(row.get("source"), "")
    label = f"{track} — {artist}"
    if release:
        label += f" · {release}"
    if source:
        label += f" [{source}]"
    return label


def add_common_song_columns(df: pd.DataFrame, source: str) -> pd.DataFrame:
    if df.empty:
        return df
    result = df.copy()
    for col in ["track_name", "artist_name", "release_name", "recording_mbid", "track_key"]:
        if col not in result.columns:
            result[col] = ""
    result["track_name"] = result["track_name"].apply(lambda x: safe_text(x, "Unknown Track"))
    result["artist_name"] = result["artist_name"].apply(lambda x: safe_text(x, "Unknown Artist"))
    result["release_name"] = result["release_name"].apply(lambda x: safe_text(x, ""))
    result["recording_mbid"] = result["recording_mbid"].apply(lambda x: safe_text(x, ""))
    result["track_key"] = result.apply(
        lambda r: safe_text(r.get("track_key")) or make_track_key(r["track_name"], r["artist_name"], r["recording_mbid"]),
        axis=1,
    )
    result["song_key"] = result["track_key"]
    result["match_key"] = result.apply(lambda r: make_match_key(r["track_name"], r["artist_name"]), axis=1)
    result["title_key"] = result["track_name"].apply(make_title_key)
    result["artist_key"] = result["artist_name"].apply(make_artist_key)
    if "content_text" not in result.columns:
        result["content_text"] = result.apply(
            lambda r: build_content_text(r["track_name"], r["artist_name"], r["release_name"]),
            axis=1,
        )
    else:
        result["content_text"] = result.apply(
            lambda r: safe_text(r.get("content_text")) or build_content_text(r["track_name"], r["artist_name"], r["release_name"]),
            axis=1,
        )
    result["source"] = result.get("source", source)
    result["source"] = result["source"].apply(lambda x: safe_text(x, source))
    result["song_label"] = result.apply(make_song_label, axis=1)
    # MusicBrainz sering mengembalikan recording yang sama dalam versi album/live/remaster berbeda.
    # song_key tetap disimpan, tetapi tampilan kandidat dibersihkan per judul+artis agar tidak repetitif.
    return result.drop_duplicates(subset=["song_key"]).reset_index(drop=True)


# ============================================================
# Data demo fallback untuk Mode 2
# ============================================================

def demo_track_catalog() -> pd.DataFrame:
    rows = [
        ["Yellow", "Coldplay", "Parachutes"],
        ["The Scientist", "Coldplay", "A Rush of Blood to the Head"],
        ["Fix You", "Coldplay", "X&Y"],
        ["Viva La Vida", "Coldplay", "Viva La Vida"],
        ["A Sky Full of Stars", "Coldplay", "Ghost Stories"],
        ["Adventure of a Lifetime", "Coldplay", "A Head Full of Dreams"],
        ["505", "Arctic Monkeys", "Favourite Worst Nightmare"],
        ["Do I Wanna Know?", "Arctic Monkeys", "AM"],
        ["I Wanna Be Yours", "Arctic Monkeys", "AM"],
        ["Creep", "Radiohead", "Pablo Honey"],
        ["Let Down", "Radiohead", "OK Computer"],
        ["No Surprises", "Radiohead", "OK Computer"],
        ["Blinding Lights", "The Weeknd", "After Hours"],
        ["Save Your Tears", "The Weeknd", "After Hours"],
        ["Slow Dancing in the Dark", "Joji", "BALLADS 1"],
        ["Glimpse of Us", "Joji", "Smithereens"],
        ["Sweater Weather", "The Neighbourhood", "I Love You."],
        ["Lovers Rock", "TV Girl", "French Exit"],
        ["The Less I Know The Better", "Tame Impala", "Currents"],
        ["Somewhere Only We Know", "Keane", "Hopes and Fears"],
        ["Wonderwall", "Oasis", "Morning Glory"],
        ["Set Fire to the Rain", "Adele", "21"],
        ["Rolling in the Deep", "Adele", "21"],
        ["Someone Like You", "Adele", "21"],
        ["Hello", "Adele", "25"],
        ["Easy On Me", "Adele", "30"],
    ]
    df = pd.DataFrame(rows, columns=["track_name", "artist_name", "release_name"])
    df["recording_mbid"] = ""
    df["track_key"] = df.apply(lambda r: make_track_key(r["track_name"], r["artist_name"]), axis=1)
    return add_common_song_columns(df, "Data Demo")


def demo_interactions(catalog: pd.DataFrame) -> pd.DataFrame:
    users = [f"demo_user_{i:02d}" for i in range(1, 16)]
    rows = []
    for u_idx, user in enumerate(users):
        for t_idx, row in catalog.iterrows():
            if (u_idx + t_idx) % 3 != 0:
                rows.append({
                    "user": user,
                    "song_key": row["song_key"],
                    "track_name": row["track_name"],
                    "artist_name": row["artist_name"],
                    "release_name": row.get("release_name", ""),
                    "interaction_count": ((u_idx + t_idx) % 5) + 1,
                    "source": row.get("source", "Data Demo"),
                })
    return pd.DataFrame(rows)


def demo_comparison() -> pd.DataFrame:
    return pd.DataFrame([
        {
            "algorithm": "Content-Based Filtering",
            "users_evaluated": 100,
            "hit_rate_at_n_mean": 0.03,
            "precision_at_n_mean": 0.003,
            "recall_at_n_mean": 0.03,
            "ndcg_at_n_mean": 0.0189,
            "mrr_at_n_mean": 0.0153,
            "execution_time_sec": 0.708,
            "memory_usage_mb": 4.80,
        },
        {
            "algorithm": "User-Based Collaborative Filtering",
            "users_evaluated": 100,
            "hit_rate_at_n_mean": 0.21,
            "precision_at_n_mean": 0.021,
            "recall_at_n_mean": 0.21,
            "ndcg_at_n_mean": 0.1511,
            "mrr_at_n_mean": 0.1337,
            "execution_time_sec": 0.407,
            "memory_usage_mb": 14.16,
        },
    ])


# ============================================================
# Normalisasi output project
# ============================================================

def normalize_catalog(raw: pd.DataFrame) -> pd.DataFrame:
    if raw.empty:
        return demo_track_catalog()

    key_col = find_col(raw, ["track_key", "song_key", "item_id", "recording_key"])
    track_col = find_col(raw, ["track_name", "track", "song", "title", "recording_name"])
    artist_col = find_col(raw, ["artist_name", "artist", "artist_credit_name"])
    release_col = find_col(raw, ["release_name", "album", "album_name", "release"])
    mbid_col = find_col(raw, ["recording_mbid", "mbid", "recording_id"])
    content_col = find_col(raw, ["content_text", "metadata_text", "tags_text"])

    if not track_col and not key_col:
        return demo_track_catalog()

    rows = []
    for _, row in raw.iterrows():
        key = safe_text(row.get(key_col), "") if key_col else ""
        track = safe_text(row.get(track_col), "") if track_col else ""
        artist = safe_text(row.get(artist_col), "") if artist_col else ""
        release = safe_text(row.get(release_col), "") if release_col else ""
        mbid = safe_text(row.get(mbid_col), "") if mbid_col else ""
        content = safe_text(row.get(content_col), "") if content_col else ""

        if not track and key.startswith("text::"):
            raw_key = key.replace("text::", "", 1)
            parts = raw_key.split("||")
            track = parts[0].strip() if parts else "Unknown Track"
            if not artist and len(parts) > 1:
                artist = parts[1].strip()
        if not track:
            track = "Unknown Track"
        if not artist:
            artist = "Unknown Artist"
        if not key:
            key = make_track_key(track, artist, mbid)

        rows.append({
            "track_key": key,
            "track_name": track,
            "artist_name": artist,
            "release_name": release,
            "recording_mbid": mbid,
            "content_text": content or build_content_text(track, artist, release),
        })

    return add_common_song_columns(pd.DataFrame(rows), "Output Eksperimen")


def normalize_interactions(raw: pd.DataFrame, catalog: pd.DataFrame) -> pd.DataFrame:
    if raw.empty:
        return demo_interactions(catalog)

    user_col = find_col(raw, ["username", "user", "user_name", "user_id", "listener", "listener_name"])
    key_col = find_col(raw, ["track_key", "song_key", "item_id", "recording_key"])
    track_col = find_col(raw, ["track_name", "track", "song", "title", "recording_name"])
    artist_col = find_col(raw, ["artist_name", "artist", "artist_credit_name"])
    count_col = find_col(raw, ["interaction_count", "count", "play_count", "listen_count"])

    if not user_col:
        return demo_interactions(catalog)

    rows = []
    catalog_lookup = catalog.set_index("song_key").to_dict(orient="index") if not catalog.empty else {}

    for _, row in raw.iterrows():
        user = safe_text(row.get(user_col), "unknown_user")
        key = safe_text(row.get(key_col), "") if key_col else ""
        track = safe_text(row.get(track_col), "") if track_col else ""
        artist = safe_text(row.get(artist_col), "") if artist_col else ""
        count = safe_float(row.get(count_col), 1.0) if count_col else 1.0

        if not key and track:
            key = make_track_key(track, artist)
        meta = catalog_lookup.get(key, {}) if key else {}
        if not track:
            track = safe_text(meta.get("track_name"), "Unknown Track")
        if not artist:
            artist = safe_text(meta.get("artist_name"), "Unknown Artist")
        release = safe_text(meta.get("release_name"), "")
        source = safe_text(meta.get("source"), "Output Eksperimen")

        if not key:
            key = make_track_key(track, artist)

        rows.append({
            "user": user,
            "song_key": key,
            "track_name": track,
            "artist_name": artist,
            "release_name": release,
            "interaction_count": count,
            "source": source,
        })

    df = pd.DataFrame(rows)
    if df.empty:
        return demo_interactions(catalog)
    return df


def load_project_data() -> Dict[str, pd.DataFrame | bool]:
    catalog_raw = read_csv_safe(TRACK_FILE)
    interaction_raw = read_csv_safe(INTERACTION_FILE)
    comparison = read_csv_safe(COMPARISON_FILE)
    dataset_summary = read_csv_safe(DATASET_SUMMARY_FILE)
    rec_cbf = read_csv_safe(REC_CBF_FILE)
    rec_ubcf = read_csv_safe(REC_UBCF_FILE)
    eval_user = read_csv_safe(EVAL_USER_FILE)
    train_test = read_csv_safe(TRAIN_TEST_FILE)

    catalog = normalize_catalog(catalog_raw)
    interactions = normalize_interactions(interaction_raw, catalog)

    using_real = not catalog_raw.empty and not interaction_raw.empty and not comparison.empty
    if comparison.empty:
        comparison = demo_comparison()

    return {
        "catalog": catalog,
        "interactions": interactions,
        "comparison": comparison,
        "dataset_summary": dataset_summary,
        "rec_cbf": rec_cbf,
        "rec_ubcf": rec_ubcf,
        "eval_user": eval_user,
        "train_test": train_test,
        "using_real": using_real,
        "catalog_raw_empty": catalog_raw.empty,
        "interaction_raw_empty": interaction_raw.empty,
        "comparison_empty": comparison.empty,
    }


# ============================================================
# MusicBrainz API untuk Mode 2
# ============================================================


@st.cache_data(ttl=3600, show_spinner=False)
def lookup_listenbrainz_recording_popularity(recording_mbids: Tuple[str, ...]) -> Dict[str, Dict[str, int]]:
    """
    Mengambil popularitas recording dari ListenBrainz.
    Dipakai untuk meranking hasil MusicBrainz agar yang populer/original lebih naik.
    """
    mbids = [safe_text(mbid) for mbid in recording_mbids if safe_text(mbid)]
    if not mbids:
        return {}

    # ListenBrainz membatasi jumlah item per request, jadi dibuat aman per 100 MBID.
    output: Dict[str, Dict[str, int]] = {}
    for start in range(0, len(mbids), 100):
        chunk = mbids[start:start + 100]
        try:
            response = requests.post(
                LISTENBRAINZ_POPULARITY_RECORDING_URL,
                json={"recording_mbids": chunk},
                headers=LISTENBRAINZ_HEADERS,
                timeout=12,
            )
            if response.status_code != 200:
                continue
            data = response.json()
            if isinstance(data, dict):
                # Jaga-jaga jika response dibungkus payload/data.
                data = data.get("payload") or data.get("data") or []
            if not isinstance(data, list):
                continue
            for item in data:
                if not isinstance(item, dict):
                    continue
                mbid = safe_text(item.get("recording_mbid"))
                if not mbid:
                    continue
                listen_count = item.get("total_listen_count")
                user_count = item.get("total_user_count")
                output[mbid] = {
                    "total_listen_count": int(listen_count) if listen_count not in [None, ""] else 0,
                    "total_user_count": int(user_count) if user_count not in [None, ""] else 0,
                }
        except Exception:
            continue
    return output


def attach_listenbrainz_popularity(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty or "recording_mbid" not in df.columns:
        return df
    result = df.copy()
    mbids = tuple(result["recording_mbid"].dropna().astype(str).str.strip().drop_duplicates().tolist())
    pop = lookup_listenbrainz_recording_popularity(mbids)
    result["total_listen_count"] = result["recording_mbid"].apply(lambda x: pop.get(safe_text(x), {}).get("total_listen_count", 0))
    result["total_user_count"] = result["recording_mbid"].apply(lambda x: pop.get(safe_text(x), {}).get("total_user_count", 0))
    return result

@st.cache_data(ttl=3600, show_spinner=False)
def search_musicbrainz_recordings(
    keyword: str,
    artist_hint: str = "",
    limit: int = 20,
    original_focus: bool = True,
    raw_lucene: bool = False,
) -> pd.DataFrame:
    """
    Search MusicBrainz dengan prioritas hasil yang lebih mirip versi original.
    Catatan: MusicBrainz adalah database metadata dan tidak punya skor popularitas streaming,
    jadi pencarian paling akurat tetap menggunakan judul + artist.
    """
    keyword = safe_text(keyword)
    artist_hint = safe_text(artist_hint)
    if not keyword:
        return pd.DataFrame()

    title_query, parsed_artist = parse_title_artist_query(keyword)
    if not artist_hint and parsed_artist:
        artist_hint = parsed_artist
    if not title_query:
        title_query = keyword

    if raw_lucene:
        query = keyword
    else:
        # Query dibuat lebih fokus ke judul recording, bukan semua metadata, supaya cover/kompilasi berkurang.
        query = f"recording:{lucene_quote(title_query)}"
        if artist_hint:
            query += f" AND artist:{lucene_quote(artist_hint)}"

    try:
        response = requests.get(
            MUSICBRAINZ_RECORDING_URL,
            params={"query": query, "fmt": "json", "limit": 100 if not raw_lucene else max(limit, 50)},
            headers=MUSICBRAINZ_HEADERS,
            timeout=12,
        )
        if response.status_code != 200:
            return pd.DataFrame()
        data = response.json()
    except Exception:
        return pd.DataFrame()

    rows = []
    for item in data.get("recordings", []):
        track = safe_text(item.get("title"), "Unknown Track")
        artist_credit = item.get("artist-credit", []) or []
        artist_parts = []
        artist_mbids = []
        for credit in artist_credit:
            if isinstance(credit, dict):
                artist = credit.get("artist", {}) or {}
                name = safe_text(artist.get("name"), "")
                mbid_artist = safe_text(artist.get("id"), "")
                if name:
                    artist_parts.append(name)
                if mbid_artist:
                    artist_mbids.append(mbid_artist)
        artist_name = ", ".join(artist_parts) if artist_parts else "Unknown Artist"
        releases = item.get("releases", []) or []
        release_name = ""
        if releases and isinstance(releases[0], dict):
            release_name = safe_text(releases[0].get("title"), "")
        mbid = safe_text(item.get("id"), "")
        first_release_date = safe_text(item.get("first-release-date"), "")
        musicbrainz_score = safe_float(item.get("score"), 0.0)

        rows.append({
            "track_key": make_track_key(track, artist_name, mbid),
            "track_name": track,
            "artist_name": artist_name,
            "release_name": release_name,
            "recording_mbid": mbid,
            "artist_mbids": ";".join(artist_mbids),
            "first_release_date": first_release_date,
            "musicbrainz_score": musicbrainz_score,
            "content_text": build_content_text(track, artist_name, release_name),
            "source": "MusicBrainz API",
        })

    if not rows:
        return pd.DataFrame()

    df = add_common_song_columns(pd.DataFrame(rows), "MusicBrainz API")
    if not raw_lucene:
        df = attach_listenbrainz_popularity(df)
    else:
        df["total_listen_count"] = 0
        df["total_user_count"] = 0

    if original_focus and not raw_lucene:
        df = rank_musicbrainz_results(df, title_query=title_query, artist_hint=artist_hint)
    else:
        df = df.drop_duplicates(subset=["title_key", "artist_key"]).reset_index(drop=True)
    return df.head(limit).reset_index(drop=True)


def musicbrainz_artist_query(artist_name: str) -> str:
    artist = safe_text(artist_name)
    if not artist or artist.lower() == "unknown artist":
        return ""
    return f'artist:{lucene_quote(artist)}'


@st.cache_data(ttl=3600, show_spinner=False)
def search_musicbrainz_by_artist(artist_name: str, limit: int = 50) -> pd.DataFrame:
    query = musicbrainz_artist_query(artist_name)
    if not query:
        return pd.DataFrame()
    df = search_musicbrainz_recordings(query, limit=limit, original_focus=False, raw_lucene=True)
    if df.empty:
        return df

    target_artist = make_artist_key(artist_name)
    df = add_common_song_columns(df, "MusicBrainz API")
    df["artist_name"] = df["artist_name"].apply(primary_artist_name)
    df["artist_key"] = df["artist_name"].apply(make_artist_key)
    mask = df["artist_key"].apply(lambda value: target_artist == value or target_artist in value or value in target_artist)
    filtered = df[mask].copy()
    if filtered.empty:
        filtered = df.copy()

    filtered["_penalty"] = filtered.apply(
        lambda r: bad_version_penalty_text(r.get("track_name"), r.get("release_name"), r.get("artist_name")),
        axis=1,
    )
    clean_only = filtered[filtered["_penalty"] == 0].copy()
    if len(clean_only) >= min(10, limit):
        filtered = clean_only

    if "total_user_count" not in filtered.columns:
        filtered["total_user_count"] = 0
    if "total_listen_count" not in filtered.columns:
        filtered["total_listen_count"] = 0

    filtered = filtered.sort_values(
        ["_penalty", "total_user_count", "total_listen_count", "musicbrainz_score", "track_name"],
        ascending=[True, False, False, False, True],
    ).drop(columns=["_penalty"], errors="ignore")
    filtered = filtered.drop_duplicates(subset=["title_key", "artist_key"]).reset_index(drop=True)
    return filtered.head(limit)
# ============================================================
# Mesin rekomendasi Mode 2
# ============================================================

def clean_musicbrainz_candidate_catalog(df: pd.DataFrame, selected_df: pd.DataFrame | None = None) -> pd.DataFrame:
    if df.empty:
        return df
    result = add_common_song_columns(df, "MusicBrainz API").copy()
    result["artist_name"] = result["artist_name"].apply(primary_artist_name)
    result["artist_key"] = result["artist_name"].apply(make_artist_key)
    result["title_key"] = result["track_name"].apply(make_title_key)
    result["_penalty"] = result.apply(
        lambda r: bad_version_penalty_text(r.get("track_name"), r.get("release_name"), r.get("artist_name")),
        axis=1,
    )

    if selected_df is not None and not selected_df.empty:
        selected_titles = set(selected_df.get("title_key", selected_df["track_name"].apply(make_title_key)).tolist())
        selected_song_keys = set(selected_df["song_key"].tolist())
        selected_artists = selected_artist_keys_from_df(selected_df)
        result = result[~result["song_key"].isin(selected_song_keys)]
        result = result[~result["title_key"].isin(selected_titles)]
        artist_filtered = result[result["artist_name"].apply(lambda x: artist_matches_any(x, selected_artists))].copy()
        if not artist_filtered.empty:
            result = artist_filtered

    clean_only = result[result["_penalty"] == 0].copy()
    if len(clean_only) >= 10:
        result = clean_only

    if "total_user_count" not in result.columns:
        result["total_user_count"] = 0
    if "total_listen_count" not in result.columns:
        result["total_listen_count"] = 0

    result = result.sort_values(
        ["_penalty", "total_user_count", "total_listen_count", "musicbrainz_score", "track_name"],
        ascending=[True, False, False, False, True],
    )
    result = result.drop_duplicates(subset=["title_key", "artist_key"]).drop(columns=["_penalty"], errors="ignore")
    return result.reset_index(drop=True)

def expand_musicbrainz_candidates_for_selected(selected_df: pd.DataFrame, pool_df: pd.DataFrame) -> pd.DataFrame:
    """
    MusicBrainz adalah database metadata, bukan mesin rekomendasi.
    Agar Mode 2 tidak mengeluarkan artist acak, kandidat diperluas terutama dari artist lagu pilihan.
    """
    frames = []
    if not selected_df.empty:
        frames.append(selected_df)

    selected_artists = selected_artist_keys_from_df(selected_df)
    if pool_df is not None and not pool_df.empty:
        pool = add_common_song_columns(pool_df, "MusicBrainz API").copy()
        pool["artist_name"] = pool["artist_name"].apply(primary_artist_name)
        pool["artist_key"] = pool["artist_name"].apply(make_artist_key)
        pool = pool[pool["artist_name"].apply(lambda x: artist_matches_any(x, selected_artists))]
        if not pool.empty:
            frames.append(pool)

    artists = []
    if not selected_df.empty and "artist_name" in selected_df.columns:
        artists = selected_df["artist_name"].dropna().astype(str).apply(primary_artist_name).drop_duplicates().head(5).tolist()

    for artist in artists:
        artist_df = search_musicbrainz_by_artist(artist, limit=80)
        if not artist_df.empty:
            frames.append(artist_df)

    if not frames:
        return pd.DataFrame()

    combined = pd.concat(frames, ignore_index=True)
    return clean_musicbrainz_candidate_catalog(combined, selected_df=selected_df)

def build_candidate_catalog(base_catalog: pd.DataFrame, selected_df: pd.DataFrame, mb_result_df: pd.DataFrame) -> pd.DataFrame:
    frames = []
    if not selected_df.empty:
        frames.append(selected_df)
    if not mb_result_df.empty:
        frames.append(mb_result_df)
    combined = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if combined.empty:
        return pd.DataFrame()
    combined = add_common_song_columns(combined, "MusicBrainz API")
    combined["artist_name"] = combined["artist_name"].apply(primary_artist_name)
    combined["artist_key"] = combined["artist_name"].apply(make_artist_key)
    combined["title_key"] = combined["track_name"].apply(make_title_key)
    combined = clean_musicbrainz_candidate_catalog(combined, selected_df=selected_df)
    combined = pd.concat([add_common_song_columns(selected_df, "MusicBrainz API"), combined], ignore_index=True)
    combined = combined.drop_duplicates(subset=["song_key"]).reset_index(drop=True)
    return combined

def clean_recommendation_result(result: pd.DataFrame, selected_df: pd.DataFrame, top_n: int = TOP_N_RECOMMENDATIONS) -> pd.DataFrame:
    if result.empty:
        return result

    cleaned = add_common_song_columns(result, "MusicBrainz API").copy()
    cleaned["artist_name"] = cleaned["artist_name"].apply(primary_artist_name)
    cleaned["artist_key"] = cleaned["artist_name"].apply(make_artist_key)
    cleaned["title_key"] = cleaned["track_name"].apply(make_title_key)
    selected_titles = set(selected_df.get("title_key", selected_df["track_name"].apply(make_title_key)).tolist()) if not selected_df.empty else set()
    selected_keys = set(selected_df["song_key"].tolist()) if not selected_df.empty else set()
    selected_artists = selected_artist_keys_from_df(selected_df)

    cleaned = cleaned[~cleaned["song_key"].isin(selected_keys)]
    cleaned = cleaned[~cleaned["title_key"].isin(selected_titles)]
    artist_filtered = cleaned[cleaned["artist_name"].apply(lambda x: artist_matches_any(x, selected_artists))].copy()
    if not artist_filtered.empty:
        cleaned = artist_filtered

    cleaned["_penalty"] = cleaned.apply(
        lambda r: bad_version_penalty_text(r.get("track_name"), r.get("release_name"), r.get("artist_name")),
        axis=1,
    )
    clean_only = cleaned[cleaned["_penalty"] == 0].copy()
    if len(clean_only) >= min(5, top_n):
        cleaned = clean_only

    if "score" not in cleaned.columns:
        cleaned["score"] = 0.0
    if "total_user_count" not in cleaned.columns:
        cleaned["total_user_count"] = 0
    if "total_listen_count" not in cleaned.columns:
        cleaned["total_listen_count"] = 0

    cleaned = cleaned.sort_values(
        ["score", "total_user_count", "total_listen_count", "_penalty"],
        ascending=[False, False, False, True],
    )
    cleaned = cleaned.drop_duplicates(subset=["title_key", "artist_key"]).head(top_n).copy()
    cleaned["rank"] = range(1, len(cleaned) + 1)
    cols = [col for col in ["rank", "song_key", "track_name", "artist_name", "release_name", "source", "score"] if col in cleaned.columns]
    return cleaned[cols].reset_index(drop=True)

def recommend_cbf_free_mode(
    candidate_catalog: pd.DataFrame,
    selected_df: pd.DataFrame,
    top_n: int = TOP_N_RECOMMENDATIONS,
) -> Tuple[pd.DataFrame, float]:
    start = time.perf_counter()
    if candidate_catalog.empty or selected_df.empty:
        return pd.DataFrame(), time.perf_counter() - start

    df = candidate_catalog.copy().reset_index(drop=True)
    selected_keys = set(selected_df["song_key"].tolist())
    selected_artists = selected_artist_keys_from_df(selected_df)
    selected_indices = df.index[df["song_key"].isin(selected_keys)].tolist()

    if not selected_indices:
        return pd.DataFrame(), time.perf_counter() - start

    if SKLEARN_AVAILABLE and len(df) > 1:
        vectorizer = TfidfVectorizer(token_pattern=r"(?u)\b\w+\b", min_df=1)
        tfidf_matrix = vectorizer.fit_transform(df["content_text"].fillna("unknown"))
        user_profile = np.asarray(tfidf_matrix[selected_indices].mean(axis=0))
        if user_profile.ndim == 1:
            user_profile = user_profile.reshape(1, -1)
        scores = cosine_similarity(user_profile, tfidf_matrix).ravel()
        df["score"] = scores
    else:
        df["score"] = 0.2

    df["_artist_match"] = df["artist_name"].apply(lambda x: 1.0 if artist_matches_any(x, selected_artists) else 0.0)
    df["_penalty"] = df.apply(lambda r: bad_version_penalty_text(r.get("track_name"), r.get("release_name"), r.get("artist_name")), axis=1)
    df["score"] = df["score"].astype(float) + df["_artist_match"] * 1.25 - df["_penalty"] * 0.35

    result = (
        df[~df["song_key"].isin(selected_keys)]
        .sort_values("score", ascending=False)
        .copy()
    )
    result = clean_recommendation_result(result, selected_df, top_n=top_n)
    return result, time.perf_counter() - start

def make_dummy_interactions_for_selected(candidate_catalog: pd.DataFrame, selected_df: pd.DataFrame) -> pd.DataFrame:
    if candidate_catalog.empty or selected_df.empty:
        return pd.DataFrame()

    selected_keys = selected_df["song_key"].tolist()
    selected_artists = selected_artist_keys_from_df(selected_df)
    selected_words = set(" ".join(selected_df["content_text"].astype(str)).lower().split())

    pool = candidate_catalog[~candidate_catalog["song_key"].isin(selected_keys)].copy()
    if pool.empty:
        return pd.DataFrame()

    pool["_artist_match"] = pool["artist_name"].apply(lambda x: 1.0 if artist_matches_any(x, selected_artists) else 0.0)
    artist_pool = pool[pool["_artist_match"] > 0].copy()
    if not artist_pool.empty:
        pool = artist_pool

    def candidate_score(row: pd.Series) -> float:
        score = 0.0
        if artist_matches_any(row.get("artist_name"), selected_artists):
            score += 5.0
        words = set(safe_text(row.get("content_text")).lower().split())
        score += min(len(words & selected_words), 5) * 0.20
        score -= bad_version_penalty_text(row.get("track_name"), row.get("release_name"), row.get("artist_name")) * 0.75
        if safe_text(row.get("source")) == "MusicBrainz API":
            score += 0.2
        return score

    pool["dummy_score"] = pool.apply(candidate_score, axis=1)
    pool = pool[pool["dummy_score"] > 0].copy()
    if pool.empty:
        return pd.DataFrame()
    pool = pool.sort_values(["dummy_score", "track_name"], ascending=[False, True]).drop_duplicates(subset=["title_key", "artist_key"]).head(80)
    if pool.empty:
        return pd.DataFrame()

    rng = np.random.default_rng(42)
    rows = []
    selected_meta = selected_df.set_index("song_key").to_dict(orient="index")

    for i in range(1, 21):
        user = f"sim_dummy_user_{i:02d}"
        for key in selected_keys:
            if rng.random() < 0.9:
                meta = selected_meta.get(key, {})
                rows.append({
                    "user": user,
                    "song_key": key,
                    "track_name": meta.get("track_name", ""),
                    "artist_name": primary_artist_name(meta.get("artist_name", "")),
                    "release_name": meta.get("release_name", ""),
                    "interaction_count": int(rng.integers(3, 8)),
                    "source": "Dummy Simulasi",
                })
        n_pick = int(rng.integers(4, 9))
        if len(pool) <= n_pick:
            sampled = pool
        else:
            weights = pool["dummy_score"].to_numpy(dtype=float) + 0.3
            weights = weights / weights.sum() if weights.sum() > 0 else None
            sampled_idx = rng.choice(pool.index.to_numpy(), size=n_pick, replace=False, p=weights)
            sampled = pool.loc[sampled_idx]
        for _, row in sampled.iterrows():
            rows.append({
                "user": user,
                "song_key": row["song_key"],
                "track_name": row["track_name"],
                "artist_name": primary_artist_name(row["artist_name"]),
                "release_name": row["release_name"],
                "interaction_count": int(rng.integers(1, 6)) + int(row.get("dummy_score", 0) > 0),
                "source": row.get("source", "Dummy Simulasi"),
            })

    return pd.DataFrame(rows)

def recommend_ubcf_free_mode(
    candidate_catalog: pd.DataFrame,
    interactions: pd.DataFrame,
    selected_df: pd.DataFrame,
    top_n: int = TOP_N_RECOMMENDATIONS,
    top_k_neighbors: int = TOP_K_NEIGHBORS,
) -> Tuple[pd.DataFrame, float, int, bool]:
    start = time.perf_counter()
    if candidate_catalog.empty or selected_df.empty:
        return pd.DataFrame(), time.perf_counter() - start, 0, False

    selected_keys = selected_df["song_key"].tolist()
    selected_set = set(selected_keys)
    base_interactions = interactions.copy() if not interactions.empty else pd.DataFrame()

    used_dummy = False
    local_match_count = 0
    if not base_interactions.empty and "song_key" in base_interactions.columns:
        local_match_count = int(base_interactions["song_key"].isin(selected_set).sum())

    dummy_interactions = make_dummy_interactions_for_selected(candidate_catalog, selected_df)
    if local_match_count == 0 or any(key not in set(base_interactions.get("song_key", [])) for key in selected_keys):
        used_dummy = True
        base_interactions = pd.concat([base_interactions, dummy_interactions], ignore_index=True)
    else:
        # Walau ada match lokal, dummy kecil tetap membantu jika user memilih lagu eksternal.
        external_keys = set(selected_df[selected_df["source"].eq("MusicBrainz API")]["song_key"].tolist())
        if external_keys:
            used_dummy = True
            base_interactions = pd.concat([base_interactions, dummy_interactions], ignore_index=True)

    if base_interactions.empty:
        return pd.DataFrame(), time.perf_counter() - start, 0, used_dummy

    base_interactions = base_interactions.dropna(subset=["user", "song_key"])
    if base_interactions.empty:
        return pd.DataFrame(), time.perf_counter() - start, 0, used_dummy

    pivot = base_interactions.pivot_table(
        index="user",
        columns="song_key",
        values="interaction_count",
        aggfunc="sum",
        fill_value=0,
    )
    if pivot.empty:
        return pd.DataFrame(), time.perf_counter() - start, 0, used_dummy

    for key in selected_keys:
        if key not in pivot.columns:
            pivot[key] = 0.0

    target = pd.Series(0.0, index=pivot.columns, name="target_simulation_user")
    target.loc[selected_keys] = 5.0

    if SKLEARN_AVAILABLE:
        sims = cosine_similarity(target.to_frame().T.values, pivot.values).ravel()
    else:
        target_values = target.to_numpy(dtype=float)
        pivot_values = pivot.to_numpy(dtype=float)
        denom = (np.linalg.norm(target_values) * np.linalg.norm(pivot_values, axis=1)) + 1e-12
        sims = (pivot_values @ target_values) / denom

    sims_series = pd.Series(sims, index=pivot.index).sort_values(ascending=False)
    sims_series = sims_series[sims_series > 0]
    neighbors = sims_series.head(top_k_neighbors)

    if neighbors.empty:
        return pd.DataFrame(), time.perf_counter() - start, 0, used_dummy

    neighbor_matrix = pivot.loc[neighbors.index]
    weighted_scores = neighbor_matrix.mul(neighbors, axis=0).sum(axis=0) / (np.abs(neighbors).sum() + 1e-12)
    weighted_scores.loc[list(selected_set)] = -np.inf
    ranked = weighted_scores.sort_values(ascending=False)
    ranked = ranked[ranked > 0].head(top_n)

    if ranked.empty:
        return pd.DataFrame(), time.perf_counter() - start, len(neighbors), used_dummy

    score_df = ranked.reset_index()
    score_df.columns = ["song_key", "score"]
    meta_cols = ["song_key", "track_name", "artist_name", "release_name", "source"]
    meta = candidate_catalog[meta_cols].drop_duplicates("song_key")
    result = score_df.merge(meta, on="song_key", how="left")
    result = clean_recommendation_result(result, selected_df, top_n=top_n)
    return result, time.perf_counter() - start, len(neighbors), used_dummy


# ============================================================
# Metrik evaluasi global
# ============================================================

def get_algorithm_row(comparison: pd.DataFrame, keyword: str) -> pd.Series:
    if comparison.empty:
        return pd.Series(dtype="object")
    alg_col = find_col(comparison, ["algorithm", "method", "model"])
    if not alg_col:
        return comparison.iloc[0]

    if keyword == "CBF":
        mask = comparison[alg_col].astype(str).str.lower().str.contains("content|cbf")
    else:
        mask = comparison[alg_col].astype(str).str.lower().str.contains("user|collaborative|ubcf")
    selected = comparison[mask]
    return selected.iloc[0] if not selected.empty else comparison.iloc[0]


def get_metric(row: pd.Series, metric_name: str) -> float:
    candidates: Dict[str, List[str]] = {
        "users": ["users_evaluated", "total_users_evaluated"],
        "hit_rate": ["hit_rate_at_n_mean", "hit_rate", "hit_rate_at_10"],
        "precision": ["precision_at_n_mean", "precision", "precision_at_10"],
        "recall": ["recall_at_n_mean", "recall", "recall_at_10"],
        "ndcg": ["ndcg_at_n_mean", "ndcg", "ndcg_at_10"],
        "mrr": ["mrr_at_n_mean", "mrr", "mrr_at_10"],
        "execution_time": ["execution_time_sec", "execution_time", "time_sec"],
        "memory": ["memory_usage_mb", "memory_mb", "memory_usage"],
    }
    for col in candidates[metric_name]:
        if col in row.index:
            return safe_float(row[col])
    return 0.0


def build_global_eval_df(comparison: pd.DataFrame) -> pd.DataFrame:
    cbf_row = get_algorithm_row(comparison, "CBF")
    ubcf_row = get_algorithm_row(comparison, "UBCF")
    return pd.DataFrame({
        "Metode": ["Content-Based Filtering", "User-Based Collaborative Filtering"],
        "Users Evaluated": [get_metric(cbf_row, "users"), get_metric(ubcf_row, "users")],
        "Hit Rate@10": [get_metric(cbf_row, "hit_rate"), get_metric(ubcf_row, "hit_rate")],
        "Precision@10": [get_metric(cbf_row, "precision"), get_metric(ubcf_row, "precision")],
        "Recall@10": [get_metric(cbf_row, "recall"), get_metric(ubcf_row, "recall")],
        "NDCG@10": [get_metric(cbf_row, "ndcg"), get_metric(ubcf_row, "ndcg")],
        "MRR@10": [get_metric(cbf_row, "mrr"), get_metric(ubcf_row, "mrr")],
        "Execution Time (s)": [get_metric(cbf_row, "execution_time"), get_metric(ubcf_row, "execution_time")],
        "Memory Usage (MB)": [get_metric(cbf_row, "memory"), get_metric(ubcf_row, "memory")],
    })


def average_score(df: pd.DataFrame) -> float:
    if df.empty or "score" not in df.columns:
        return 0.0
    return safe_float(pd.to_numeric(df["score"], errors="coerce").mean())


# ============================================================
# UI dan CSS
# ============================================================

def inject_css() -> None:
    st.markdown(
        """
        <style>
        .stApp {
            background: linear-gradient(135deg, #07111f 0%, #0f172a 48%, #020617 100%);
            color: #f8fafc;
        }
        .block-container { padding-top: 2.4rem; max-width: 1240px; }
        .title-box {
            padding: 24px; border-radius: 24px; background: rgba(15, 23, 42, 0.94);
            border: 1px solid rgba(148, 163, 184, 0.28); margin-bottom: 18px;
            box-shadow: 0 18px 45px rgba(0, 0, 0, 0.25);
        }
        .big-title { font-size: 36px; font-weight: 800; color: #ffffff; margin-bottom: 4px; }
        .sub-title { font-size: 16px; color: #cbd5e1; }
        .note-box {
            padding: 16px; border-radius: 16px; background: rgba(15, 23, 42, 0.85);
            border: 1px solid rgba(148, 163, 184, 0.26); color: #f8fafc;
            box-shadow: 0 12px 30px rgba(0, 0, 0, 0.22);
        }
        .winner {
            padding: 18px; border-radius: 18px; background: rgba(34, 197, 94, 0.16);
            border: 1px solid rgba(34, 197, 94, 0.38); color: #dcfce7;
            font-size: 17px; font-weight: 700; min-height: 74px;
        }
        .warn-card {
            padding: 16px; border-radius: 16px; background: rgba(245, 158, 11, 0.14);
            border: 1px solid rgba(245, 158, 11, 0.35); color: #fef3c7;
        }
        h1, h2, h3, h4, h5, h6, p, label, span, div { color: inherit; }
        .stMarkdown, .stCaption, .stText, .stAlert { color: #e2e8f0 !important; }
        div[data-baseweb="select"] > div, div[data-baseweb="input"] > div, input, textarea {
            background: #111827 !important; color: #f8fafc !important; border-color: #334155 !important;
        }
        div[data-baseweb="select"] input, div[data-baseweb="select"] span, div[data-baseweb="select"] div {
            color: #f8fafc !important;
        }
        span[data-baseweb="tag"] { background: #2563eb !important; color: #ffffff !important; border-radius: 10px !important; }
        span[data-baseweb="tag"] span { color: #ffffff !important; }
        div[data-baseweb="popover"], div[data-baseweb="menu"], ul[role="listbox"], li[role="option"] {
            background: #0f172a !important; color: #f8fafc !important; border-color: #334155 !important;
        }
        li[role="option"] div, li[role="option"] span { color: #f8fafc !important; }
        li[role="option"]:hover, li[aria-selected="true"] { background: #1e293b !important; color: #ffffff !important; }
        div[data-testid="stDataFrame"] { background: #0f172a !important; color: #f8fafc !important; }
        .stButton > button { color: #ffffff !important; font-weight: 700 !important; border-radius: 12px !important; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def show_header() -> None:
    st.markdown(
        """
        <div class="title-box">
            <div class="big-title">🎵 Music Recommendation Simulator</div>
            <div class="sub-title">Mode 1 menjalankan simulasi alur eksperimen main.py; Mode 2 untuk simulasi bebas memakai MusicBrainz API</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def show_sidebar(data: Dict[str, pd.DataFrame | bool]) -> None:
    catalog = data["catalog"]
    interactions = data["interactions"]
    using_real = bool(data["using_real"])

    st.sidebar.header("Status Data")
    if using_real:
        st.sidebar.success("Menggunakan output eksperimen utama.")
    else:
        st.sidebar.warning("Output eksperimen belum lengkap. Jalankan main.py agar Mode 1 resmi terisi.")

    st.sidebar.metric("Total lagu katalog", f"{len(catalog):,}".replace(",", "."))
    st.sidebar.metric("Total interaksi", f"{len(interactions):,}".replace(",", "."))
    if not interactions.empty and "user" in interactions.columns:
        st.sidebar.metric("Total user", f"{interactions['user'].nunique():,}".replace(",", "."))

    st.sidebar.markdown("---")
    st.sidebar.caption(
        "Mode 1 adalah hasil resmi sesuai main.py. Mode 2 hanya demo interaktif memakai MusicBrainz API + popularitas ListenBrainz + dummy interaction, dengan filter duplikasi dan artist."
    )


def round_numeric_df(df: pd.DataFrame, ndigits: int = 4) -> pd.DataFrame:
    result = df.copy()
    for col in result.columns:
        if pd.api.types.is_numeric_dtype(result[col]):
            result[col] = result[col].round(ndigits)
    return result


def run_process_animation(selected_labels: List[str], free_mode: bool) -> None:
    preview = ", ".join(selected_labels[:3])
    if len(selected_labels) > 3:
        preview += ", ..."
    steps = [
        f"User memilih {len(selected_labels)} lagu sebagai preferensi awal: {preview}",
        "Sistem membaca katalog, metadata, dan interaksi user-item",
        "CBF membentuk profil konten dari metadata lagu pilihan",
        "UBCF membentuk user target sementara dan mencari neighbor terdekat",
        "Sistem menghitung skor rekomendasi Top-10",
        "Hasil mode simulasi ditampilkan terpisah dari evaluasi resmi laporan" if free_mode else "Hasil dibandingkan dengan evaluasi utama",
    ]
    progress = st.progress(0)
    log = st.empty()
    logs = []
    for i, step in enumerate(steps, start=1):
        time.sleep(0.25)
        logs.append(f"✅ {step}")
        progress.progress(i / len(steps))
        log.markdown("<br>".join(logs), unsafe_allow_html=True)
    st.success("Rekomendasi berhasil dibuat.")



def show_result_table(title: str, df: pd.DataFrame) -> None:
    st.subheader(title)
    if df.empty:
        st.warning("Rekomendasi tidak tersedia untuk kombinasi lagu ini.")
        return
    show_df = df.copy()
    if "score" in show_df.columns:
        show_df["score"] = pd.to_numeric(show_df["score"], errors="coerce").round(4)
    cols = [col for col in ["rank", "track_name", "artist_name", "release_name", "source", "score"] if col in show_df.columns]
    st.dataframe(show_df[cols], use_container_width=True, hide_index=True)


def ui_key(prefix: str, value: str) -> str:
    safe = re.sub(r"[^a-zA-Z0-9_]+", "_", str(value))[:90]
    return f"{prefix}_{safe}"


def init_free_selection() -> None:
    if "free_selected_songs" not in st.session_state:
        st.session_state.free_selected_songs = []
    if "musicbrainz_candidate_pool" not in st.session_state:
        st.session_state.musicbrainz_candidate_pool = []



def add_to_musicbrainz_pool(df: pd.DataFrame) -> None:
    init_free_selection()
    if df.empty:
        return
    existing = pd.DataFrame(st.session_state.musicbrainz_candidate_pool)
    combined = pd.concat([existing, df], ignore_index=True) if not existing.empty else df.copy()
    combined = add_common_song_columns(combined, "MusicBrainz API")
    st.session_state.musicbrainz_candidate_pool = combined.drop_duplicates(subset=["song_key"]).to_dict(orient="records")


def musicbrainz_pool_df() -> pd.DataFrame:
    init_free_selection()
    if not st.session_state.musicbrainz_candidate_pool:
        return pd.DataFrame()
    return add_common_song_columns(pd.DataFrame(st.session_state.musicbrainz_candidate_pool), "MusicBrainz API")


def selected_songs_df() -> pd.DataFrame:
    init_free_selection()
    if not st.session_state.free_selected_songs:
        return pd.DataFrame()
    df = pd.DataFrame(st.session_state.free_selected_songs)
    return add_common_song_columns(df, "Preferensi User").drop_duplicates(subset=["song_key"]).reset_index(drop=True)


def add_song_to_free_selection(row: pd.Series) -> None:
    init_free_selection()
    current = selected_songs_df()
    song_key = safe_text(row.get("song_key")) or safe_text(row.get("track_key"))
    if not song_key:
        return
    if not current.empty and song_key in set(current["song_key"]):
        st.toast("Lagu sudah ada di preferensi.", icon="ℹ️")
        return
    if len(current) >= MAX_SELECTED_SONGS:
        st.toast(f"Maksimal {MAX_SELECTED_SONGS} lagu.", icon="⚠️")
        return

    song = {
        "track_key": song_key,
        "song_key": song_key,
        "track_name": safe_text(row.get("track_name"), "Unknown Track"),
        "artist_name": safe_text(row.get("artist_name"), "Unknown Artist"),
        "release_name": safe_text(row.get("release_name"), ""),
        "recording_mbid": safe_text(row.get("recording_mbid"), ""),
        "content_text": safe_text(row.get("content_text")) or build_content_text(
            row.get("track_name"), row.get("artist_name"), row.get("release_name")
        ),
        "source": safe_text(row.get("source"), "Preferensi User"),
    }
    st.session_state.free_selected_songs.append(song)
    st.toast("Lagu ditambahkan ke preferensi.", icon="✅")


def remove_song_from_free_selection(song_key: str) -> None:
    init_free_selection()
    st.session_state.free_selected_songs = [
        song for song in st.session_state.free_selected_songs
        if safe_text(song.get("song_key")) != song_key and safe_text(song.get("track_key")) != song_key
    ]


def render_addable_song_results(df: pd.DataFrame, prefix: str, max_rows: int = 12) -> None:
    if df.empty:
        st.info("Tidak ada hasil yang cocok.")
        return

    selected = selected_songs_df()
    selected_keys = set(selected["song_key"].tolist()) if not selected.empty else set()
    remaining_slots = MAX_SELECTED_SONGS - len(selected_keys)

    for idx, row in df.head(max_rows).reset_index(drop=True).iterrows():
        song_key = safe_text(row.get("song_key"))
        already_selected = song_key in selected_keys
        disabled = already_selected or remaining_slots <= 0
        label_status = "Sudah dipilih" if already_selected else "Tambah"

        col_song, col_source, col_action = st.columns([6, 2, 1.4])
        with col_song:
            title = safe_text(row.get("track_name"), "Unknown Track")
            artist = safe_text(row.get("artist_name"), "Unknown Artist")
            release = safe_text(row.get("release_name"), "")
            first_date = safe_text(row.get("first_release_date"), "")
            listen_count = int(safe_float(row.get("total_listen_count"), 0))
            user_count = int(safe_float(row.get("total_user_count"), 0))
            small_info = release
            if first_date:
                small_info = f"{release} · {first_date}" if release else first_date
            if user_count > 0:
                pop_info = f"Popularitas LB: {user_count:,} listeners / {listen_count:,} listens".replace(",", ".")
                small_info = f"{small_info} · {pop_info}" if small_info else pop_info
            st.markdown(f"**{title}** — {artist}" + (f"  \n<small>{small_info}</small>" if small_info else ""), unsafe_allow_html=True)
        with col_source:
            st.caption(safe_text(row.get("source"), ""))
        with col_action:
            if st.button(label_status, key=ui_key(prefix, f"{idx}_{song_key}"), disabled=disabled, use_container_width=True):
                add_song_to_free_selection(row)
                st.rerun()


def render_selected_preferences() -> pd.DataFrame:
    selected_df = selected_songs_df()
    if selected_df.empty:
        return selected_df

    st.markdown("---")
    st.subheader("✅ Lagu Preferensi yang Dipilih")
    st.caption("Daftar ini sengaja dipisah dari kolom input supaya pencarian tetap bisa dipakai untuk menambah lagu lain.")

    for idx, row in selected_df.reset_index(drop=True).iterrows():
        col_no, col_song, col_source, col_remove = st.columns([0.5, 6, 2, 1.3])
        with col_no:
            st.markdown(f"**{idx + 1}.**")
        with col_song:
            title = safe_text(row.get("track_name"), "Unknown Track")
            artist = safe_text(row.get("artist_name"), "Unknown Artist")
            release = safe_text(row.get("release_name"), "")
            st.markdown(f"**{title}** — {artist}" + (f"  \n<small>{release}</small>" if release else ""), unsafe_allow_html=True)
        with col_source:
            st.caption(safe_text(row.get("source"), ""))
        with col_remove:
            if st.button("Hapus", key=ui_key("remove_selected", f"{idx}_{row['song_key']}"), use_container_width=True):
                remove_song_from_free_selection(row["song_key"])
                st.rerun()

    clear_col, info_col = st.columns([1.2, 6])
    with clear_col:
        if st.button("Kosongkan", key="clear_free_selection", use_container_width=True):
            st.session_state.free_selected_songs = []
            st.rerun()
    with info_col:
        st.caption(f"Total preferensi: {len(selected_df)} dari maksimal {MAX_SELECTED_SONGS} lagu.")
    return selected_df





def init_mode1_state() -> None:
    if "mode1_processed" not in st.session_state:
        st.session_state.mode1_processed = False


def run_mainpy_process_animation(data: Dict[str, pd.DataFrame | bool], user_table: pd.DataFrame) -> None:
    """Animasi proses untuk Mode 1. Data tetap berasal dari output main.py."""
    catalog = data["catalog"]
    interactions = data["interactions"]
    comparison = data["comparison"]
    dataset_summary = data["dataset_summary"]

    total_users = user_table["username"].nunique() if not user_table.empty and "username" in user_table.columns else 0
    total_tracks = len(catalog)
    total_interactions = len(interactions)

    steps = [
        ("Membaca output eksperimen main.py", f"Ditemukan {total_users} user, {total_tracks} lagu katalog, dan {total_interactions} interaksi."),
        ("Memuat dataset_summary.csv", "Ringkasan dataset dan parameter eksperimen disiapkan." if not dataset_summary.empty else "dataset_summary.csv belum ditemukan."),
        ("Memuat comparison_results.csv", "Metrik CBF dan UBCF berhasil dibaca." if not comparison.empty else "comparison_results.csv belum ditemukan."),
        ("Menyiapkan hasil Content-Based Filtering", "Rekomendasi CBF dibaca dari recommendations_content_based_filtering.csv."),
        ("Menyiapkan hasil User-Based Collaborative Filtering", "Rekomendasi UBCF dibaca dari recommendations_user_based_collaborative_filtering.csv."),
        ("Membandingkan performa", "Kualitas solusi, execution time, dan memory usage siap ditampilkan."),
    ]

    st.subheader("⚙️ Proses Eksperimen Utama")
    st.caption("Klik tombol proses untuk mensimulasikan alur main.py. Hasil yang ditampilkan tetap berasal dari file output resmi.")
    progress = st.progress(0)
    log = st.empty()
    logs = []
    for i, (title, detail) in enumerate(steps, start=1):
        time.sleep(0.45)
        logs.append(f"✅ **{title}**  \n{detail}")
        progress.progress(i / len(steps))
        log.markdown("\n\n".join(logs))
    st.success("Proses eksperimen utama selesai. Output resmi siap ditampilkan.")


def render_experiment_process_summary(data: Dict[str, pd.DataFrame | bool], user_table: pd.DataFrame) -> None:
    """Menampilkan alur eksperimen utama tanpa input manual user."""
    catalog = data["catalog"]
    interactions = data["interactions"]
    comparison = data["comparison"]

    total_users = user_table["username"].nunique() if not user_table.empty and "username" in user_table.columns else 0
    total_tracks = len(catalog)
    total_interactions = len(interactions)

    st.subheader("⚙️ Proses Eksperimen Utama Otomatis")
    st.caption("Bagian ini menggambarkan alur main.py. Tidak ada input lagu manual karena semua user dataset langsung dievaluasi.")

    step_df = pd.DataFrame([
        {"Tahap": 1, "Proses": "Membaca output dataset dari main.py", "Status": "Selesai", "Ringkasan": f"{total_users} user, {total_tracks} lagu katalog, {total_interactions} interaksi"},
        {"Tahap": 2, "Proses": "Membentuk data interaksi user-item", "Status": "Selesai", "Ringkasan": "interaction_count digunakan sebagai implicit feedback"},
        {"Tahap": 3, "Proses": "Menjalankan Content-Based Filtering", "Status": "Selesai", "Ringkasan": "Metadata lagu direpresentasikan dengan TF-IDF dan cosine similarity"},
        {"Tahap": 4, "Proses": "Menjalankan User-Based Collaborative Filtering", "Status": "Selesai", "Ringkasan": "Matriks user-item dan similarity antar user digunakan untuk rekomendasi"},
        {"Tahap": 5, "Proses": "Membandingkan hasil CBF vs UBCF", "Status": "Selesai", "Ringkasan": "Metrik kualitas, execution time, dan memory usage dibaca dari comparison_results.csv"},
    ])
    st.dataframe(step_df, use_container_width=True, hide_index=True)

    if not comparison.empty:
        eval_df = build_global_eval_df(comparison)
        best_quality = eval_df.loc[eval_df["Hit Rate@10"].idxmax(), "Metode"]
        fastest = eval_df.loc[eval_df["Execution Time (s)"].idxmin(), "Metode"]
        lowest_mem = eval_df.loc[eval_df["Memory Usage (MB)"].idxmin(), "Metode"]
        col1, col2, col3 = st.columns(3)
        col1.markdown(f"<div class='winner'>🎯 Kualitas terbaik<br>{best_quality}</div>", unsafe_allow_html=True)
        col2.markdown(f"<div class='winner'>⚡ Waktu tercepat<br>{fastest}</div>", unsafe_allow_html=True)
        col3.markdown(f"<div class='winner'>💾 Memori paling hemat<br>{lowest_mem}</div>", unsafe_allow_html=True)


# ============================================================
# Mode 1 - Eksperimen Utama
# ============================================================

def build_dataset_user_table(data: Dict[str, pd.DataFrame | bool]) -> pd.DataFrame:
    interactions = data["interactions"]
    rec_cbf = normalize_recommendation_output(data["rec_cbf"])
    eval_user = data["eval_user"]

    users = []
    if not interactions.empty and "user" in interactions.columns:
        base = (
            interactions.groupby("user", as_index=False)
            .agg(
                total_interactions=("interaction_count", "sum"),
                total_unique_tracks=("song_key", "nunique"),
            )
            .rename(columns={"user": "username"})
        )
        users.append(base)

    if not rec_cbf.empty and "username" in rec_cbf.columns:
        rec_users = pd.DataFrame({"username": sorted(rec_cbf["username"].dropna().astype(str).unique())})
        users.append(rec_users)

    if not users:
        return pd.DataFrame()

    user_df = users[0]
    for extra in users[1:]:
        user_df = user_df.merge(extra, on="username", how="outer")

    user_df["username"] = user_df["username"].astype(str)
    if "total_interactions" not in user_df.columns:
        user_df["total_interactions"] = 0
    if "total_unique_tracks" not in user_df.columns:
        user_df["total_unique_tracks"] = 0

    if not eval_user.empty:
        alg_col = find_col(eval_user, ["algorithm", "method"])
        user_col = find_col(eval_user, ["username", "user"])
        hit_col = find_col(eval_user, ["hit_rate_at_n", "hit", "hit_rate"])
        rank_col = find_col(eval_user, ["found_rank", "rank"])
        if user_col and alg_col:
            eval_small = eval_user.copy().rename(columns={user_col: "username", alg_col: "algorithm"})
            if hit_col:
                eval_small = eval_small.rename(columns={hit_col: "hit"})
            if rank_col:
                eval_small = eval_small.rename(columns={rank_col: "found_rank"})
            rows = []
            for username, part in eval_small.groupby("username"):
                row = {"username": str(username)}
                for _, ev in part.iterrows():
                    alg = safe_text(ev.get("algorithm"))
                    prefix = "CBF" if "content" in alg.lower() or "cbf" in alg.lower() else "UBCF"
                    if "hit" in ev.index:
                        row[f"{prefix}_hit"] = safe_float(ev.get("hit"))
                    if "found_rank" in ev.index:
                        row[f"{prefix}_rank"] = ev.get("found_rank")
                rows.append(row)
            if rows:
                user_df = user_df.merge(pd.DataFrame(rows), on="username", how="left")

    user_df["jenis_user"] = user_df["username"].apply(lambda x: "Dummy" if str(x).startswith("dummy_user") else "Asli/ListenBrainz")
    return user_df.sort_values("username").reset_index(drop=True)


def show_mode_experiment(data: Dict[str, pd.DataFrame | bool]) -> None:
    init_mode1_state()
    st.header("Mode 1 — Eksperimen Utama Sesuai main.py dan Laporan")
    st.markdown(
        """
        <div class="note-box">
        Mode ini tidak memakai pemilihan lagu manual. Daftar user ditampilkan dari dataset, lalu tombol proses menjalankan
        simulasi alur <b>main.py</b>. Setelah proses selesai, GUI menampilkan perbandingan CBF vs UBCF, grafik evaluasi,
        dan rekomendasi final dari file output resmi.
        </div>
        """,
        unsafe_allow_html=True,
    )

    comparison = data["comparison"]
    dataset_summary = data["dataset_summary"]
    using_real = bool(data["using_real"])

    if not using_real:
        st.warning("File output utama belum lengkap. Jalankan main.py terlebih dahulu agar Mode 1 menampilkan hasil resmi.")

    user_table = build_dataset_user_table(data)
    st.subheader("👥 Daftar User dari Dataset Eksperimen")
    if user_table.empty:
        st.info("Daftar user belum tersedia. Pastikan user_item_interactions.csv atau file rekomendasi final sudah dibuat.")
    else:
        st.caption("Semua user pada daftar ini diproses langsung oleh eksperimen utama. Tidak ada pemilihan lagu manual pada Mode 1.")
        display_cols = [col for col in [
            "username", "jenis_user", "total_interactions", "total_unique_tracks", "CBF_hit", "CBF_rank", "UBCF_hit", "UBCF_rank"
        ] if col in user_table.columns]
        st.dataframe(round_numeric_df(user_table[display_cols]), use_container_width=True, hide_index=True, height=300)

    col_run, col_reset = st.columns([3, 1])
    with col_run:
        run_clicked = st.button(
            "▶️ Jalankan Proses Eksperimen Utama",
            type="primary",
            use_container_width=True,
            key="run_mode1_process_button",
        )
    with col_reset:
        if st.button("Reset Tampilan", use_container_width=True, key="reset_mode1_process_button"):
            st.session_state.mode1_processed = False
            st.rerun()

    if run_clicked:
        run_mainpy_process_animation(data, user_table)
        st.session_state.mode1_processed = True

    if not st.session_state.mode1_processed:
        st.info("Klik tombol **Jalankan Proses Eksperimen Utama** untuk menampilkan output perbandingan CBF vs UBCF.")
        return

    render_experiment_process_summary(data, user_table)

    st.subheader("📊 Ringkasan Perbandingan Performa Resmi")
    eval_df = build_global_eval_df(comparison)
    st.dataframe(round_numeric_df(eval_df), use_container_width=True, hide_index=True)

    chart_df = eval_df.set_index("Metode")
    tab_quality, tab_time, tab_memory, tab_dataset = st.tabs([
        "Kualitas Rekomendasi",
        "Execution Time",
        "Memory Usage",
        "Dataset & Parameter",
    ])

    with tab_quality:
        st.bar_chart(chart_df[["Hit Rate@10", "Precision@10", "Recall@10", "NDCG@10", "MRR@10"]])
    with tab_time:
        st.bar_chart(chart_df[["Execution Time (s)"]])
    with tab_memory:
        st.bar_chart(chart_df[["Memory Usage (MB)"]])
    with tab_dataset:
        if dataset_summary.empty:
            st.info("dataset_summary.csv belum ditemukan.")
        else:
            st.dataframe(round_numeric_df(dataset_summary), use_container_width=True, hide_index=True)

    show_official_recommendation_samples(data, user_table)

    with st.expander("📁 Cek File Output main.py"):
        files = [
            ("listens_raw.csv", OUTPUT_DIR / "listens_raw.csv"),
            ("user_item_interactions.csv", INTERACTION_FILE),
            ("track_catalog.csv", TRACK_FILE),
            ("train_test_targets.csv", TRAIN_TEST_FILE),
            ("evaluation_user_level.csv", EVAL_USER_FILE),
            ("comparison_results.csv", COMPARISON_FILE),
            ("dataset_summary.csv", DATASET_SUMMARY_FILE),
            ("recommendations_content_based_filtering.csv", REC_CBF_FILE),
            ("recommendations_user_based_collaborative_filtering.csv", REC_UBCF_FILE),
        ]
        file_status = pd.DataFrame([
            {"File": name, "Status": "ADA" if path.exists() else "BELUM ADA", "Path": str(path)}
            for name, path in files
        ])
        st.dataframe(file_status, use_container_width=True, hide_index=True)


def normalize_recommendation_output(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    result = df.copy()
    rank_col = find_col(result, ["rank", "ranking", "no"])
    track_col = find_col(result, ["track_name", "track", "song", "title"])
    artist_col = find_col(result, ["artist_name", "artist"])
    release_col = find_col(result, ["release_name", "album", "release"])
    score_col = find_col(result, ["score", "similarity", "prediction_score"])
    username_col = find_col(result, ["username", "user", "user_name"])
    rename_map = {}
    for old, new in [
        (rank_col, "rank"),
        (track_col, "track_name"),
        (artist_col, "artist_name"),
        (release_col, "release_name"),
        (score_col, "score"),
        (username_col, "username"),
    ]:
        if old and old != new:
            rename_map[old] = new
    result = result.rename(columns=rename_map)
    return result


def show_official_recommendation_samples(data: Dict[str, pd.DataFrame | bool], user_table: pd.DataFrame) -> None:
    rec_cbf = normalize_recommendation_output(data["rec_cbf"])
    rec_ubcf = normalize_recommendation_output(data["rec_ubcf"])
    st.subheader("🎧 Hasil Rekomendasi Final dari Output main.py")

    if rec_cbf.empty or rec_ubcf.empty or "username" not in rec_cbf.columns:
        st.info("File rekomendasi final belum tersedia. Jalankan main.py sampai proses generate rekomendasi final selesai.")
        return

    if not user_table.empty and "username" in user_table.columns:
        users = sorted(user_table["username"].dropna().astype(str).unique().tolist())
    else:
        users = sorted(rec_cbf["username"].dropna().astype(str).unique().tolist())

    if not users:
        st.info("Tidak ada username pada file rekomendasi final.")
        return

    st.caption(
        "Tabel ini otomatis mengambil beberapa user dari dataset untuk memperlihatkan output rekomendasi final. "
        "Tidak perlu memilih user atau memilih lagu secara manual pada Mode 1."
    )

    sample_users = users[:8]

    cbf_sample = rec_cbf[rec_cbf["username"].astype(str).isin(sample_users)].copy()
    ubcf_sample = rec_ubcf[rec_ubcf["username"].astype(str).isin(sample_users)].copy()
    if "rank" in cbf_sample.columns:
        cbf_sample = cbf_sample.sort_values(["username", "rank"])
    if "rank" in ubcf_sample.columns:
        ubcf_sample = ubcf_sample.sort_values(["username", "rank"])

    cols = ["username", "rank", "track_name", "artist_name", "release_name", "score"]
    cbf_cols = [col for col in cols if col in cbf_sample.columns]
    ubcf_cols = [col for col in cols if col in ubcf_sample.columns]

    tab_cbf, tab_ubcf, tab_all = st.tabs([
        "Sample Rekomendasi CBF",
        "Sample Rekomendasi UBCF",
        "Seluruh File Rekomendasi",
    ])

    with tab_cbf:
        st.dataframe(round_numeric_df(cbf_sample[cbf_cols]) if cbf_cols else cbf_sample, use_container_width=True, hide_index=True, height=360)
    with tab_ubcf:
        st.dataframe(round_numeric_df(ubcf_sample[ubcf_cols]) if ubcf_cols else ubcf_sample, use_container_width=True, hide_index=True, height=360)
    with tab_all:
        st.caption("Gunakan tab ini bila ingin mengecek semua output rekomendasi resmi dari main.py.")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**recommendations_content_based_filtering.csv**")
            st.dataframe(round_numeric_df(rec_cbf[cbf_cols]) if cbf_cols else rec_cbf, use_container_width=True, hide_index=True, height=360)
        with c2:
            st.markdown("**recommendations_user_based_collaborative_filtering.csv**")
            st.dataframe(round_numeric_df(rec_ubcf[ubcf_cols]) if ubcf_cols else rec_ubcf, use_container_width=True, hide_index=True, height=360)

# ============================================================
# Mode 2 - Simulasi Bebas
# ============================================================

def filter_catalog_by_keyword(catalog: pd.DataFrame, keyword: str, limit: int = 20) -> pd.DataFrame:
    if catalog.empty:
        return pd.DataFrame()
    keyword = safe_text(keyword).lower()
    if not keyword:
        # Tampilkan sebagian lagu awal agar user tetap bisa menambah lagu tanpa mengetik.
        return catalog.sort_values("song_label").head(limit).copy()
    haystack = (
        catalog["track_name"].astype(str).str.lower() + " " +
        catalog["artist_name"].astype(str).str.lower() + " " +
        catalog["release_name"].astype(str).str.lower()
    )
    mask = haystack.str.contains(re.escape(keyword), na=False)
    return catalog[mask].sort_values("song_label").head(limit).copy()


def show_song_picker_free_mode(catalog: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    init_free_selection()
    st.subheader("🎧 Pilih Lagu Preferensi User dari MusicBrainz API")
    st.caption(
        f"Pilih {MIN_RECOMMENDED_SONGS}–{MAX_SELECTED_SONGS} lagu. "
        "Katalog eksperimen tidak ditampilkan di Mode 2 supaya mode ini murni simulasi bebas dari MusicBrainz API."
    )

    search_col, artist_col = st.columns([2.2, 1])
    with search_col:
        keyword = st.text_input(
            "Judul lagu",
            placeholder="Contoh: I Wanna Be Yours, Yellow, Hati-Hati di Jalan",
            key="musicbrainz_query_only",
        )
    with artist_col:
        artist_hint = st.text_input(
            "Artist opsional",
            placeholder="Contoh: Arctic Monkeys",
            key="musicbrainz_artist_hint",
        )

    mb_df = pd.DataFrame()
    if safe_text(keyword):
        with st.spinner("Mencari versi paling relevan di MusicBrainz..."):
            mb_df = search_musicbrainz_recordings(keyword, artist_hint=artist_hint, limit=12, original_focus=True)
        if mb_df.empty:
            st.warning("Tidak ada hasil dari MusicBrainz untuk kata kunci tersebut, atau API sedang tidak merespons.")
        else:
            add_to_musicbrainz_pool(mb_df)
            if safe_text(artist_hint):
                st.caption("Hasil diprioritaskan berdasarkan judul + artist, lalu diranking ulang memakai popularitas ListenBrainz.")
            else:
                st.caption("Hasil diranking ulang memakai popularitas ListenBrainz. Jika masih kurang tepat, isi Artist opsional.")
            render_addable_song_results(mb_df, prefix="add_mb_song", max_rows=8)
    else:
        st.info("Ketik judul lagu. Untuk hasil paling tepat/original, isi juga nama artist.")

    selected_df = render_selected_preferences()
    mb_pool = musicbrainz_pool_df()
    if not mb_pool.empty:
        with st.expander("Lihat kandidat MusicBrainz yang sudah termuat", expanded=False):
            cols = [col for col in ["track_name", "artist_name", "release_name", "source"] if col in mb_pool.columns]
            st.dataframe(mb_pool[cols].head(80), use_container_width=True, hide_index=True)
    return selected_df, mb_pool


def show_mode_free_simulation(data: Dict[str, pd.DataFrame | bool]) -> None:
    st.header("Mode 2 — Simulasi Bebas untuk Demo Interaktif")
    st.markdown(
        """
        <div class="warn-card">
        Mode ini memakai MusicBrainz API untuk memilih lagu sendiri dan dummy interaction kecil untuk keperluan simulasi. Nilai evaluasi resmi
        laporan tetap berasal dari Mode 1 / main.py. Jadi mode ini aman dipakai untuk membuat presentasi terlihat lebih interaktif,
        selama dijelaskan sebagai demo tambahan.
        </div>
        """,
        unsafe_allow_html=True,
    )

    catalog = pd.DataFrame()  # Mode 2 sengaja tidak memakai katalog eksperimen sebagai pilihan/kandidat.
    interactions = pd.DataFrame()  # UBCF Mode 2 memakai dummy interaction agar murni simulasi bebas MusicBrainz.
    comparison = data["comparison"]

    selected_df, mb_df = show_song_picker_free_mode(catalog)
    selected_count = len(selected_df)

    if selected_count == 0:
        st.info("Pilih minimal 3 lagu agar simulasi rekomendasi lebih informatif.")
        st.button("🚀 Generate Rekomendasi CBF vs UBCF", type="primary", use_container_width=True, disabled=True)
        return
    if selected_count < MIN_RECOMMENDED_SONGS:
        st.warning(f"Saat ini baru memilih {selected_count} lagu. Untuk demo yang lebih kuat, pilih minimal {MIN_RECOMMENDED_SONGS} lagu.")

    run_button = st.button("🚀 Generate Rekomendasi CBF vs UBCF", type="primary", use_container_width=True)
    if not run_button:
        return

    st.markdown("---")
    st.subheader("⚙️ Proses Rekomendasi")
    run_process_animation(selected_df["song_label"].tolist(), free_mode=True)

    # Kandidat rekomendasi Mode 2 berasal dari MusicBrainz API.
    # Pool hasil search diperluas otomatis dengan lagu-lagu dari artis yang dipilih agar output tidak berisi judul yang sama berulang.
    with st.spinner("Memperluas kandidat rekomendasi dari MusicBrainz berdasarkan artis lagu pilihan..."):
        expanded_mb_df = expand_musicbrainz_candidates_for_selected(selected_df, mb_df)
    candidate_catalog = build_candidate_catalog(catalog, selected_df, expanded_mb_df)

    if candidate_catalog.empty or len(clean_musicbrainz_candidate_catalog(candidate_catalog, selected_df)) == 0:
        st.warning("Kandidat MusicBrainz belum cukup untuk membuat rekomendasi. Coba pilih lagu dari artis yang lebih jelas atau cari beberapa lagu lain.")
        return

    cbf_result, cbf_sim_time = recommend_cbf_free_mode(candidate_catalog, selected_df)
    ubcf_result, ubcf_sim_time, neighbor_count, used_dummy = recommend_ubcf_free_mode(candidate_catalog, interactions, selected_df)

    eval_df = build_global_eval_df(comparison)
    cbf_global = eval_df[eval_df["Metode"].str.contains("Content", case=False)].iloc[0]
    ubcf_global = eval_df[eval_df["Metode"].str.contains("User", case=False)].iloc[0]

    faster_sim = "CBF" if cbf_sim_time < ubcf_sim_time else "UBCF"
    higher_score_sim = "CBF" if average_score(cbf_result) > average_score(ubcf_result) else "UBCF"
    more_accurate_global = "CBF" if cbf_global["Hit Rate@10"] > ubcf_global["Hit Rate@10"] else "UBCF"

    st.markdown("---")
    st.subheader("🏁 Hasil Ringkas Simulasi")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("CBF Sim Time", display_seconds(cbf_sim_time))
    col2.metric("UBCF Sim Time", display_seconds(ubcf_sim_time))
    col3.metric("Neighbor UBCF", str(neighbor_count))
    col4.metric("Top-N", str(TOP_N_RECOMMENDATIONS))

    c1, c2, c3 = st.columns(3)
    c1.markdown(
        f"<div class='winner'>⏱️ Waktu simulasi lokal:<br>CBF {display_seconds(cbf_sim_time)}, UBCF {display_seconds(ubcf_sim_time)}</div>",
        unsafe_allow_html=True,
    )
    c2.markdown(f"<div class='winner'>🎯 Skor rata-rata simulasi lebih tinggi: {higher_score_sim}</div>", unsafe_allow_html=True)
    c3.markdown(f"<div class='winner'>📊 Evaluasi resmi laporan unggul: {more_accurate_global}</div>", unsafe_allow_html=True)

    if used_dummy:
        st.info(
            "UBCF pada Mode 2 memakai dummy interaction karena mode ini sengaja tidak memakai dataset interaksi utama. "
            "Ini hanya untuk demo, bukan evaluasi resmi."
        )

    col_left, col_right = st.columns(2)
    with col_left:
        show_result_table("Top-10 Content-Based Filtering", cbf_result)
    with col_right:
        show_result_table("Top-10 User-Based Collaborative Filtering", ubcf_result)

    st.markdown("---")
    st.subheader("📊 Evaluasi Resmi dari comparison_results.csv")
    st.caption("Tabel ini tetap hasil main.py, bukan hasil simulasi bebas.")
    st.dataframe(round_numeric_df(eval_df), use_container_width=True, hide_index=True)

    chart_df = eval_df.set_index("Metode")
    tab1, tab2, tab3 = st.tabs(["Kualitas Rekomendasi", "Execution Time", "Memory Usage"])
    with tab1:
        st.bar_chart(chart_df[["Hit Rate@10", "Precision@10", "Recall@10", "NDCG@10", "MRR@10"]])
    with tab2:
        st.bar_chart(chart_df[["Execution Time (s)"]])
    with tab3:
        st.bar_chart(chart_df[["Memory Usage (MB)"]])

# ============================================================
# Main App
# ============================================================

def main() -> None:
    st.set_page_config(page_title="Music Recommendation Simulator", page_icon="🎵", layout="wide")
    inject_css()
    show_header()

    data = load_project_data()
    show_sidebar(data)

    mode = st.radio(
        "Pilih mode tampilan",
        options=[
            "Mode 1 — Eksperimen Utama sesuai main.py",
            "Mode 2 — Simulasi Bebas pilih lagu sendiri",
        ],
        index=0,
        horizontal=True,
        key="main_mode_selector",
    )

    st.markdown("---")
    if mode.startswith("Mode 1"):
        show_mode_experiment(data)
    else:
        show_mode_free_simulation(data)


if __name__ == "__main__":
    main()
