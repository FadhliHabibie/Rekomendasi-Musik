# ============================================================
# main.py
# Project UAS Strategi Algoritma
# Perbandingan Content-Based Filtering vs User-Based Collaborative Filtering
# Dataset: ListenBrainz API + ready_users_30.csv
# ============================================================
# Versi menu CLI sederhana:
# - Proses utama eksperimen disatukan dalam satu menu
# - Menu lain hanya untuk fitur yang berbeda dan berguna saat demo
# - Algoritma, parameter, dan nama output tetap sama dengan laporan
# ============================================================

import os
from typing import List, Optional, Tuple

import pandas as pd

from config import (
    FINAL_RECOMMEND_ALL_USERS,
    INPUT_USERS_CSV,
    MIN_USERS_FOR_EVAL,
    NUM_DUMMY_USERS,
    OUTPUT_DIR,
    TOP_K_NEIGHBORS,
    TOP_N_RECOMMENDATIONS,
    USE_DUMMY_USERS,
)
from data_preparation import (
    build_dataset_summary,
    build_raw_listens_dataset,
    build_track_catalog,
    build_user_item_interactions,
    generate_dummy_users,
    load_usernames,
)
from evaluation import evaluate_methods
from final_recommendation import generate_final_recommendations


# ============================================================
# Utility Tampilan dan File
# ============================================================

def make_output_dir() -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)


def out_path(filename: str) -> str:
    return os.path.join(OUTPUT_DIR, filename)


def clear_screen() -> None:
    os.system("cls" if os.name == "nt" else "clear")


def pause() -> None:
    input("\nTekan Enter untuk kembali ke menu...")


def print_header() -> None:
    print("=" * 72)
    print(" SISTEM REKOMENDASI LAGU - CBF vs UBCF ")
    print(" Research-Based Project - Strategi Algoritma ")
    print("=" * 72)


def print_section(title: str) -> None:
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


def save_csv(df: pd.DataFrame, filename: str) -> None:
    make_output_dir()
    path = out_path(filename)
    df.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"[OK] {filename} disimpan ke {path}")


def load_csv_required(filename: str) -> pd.DataFrame:
    path = out_path(filename)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"File {path} belum ada. Jalankan menu 1 terlebih dahulu."
        )
    return pd.read_csv(path)


# ============================================================
# Menu 1: Jalankan Eksperimen Lengkap
# ============================================================

def run_full_experiment() -> None:
    """
    Menjalankan seluruh alur eksperimen sesuai laporan:
    1. Load username
    2. Ambil data ListenBrainz
    3. Tambah dummy user jika aktif
    4. Preprocessing dataset
    5. Evaluasi CBF dan UBCF
    6. Simpan hasil evaluasi
    7. Generate rekomendasi final
    """
    make_output_dir()

    print_section("1. LOAD USERNAME")
    usernames = load_usernames(INPUT_USERS_CSV)

    if len(usernames) < MIN_USERS_FOR_EVAL:
        raise ValueError("Jumlah user pada CSV terlalu sedikit untuk evaluasi.")

    print(f"File input username : {INPUT_USERS_CSV}")
    print(f"Total username      : {len(usernames)}")

    print_section("2. AMBIL DATA HISTORI PEMUTARAN DARI LISTENBRAINZ")
    raw_df = build_raw_listens_dataset(usernames)

    print_section("3. DATA AUGMENTASI")
    if USE_DUMMY_USERS:
        raw_df = generate_dummy_users(raw_df, num_dummy=NUM_DUMMY_USERS)
    else:
        print("Dummy user tidak digunakan.")

    if raw_df.empty:
        raise ValueError("Data listens kosong. Tidak bisa melanjutkan proses.")

    print_section("4. PREPROCESSING DATASET")
    track_catalog = build_track_catalog(raw_df)
    interactions_df = build_user_item_interactions(raw_df)

    print("Ringkasan dataset awal:")
    print(f"- Total raw listens : {len(raw_df)}")
    print(f"- Total user unik   : {raw_df['username'].nunique()}")
    print(f"- Total track unik  : {raw_df['track_key'].nunique()}")
    print(f"- Total interaction : {len(interactions_df)}")

    print_section("5. SIMPAN DATASET DASAR")
    save_csv(raw_df, "listens_raw.csv")
    save_csv(interactions_df, "user_item_interactions.csv")
    save_csv(track_catalog, "track_catalog.csv")

    print_section("6. EVALUASI CBF DAN UBCF")
    eval_df, eval_recs_df, summary_df, test_df = evaluate_methods(raw_df, track_catalog)

    dataset_summary_df = build_dataset_summary(
        raw_df=raw_df,
        interactions_df=interactions_df,
        track_catalog=track_catalog,
        test_df=test_df,
        use_dummy_users=USE_DUMMY_USERS,
        num_dummy_users=NUM_DUMMY_USERS,
        top_n_recommendations=TOP_N_RECOMMENDATIONS,
        top_k_neighbors=TOP_K_NEIGHBORS,
    )

    print_section("7. SIMPAN HASIL EVALUASI")
    save_csv(test_df, "train_test_targets.csv")
    save_csv(eval_df, "evaluation_user_level.csv")
    save_csv(summary_df, "comparison_results.csv")
    save_csv(dataset_summary_df, "dataset_summary.csv")

    print_section("8. GENERATE REKOMENDASI FINAL")
    if FINAL_RECOMMEND_ALL_USERS:
        final_usernames = sorted(raw_df["username"].dropna().unique().tolist())
    else:
        final_usernames = usernames

    final_cbf_df, final_ubcf_df = generate_final_recommendations(
        interactions_df=interactions_df,
        track_catalog=track_catalog,
        usernames=final_usernames,
    )

    save_csv(final_cbf_df, "recommendations_content_based_filtering.csv")
    save_csv(final_ubcf_df, "recommendations_user_based_collaborative_filtering.csv")

    print_section("RINGKASAN HASIL EKSPERIMEN")
    print(summary_df.to_string(index=False))

    print_section("RINGKASAN DATASET")
    print(dataset_summary_df.to_string(index=False))

    print_section("EKSPERIMEN SELESAI")
    print("Semua dataset, hasil evaluasi, dan rekomendasi final sudah tersimpan di folder output/.")


# ============================================================
# Menu 2: Lihat Ringkasan Hasil
# ============================================================

def show_summary_results() -> None:
    print_section("RINGKASAN HASIL EKSPERIMEN")

    comparison_df = load_csv_required("comparison_results.csv")
    dataset_summary_df = load_csv_required("dataset_summary.csv")

    # -----------------------------
    # 1. Tabel Kualitas Rekomendasi
    # -----------------------------
    print("\n[1] KUALITAS REKOMENDASI")
    quality_cols = [
        "algorithm",
        "users_evaluated",
        "hit_rate_at_n_mean",
        "precision_at_n_mean",
        "recall_at_n_mean",
        "ndcg_at_n_mean",
        "mrr_at_n_mean",
    ]

    quality_df = comparison_df[quality_cols].copy()
    for col in quality_cols[2:]:
        quality_df[col] = quality_df[col].round(4)

    print(quality_df.to_string(index=False))

    # -----------------------------
    # 2. Tabel Efisiensi
    # -----------------------------
    print("\n[2] EFISIENSI KOMPUTASI")
    efficiency_cols = [
        "algorithm",
        "execution_time_sec",
        "memory_usage_mb",
    ]

    efficiency_df = comparison_df[efficiency_cols].copy()
    efficiency_df["execution_time_sec"] = efficiency_df["execution_time_sec"].round(4)
    efficiency_df["memory_usage_mb"] = efficiency_df["memory_usage_mb"].round(4)

    print(efficiency_df.to_string(index=False))

    # -----------------------------
    # 3. Ringkasan Dataset
    # -----------------------------
    print("\n[3] RINGKASAN DATASET")
    ds_cols_1 = [
        "total_users",
        "total_raw_listens",
        "total_unique_tracks",
        "total_user_item_interactions",
        "total_tracks_in_catalog",
        "total_users_evaluated",
    ]

    ds_view_1 = dataset_summary_df[ds_cols_1].copy()
    print(ds_view_1.to_string(index=False))

    print("\n[4] PARAMETER EKSPERIMEN")
    ds_cols_2 = [
        "use_dummy_users",
        "num_dummy_users",
        "top_n_recommendations",
        "top_k_neighbors",
        "empty_track_name_in_catalog",
        "empty_artist_name_in_catalog",
    ]

    ds_view_2 = dataset_summary_df[ds_cols_2].copy()
    print(ds_view_2.to_string(index=False))

    # -----------------------------
    # 4. Deskripsi Singkat Hasil
    # -----------------------------
    print("\n[5] DESKRIPSI SINGKAT HASIL")

    best_hr_row = comparison_df.loc[comparison_df["hit_rate_at_n_mean"].idxmax()]
    fastest_row = comparison_df.loc[comparison_df["execution_time_sec"].idxmin()]
    lowest_mem_row = comparison_df.loc[comparison_df["memory_usage_mb"].idxmin()]

    print(
        f"- Algoritma dengan kualitas rekomendasi terbaik adalah "
        f"{best_hr_row['algorithm']} "
        f"dengan Hit Rate@N = {best_hr_row['hit_rate_at_n_mean']:.4f}, "
        f"Recall@N = {best_hr_row['recall_at_n_mean']:.4f}, "
        f"NDCG@N = {best_hr_row['ndcg_at_n_mean']:.4f}, "
        f"dan MRR@N = {best_hr_row['mrr_at_n_mean']:.4f}."
    )

    print(
        f"- Algoritma dengan waktu eksekusi tercepat adalah "
        f"{fastest_row['algorithm']} "
        f"dengan execution time = {fastest_row['execution_time_sec']:.4f} detik."
    )

    print(
        f"- Algoritma dengan penggunaan memori paling efisien adalah "
        f"{lowest_mem_row['algorithm']} "
        f"dengan memory usage = {lowest_mem_row['memory_usage_mb']:.4f} MB."
    )

    if best_hr_row["algorithm"] == fastest_row["algorithm"]:
        print(
            f"- Secara umum, {best_hr_row['algorithm']} unggul pada kualitas rekomendasi "
            f"dan juga lebih cepat dalam eksperimen ini."
        )
    else:
        print(
            "- Secara umum terdapat trade-off antara kualitas rekomendasi dan efisiensi komputasi."
        )

# ============================================================
# Menu 3: Lihat Contoh Rekomendasi User
# ============================================================

def show_user_recommendations() -> None:
    print_section("LIHAT REKOMENDASI USER")

    cbf_df = load_csv_required("recommendations_content_based_filtering.csv")
    ubcf_df = load_csv_required("recommendations_user_based_collaborative_filtering.csv")

    all_users = sorted(set(cbf_df["username"].dropna().unique().tolist()))

    if not all_users:
        print("Belum ada data rekomendasi user.")
        return

    print("Contoh username yang tersedia:")
    for user in all_users[:10]:
        print(f"- {user}")

    username = input("\nMasukkan username yang ingin dilihat rekomendasinya: ").strip()
    if not username:
        print("Username kosong. Proses dibatalkan.")
        return

    print("\nTop-10 Content-Based Filtering:")
    cbf_user = cbf_df[cbf_df["username"] == username].sort_values("rank")
    if cbf_user.empty:
        print("Tidak ada rekomendasi CBF untuk user tersebut.")
    else:
        print(cbf_user[["rank", "track_name", "artist_name", "score"]].to_string(index=False))

    print("\nTop-10 User-Based Collaborative Filtering:")
    ubcf_user = ubcf_df[ubcf_df["username"] == username].sort_values("rank")
    if ubcf_user.empty:
        print("Tidak ada rekomendasi UBCF untuk user tersebut.")
    else:
        print(ubcf_user[["rank", "track_name", "artist_name", "score"]].to_string(index=False))


# ============================================================
# Menu 4: Cek File Output
# ============================================================

def show_output_files() -> None:
    print_section("CEK FILE OUTPUT")

    files = [
        "listens_raw.csv",
        "user_item_interactions.csv",
        "track_catalog.csv",
        "train_test_targets.csv",
        "recommendations_content_based_filtering.csv",
        "recommendations_user_based_collaborative_filtering.csv",
        "evaluation_user_level.csv",
        "comparison_results.csv",
        "dataset_summary.csv",
    ]

    for i, filename in enumerate(files, start=1):
        status = "ADA" if os.path.exists(out_path(filename)) else "BELUM ADA"
        print(f"{i}. {filename:<58} [{status}]")


# ============================================================
# Menu Utama
# ============================================================

def print_menu() -> None:
    print("\nMENU UTAMA")
    print("1. Jalankan eksperimen lengkap")
    print("2. Lihat ringkasan hasil eksperimen")
    print("3. Lihat rekomendasi user")
    print("4. Cek file output")
    print("0. Keluar")


def main() -> None:
    while True:
        clear_screen()
        print_header()
        print_menu()

        choice = input("Pilih menu [0-4]: ").strip()

        try:
            if choice == "1":
                run_full_experiment()
                pause()
            elif choice == "2":
                show_summary_results()
                pause()
            elif choice == "3":
                show_user_recommendations()
                pause()
            elif choice == "4":
                show_output_files()
                pause()
            elif choice == "0":
                print("\nProgram selesai. Terima kasih.")
                break
            else:
                print("\nPilihan tidak valid. Masukkan angka 0 sampai 4.")
                pause()

        except KeyboardInterrupt:
            print("\n\nProses dihentikan oleh pengguna.")
            pause()
        except Exception as error:
            print("\n[ERROR] Terjadi kesalahan:")
            print(error)
            pause()


if __name__ == "__main__":
    main()
