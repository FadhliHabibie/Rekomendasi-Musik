# Project Rekomendasi Lagu Modular

Project UAS Strategi Algoritma: Perbandingan Content-Based Filtering dan User-Based Collaborative Filtering pada sistem rekomendasi lagu.

## Struktur File

```text
project_rekomendasi_lagu_modular/
├── main.py
├── config.py
├── utils.py
├── data_preparation.py
├── content_based_filtering.py
├── user_based_collaborative_filtering.py
├── evaluation.py
├── final_recommendation.py
├── visualize_results.py
├── requirements.txt
└── ready_users_30_TEMPLATE.csv
```

## Fungsi Tiap File

- `main.py`: alur utama program.
- `config.py`: konfigurasi API, jumlah rekomendasi, dummy user, dan parameter eksperimen.
- `utils.py`: fungsi utilitas umum.
- `data_preparation.py`: pengambilan data API, preprocessing, katalog lagu, interaksi user-item, dan dummy user.
- `content_based_filtering.py`: implementasi Content-Based Filtering.
- `user_based_collaborative_filtering.py`: implementasi User-Based Collaborative Filtering.
- `evaluation.py`: train-test split, metrik evaluasi, execution time, dan memory usage.
- `final_recommendation.py`: generate rekomendasi final untuk user.
- `visualize_results.py`: membuat grafik performa dari `comparison_results.csv`.

## Cara Menjalankan

1. Install library:

```bash
pip install -r requirements.txt
```

2. Siapkan file user:

Buat file `ready_users_30.csv` di folder yang sama dengan `main.py`.
Format minimal:

```csv
username
nama_user_1
nama_user_2
nama_user_3
```

3. Jalankan program utama:

```bash
py main.py
```

atau:

```bash
python main.py
```

4. Jika ingin membuat grafik performa setelah `main.py` selesai:

```bash
py visualize_results.py
```

## Output

Output akan dibuat otomatis di folder `output/`:

- `listens_raw.csv`
- `user_item_interactions.csv`
- `track_catalog.csv`
- `train_test_targets.csv`
- `recommendations_content_based_filtering.csv`
- `recommendations_user_based_collaborative_filtering.csv`
- `evaluation_user_level.csv`
- `comparison_results.csv`
- `dataset_summary.csv`
- `grafik_execution_time.png` jika menjalankan `visualize_results.py`
- `grafik_memory_usage.png` jika menjalankan `visualize_results.py`
- `grafik_hit_rate.png` jika menjalankan `visualize_results.py`
- `grafik_ndcg.png` jika menjalankan `visualize_results.py`

## Catatan

Kode ini tetap mempertahankan logika dari file utama sebelumnya, tetapi dipisah agar dosen lebih mudah mengecek bagian implementasi masing-masing metode.
