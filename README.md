# Project Rekomendasi Lagu Modular

Project UAS Strategi Algoritma: **Perbandingan Metode Content-Based Filtering dan User-Based Collaborative Filtering dalam Sistem Rekomendasi Lagu pada Platform Streaming Musik**.

Project ini terdiri dari dua bagian utama:

1. **Program eksperimen utama berbasis CLI (`main.py`)**  
   Digunakan sebagai hasil resmi penelitian sesuai laporan. Program ini menjalankan pengambilan data, preprocessing, evaluasi CBF dan UBCF, pengukuran execution time, memory usage, serta penyimpanan hasil eksperimen.

2. **Simulator GUI berbasis Streamlit (`simulator_gui_streamlit.py`)**  
   Digunakan sebagai demo interaktif saat presentasi. GUI memiliki dua mode: mode eksperimen utama dan mode simulasi bebas menggunakan MusicBrainz API.

---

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
├── simulator_gui_streamlit.py
├── requirements.txt
├── requirements_revisi.txt
├── ready_users_30.csv
└── output/
```

---

## Fungsi Tiap File

- `main.py`: program utama untuk menjalankan eksperimen resmi CBF vs UBCF.
- `config.py`: konfigurasi API, jumlah rekomendasi, jumlah neighbor, dummy user, dan parameter eksperimen.
- `utils.py`: fungsi utilitas umum, seperti pembersihan teks, pembuatan `track_key`, dan request API.
- `data_preparation.py`: pengambilan data ListenBrainz API, preprocessing, pembentukan katalog lagu, interaksi user-item, dan dummy user.
- `content_based_filtering.py`: implementasi metode Content-Based Filtering menggunakan TF-IDF dan cosine similarity.
- `user_based_collaborative_filtering.py`: implementasi metode User-Based Collaborative Filtering menggunakan matriks user-item dan cosine similarity antar pengguna.
- `evaluation.py`: train-test split, metrik evaluasi, execution time, dan memory usage.
- `final_recommendation.py`: menghasilkan rekomendasi final untuk seluruh user.
- `visualize_results.py`: membuat grafik performa dari hasil `comparison_results.csv`.
- `simulator_gui_streamlit.py`: GUI tambahan untuk demo presentasi, terdiri dari Mode 1 dan Mode 2.
- `ready_users_30.csv`: daftar username ListenBrainz yang digunakan sebagai input awal.

---

## Library yang Dibutuhkan

Install library dengan salah satu cara berikut.

Jika memakai file utama:

```bash
pip install -r requirements.txt
```

Jika memakai versi revisi yang sudah mendukung GUI Streamlit:

```bash
pip install -r requirements_revisi.txt
```

Library utama yang digunakan:

```text
requests
pandas
numpy
scikit-learn
matplotlib
streamlit
```

---

## Cara Menjalankan Program Utama

Program utama digunakan untuk menghasilkan hasil resmi penelitian.

1. Pastikan file `ready_users_30.csv` berada satu folder dengan `main.py`.

Format minimal:

```csv
username
nama_user_1
nama_user_2
nama_user_3
```

2. Jalankan program utama:

```bash
python main.py
```

atau:

```bash
py main.py
```

3. Pada menu terminal, pilih:

```text
1. Jalankan eksperimen lengkap
```

Program akan menjalankan alur berikut:

1. Membaca daftar username.
2. Mengambil histori pemutaran lagu dari ListenBrainz API.
3. Melakukan augmentasi dummy user jika aktif.
4. Membentuk katalog lagu dan data interaksi user-item.
5. Mengevaluasi metode Content-Based Filtering dan User-Based Collaborative Filtering.
6. Menyimpan hasil evaluasi ke folder `output/`.
7. Membuat rekomendasi final untuk user.

---

## Cara Membuat Grafik Performa

Setelah `main.py` selesai dijalankan dan folder `output/` sudah terisi, jalankan:

```bash
python visualize_results.py
```

Grafik akan disimpan di folder `graph/`.

---

## Cara Menjalankan GUI Simulator

GUI digunakan untuk demo presentasi, bukan sebagai pengganti eksperimen utama.

Jalankan:

```bash
streamlit run simulator_gui_streamlit.py
```

Jika memakai file versi tertentu, misalnya `simulator_gui_streamlit_v13.py`, jalankan:

```bash
streamlit run simulator_gui_streamlit_v13.py
```

---

## Mode pada GUI Simulator

### Mode 1 — Eksperimen Utama

Mode ini digunakan untuk menampilkan hasil resmi dari program `main.py`.

Mode ini tidak meminta user memilih lagu secara manual. Sistem langsung membaca file hasil eksperimen dari folder `output/`, seperti:

- `dataset_summary.csv`
- `comparison_results.csv`
- `recommendations_content_based_filtering.csv`
- `recommendations_user_based_collaborative_filtering.csv`
- `user_item_interactions.csv`
- `track_catalog.csv`

Pada Mode 1, GUI menampilkan:

- daftar user dari dataset eksperimen,
- proses eksperimen utama dalam bentuk progress/log,
- ringkasan dataset,
- perbandingan performa CBF dan UBCF,
- grafik kualitas rekomendasi,
- grafik execution time,
- grafik memory usage,
- contoh rekomendasi Top-10 untuk user.

Mode 1 adalah mode yang paling sesuai dengan laporan karena hasilnya berasal dari output resmi `main.py`.

---

### Mode 2 — Simulasi Bebas MusicBrainz API

Mode ini digunakan untuk demo interaktif. User dapat mencari lagu secara bebas menggunakan MusicBrainz API, lalu sistem menampilkan simulasi rekomendasi CBF dan UBCF.

Fitur Mode 2:

- pencarian lagu dari MusicBrainz API,
- ranking hasil pencarian menggunakan bantuan popularitas ListenBrainz jika tersedia,
- filter duplikasi lagu, remix, live version, dan cover yang tidak relevan,
- pemilihan 3–5 lagu preferensi,
- rekomendasi Top-10 CBF dan UBCF,
- tampilan waktu simulasi lokal.

Catatan penting:

Mode 2 hanya digunakan untuk simulasi demo. Mode ini memakai data kandidat dari MusicBrainz API dan dummy interaction agar proses UBCF dapat divisualisasikan. Oleh karena itu, hasil Mode 2 tidak digunakan sebagai kesimpulan resmi penelitian.

Kalimat yang dapat digunakan saat presentasi:

> Mode 1 adalah hasil eksperimen resmi sesuai laporan dan output `main.py`. Mode 2 adalah simulasi interaktif untuk memperlihatkan cara kerja sistem ketika user memilih lagu bebas dari MusicBrainz API. Kesimpulan penelitian tetap mengacu pada hasil Mode 1.

---

## Output Program Utama

Output dari `main.py` akan dibuat otomatis di folder `output/`:

- `listens_raw.csv`
- `user_item_interactions.csv`
- `track_catalog.csv`
- `train_test_targets.csv`
- `recommendations_content_based_filtering.csv`
- `recommendations_user_based_collaborative_filtering.csv`
- `evaluation_user_level.csv`
- `comparison_results.csv`
- `dataset_summary.csv`

Output grafik dari `visualize_results.py` akan dibuat di folder `graph/`:

- `grafik_kualitas_rekomendasi.png`
- `grafik_execution_time.png`
- `grafik_memory_usage.png`

---

## Penjelasan Singkat Metode

### Content-Based Filtering

Content-Based Filtering menghasilkan rekomendasi berdasarkan kemiripan metadata lagu. Metadata seperti judul lagu, nama artis, dan nama rilis digabungkan menjadi `content_text`, kemudian diubah menjadi vektor TF-IDF. Sistem menghitung cosine similarity antara profil user dan lagu kandidat, lalu mengambil Top-10 lagu dengan skor tertinggi.

### User-Based Collaborative Filtering

User-Based Collaborative Filtering menghasilkan rekomendasi berdasarkan kemiripan pola interaksi antar pengguna. Sistem membentuk matriks user-item berdasarkan `interaction_count`, menghitung cosine similarity antar user, memilih Top-K neighbor, lalu merekomendasikan lagu yang didengarkan oleh user mirip tetapi belum didengarkan oleh user target.

---

## Metrik Evaluasi

Metrik evaluasi yang digunakan dalam eksperimen utama:

- Hit Rate@10
- Precision@10
- Recall@10
- NDCG@10
- MRR@10
- Execution Time
- Memory Usage

Hasil ringkasan performa disimpan pada file:

```text
output/comparison_results.csv
```

---

## Catatan Penting

- `main.py` adalah program utama yang digunakan sebagai hasil resmi laporan.
- `simulator_gui_streamlit.py` adalah GUI tambahan untuk demo presentasi.
- Mode 1 pada GUI membaca output resmi dari `main.py`.
- Mode 2 pada GUI hanya simulasi bebas menggunakan MusicBrainz API dan dummy interaction.
- Kesimpulan penelitian tetap berdasarkan hasil eksperimen utama, bukan hasil simulasi Mode 2.
- Jika folder `output/` belum ada, jalankan `main.py` terlebih dahulu.

---

## Troubleshooting

### 1. GUI memakai data kosong atau tidak muncul hasil eksperimen

Jalankan `main.py` terlebih dahulu sampai folder `output/` terisi.

```bash
python main.py
```

Lalu pilih menu:

```text
1. Jalankan eksperimen lengkap
```

### 2. Streamlit tidak dikenali

Install Streamlit:

```bash
pip install streamlit
```

atau:

```bash
pip install -r requirements_revisi.txt
```

### 3. Hasil MusicBrainz API tidak muncul

Pastikan koneksi internet aktif, lalu coba ulangi pencarian dengan mengisi judul dan artist.

Contoh:

```text
Judul lagu: I Wanna Be Yours
Artist: Arctic Monkeys
```

### 4. Tampilan GUI masih versi lama

Hentikan Streamlit dengan `Ctrl + C`, lalu jalankan ulang file terbaru.

```bash
streamlit run simulator_gui_streamlit.py
```

---

## Posisi Project terhadap Laporan

Project ini termasuk kategori **Comparative Algorithm Strategy** karena membandingkan dua metode rekomendasi, yaitu Content-Based Filtering dan User-Based Collaborative Filtering, berdasarkan kualitas rekomendasi, waktu eksekusi, dan penggunaan memori.

Program utama (`main.py`) digunakan untuk menghasilkan data eksperimen resmi, sedangkan GUI Streamlit digunakan untuk memperjelas demo saat presentasi seminar.
