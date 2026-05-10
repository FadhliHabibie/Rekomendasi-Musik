import os
import pandas as pd
import matplotlib.pyplot as plt

# =========================
# PATH FILE
# =========================
OUTPUT_DIR = "output"
GRAPH_DIR = "graph"

comparison_path = os.path.join(OUTPUT_DIR, "comparison_results.csv")

os.makedirs(GRAPH_DIR, exist_ok=True)

# =========================
# LOAD DATA
# =========================
df = pd.read_csv(comparison_path)

# =========================
# 1. GRAFIK KUALITAS REKOMENDASI
# =========================
quality_metrics = [
    "hit_rate_at_n_mean",
    "precision_at_n_mean",
    "recall_at_n_mean",
    "ndcg_at_n_mean",
    "mrr_at_n_mean"
]

quality_labels = [
    "Hit Rate@10",
    "Precision@10",
    "Recall@10",
    "NDCG@10",
    "MRR@10"
]

quality_df = df.set_index("algorithm")[quality_metrics].T
quality_df.index = quality_labels

plt.figure(figsize=(10, 6))
quality_df.plot(kind="bar")
plt.title("Perbandingan Kualitas Rekomendasi CBF dan UBCF")
plt.xlabel("Metrik Evaluasi")
plt.ylabel("Nilai")
plt.xticks(rotation=0)
plt.legend(title="Metode")
plt.tight_layout()
plt.savefig(os.path.join(GRAPH_DIR, "grafik_kualitas_rekomendasi.png"), dpi=300)
plt.close()

# =========================
# 2. GRAFIK EXECUTION TIME
# =========================
plt.figure(figsize=(8, 5))
plt.bar(df["algorithm"], df["execution_time_sec"])
plt.title("Perbandingan Execution Time")
plt.xlabel("Metode")
plt.ylabel("Waktu Eksekusi (detik)")
plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig(os.path.join(GRAPH_DIR, "grafik_execution_time.png"), dpi=300)
plt.close()

# =========================
# 3. GRAFIK MEMORY USAGE
# =========================
plt.figure(figsize=(8, 5))
plt.bar(df["algorithm"], df["memory_usage_mb"])
plt.title("Perbandingan Memory Usage")
plt.xlabel("Metode")
plt.ylabel("Memory Usage (MB)")
plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig(os.path.join(GRAPH_DIR, "grafik_memory_usage.png"), dpi=300)
plt.close()

print("Grafik berhasil dibuat di folder graph:")
print("1. graph/grafik_kualitas_rekomendasi.png")
print("2. graph/grafik_execution_time.png")
print("3. graph/grafik_memory_usage.png")