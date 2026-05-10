# ============================================================
# config.py
# Konfigurasi Project UAS Strategi Algoritma
# ============================================================

import numpy as np
import requests

BASE_URL = "https://api.listenbrainz.org/1"
HEADERS = {
    "User-Agent": "UAS-Strategi-Algoritma/1.0"
}

OUTPUT_DIR = "output"
INPUT_USERS_CSV = "ready_users_30.csv"

LISTEN_COUNT_PER_USER = 300
TOP_N_RECOMMENDATIONS = 10
TOP_K_NEIGHBORS = 5

REQUEST_TIMEOUT = 20
REQUEST_RETRIES = 3
REQUEST_DELAY = 0.25

MIN_USERS_FOR_EVAL = 2

# Konfigurasi eksperimen
USE_DUMMY_USERS = True
NUM_DUMMY_USERS = 70
RANDOM_SEED = 42
FINAL_RECOMMEND_ALL_USERS = True

np.random.seed(RANDOM_SEED)
SESSION = requests.Session()
