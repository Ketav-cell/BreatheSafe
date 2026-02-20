"""BreatheSafe configuration — all paths, hyperparameters, and constants."""
from __future__ import annotations

import os
from pathlib import Path

# ── Paths ────────────────────────────────────────────────────────────────
ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
RESULTS_DIR = ROOT_DIR / "results"
MODELS_DIR = ROOT_DIR / "results" / "saved_models"

RAW_CSV = RESULTS_DIR / "raw_data.csv"
TRAIN_X = RESULTS_DIR / "X_train.npy"
TRAIN_Y = RESULTS_DIR / "Y_train.npy"
VAL_X = RESULTS_DIR / "X_val.npy"
VAL_Y = RESULTS_DIR / "Y_val.npy"
TEST_X = RESULTS_DIR / "X_test.npy"
TEST_Y = RESULTS_DIR / "Y_test.npy"
SCALER_PATH = RESULTS_DIR / "scaler.pkl"
FEATURE_NAMES_PATH = RESULTS_DIR / "feature_names.json"
MODEL_PATH = MODELS_DIR / "bilstm_best.keras"

# ── Data generation ──────────────────────────────────────────────────────
YEARS = 3
HOURS_PER_YEAR = 8760
TOTAL_HOURS = YEARS * HOURS_PER_YEAR  # 26280 per city

CITIES = {
    "Raleigh": {
        "temp_mean": 16, "temp_amp": 18, "phase": 1.4,
        "pm25_base": 8, "no2_base": 12, "so2_base": 3, "co_base": 0.4, "o3_base": 15,
        "traffic_amp": 6, "lat": 35.78,
    },
    "Los_Angeles": {
        "temp_mean": 19, "temp_amp": 8, "phase": 1.4,
        "pm25_base": 8, "no2_base": 14, "so2_base": 3, "co_base": 0.5, "o3_base": 15,
        "traffic_amp": 6, "lat": 34.05,
    },
    "Houston": {
        "temp_mean": 21, "temp_amp": 14, "phase": 1.4,
        "pm25_base": 8, "no2_base": 13, "so2_base": 4, "co_base": 0.4, "o3_base": 14,
        "traffic_amp": 5, "lat": 29.76,
    },
}

# ── Preprocessing ────────────────────────────────────────────────────────
SEQUENCE_LENGTH = 72  # hours of history
FORECAST_HORIZONS = [24, 48, 72]  # hours ahead
ROLLING_WINDOWS = [3, 6, 12, 24]

# ── Model hyper-parameters ───────────────────────────────────────────────
LSTM_UNITS_1 = 128
LSTM_UNITS_2 = 64
DROPOUT_RECURRENT = 0.3
DROPOUT_DENSE = 0.2
DENSE_UNITS_1 = 64
DENSE_UNITS_2 = 32
LEARNING_RATE = 0.001
HUBER_DELTA = 10.0
BATCH_SIZE = 128
EPOCHS = 60
PATIENCE_ES = 8
PATIENCE_LR = 4
LR_FACTOR = 0.5
MIN_LR = 1e-6

# ── Evaluation ───────────────────────────────────────────────────────────
ABLATION_GROUPS = {
    "weather": ["temperature", "pressure", "humidity", "wind_speed", "wind_dir"],
    "rolling_stats": [],  # populated at runtime – columns containing '_roll_'
    "temporal": [],       # columns containing '_sin' or '_cos' for hour/dow/month
    "interaction": [],    # columns containing '_x_'
    "rate_of_change": [], # columns containing '_roc_'
    "lag": [],            # columns containing '_lag_'
}

# ── AQI breakpoints (EPA standard) ──────────────────────────────────────
AQI_BREAKPOINTS = {
    "pm25_24h": [
        (0.0, 12.0, 0, 50),
        (12.1, 35.4, 51, 100),
        (35.5, 55.4, 101, 150),
        (55.5, 150.4, 151, 200),
        (150.5, 250.4, 201, 300),
        (250.5, 350.4, 301, 400),
        (350.5, 500.4, 401, 500),
    ],
    "pm10_24h": [
        (0, 54, 0, 50),
        (55, 154, 51, 100),
        (155, 254, 101, 150),
        (255, 354, 151, 200),
        (355, 424, 201, 300),
        (425, 504, 301, 400),
        (505, 604, 401, 500),
    ],
    "o3_8h": [
        (0.000, 0.054, 0, 50),
        (0.055, 0.070, 51, 100),
        (0.071, 0.085, 101, 150),
        (0.086, 0.105, 151, 200),
        (0.106, 0.200, 201, 300),
    ],
    "no2_1h": [
        (0, 53, 0, 50),
        (54, 100, 51, 100),
        (101, 360, 101, 150),
        (361, 649, 151, 200),
        (650, 1249, 201, 300),
        (1250, 1649, 301, 400),
        (1650, 2049, 401, 500),
    ],
    "so2_1h": [
        (0, 35, 0, 50),
        (36, 75, 51, 100),
        (76, 185, 101, 150),
        (186, 304, 151, 200),
        (305, 604, 201, 300),
        (605, 804, 301, 400),
        (805, 1004, 401, 500),
    ],
    "co_8h": [
        (0.0, 4.4, 0, 50),
        (4.5, 9.4, 51, 100),
        (9.5, 12.4, 101, 150),
        (12.5, 15.4, 151, 200),
        (15.5, 30.4, 201, 300),
        (30.5, 40.4, 301, 400),
        (40.5, 50.4, 401, 500),
    ],
}

# Ensure results dirs exist
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)
