"""Feature engineering, sequence creation, and temporal train/val/test split."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import joblib

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import (
    RESULTS_DIR, RAW_CSV, SEQUENCE_LENGTH, FORECAST_HORIZONS,
    ROLLING_WINDOWS, TRAIN_X, TRAIN_Y, VAL_X, VAL_Y, TEST_X, TEST_Y,
    SCALER_PATH, FEATURE_NAMES_PATH,
)


def _add_rolling(df: pd.DataFrame, cols: list[str], windows: list[int]) -> pd.DataFrame:
    for col in cols:
        for w in windows:
            df[f"{col}_roll_mean_{w}"] = (
                df.groupby("city")[col]
                .transform(lambda s: s.rolling(w, min_periods=1).mean())
            )
            df[f"{col}_roll_std_{w}"] = (
                df.groupby("city")[col]
                .transform(lambda s: s.rolling(w, min_periods=1).std().fillna(0))
            )
    return df


def _add_rate_of_change(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    for col in cols:
        for lag in [6, 24]:
            df[f"{col}_roc_{lag}"] = df.groupby("city")[col].transform(
                lambda s: s - s.shift(lag)
            ).fillna(0)
    return df


def _add_cyclical(df: pd.DataFrame) -> pd.DataFrame:
    hour = df["datetime"].dt.hour
    dow = df["datetime"].dt.dayofweek
    month = df["datetime"].dt.month

    df["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    df["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    df["dow_sin"] = np.sin(2 * np.pi * dow / 7)
    df["dow_cos"] = np.cos(2 * np.pi * dow / 7)
    df["month_sin"] = np.sin(2 * np.pi * month / 12)
    df["month_cos"] = np.cos(2 * np.pi * month / 12)

    # wind direction
    wd_rad = np.deg2rad(df["wind_dir"])
    df["wind_dir_sin"] = np.sin(wd_rad)
    df["wind_dir_cos"] = np.cos(wd_rad)
    return df


def _add_interactions(df: pd.DataFrame) -> pd.DataFrame:
    df["temp_x_wind"] = df["temperature"] * df["wind_speed"]
    df["pres_x_wind"] = df["pressure"] * df["wind_speed"]
    df["pres_x_hum"] = df["pressure"] * df["humidity"]
    return df


def _add_lags(df: pd.DataFrame) -> pd.DataFrame:
    for lag in [24, 48, 72]:
        df[f"AQI_lag_{lag}"] = df.groupby("city")["AQI"].shift(lag).bfill()
    return df


def _add_targets(df: pd.DataFrame) -> pd.DataFrame:
    for h in FORECAST_HORIZONS:
        df[f"target_{h}h"] = df.groupby("city")["AQI"].shift(-h)
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Full feature engineering pipeline."""
    df = df.copy()
    df["datetime"] = pd.to_datetime(df["datetime"])
    df = df.sort_values(["city", "datetime"]).reset_index(drop=True)

    pollutant_cols = ["AQI", "pm25", "pm10", "o3", "no2", "so2", "co"]

    df = _add_rolling(df, pollutant_cols, ROLLING_WINDOWS)
    df = _add_rate_of_change(df, pollutant_cols)
    df = _add_cyclical(df)
    df = _add_interactions(df)
    df = _add_lags(df)
    df = _add_targets(df)

    # drop rows without targets (last FORECAST_HORIZONS[-1] per city)
    df = df.dropna(subset=[f"target_{h}h" for h in FORECAST_HORIZONS])
    return df


def build_sequences(df: pd.DataFrame) -> tuple:
    """Create (X, Y) arrays with temporal train/val/test split."""

    # identify feature columns (exclude metadata & targets)
    exclude = {"datetime", "city"} | {f"target_{h}h" for h in FORECAST_HORIZONS}
    feature_cols = [c for c in df.columns if c not in exclude]

    # save feature names
    with open(FEATURE_NAMES_PATH, "w") as f:
        json.dump(feature_cols, f)
    print(f"  Feature count: {len(feature_cols)}")

    # temporal split per city (last 3mo = test, prev 3mo = val, rest = train)
    train_frames, val_frames, test_frames = [], [], []
    for city in df["city"].unique():
        cd = df[df["city"] == city].sort_values("datetime")
        n = len(cd)
        test_start = n - 90 * 24  # last 3 months
        val_start = test_start - 90 * 24
        train_frames.append(cd.iloc[:val_start])
        val_frames.append(cd.iloc[val_start:test_start])
        test_frames.append(cd.iloc[test_start:])

    train_df = pd.concat(train_frames)
    val_df = pd.concat(val_frames)
    test_df = pd.concat(test_frames)

    print(f"  Train: {len(train_df):,}  Val: {len(val_df):,}  Test: {len(test_df):,}")

    # fit scaler on train
    scaler = StandardScaler()
    scaler.fit(train_df[feature_cols].values)
    joblib.dump(scaler, SCALER_PATH)

    def _make_sequences(frame: pd.DataFrame):
        xs, ys = [], []
        for city in frame["city"].unique():
            cd = frame[frame["city"] == city].sort_values("datetime")
            features_scaled = scaler.transform(cd[feature_cols].values)
            targets = cd[[f"target_{h}h" for h in FORECAST_HORIZONS]].values
            for i in range(SEQUENCE_LENGTH, len(cd)):
                xs.append(features_scaled[i - SEQUENCE_LENGTH: i])
                ys.append(targets[i - 1])  # target aligned with end of window
        return np.array(xs, dtype=np.float32), np.array(ys, dtype=np.float32)

    print("  Building train sequences…")
    X_train, Y_train = _make_sequences(train_df)
    print("  Building val sequences…")
    X_val, Y_val = _make_sequences(val_df)
    print("  Building test sequences…")
    X_test, Y_test = _make_sequences(test_df)

    # shuffle training (no oversampling to preserve distribution alignment)
    idx = np.random.permutation(len(X_train))
    X_train, Y_train = X_train[idx], Y_train[idx]

    print(f"  Shapes — X_train: {X_train.shape}  Y_train: {Y_train.shape}")
    print(f"           X_val:   {X_val.shape}    Y_val:   {Y_val.shape}")
    print(f"           X_test:  {X_test.shape}   Y_test:  {Y_test.shape}")

    np.save(TRAIN_X, X_train)
    np.save(TRAIN_Y, Y_train)
    np.save(VAL_X, X_val)
    np.save(VAL_Y, Y_val)
    np.save(TEST_X, X_test)
    np.save(TEST_Y, Y_test)

    return X_train, Y_train, X_val, Y_val, X_test, Y_test


def main() -> None:
    print("Loading raw data…")
    df = pd.read_csv(RAW_CSV)
    print("Engineering features…")
    df = engineer_features(df)
    print("Building sequences…")
    build_sequences(df)
    print("Preprocessing complete.")


if __name__ == "__main__":
    main()
