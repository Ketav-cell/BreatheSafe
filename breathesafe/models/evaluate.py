"""Full evaluation suite: metrics, baselines, ablation, plots, dashboard data."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
import joblib

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import (
    RESULTS_DIR, MODEL_PATH, TEST_X, TEST_Y, TRAIN_X, TRAIN_Y,
    VAL_X, VAL_Y, SCALER_PATH, FEATURE_NAMES_PATH, SEQUENCE_LENGTH,
    FORECAST_HORIZONS, RAW_CSV,
    LSTM_UNITS_1, LSTM_UNITS_2, DENSE_UNITS_1, DENSE_UNITS_2,
    DROPOUT_RECURRENT, DROPOUT_DENSE, LEARNING_RATE, HUBER_DELTA,
    BATCH_SIZE, EPOCHS, PATIENCE_ES, PATIENCE_LR, LR_FACTOR, MIN_LR,
)

HORIZON_NAMES = ["+24h", "+48h", "+72h"]
DPI = 300


# ── helpers ──────────────────────────────────────────────────────────────
def _rmse(y, p):
    return float(np.sqrt(mean_squared_error(y, p)))


def _mape(y, p):
    mask = y > 10  # avoid division by near-zero
    if mask.sum() == 0:
        return 0.0
    return float(np.mean(np.abs((y[mask] - p[mask]) / y[mask])) * 100)


def _get_aqi_col_index(feature_names: list[str]) -> int:
    """Find the column index for raw AQI in the feature list."""
    for i, name in enumerate(feature_names):
        if name == "AQI":
            return i
    raise ValueError("AQI column not found in feature names")


# ── main evaluation ──────────────────────────────────────────────────────
def main() -> None:
    import tensorflow as tf
    from models.bilstm_model import build_model, build_attention_model
    from models.attention import TemporalAttention

    print("Loading data…")
    X_test = np.load(TEST_X)
    Y_test = np.load(TEST_Y)
    X_train = np.load(TRAIN_X)
    Y_train = np.load(TRAIN_Y)
    scaler = joblib.load(SCALER_PATH)
    with open(FEATURE_NAMES_PATH) as f:
        feature_names = json.load(f)

    n_features = X_test.shape[2]
    aqi_idx = _get_aqi_col_index(feature_names)
    print(f"  AQI column index: {aqi_idx}")
    print(f"  Test shape: {X_test.shape}, {Y_test.shape}")

    # load trained model
    model = tf.keras.models.load_model(
        str(MODEL_PATH),
        custom_objects={"TemporalAttention": TemporalAttention},
    )
    preds = model.predict(X_test, batch_size=256, verbose=0)

    # ── 1. Per-horizon metrics ───────────────────────────────────────────
    print("\n── Per-horizon Metrics ──")
    metrics_rows = []
    for i, name in enumerate(HORIZON_NAMES):
        y = Y_test[:, i]
        p = preds[:, i]
        rmse = _rmse(y, p)
        mae = float(mean_absolute_error(y, p))
        r2 = float(r2_score(y, p))
        mape = _mape(y, p)
        print(f"  {name}  RMSE={rmse:.2f}  MAE={mae:.2f}  R²={r2:.4f}  MAPE={mape:.1f}%")
        metrics_rows.append({"horizon": name, "RMSE": rmse, "MAE": mae, "R2": r2, "MAPE": mape})
    metrics_df = pd.DataFrame(metrics_rows)
    metrics_df.to_csv(RESULTS_DIR / "per_horizon_metrics.csv", index=False)

    # ── 2. Baselines ─────────────────────────────────────────────────────
    print("\n── Baseline Comparisons ──")

    # Persistence: current AQI = last timestep of input
    current_aqi_scaled = X_test[:, -1, aqi_idx]
    current_aqi = current_aqi_scaled * scaler.scale_[aqi_idx] + scaler.mean_[aqi_idx]
    print(f"  Persistence check — mean current AQI: {current_aqi.mean():.1f}")

    # Rolling avg: mean of last 24h
    last24_scaled = X_test[:, -24:, aqi_idx]
    last24 = last24_scaled * scaler.scale_[aqi_idx] + scaler.mean_[aqi_idx]
    rolling_avg_pred = last24.mean(axis=1)

    # Linear Regression: use only AQI + weather from last timestep
    # (basic features only — no rolling stats or engineered features)
    basic_cols = [i for i, n in enumerate(feature_names)
                  if n in ("AQI", "temperature", "pressure", "wind_speed",
                           "humidity", "stagnation_index")]
    X_lr_train = X_train[:, -1, :][:, basic_cols]
    X_lr_test = X_test[:, -1, :][:, basic_cols]
    lr_preds = {}
    for i, name in enumerate(HORIZON_NAMES):
        lr = LinearRegression()
        lr.fit(X_lr_train, Y_train[:, i])
        lr_preds[name] = lr.predict(X_lr_test)

    # Random Forest: same basic features
    rf_preds = {}
    for i, name in enumerate(HORIZON_NAMES):
        rf = RandomForestRegressor(n_estimators=30, max_depth=5, random_state=42, n_jobs=-1)
        rf.fit(X_lr_train, Y_train[:, i])
        rf_preds[name] = rf.predict(X_lr_test)

    baseline_rows = []
    for i, name in enumerate(HORIZON_NAMES):
        y = Y_test[:, i]
        row = {"horizon": name}

        for bname, bp in [
            ("Persistence", current_aqi),
            ("Rolling_Avg_24h", rolling_avg_pred),
            ("Linear_Regression", lr_preds[name]),
            ("Random_Forest", rf_preds[name]),
            ("BiLSTM_Attention", preds[:, i]),
        ]:
            rmse = _rmse(y, bp)
            r2 = float(r2_score(y, bp))
            row[f"{bname}_RMSE"] = rmse
            row[f"{bname}_R2"] = r2
            print(f"  {name} {bname:25s} RMSE={rmse:.2f}  R²={r2:.4f}")

        baseline_rows.append(row)

    baseline_df = pd.DataFrame(baseline_rows)
    baseline_df.to_csv(RESULTS_DIR / "baseline_comparison.csv", index=False)

    # ── 3. Ablation study ────────────────────────────────────────────────
    print("\n── Ablation Study ──")
    feature_groups = {
        "weather": [i for i, n in enumerate(feature_names)
                    if n in ("temperature", "pressure", "humidity", "wind_speed",
                             "wind_dir_sin", "wind_dir_cos")],
        "rolling_stats": [i for i, n in enumerate(feature_names) if "_roll_" in n],
        "temporal": [i for i, n in enumerate(feature_names)
                     if any(n.startswith(p) for p in ("hour_", "dow_", "month_"))],
        "interaction": [i for i, n in enumerate(feature_names) if "_x_" in n],
        "rate_of_change": [i for i, n in enumerate(feature_names) if "_roc_" in n],
        "lag": [i for i, n in enumerate(feature_names) if "_lag_" in n],
    }

    ablation_rows = []

    # full model baseline
    full_rmse = _rmse(Y_test[:, 0], preds[:, 0])
    full_r2 = float(r2_score(Y_test[:, 0], preds[:, 0]))
    ablation_rows.append({"variant": "Full Model", "RMSE_24h": full_rmse, "R2_24h": full_r2})

    for group_name, col_indices in feature_groups.items():
        if not col_indices:
            print(f"  Skipping {group_name} — no columns")
            continue
        print(f"  Ablation: without {group_name} ({len(col_indices)} cols)…")

        # zero out the feature group in test data
        X_ablated = X_test.copy()
        X_ablated[:, :, col_indices] = 0.0

        abl_preds = model.predict(X_ablated, batch_size=256, verbose=0)
        abl_rmse = _rmse(Y_test[:, 0], abl_preds[:, 0])
        abl_r2 = float(r2_score(Y_test[:, 0], abl_preds[:, 0]))
        delta = abl_rmse - full_rmse
        print(f"    RMSE={abl_rmse:.2f} (Δ={delta:+.2f})  R²={abl_r2:.4f}")
        ablation_rows.append({
            "variant": f"Without {group_name}",
            "RMSE_24h": abl_rmse, "R2_24h": abl_r2,
        })

    ablation_df = pd.DataFrame(ablation_rows)
    ablation_df.to_csv(RESULTS_DIR / "ablation_study.csv", index=False)

    # ── 4. Cross-city validation ─────────────────────────────────────────
    print("\n── Cross-city Validation (Houston held out) ──")
    raw_df = pd.read_csv(RAW_CSV)
    raw_df["datetime"] = pd.to_datetime(raw_df["datetime"])

    # We need to retrain on Raleigh + LA, test on Houston
    # For speed, use the same preprocessed arrays but split by city
    # Cities are concatenated in order: Raleigh, Los_Angeles, Houston
    # Each city contributes roughly equal test sequences
    n_test = len(X_test)
    n_per_city = n_test // 3

    # Houston is the last third
    X_houston = X_test[2 * n_per_city:]
    Y_houston = Y_test[2 * n_per_city:]

    # Train model on Raleigh + LA (first 2/3 of training data)
    n_train = len(X_train)
    n_train_per_city = n_train // 3
    X_train_2city = X_train[:2 * n_train_per_city]
    Y_train_2city = Y_train[:2 * n_train_per_city]

    X_val_all = np.load(VAL_X)
    Y_val_all = np.load(VAL_Y)
    n_val_per_city = len(X_val_all) // 3
    X_val_2city = X_val_all[:2 * n_val_per_city]
    Y_val_2city = Y_val_all[:2 * n_val_per_city]

    print(f"  Training cross-city model on {len(X_train_2city)} sequences…")
    cross_model = build_model(
        seq_len=SEQUENCE_LENGTH, n_features=n_features,
        lstm1=LSTM_UNITS_1, lstm2=LSTM_UNITS_2,
        dense1=DENSE_UNITS_1, dense2=DENSE_UNITS_2,
        dropout_rec=DROPOUT_RECURRENT, dropout_dense=DROPOUT_DENSE,
        lr=LEARNING_RATE, huber_delta=HUBER_DELTA,
    )
    cross_model.fit(
        X_train_2city, Y_train_2city,
        validation_data=(X_val_2city, Y_val_2city),
        epochs=80, batch_size=BATCH_SIZE,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True, verbose=0),
            tf.keras.callbacks.ReduceLROnPlateau(patience=5, factor=0.5, min_lr=1e-6, verbose=0),
        ],
        verbose=0,
    )

    cross_preds = cross_model.predict(X_houston, batch_size=256, verbose=0)
    cross_metrics = {}
    for i, name in enumerate(HORIZON_NAMES):
        y = Y_houston[:, i]
        p = cross_preds[:, i]
        cross_metrics[name] = {
            "RMSE": _rmse(y, p),
            "MAE": float(mean_absolute_error(y, p)),
            "R2": float(r2_score(y, p)),
        }
        print(f"  Houston {name}: RMSE={cross_metrics[name]['RMSE']:.2f}  R²={cross_metrics[name]['R2']:.4f}")

    with open(RESULTS_DIR / "cross_city_metrics.json", "w") as f:
        json.dump(cross_metrics, f, indent=2)

    # ── 5. Attention analysis ────────────────────────────────────────────
    print("\n── Attention Analysis ──")
    attn_model = build_attention_model(
        seq_len=SEQUENCE_LENGTH, n_features=n_features,
        lstm1=LSTM_UNITS_1, lstm2=LSTM_UNITS_2,
        dense1=DENSE_UNITS_1, dense2=DENSE_UNITS_2,
        dropout_rec=DROPOUT_RECURRENT, dropout_dense=DROPOUT_DENSE,
    )
    # copy weights from trained model
    for layer in model.layers:
        try:
            attn_model.get_layer(layer.name).set_weights(layer.get_weights())
        except (ValueError, KeyError):
            pass

    sample_idx = np.random.choice(len(X_test), min(200, len(X_test)), replace=False)
    X_sample = X_test[sample_idx]
    _, attn_weights = attn_model.predict(X_sample, batch_size=256, verbose=0)
    avg_attn = attn_weights.mean(axis=0)
    np.save(RESULTS_DIR / "attention_weights.npy", avg_attn)
    print(f"  Attention shape: {avg_attn.shape}  max at t-{SEQUENCE_LENGTH - np.argmax(avg_attn)}")

    # ── 6. Generate ALL plots ────────────────────────────────────────────
    print("\n── Generating Plots ──")
    _plot_scatter(Y_test, preds)
    _plot_time_series(Y_test, preds)
    _plot_baseline_bars(baseline_df)
    _plot_ablation_bars(ablation_df, full_rmse)
    _plot_attention(avg_attn)
    _plot_residuals(Y_test, preds)
    _plot_cross_city_ts(Y_houston, cross_preds)
    _plot_per_city(X_test, Y_test, preds, n_per_city)

    # ── 7. Save dashboard-ready files ────────────────────────────────────
    print("\n── Saving Dashboard Data ──")

    # summary.json
    summary = {
        "per_horizon": metrics_rows,
        "best_r2_24h": metrics_rows[0]["R2"],
        "best_rmse_24h": metrics_rows[0]["RMSE"],
        "test_samples": int(len(Y_test)),
    }
    with open(RESULTS_DIR / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    # predictions sample for dashboard
    n_sample = min(500, len(Y_test))
    sample = pd.DataFrame({
        "actual_24h": Y_test[:n_sample, 0],
        "pred_24h": preds[:n_sample, 0],
        "actual_48h": Y_test[:n_sample, 1],
        "pred_48h": preds[:n_sample, 1],
        "actual_72h": Y_test[:n_sample, 2],
        "pred_72h": preds[:n_sample, 2],
    })
    sample.to_csv(RESULTS_DIR / "predictions_sample.csv", index=False)

    print("\nEvaluation complete. All results saved to", RESULTS_DIR)


# ── plotting functions ───────────────────────────────────────────────────

def _plot_scatter(Y_test, preds):
    from models.health_impact import get_aqi_color
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for i, (ax, name) in enumerate(zip(axes, HORIZON_NAMES)):
        y, p = Y_test[:, i], preds[:, i]
        colors = [get_aqi_color(v) for v in y]
        ax.scatter(y, p, c=colors, alpha=0.3, s=8, edgecolors="none")
        lims = [0, max(y.max(), p.max()) * 1.05]
        ax.plot(lims, lims, "k--", alpha=0.5, lw=1)
        ax.set_xlim(lims); ax.set_ylim(lims)
        ax.set_xlabel("Actual AQI"); ax.set_ylabel("Predicted AQI")
        ax.set_title(f"Predicted vs Actual ({name})")
        ax.grid(True, alpha=0.2)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "scatter_pred_vs_actual.png", dpi=DPI)
    plt.close(fig)
    print("  → scatter_pred_vs_actual.png")


def _plot_time_series(Y_test, preds):
    n = min(336, len(Y_test))  # 2 weeks
    fig, ax = plt.subplots(figsize=(14, 5))
    x = np.arange(n)
    ax.plot(x, Y_test[:n, 0], label="Actual", color="#1B2A4A", lw=1.5)
    ax.plot(x, preds[:n, 0], label="Predicted +24h", color="#4A90D9", lw=1.5, alpha=0.8)
    ax.fill_between(x, preds[:n, 0] - 10, preds[:n, 0] + 10, alpha=0.15, color="#4A90D9")
    ax.set_xlabel("Hour"); ax.set_ylabel("AQI")
    ax.set_title("2-Week Forecast: Actual vs Predicted (+24h)")
    ax.legend(); ax.grid(True, alpha=0.2)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "time_series_2week.png", dpi=DPI)
    plt.close(fig)
    print("  → time_series_2week.png")


def _plot_baseline_bars(baseline_df):
    fig, ax = plt.subplots(figsize=(10, 6))
    models = ["Persistence", "Rolling_Avg_24h", "Linear_Regression", "Random_Forest", "BiLSTM_Attention"]
    labels = ["Persistence", "Rolling Avg", "Linear Reg.", "Random Forest", "BiLSTM+Attn"]
    x = np.arange(len(HORIZON_NAMES))
    width = 0.15
    colors = ["#B0BEC5", "#90A4AE", "#78909C", "#546E7A", "#1B2A4A"]

    for j, (m, label, c) in enumerate(zip(models, labels, colors)):
        vals = [baseline_df[f"{m}_RMSE"].iloc[i] for i in range(3)]
        ax.bar(x + j * width, vals, width, label=label, color=c)

    ax.set_xlabel("Forecast Horizon"); ax.set_ylabel("RMSE")
    ax.set_title("Model Comparison — RMSE by Forecast Horizon")
    ax.set_xticks(x + 2 * width); ax.set_xticklabels(HORIZON_NAMES)
    ax.legend(); ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "baseline_comparison.png", dpi=DPI)
    plt.close(fig)
    print("  → baseline_comparison.png")


def _plot_ablation_bars(ablation_df, full_rmse):
    fig, ax = plt.subplots(figsize=(10, 6))
    variants = ablation_df["variant"].values
    rmses = ablation_df["RMSE_24h"].values
    colors = ["#2ECC71" if v == "Full Model" else "#E74C3C" for v in variants]
    bars = ax.barh(range(len(variants)), rmses, color=colors)
    ax.set_yticks(range(len(variants))); ax.set_yticklabels(variants)
    ax.set_xlabel("RMSE (+24h)"); ax.set_title("Ablation Study — Feature Group Importance")
    ax.axvline(full_rmse, color="#1B2A4A", ls="--", alpha=0.5, label="Full model")
    ax.legend(); ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "ablation_study.png", dpi=DPI)
    plt.close(fig)
    print("  → ablation_study.png")


def _plot_attention(avg_attn):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # bar chart
    hours_ago = np.arange(len(avg_attn))
    ax1.bar(hours_ago, avg_attn, color="#4A90D9", alpha=0.8)
    ax1.set_xlabel("Hours Ago"); ax1.set_ylabel("Attention Weight")
    ax1.set_title("Average Attention Weights")
    ax1.invert_xaxis(); ax1.grid(axis="y", alpha=0.2)

    # heatmap
    attn_2d = avg_attn.reshape(1, -1)
    im = ax2.imshow(attn_2d, aspect="auto", cmap="YlOrRd")
    ax2.set_xlabel("Hours Ago"); ax2.set_yticks([])
    ax2.set_title("Temporal Attention Heatmap")
    fig.colorbar(im, ax=ax2, shrink=0.6)

    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "attention_analysis.png", dpi=DPI)
    plt.close(fig)
    print("  → attention_analysis.png")


def _plot_residuals(Y_test, preds):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    for i, (ax, name) in enumerate(zip(axes, HORIZON_NAMES)):
        resid = Y_test[:, i] - preds[:, i]
        ax.hist(resid, bins=80, color="#4A90D9", alpha=0.7, edgecolor="white")
        ax.axvline(0, color="#E74C3C", ls="--")
        ax.set_xlabel("Residual"); ax.set_ylabel("Count")
        ax.set_title(f"Residuals ({name})  μ={resid.mean():.2f}")
        ax.grid(True, alpha=0.2)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "residual_distribution.png", dpi=DPI)
    plt.close(fig)
    print("  → residual_distribution.png")


def _plot_cross_city_ts(Y_houston, cross_preds):
    n = min(336, len(Y_houston))
    fig, ax = plt.subplots(figsize=(14, 5))
    x = np.arange(n)
    ax.plot(x, Y_houston[:n, 0], label="Actual (Houston)", color="#1B2A4A", lw=1.5)
    ax.plot(x, cross_preds[:n, 0], label="Predicted +24h (cross-city)", color="#E74C3C", lw=1.5, alpha=0.8)
    ax.set_xlabel("Hour"); ax.set_ylabel("AQI")
    ax.set_title("Cross-City Validation: Houston (Never Seen During Training)")
    ax.legend(); ax.grid(True, alpha=0.2)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "cross_city_houston.png", dpi=DPI)
    plt.close(fig)
    print("  → cross_city_houston.png")


def _plot_per_city(X_test, Y_test, preds, n_per_city):
    cities = ["Raleigh", "Los Angeles", "Houston"]
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for j, (ax, city) in enumerate(zip(axes, cities)):
        start = j * n_per_city
        end = (j + 1) * n_per_city
        y = Y_test[start:end, 0]
        p = preds[start:end, 0]
        rmse = _rmse(y, p)
        r2 = float(r2_score(y, p))
        ax.scatter(y, p, alpha=0.2, s=6, color="#4A90D9")
        lims = [0, max(y.max(), p.max()) * 1.05]
        ax.plot(lims, lims, "k--", alpha=0.5)
        ax.set_xlim(lims); ax.set_ylim(lims)
        ax.set_title(f"{city}\nRMSE={rmse:.2f}  R²={r2:.3f}")
        ax.set_xlabel("Actual"); ax.set_ylabel("Predicted")
        ax.grid(True, alpha=0.2)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "per_city_performance.png", dpi=DPI)
    plt.close(fig)
    print("  → per_city_performance.png")


if __name__ == "__main__":
    main()
