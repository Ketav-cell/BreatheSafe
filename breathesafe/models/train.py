"""Train BiLSTM model with early stopping, LR reduction, and sample weighting."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import (
    TRAIN_X, TRAIN_Y, VAL_X, VAL_Y,
    SEQUENCE_LENGTH, MODEL_PATH, RESULTS_DIR,
    LSTM_UNITS_1, LSTM_UNITS_2, DENSE_UNITS_1, DENSE_UNITS_2,
    DROPOUT_RECURRENT, DROPOUT_DENSE, LEARNING_RATE, HUBER_DELTA,
    BATCH_SIZE, EPOCHS, PATIENCE_ES, PATIENCE_LR, LR_FACTOR, MIN_LR,
)


def main() -> None:
    # ── lazy-import TF (heavy) ──
    import tensorflow as tf
    from models.bilstm_model import build_model

    print("Loading preprocessed arrays…")
    X_train = np.load(TRAIN_X)
    Y_train = np.load(TRAIN_Y)
    X_val = np.load(VAL_X)
    Y_val = np.load(VAL_Y)

    n_features = X_train.shape[2]
    print(f"  Sequences — train: {X_train.shape}  val: {X_val.shape}")
    print(f"  Features: {n_features}")

    # ── sample weights (emphasise high-AQI events) ──
    target_24h = Y_train[:, 0]
    sample_weights = 1.0 + 2.0 * (target_24h > 100) + 3.0 * (target_24h > 150)

    # ── build model ──
    model = build_model(
        seq_len=SEQUENCE_LENGTH,
        n_features=n_features,
        lstm1=LSTM_UNITS_1,
        lstm2=LSTM_UNITS_2,
        dense1=DENSE_UNITS_1,
        dense2=DENSE_UNITS_2,
        dropout_rec=DROPOUT_RECURRENT,
        dropout_dense=DROPOUT_DENSE,
        n_outputs=3,
        lr=LEARNING_RATE,
        huber_delta=HUBER_DELTA,
    )
    model.summary()

    # ── callbacks ──
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=PATIENCE_ES,
            restore_best_weights=True, verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", patience=PATIENCE_LR,
            factor=LR_FACTOR, min_lr=MIN_LR, verbose=1,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            str(MODEL_PATH), monitor="val_loss",
            save_best_only=True, verbose=1,
        ),
    ]

    # ── train ──
    history = model.fit(
        X_train, Y_train,
        validation_data=(X_val, Y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        sample_weight=sample_weights,
        callbacks=callbacks,
        verbose=1,
    )

    # ── save history ──
    hist_dict = {k: [float(v) for v in vals] for k, vals in history.history.items()}
    with open(RESULTS_DIR / "training_history.json", "w") as f:
        json.dump(hist_dict, f, indent=2)

    # ── loss curves ──
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(hist_dict["loss"], label="Train Loss", color="#1B2A4A")
    ax.plot(hist_dict["val_loss"], label="Val Loss", color="#4A90D9")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Huber Loss")
    ax.set_title("Training & Validation Loss")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "training_loss.png", dpi=300)
    plt.close(fig)

    best_epoch = int(np.argmin(hist_dict["val_loss"])) + 1
    print(f"\nTraining complete. Best epoch: {best_epoch}")
    print(f"  Best val_loss: {min(hist_dict['val_loss']):.4f}")
    print(f"  Model saved → {MODEL_PATH}")


if __name__ == "__main__":
    main()
