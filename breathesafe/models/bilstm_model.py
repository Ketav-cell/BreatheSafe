"""BiLSTM + Temporal Attention model for AQI forecasting."""
from __future__ import annotations

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from .attention import TemporalAttention


def build_model(
    seq_len: int,
    n_features: int,
    lstm1: int = 128,
    lstm2: int = 64,
    dense1: int = 64,
    dense2: int = 32,
    dropout_rec: float = 0.3,
    dropout_dense: float = 0.2,
    n_outputs: int = 3,
    lr: float = 0.001,
    huber_delta: float = 10.0,
) -> keras.Model:
    """Standard training model — returns predictions only."""
    inp = layers.Input(shape=(seq_len, n_features), name="input")

    x = layers.BatchNormalization()(inp)

    x = layers.Bidirectional(
        layers.LSTM(lstm1, return_sequences=True), name="bilstm_1"
    )(x)
    x = layers.Dropout(dropout_rec)(x)

    x = layers.Bidirectional(
        layers.LSTM(lstm2, return_sequences=True), name="bilstm_2"
    )(x)
    x = layers.Dropout(dropout_rec)(x)

    x = TemporalAttention(units=64, name="attention")(x)

    x = layers.Dense(dense1, activation="relu")(x)
    x = layers.Dropout(dropout_dense)(x)
    x = layers.Dense(dense2, activation="relu")(x)
    out = layers.Dense(n_outputs, activation="linear", name="predictions")(x)

    model = keras.Model(inputs=inp, outputs=out)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=lr),
        loss=keras.losses.Huber(delta=huber_delta),
        metrics=["mae"],
    )
    return model


def build_attention_model(
    seq_len: int,
    n_features: int,
    lstm1: int = 128,
    lstm2: int = 64,
    dense1: int = 64,
    dense2: int = 32,
    dropout_rec: float = 0.3,
    dropout_dense: float = 0.2,
    n_outputs: int = 3,
) -> keras.Model:
    """Model that outputs BOTH predictions AND attention weights."""
    inp = layers.Input(shape=(seq_len, n_features), name="input")

    x = layers.BatchNormalization()(inp)

    x = layers.Bidirectional(
        layers.LSTM(lstm1, return_sequences=True), name="bilstm_1"
    )(x)
    x = layers.Dropout(dropout_rec)(x)

    x = layers.Bidirectional(
        layers.LSTM(lstm2, return_sequences=True), name="bilstm_2"
    )(x)
    x = layers.Dropout(dropout_rec)(x)

    attn_layer = TemporalAttention(units=64, name="attention")
    context, attn_weights = attn_layer(x, return_attention=True)

    h = layers.Dense(dense1, activation="relu")(context)
    h = layers.Dropout(dropout_dense)(h)
    h = layers.Dense(dense2, activation="relu")(h)
    preds = layers.Dense(n_outputs, activation="linear", name="predictions")(h)

    model = keras.Model(inputs=inp, outputs=[preds, attn_weights])
    return model
