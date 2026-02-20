"""Custom Temporal Attention layer for BiLSTM."""
from __future__ import annotations

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


class TemporalAttention(layers.Layer):
    """Bahdanau-style additive attention over time steps.

    Input : (batch, timesteps, features)
    Output: (batch, features)           — context vector
            (batch, timesteps)          — attention weights  (returned separately)
    """

    def __init__(self, units: int = 64, **kwargs):
        super().__init__(**kwargs)
        self.units = units

    def build(self, input_shape):
        feat_dim = int(input_shape[-1])
        self.W = self.add_weight(
            name="attn_W", shape=(feat_dim, self.units),
            initializer="glorot_uniform", trainable=True,
        )
        self.b = self.add_weight(
            name="attn_b", shape=(self.units,),
            initializer="zeros", trainable=True,
        )
        self.v = self.add_weight(
            name="attn_v", shape=(self.units, 1),
            initializer="glorot_uniform", trainable=True,
        )
        super().build(input_shape)

    def call(self, inputs, return_attention: bool = False):
        # inputs: (batch, T, F)
        score = tf.nn.tanh(tf.tensordot(inputs, self.W, axes=[[2], [0]]) + self.b)
        # score: (batch, T, units)
        score = tf.tensordot(score, self.v, axes=[[2], [0]])
        # score: (batch, T, 1)
        score = tf.squeeze(score, axis=-1)  # (batch, T)
        weights = tf.nn.softmax(score, axis=-1)  # (batch, T)

        # context = weighted sum
        context = tf.reduce_sum(inputs * tf.expand_dims(weights, -1), axis=1)  # (batch, F)

        if return_attention:
            return context, weights
        return context

    def get_config(self):
        cfg = super().get_config()
        cfg["units"] = self.units
        return cfg
