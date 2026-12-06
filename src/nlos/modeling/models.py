"""Model builders. Inputs have shape [batch, 1, length, 1].

The 1D convolutions are written as Conv2D with (1, k) kernels: the TFLite converter
turns a Conv1D into CONV_2D anyway, and this form is supported by quantization-aware
training and needs no reshape operators around each layer.
"""

from __future__ import annotations

from nlos.modeling.config import CompactConfig
from nlos.modeling.keras import keras


def build_compact(config: CompactConfig, length: int) -> keras.Model:
    inputs = keras.Input((1, length, 1), name="cir")
    h = inputs
    for i, (filters, kernel) in enumerate(zip(config.filters, config.kernels, strict=True)):
        if config.separable and i > 0:
            h = keras.layers.DepthwiseConv2D(
                (1, kernel), strides=(1, 2), padding="same", activation="relu"
            )(h)
            h = keras.layers.Conv2D(filters, 1, activation="relu")(h)
        else:
            h = keras.layers.Conv2D(
                filters, (1, kernel), strides=(1, 2), padding="same", activation="relu"
            )(h)
    h = keras.layers.Flatten()(h)
    outputs = keras.layers.Dense(1, name="logit")(h)
    return keras.Model(inputs, outputs, name=config.name)


def build_reference(length: int, lstm_units: int = 128) -> keras.Model:
    """Uncompressed reference: convolutions, a bidirectional LSTM and attention pooling.

    It plays the role of the oversized model to compress, in the spirit of the
    CNN-BiLSTM-attention models published for eWINE. It is not meant to be deployed.
    """
    inputs = keras.Input((1, length, 1), name="cir")
    h = inputs
    for filters, kernel in ((32, 7), (64, 5), (64, 3)):
        h = keras.layers.Conv2D(
            filters, (1, kernel), strides=(1, 2), padding="same", activation="relu"
        )(h)
    h = keras.layers.Reshape((h.shape[2], h.shape[3]))(h)
    h = keras.layers.Bidirectional(keras.layers.LSTM(lstm_units, return_sequences=True))(h)
    scores = keras.layers.Dense(1)(h)
    weights = keras.layers.Softmax(axis=1)(scores)
    context = keras.layers.Dot(axes=1)([weights, h])
    h = keras.layers.Flatten()(context)
    h = keras.layers.Dense(64, activation="relu")(h)
    outputs = keras.layers.Dense(1, name="logit")(h)
    return keras.Model(inputs, outputs, name="reference")
