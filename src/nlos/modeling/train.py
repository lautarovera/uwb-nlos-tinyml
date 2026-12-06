"""Training loop shared by every model: binary cross-entropy on logits, early stopping
on the validation loss. The test set is never used here."""

from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np

from nlos.modeling.keras import keras, tf


@dataclass(frozen=True)
class TrainConfig:
    epochs: int = 40
    batch_size: int = 256
    learning_rate: float = 1e-3
    patience: int = 6
    seed: int = 0


DEFAULT_TRAIN = TrainConfig()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def as_model_input(x: np.ndarray) -> np.ndarray:
    """[n, length] windows to the [n, 1, length, 1] model layout."""
    return x[:, None, :, None].astype(np.float32)


def fit(
    model: keras.Model,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    config: TrainConfig = DEFAULT_TRAIN,
    loss: keras.losses.Loss | None = None,
) -> keras.callbacks.History:
    """Train in place; the best weights on validation are restored at the end."""
    set_seed(config.seed)
    model.compile(
        optimizer=keras.optimizers.Adam(config.learning_rate),
        loss=loss or keras.losses.BinaryCrossentropy(from_logits=True),
    )
    stop = keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=config.patience, restore_best_weights=True
    )
    return model.fit(
        as_model_input(x_train),
        y_train.astype(np.float32),
        validation_data=(as_model_input(x_val), y_val.astype(np.float32)),
        epochs=config.epochs,
        batch_size=config.batch_size,
        callbacks=[stop],
        verbose=0,
    )


def predict_logits(model: keras.Model, x: np.ndarray) -> np.ndarray:
    return model.predict(as_model_input(x), batch_size=2048, verbose=0)[:, 0]
