"""Knowledge distillation for a binary classifier with logit outputs.

The student learns from the hard labels and from the teacher's softened probability:

    loss = alpha * BCE(y, s) + (1 - alpha) * T^2 * BCE(sigmoid(t / T), s / T)

The teacher logit travels with the label in a two-column target, so the standard
``fit`` loop and early stopping can be reused unchanged.
"""

from __future__ import annotations

import numpy as np

from nlos.modeling.keras import keras, tf
from nlos.modeling.train import DEFAULT_TRAIN, TrainConfig, fit


class DistillationLoss(keras.losses.Loss):
    def __init__(self, temperature: float = 4.0, alpha: float = 0.5, **kwargs) -> None:
        super().__init__(**kwargs)
        self.temperature = temperature
        self.alpha = alpha

    def call(self, y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
        label, teacher = y_true[:, :1], y_true[:, 1:]
        bce = tf.nn.sigmoid_cross_entropy_with_logits
        hard = bce(labels=label, logits=y_pred)
        soft_target = tf.sigmoid(teacher / self.temperature)
        soft = bce(labels=soft_target, logits=y_pred / self.temperature)
        loss = self.alpha * hard + (1 - self.alpha) * self.temperature**2 * soft
        return tf.squeeze(loss, axis=-1)

    def get_config(self) -> dict:
        return {**super().get_config(), "temperature": self.temperature, "alpha": self.alpha}


def fit_distilled(
    student: keras.Model,
    x_train: np.ndarray,
    y_train: np.ndarray,
    teacher_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    teacher_val: np.ndarray,
    config: TrainConfig = DEFAULT_TRAIN,
    temperature: float = 4.0,
    alpha: float = 0.5,
) -> keras.callbacks.History:
    """Train the student in place against labels and teacher logits."""
    target_train = np.stack([y_train, teacher_train], axis=1).astype(np.float32)
    target_val = np.stack([y_val, teacher_val], axis=1).astype(np.float32)
    return fit(
        student,
        x_train,
        target_train,
        x_val,
        target_val,
        config,
        loss=DistillationLoss(temperature, alpha),
    )
