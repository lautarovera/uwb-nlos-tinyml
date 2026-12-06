"""Single import point for TensorFlow and Keras 2.

Quantization-aware training uses the TensorFlow Model Optimization Toolkit, which only
supports Keras 2 (the ``tf_keras`` package). ``TF_USE_LEGACY_KERAS`` must be set before
TensorFlow is imported, so every modeling module imports ``tf`` and ``keras`` from here.
"""

import os

os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import tensorflow as tf  # noqa: E402
import tensorflow_model_optimization as tfmot  # noqa: E402
import tf_keras as keras  # noqa: E402

__all__ = ["keras", "tf", "tfmot"]
