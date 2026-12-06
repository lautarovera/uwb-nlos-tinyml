"""Full-integer int8 conversion: post-training (PTQ) or quantization-aware (QAT).

Both produce a ``.tflite`` whose inputs, outputs, weights and activations are int8,
the format LiteRT for Microcontrollers and CMSIS-NN run on the Cortex-M33.
"""

from __future__ import annotations

import numpy as np

from nlos.modeling.keras import keras, tf, tfmot
from nlos.modeling.train import TrainConfig, as_model_input, fit

CALIBRATION_SAMPLES = 1000
# QAT fine-tunes an already trained model: few epochs, small learning rate.
QAT_TRAIN = TrainConfig(epochs=10, learning_rate=1e-4)


def converter_for(model: keras.Model) -> tf.lite.TFLiteConverter:
    """Converter with a fixed batch of one, as on the microcontroller.

    A static batch also lets recurrent layers fuse into LiteRT LSTM operators instead
    of failing on dynamic tensor lists.
    """
    spec = tf.TensorSpec([1, *model.input_shape[1:]], tf.float32)
    function = tf.function(lambda x: model(x, training=False)).get_concrete_function(spec)
    return tf.lite.TFLiteConverter.from_concrete_functions([function], model)


def to_int8_tflite(model: keras.Model, x_calibration: np.ndarray) -> bytes:
    """Convert a Keras model to a full-int8 ``.tflite`` using ``x_calibration`` windows."""
    samples = as_model_input(x_calibration[:CALIBRATION_SAMPLES])

    def representative():
        for sample in samples:
            yield [sample[None]]

    converter = converter_for(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = representative
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    return converter.convert()


def quantization_aware(
    model: keras.Model,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    config: TrainConfig = QAT_TRAIN,
) -> keras.Model:
    """Fine-tune a trained float model with fake quantization; returns the QAT model."""
    qat_model = tfmot.quantization.keras.quantize_model(model)
    fit(qat_model, x_train, y_train, x_val, y_val, config)
    return qat_model
