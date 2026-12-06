"""Static metrics and target checks on real ``.tflite`` files (needs the ``train`` group)."""

import numpy as np
import pytest

pytest.importorskip("tf_keras")
pytest.importorskip("ai_edge_litert")

from nlos.evaluation.static import static_metrics  # noqa: E402
from nlos.evaluation.target import target_report  # noqa: E402
from nlos.modeling.config import CompactConfig  # noqa: E402
from nlos.modeling.keras import tf  # noqa: E402
from nlos.modeling.macs import compact_cost  # noqa: E402
from nlos.modeling.models import build_compact  # noqa: E402
from nlos.modeling.quantize import to_int8_tflite  # noqa: E402

LENGTH = 152
CALIBRATION = np.random.default_rng(0).normal(size=(64, LENGTH)).astype(np.float32)


@pytest.fixture(scope="module", params=[False, True], ids=["standard", "separable"])
def int8_model(request):
    config = CompactConfig(separable=request.param)
    model = build_compact(config, LENGTH)
    # Random non-zero weights: the converter drops or shares all-zero constants.
    rng = np.random.default_rng(1)
    model.set_weights([rng.normal(0, 0.1, w.shape).astype(np.float32) for w in model.get_weights()])
    return config, to_int8_tflite(model, CALIBRATION)


def test_measured_macs_and_parameters_match_the_configuration(int8_model):
    config, model = int8_model
    metrics = static_metrics(model)
    cost = compact_cost(config, LENGTH)
    assert metrics.macs == cost.macs
    assert metrics.params == cost.params


def test_activation_peak_of_the_first_convolution(int8_model):
    config, model = int8_model
    if config.separable:
        pytest.skip("hand count written for the standard model")
    # The second CONV_2D holds its int8 input (76 x 16) and output (38 x 32) at once.
    assert static_metrics(model).peak_bytes == 76 * 16 + 38 * 32


def test_compact_models_run_on_tflm_and_are_fully_int8(int8_model):
    config, model = int8_model
    report = target_report(model)
    assert report.runs_on_tflm and report.fully_int8, report.int8_issues
    assert "CONV_2D" in report.cmsis_nn_ops and "FULLY_CONNECTED" in report.cmsis_nn_ops


def test_a_float_model_is_flagged():
    model = tf.lite.TFLiteConverter.from_keras_model(
        build_compact(CompactConfig(), LENGTH)
    ).convert()
    report = target_report(model)
    assert not report.fully_int8
    assert any("float32" in issue for issue in report.int8_issues)


def test_recurrent_state_does_not_leak_between_windows():
    from nlos.evaluation.quality import tflite_logits
    from nlos.modeling.keras import keras
    from nlos.modeling.quantize import converter_for

    inputs = keras.Input((1, 16, 1))
    x = keras.layers.Reshape((16, 1))(inputs)
    x = keras.layers.LSTM(4)(x)
    model = keras.Model(inputs, keras.layers.Dense(1)(x))
    blob = converter_for(model).convert()
    windows = np.random.default_rng(2).normal(size=(5, 16)).astype(np.float32)
    forward = tflite_logits(blob, windows)
    backward = tflite_logits(blob, windows[::-1])[::-1]
    assert np.allclose(forward, backward, atol=1e-5)
