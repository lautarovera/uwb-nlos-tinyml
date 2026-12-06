"""Tests that need TensorFlow (the ``train`` dependency group); skipped otherwise."""

import numpy as np
import pytest

pytest.importorskip("tf_keras")
pytest.importorskip("tensorflow_model_optimization")

from nlos.modeling.config import CompactConfig  # noqa: E402
from nlos.modeling.distill import DistillationLoss  # noqa: E402
from nlos.modeling.keras import tf  # noqa: E402
from nlos.modeling.macs import compact_cost  # noqa: E402
from nlos.modeling.models import build_compact  # noqa: E402
from nlos.modeling.prune import MIN_FILTERS, prune_compact  # noqa: E402
from nlos.modeling.train import as_model_input  # noqa: E402

LENGTH = 152


@pytest.mark.parametrize("separable", [False, True])
def test_builder_matches_the_analytic_parameter_count(separable):
    config = CompactConfig(separable=separable)
    assert build_compact(config, LENGTH).count_params() == compact_cost(config, LENGTH).params


def test_pruning_keeps_the_strongest_filters_and_the_output_shape():
    config = CompactConfig()
    model = build_compact(config, LENGTH)
    pruned, pruned_config = prune_compact(model, config, 0.5, LENGTH)
    assert pruned_config.filters == (8, 16, 16, 16)
    assert pruned.count_params() == compact_cost(pruned_config, LENGTH).params
    x = as_model_input(np.random.default_rng(0).normal(size=(4, LENGTH)))
    assert pruned(x).shape == (4, 1)


def test_pruning_never_goes_below_the_minimum_number_of_filters():
    config = CompactConfig()
    model = build_compact(config, LENGTH)
    _, pruned_config = prune_compact(model, config, 0.1, LENGTH)
    assert pruned_config.filters == (MIN_FILTERS,) * 4


def test_pruning_at_full_width_reproduces_the_model():
    config = CompactConfig(filters=(8, 8), kernels=(3, 3))
    model = build_compact(config, LENGTH)
    same, _ = prune_compact(model, config, 1.0, LENGTH)
    x = as_model_input(np.random.default_rng(1).normal(size=(4, LENGTH)))
    np.testing.assert_allclose(model(x).numpy(), same(x).numpy(), rtol=1e-5, atol=1e-5)


def test_distillation_loss_reduces_to_bce_when_alpha_is_one():
    loss = DistillationLoss(temperature=4.0, alpha=1.0, reduction="none")
    y_true = tf.constant([[1.0, -3.0], [0.0, 2.0]])
    logits = tf.constant([[0.5], [-1.0]])
    expected = tf.nn.sigmoid_cross_entropy_with_logits(labels=y_true[:, :1], logits=logits)
    np.testing.assert_allclose(loss(y_true, logits).numpy(), expected.numpy()[:, 0], rtol=1e-6)


def test_distillation_soft_term_is_minimal_at_the_teacher_logit():
    loss = DistillationLoss(temperature=2.0, alpha=0.0, reduction="none")
    teacher = 1.5
    candidates = np.linspace(-3, 3, 61, dtype=np.float32)
    y_true = tf.constant([[1.0, teacher]] * len(candidates))
    values = loss(y_true, tf.constant(candidates[:, None])).numpy()
    assert np.isclose(candidates[values.argmin()], teacher, atol=0.1)
