import numpy as np
import pytest

from nlos.evaluation.evaluate import compression_score, level_limits, levels_met, load_levels
from nlos.evaluation.quality import score_metrics

LEVELS = level_limits(load_levels())


def result(size, peak, macs, f1, tflm=True, int8=True):
    return {
        "static": {"size_bytes": size, "peak_bytes": peak, "macs": macs},
        "target": {"runs_on_tflm": tflm, "fully_int8": int8},
        "quality": {"f1": f1},
    }


def test_macs_limits_follow_from_the_latency_budgets():
    # 10, 5 and 2.5 ms at 260 MHz and 12 cycles per MAC.
    assert [level["macs_max"] for level in LEVELS] == [216_666, 108_333, 54_166]


def test_levels_require_every_column_of_the_row():
    assert levels_met(result(15_000, 2_000, 50_000, 0.81), LEVELS) == ["Bronze", "Silver", "Gold"]
    assert levels_met(result(15_000, 2_000, 100_000, 0.81), LEVELS) == ["Bronze", "Silver"]
    assert levels_met(result(15_000, 2_000, 50_000, 0.79), LEVELS) == ["Gold"]


def test_levels_require_a_deployable_int8_graph():
    assert levels_met(result(15_000, 2_000, 50_000, 0.85, tflm=False), LEVELS) == []
    assert levels_met(result(15_000, 2_000, 50_000, 0.85, int8=False), LEVELS) == []


def test_reference_scores_one():
    static = {"size_bytes": 1000, "macs": 5000}
    assert compression_score(static, static) == pytest.approx(1.0)
    assert compression_score(static, {"size_bytes": None, "macs": None}) is None


def test_score_metrics_use_zero_as_the_decision_threshold():
    quality = score_metrics(np.array([0, 0, 1, 1]), np.array([-2.0, 1.0, 3.0, 4.0]))
    assert quality.confusion == ((1, 1), (0, 2))
    assert quality.f1 == pytest.approx(0.8)
