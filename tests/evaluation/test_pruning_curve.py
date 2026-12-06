import pytest

from nlos.evaluation.pruning_curve import curve_points


def test_points_are_mean_and_std_over_seeds_ordered_by_macs():
    sweep = [
        {"keep": 0.5, "macs": 51_008, "val_f1": [0.83, 0.85, 0.84]},
        {"keep": 0.25, "macs": 13_856, "val_f1": [0.82, 0.82, 0.82]},
    ]
    (macs_low, mean_low, std_low), (macs_high, mean_high, std_high) = curve_points(sweep)
    assert (macs_low, macs_high) == (13_856, 51_008)
    assert mean_low == pytest.approx(0.82)
    assert std_low == pytest.approx(0.0)
    assert mean_high == pytest.approx(0.84)
    assert std_high == pytest.approx(0.0081650, abs=1e-6)
