import pytest

from nlos.modeling.config import CompactConfig
from nlos.modeling.macs import compact_cost


def test_standard_cost_matches_the_hand_count():
    # 152 -> 76 -> 38 -> 19 -> 10 taps; 16, 32, 32, 32 filters; kernels 7, 5, 3, 3.
    macs = 76 * 7 * 1 * 16 + 38 * 5 * 16 * 32 + 19 * 3 * 32 * 32 + 10 * 3 * 32 * 32 + 10 * 32
    params = (7 * 16 + 16) + (5 * 16 * 32 + 32) + 2 * (3 * 32 * 32 + 32) + (10 * 32 + 1)
    cost = compact_cost(CompactConfig(), 152)
    assert cost.macs == macs == 195_200
    assert cost.params == params == 9_249


def test_separable_blocks_cost_less():
    standard = compact_cost(CompactConfig(), 152)
    separable = compact_cost(CompactConfig(separable=True), 152)
    assert separable.macs < standard.macs / 2
    assert separable.params < standard.params / 2


def test_config_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        CompactConfig(filters=(8, 16), kernels=(3,))
