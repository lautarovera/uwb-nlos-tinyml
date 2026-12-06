import numpy as np

from nlos.preprocessing.contract import InputContract
from nlos.preprocessing.features import FEATURE_NAMES, channel_features, first_path_ratio_db

CONTRACT = InputContract(pre_taps=2, post_taps=18)


def window(first_path_energy: float, late_energy: float) -> np.ndarray:
    w = np.zeros((1, CONTRACT.length), dtype=np.float32)
    w[0, 2] = np.sqrt(first_path_energy)
    w[0, 12] = np.sqrt(late_energy)
    return w


def test_ratio_is_zero_db_when_all_energy_is_in_the_first_path():
    assert np.isclose(first_path_ratio_db(window(1.0, 0.0), CONTRACT)[0], 0.0, atol=1e-4)


def test_ratio_grows_with_energy_after_the_first_path():
    # total / first = (1 + 9) / 1 = 10 -> 10 dB
    assert np.isclose(first_path_ratio_db(window(1.0, 9.0), CONTRACT)[0], 10.0, atol=1e-3)


def test_channel_features_shape_and_rise_time():
    features = channel_features(window(1.0, 9.0), CONTRACT)
    assert features.shape == (1, len(FEATURE_NAMES))
    assert features[0, FEATURE_NAMES.index("rise_taps")] == 10  # peak 10 taps after first path
