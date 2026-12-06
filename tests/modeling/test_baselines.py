import numpy as np

from nlos.modeling.baselines import B1_THRESHOLD_DB, b1_scores, fit_logistic, logistic_scores
from nlos.preprocessing.features import FEATURE_NAMES


def test_b1_is_nlos_above_the_fixed_threshold():
    features = np.zeros((2, len(FEATURE_NAMES)), dtype=np.float32)
    features[:, FEATURE_NAMES.index("first_path_ratio_db")] = [
        B1_THRESHOLD_DB - 1,
        B1_THRESHOLD_DB + 1,
    ]
    assert (b1_scores(features) > 0).tolist() == [False, True]


def test_logistic_regression_separates_separable_features():
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 2, 400)
    features = rng.normal(size=(400, len(FEATURE_NAMES))) + 3 * labels[:, None]
    model = fit_logistic(features, labels)
    assert ((logistic_scores(model, features) > 0) == labels).mean() > 0.95
