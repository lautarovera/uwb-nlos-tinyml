"""Task baselines: the fixed 8 dB rule (B1) and logistic regression on channel features."""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from nlos.preprocessing.features import FEATURE_NAMES

B1_THRESHOLD_DB = 8.0
_RATIO_COLUMN = FEATURE_NAMES.index("first_path_ratio_db")


def b1_scores(features: np.ndarray) -> np.ndarray:
    """B1 score: the first-path ratio in dB, minus the fixed threshold (NLoS when > 0)."""
    return features[:, _RATIO_COLUMN] - B1_THRESHOLD_DB


def fit_logistic(features: np.ndarray, labels: np.ndarray) -> Pipeline:
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    return model.fit(features, labels)


def logistic_scores(model: Pipeline, features: np.ndarray) -> np.ndarray:
    """Logistic-regression decision values (NLoS when > 0)."""
    return model.decision_function(features)
