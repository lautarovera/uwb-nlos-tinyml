"""Chip-agnostic channel features computed from contract windows.

``first_path_ratio_db`` is the quantity behind the deterministic B1 rule: the energy of
the whole window over the energy of the three taps starting at the first path. Large
values mean most energy arrives after the first path, as behind an obstacle.
"""

from __future__ import annotations

import numpy as np

from nlos.preprocessing.contract import DEFAULT_CONTRACT, InputContract

FEATURE_NAMES = (
    "first_path_ratio_db",
    "kurtosis",
    "rise_taps",
    "mean_excess_delay",
    "rms_delay_spread",
    "peak_to_first_path_db",
)

_EPS = 1e-12


def first_path_ratio_db(
    windows: np.ndarray, contract: InputContract = DEFAULT_CONTRACT
) -> np.ndarray:
    first = contract.pre_taps
    total = np.sum(windows**2, axis=1)
    first_path = np.sum(windows[:, first : first + 3] ** 2, axis=1)
    return (10 * np.log10((total + _EPS) / (first_path + _EPS))).astype(np.float32)


def channel_features(windows: np.ndarray, contract: InputContract = DEFAULT_CONTRACT) -> np.ndarray:
    """The six features of ``FEATURE_NAMES``, shape [n, 6]."""
    first = contract.pre_taps
    after = windows[:, first:]
    power = after**2
    taps = np.arange(after.shape[1], dtype=np.float64)
    weight = power.sum(axis=1) + _EPS
    mean_delay = (power * taps).sum(axis=1) / weight
    rms = np.sqrt((power * (taps - mean_delay[:, None]) ** 2).sum(axis=1) / weight)

    centered = windows - windows.mean(axis=1, keepdims=True)
    variance = (centered**2).mean(axis=1) + _EPS
    kurtosis = (centered**4).mean(axis=1) / variance**2

    peak = windows.max(axis=1)
    rise = windows.argmax(axis=1) - first
    peak_to_fp = 20 * np.log10((peak + _EPS) / (windows[:, first] + _EPS))

    return np.stack(
        [first_path_ratio_db(windows, contract), kurtosis, rise, mean_delay, rms, peak_to_fp],
        axis=1,
    ).astype(np.float32)
