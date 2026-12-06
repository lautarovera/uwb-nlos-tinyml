"""Input contract v0: turn a raw CIR into the model input.

The same steps run on the PC (here) and, later, in C on the device:

1. First path: from the strongest tap, search the previous ``search_back`` taps for the
   first one above ``max(noise mean + k * noise std, peak_fraction * peak)``.
2. Window: ``pre_taps`` before the first path and ``post_taps`` from it on.
3. Noise: standard deviation of the taps before the window.
4. Scaling: ``x / (noise_scale * noise std)``, a linear noise-floor normalization.

Only the CIR magnitude is used, so the contract does not depend on the vendor's
first-path index or on the preamble accumulation count.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Taps between the peak and the end of the noise region used by the detector.
_DETECTOR_GUARD = 30
# Fewer noise taps than this are not trusted; the lowest half of the CIR is used instead.
_MIN_NOISE_TAPS = 20


@dataclass(frozen=True)
class InputContract:
    pre_taps: int = 10
    post_taps: int = 142
    search_back: int = 40
    k_sigma: float = 5.0
    peak_fraction: float = 0.1
    noise_scale: float = 100.0

    @property
    def length(self) -> int:
        return self.pre_taps + self.post_taps


DEFAULT_CONTRACT = InputContract()


def _noise_region(row: np.ndarray, end: int) -> np.ndarray:
    if end >= _MIN_NOISE_TAPS:
        return row[:end]
    return np.sort(row)[: max(len(row) // 2, 5)]


def detect_first_path(cir: np.ndarray, contract: InputContract = DEFAULT_CONTRACT) -> np.ndarray:
    """Index of the first path in each CIR row (magnitudes, shape [n, taps])."""
    first = np.empty(len(cir), dtype=np.int64)
    for i, row in enumerate(cir):
        peak = int(row.argmax())
        noise = _noise_region(row, max(peak - _DETECTOR_GUARD, 0))
        threshold = max(
            noise.mean() + contract.k_sigma * noise.std(), contract.peak_fraction * row[peak]
        )
        start = max(peak - contract.search_back, 0)
        above = np.nonzero(row[start : peak + 1] > threshold)[0]
        first[i] = start + (above[0] if len(above) else peak - start)
    return first


def extract_windows(
    cir: np.ndarray, first_path: np.ndarray, contract: InputContract = DEFAULT_CONTRACT
) -> np.ndarray:
    """Windows around the first path, zero-padded where they leave the CIR."""
    n_taps = cir.shape[1]
    windows = np.zeros((len(cir), contract.length), dtype=np.float32)
    for i, (row, fp) in enumerate(zip(cir, first_path, strict=True)):
        start, stop = fp - contract.pre_taps, fp + contract.post_taps
        lo, hi = max(start, 0), min(stop, n_taps)
        windows[i, lo - start : hi - start] = row[lo:hi]
    return windows


def noise_std(
    cir: np.ndarray, first_path: np.ndarray, contract: InputContract = DEFAULT_CONTRACT
) -> np.ndarray:
    """Noise standard deviation from the taps before each window."""
    std = np.empty(len(cir), dtype=np.float32)
    for i, (row, fp) in enumerate(zip(cir, first_path, strict=True)):
        noise = _noise_region(row, max(int(fp) - contract.pre_taps, 0))
        std[i] = max(float(noise.std()), 1e-6)
    return std


def build_inputs(
    cir: np.ndarray, contract: InputContract = DEFAULT_CONTRACT
) -> tuple[np.ndarray, np.ndarray]:
    """Model inputs [n, length] and the detected first-path indices."""
    first_path = detect_first_path(cir, contract)
    windows = extract_windows(cir, first_path, contract)
    scale = contract.noise_scale * noise_std(cir, first_path, contract)
    return (windows / scale[:, None]).astype(np.float32), first_path
