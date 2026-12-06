"""Parameter and MAC count of a compact model, computed from its configuration.

Used to discard candidates that exceed the budget before training them. The evaluator
measures the same quantities on the converted ``.tflite``.
"""

from __future__ import annotations

from dataclasses import dataclass

from nlos.modeling.config import CompactConfig


@dataclass(frozen=True)
class Cost:
    params: int
    macs: int


def compact_cost(config: CompactConfig, length: int) -> Cost:
    n, channels, params, macs = length, 1, 0, 0
    for i, (filters, kernel) in enumerate(zip(config.filters, config.kernels, strict=True)):
        n = (n + 1) // 2  # stride 2, "same" padding
        if config.separable and i > 0:
            macs += n * kernel * channels + n * channels * filters
            params += kernel * channels + channels + channels * filters + filters
        else:
            macs += n * kernel * channels * filters
            params += kernel * channels * filters + filters
        channels = filters
    macs += n * channels
    params += n * channels + 1
    return Cost(params=params, macs=macs)
