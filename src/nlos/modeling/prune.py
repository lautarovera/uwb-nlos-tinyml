"""Structured filter pruning of a compact model (standard convolutions only).

Each convolution keeps the output channels with the largest L1 norm. A narrower model
is rebuilt and the surviving weights are copied into it, so the pruned model really
has fewer parameters and MACs. Unstructured pruning would only add zeros, which a
``.tflite`` file still stores.

The criterion is the one of Li et al., "Pruning Filters for Efficient ConvNets",
ICLR 2017 (arXiv:1608.08710):

- A filter's score is the sum of its absolute weights.
- Removing a filter also removes the next layer's kernels for that feature map.
- Every layer is scored on its full kernel (the paper's "independent" strategy).
- The model is pruned once, then retrained.

Unlike the paper, every layer keeps the same ratio instead of one chosen by a
per-layer sensitivity analysis.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from nlos.modeling.config import CompactConfig
from nlos.modeling.keras import keras
from nlos.modeling.models import build_compact

MIN_FILTERS = 4  # self-chosen floor, not from the paper


def _kept_channels(kernel: np.ndarray, keep_ratio: float) -> np.ndarray:
    norms = np.abs(kernel).sum(axis=(0, 1, 2))
    n_keep = max(MIN_FILTERS, round(len(norms) * keep_ratio))
    return np.sort(np.argsort(norms)[::-1][:n_keep])


def prune_compact(
    model: keras.Model, config: CompactConfig, keep_ratio: float, length: int
) -> tuple[keras.Model, CompactConfig]:
    """Narrower copy of ``model`` keeping ``keep_ratio`` of each layer's filters."""
    if config.separable:
        raise ValueError("structured pruning supports standard convolutions only")
    convs = [layer for layer in model.layers if isinstance(layer, keras.layers.Conv2D)]
    dense = model.get_layer("logit")

    kept = [_kept_channels(conv.get_weights()[0], keep_ratio) for conv in convs]
    pruned_config = replace(config, filters=tuple(len(k) for k in kept))
    pruned = build_compact(pruned_config, length)
    pruned_convs = [layer for layer in pruned.layers if isinstance(layer, keras.layers.Conv2D)]

    previous = np.array([0])
    for source, target, keep in zip(convs, pruned_convs, kept, strict=True):
        kernel, bias = source.get_weights()
        target.set_weights([kernel[:, :, previous][:, :, :, keep], bias[keep]])
        previous = keep

    kernel, bias = dense.get_weights()
    steps = kernel.shape[0] // len(convs[-1].get_weights()[1])
    kernel = kernel.reshape(steps, -1, kernel.shape[1])[:, previous, :]
    pruned.get_layer("logit").set_weights([kernel.reshape(-1, kernel.shape[2]), bias])
    return pruned, pruned_config
