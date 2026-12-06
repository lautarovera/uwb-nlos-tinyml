"""Architecture configuration of the compact model family (no TensorFlow import)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CompactConfig:
    """Stride-2 convolution blocks, then flatten and one output logit.

    ``separable`` turns every block after the first into a depthwise convolution
    followed by a 1x1 convolution.
    """

    filters: tuple[int, ...] = (16, 32, 32, 32)
    kernels: tuple[int, ...] = (7, 5, 3, 3)
    separable: bool = False

    def __post_init__(self) -> None:
        if len(self.filters) != len(self.kernels):
            raise ValueError("filters and kernels must have the same length")

    @property
    def name(self) -> str:
        kind = "sep" if self.separable else "std"
        return f"{kind}_f{'-'.join(map(str, self.filters))}_k{'-'.join(map(str, self.kernels))}"
