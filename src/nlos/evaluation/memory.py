"""Memory budget on the RW612, anticipated without the board.

Two sources:

- From the ``.tflite`` alone: the model in flash against the 64 kB limit, and the
  activation peak as the lower bound of the tensor arena.
- From the firmware build in CI (``firmware-report.json``): code and data of the whole
  inference binary for ``cortex-m33+nodsp`` (LiteRT for Microcontrollers, CMSIS-NN,
  model), the arena measured by TFLM's recording allocator on the emulated Cortex-M33,
  and whether its predictions match the PC.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from nlos.evaluation.static import StaticMetrics


@dataclass(frozen=True)
class MemoryBudget:
    model_flash_bytes: int
    model_flash_limit_bytes: int
    activation_peak_bytes: int
    latency_estimate_ms: tuple[float, float]
    firmware: dict | None

    @property
    def model_fits(self) -> bool:
        return self.model_flash_bytes <= self.model_flash_limit_bytes


def memory_budget(
    metrics: StaticMetrics, rw612: dict, firmware_report: Path | None = None
) -> MemoryBudget:
    low, high = rw612["estimated_cycles_per_mac"]
    clock = rw612["clock_hz"]
    firmware = None
    if firmware_report is not None and firmware_report.exists():
        firmware = json.loads(firmware_report.read_text())
    return MemoryBudget(
        model_flash_bytes=metrics.size_bytes,
        model_flash_limit_bytes=rw612["model_flash_limit_bytes"],
        activation_peak_bytes=metrics.peak_bytes,
        latency_estimate_ms=(metrics.macs * low / clock * 1e3, metrics.macs * high / clock * 1e3),
        firmware=firmware,
    )
