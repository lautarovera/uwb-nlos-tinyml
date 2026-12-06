"""``firmware-report.json`` from the CI firmware run, read by the evaluator.

Usage::

    python -m nlos.deployment.firmware_report --level gold --log qemu.log \\
        --size size.txt --out firmware-report.json

``--log`` is the output of the test binary on QEMU; ``--size`` is the output of
``arm-none-eabi-size`` (Berkeley format) on the same binary.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

PASS_STRING = "~~~ALL TESTS PASSED~~~"


def parse_size(text: str) -> dict[str, int]:
    """Flash (text + data) and static RAM (data + bss) of the firmware binary."""
    header, values = text.strip().splitlines()[:2]
    fields = dict(zip(header.split(), values.split(), strict=False))
    text_b, data_b, bss_b = (int(fields[k]) for k in ("text", "data", "bss"))
    return {"flash_bytes": text_b + data_b, "ram_bytes": data_b + bss_b}


def parse_log(text: str) -> dict:
    """Arena, sample count and agreement printed by ``nlos_inference_test``."""
    numbers = dict(re.findall(r"(\w+)=(-?\d+)", text))
    keys = ("arena_used_bytes", "samples", "max_abs_diff", "decisions_agree")
    result: dict = {k: int(numbers[k]) for k in keys if k in numbers}
    result["passed"] = PASS_STRING in text
    if {"samples", "max_abs_diff", "decisions_agree"} <= result.keys():
        result["parity"] = (
            f"{result['decisions_agree']}/{result['samples']} decisions, "
            f"max |diff| {result['max_abs_diff']} int8 step(s)"
        )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--level", required=True)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--size", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = {
        "level": args.level,
        "target": "cortex-m33+nodsp, CMSIS-NN kernels, QEMU user mode",
        **parse_size(args.size.read_text()),
        **parse_log(args.log.read_text()),
    }
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
