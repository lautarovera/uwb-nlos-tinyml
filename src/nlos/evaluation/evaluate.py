"""Evaluator: the single source of every number reported in this project.

Usage::

    uv run python -m nlos.evaluation.evaluate model.tflite           # full evaluation
    uv run python -m nlos.evaluation.evaluate model.tflite --fast    # static metrics only
    uv run python -m nlos.evaluation.evaluate model.tflite --json out.json
    uv run python -m nlos.evaluation.evaluate model.tflite --split validation

Stages: static metrics (size, parameters, MACs, activation peak), target checks
(operators in TFLM, CMSIS-NN coverage, full int8), RW612 memory budget, and quality on
the frozen test set. The quality run needs the eWINE data (see data/README.md); the
test set is used only here, never to train or select models.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from importlib import resources
from pathlib import Path

from nlos.evaluation.memory import memory_budget
from nlos.evaluation.static import static_metrics
from nlos.evaluation.target import target_report


def load_levels() -> dict:
    return json.loads(resources.files("nlos.evaluation").joinpath("levels.json").read_text())


def level_limits(config: dict) -> list[dict]:
    """The levels with ``macs_max`` derived from each latency budget.

    MACs = latency × clock / cycles per MAC, at the pessimistic end of the estimate, so
    a level holds without measuring the board.
    """
    rw612 = config["rw612"]
    cycles_per_mac = max(rw612["estimated_cycles_per_mac"])
    return [
        {**level, "macs_max": int(level["latency_max_s"] * rw612["clock_hz"] / cycles_per_mac)}
        for level in config["levels"]
    ]


def levels_met(result: dict, levels: list[dict]) -> list[str]:
    f1 = result.get("quality", {}).get("f1")
    met = []
    for level in levels:
        if (
            f1 is not None
            and result["target"]["runs_on_tflm"]
            and result["target"]["fully_int8"]
            and result["static"]["size_bytes"] <= level["size_max"]
            and result["static"]["peak_bytes"] <= level["peak_max"]
            and result["static"]["macs"] <= level["macs_max"]
            and f1 >= level["f1_min"]
        ):
            met.append(level["name"])
    return met


def compression_score(static: dict, reference: dict) -> float | None:
    """½ · size / size_ref + ½ · MACs / MACs_ref (the reference scores 1)."""
    if not reference.get("size_bytes") or not reference.get("macs"):
        return None
    return (
        0.5 * static["size_bytes"] / reference["size_bytes"]
        + 0.5 * static["macs"] / reference["macs"]
    )


def evaluate(
    model_path: Path,
    fast: bool = False,
    split: str = "test",
    data_dir: Path = Path("data"),
    firmware_report: Path | None = None,
) -> dict:
    model = model_path.read_bytes()
    config = load_levels()
    static = static_metrics(model)
    target = target_report(model)
    budget = memory_budget(static, config["rw612"], firmware_report)
    result = {
        "model": model_path.name,
        "static": asdict(static),
        "target": {
            **asdict(target),
            "runs_on_tflm": target.runs_on_tflm,
            "fully_int8": target.fully_int8,
        },
        "memory": {**asdict(budget), "model_fits": budget.model_fits},
    }
    if not fast:
        from nlos.evaluation.quality import tflite_quality
        from nlos.preprocessing.dataset import load_subsets

        subset = load_subsets(data_dir)[split]
        result["quality"] = {"split": split, **asdict(tflite_quality(model, subset.x, subset.y))}
    result["levels_met"] = levels_met(result, level_limits(config))
    result["score"] = compression_score(result["static"], config["reference"])
    return result


_MAX_LISTED = 3


def _yes_or_list(ok: bool, items: list[str], separator: str = ", ") -> str:
    """'yes', or 'no:' with the first few items; the JSON output keeps all of them."""
    if ok:
        return "yes"
    more = len(items) - _MAX_LISTED
    return "no: " + separator.join(items[:_MAX_LISTED]) + (f" (+{more} more)" if more > 0 else "")


def format_report(result: dict) -> str:
    s, t, m = result["static"], result["target"], result["memory"]
    low, high = m["latency_estimate_ms"]
    limit_kb = m["model_flash_limit_bytes"] // 1024
    fit_note = f"{'fits' if m['model_fits'] else 'exceeds'} the {limit_kb} KB limit"
    lines = [
        f"=== {result['model']} ===",
        f"Model size (.tflite):  {s['size_bytes'] / 1024:.1f} KB  ({fit_note})",
        f"Parameters:            {s['params']:,}",
        f"MACs:                  {s['macs']:,}",
        f"Activation peak:       {s['peak_bytes'] / 1024:.1f} KB  (at {s['peak_op']})",
        f"Runs on TFLM:          {_yes_or_list(t['runs_on_tflm'], t['unsupported_ops'])}",
        f"CMSIS-NN kernels:      {', '.join(t['cmsis_nn_ops']) or '-'}",
        f"Reference kernels:     {', '.join(t['reference_kernel_ops']) or '-'}",
        f"Fully int8:            {_yes_or_list(t['fully_int8'], t['int8_issues'], '; ')}",
        f"RW612 latency (est.):  {low:.1f}-{high:.1f} ms  (hand estimate, not measured)",
    ]
    if m.get("firmware"):
        fw = m["firmware"]
        lines += [
            f"Firmware flash / RAM:  {fw.get('flash_bytes', '?')} B / {fw.get('ram_bytes', '?')} B",
            f"Arena on Cortex-M33:   {fw.get('arena_used_bytes', '?')} B",
            f"Emulator parity:       {fw.get('parity', '?')}",
        ]
    if "quality" in result:
        q = result["quality"]
        lines += [
            f"{'F1 (' + q['split'] + '):':<23}{q['f1']:.4f}",
            f"Balanced accuracy:     {q['balanced_accuracy']:.4f}",
            f"AUC:                   {q['auc']:.4f}",
            f"Confusion [LoS, NLoS]: {q['confusion']}",
        ]
    if "quality" in result:
        lines.append(f"Levels met:            {', '.join(result['levels_met']) or 'none'}")
    else:
        lines.append("Levels met:            needs the F1 (run without --fast)")
    score = result["score"]
    lines.append(
        f"Score:                 {score:.4f}"
        if score is not None
        else "Score:                 n/a (reference not set)"
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("model", type=Path)
    parser.add_argument("--fast", action="store_true", help="static metrics and target checks only")
    parser.add_argument("--split", default="test", choices=["validation", "test"])
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--firmware-report", type=Path)
    parser.add_argument("--json", type=Path, help="also write the result as JSON")
    args = parser.parse_args(argv)
    result = evaluate(args.model, args.fast, args.split, args.data_dir, args.firmware_report)
    print(format_report(result))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(result, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
