"""Pareto front of validation F1 against the compression score, from the pipeline JSONs.

Usage: ``uv run python -m nlos.evaluation.pareto`` -> ``reports/pareto.png``.

Every model trained by ``nlos.modeling.pipeline`` is one point: its ``.tflite`` F1 on
validation and its score (½ size/size_ref + ½ MACs/MACs_ref; the reference is 1).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from nlos.evaluation.evaluate import compression_score, load_levels  # noqa: E402

# Technique families in fixed categorical order (validated light palette, slots 1-5),
# with a marker shape each so identity never rests on color alone.
FAMILIES = (
    ("search, PTQ int8", "#257de0", "o"),
    ("QAT int8", "#f47230", "s"),
    ("distillation, PTQ int8", "#00b894", "^"),
    ("structured pruning, PTQ int8", "#f2a600", "D"),
    ("reference", "#ee7fac", "*"),
)
TEXT = "#333333"
MUTED = "#8a8a8a"


def family(technique: str) -> str:
    if technique.startswith("reference"):
        return "reference"
    if technique.startswith("structured pruning"):
        return "structured pruning, PTQ int8"
    return technique


def pareto_front(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Points no other point beats on both axes (lower score, higher F1), by score."""
    front, best_f1 = [], float("-inf")
    for score, f1 in sorted(points, key=lambda p: (p[0], -p[1])):
        if f1 > best_f1:
            front.append((score, f1))
            best_f1 = f1
    return front


def load_rows(results: Path) -> list[dict]:
    reference = json.loads((results / "reference.json").read_text())
    rows = [reference, reference["ptq_int8"]]
    for name in ("search.json", "compress.json"):
        rows += json.loads((results / name).read_text())
    return rows


def plot(results: Path, out: Path) -> None:
    config = load_levels()
    rows = load_rows(results)
    for row in rows:
        row["score"] = compression_score(row, config["reference"])
    final_path = results / "final.json"
    final = json.loads(final_path.read_text()) if final_path.exists() else {}

    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    for name, color, marker in FAMILIES:
        group = [r for r in rows if family(r["technique"]) == name]
        if group:
            ax.scatter(
                [r["score"] for r in group],
                [r["val_f1_tflite"] for r in group],
                s=48 if marker != "*" else 140,
                c=color,
                marker=marker,
                edgecolors="white",
                linewidths=1.5,
                label=name,
                zorder=3,
            )
    front = pareto_front([(r["score"], r["val_f1_tflite"]) for r in rows])
    ax.step(*zip(*front, strict=True), where="post", color=MUTED, linewidth=2, zorder=2)
    ax.annotate(
        "Pareto front",
        front[0],
        xytext=(6, -14),
        textcoords="offset points",
        color=MUTED,
        fontsize=9,
    )

    # Levels that selected the same model share one label.
    by_name = {r["name"]: r for r in rows}
    labels: dict[str, list[str]] = {}
    for level, chosen in final.items():
        labels.setdefault(chosen["selected"], []).append(level)
    for name, levels in labels.items():
        row = by_name.get(name)
        if row:
            ax.annotate(
                ", ".join(levels),
                (row["score"], row["val_f1_tflite"]),
                xytext=(8, 6),
                textcoords="offset points",
                color=TEXT,
                fontsize=9,
                weight="bold",
            )

    ax.set_xscale("log")
    ax.set_xlabel(
        "Compression score (½ size/size_ref + ½ MACs/MACs_ref; reference = 1)", color=TEXT
    )
    ax.set_ylabel("F1 on validation (.tflite)", color=TEXT)
    ax.set_title("Compact models vs the reference: quality against cost", color=TEXT)
    ax.grid(True, which="major", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.tick_params(colors=TEXT)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    print(f"wrote {out} ({len(rows)} models, {len(front)} on the front)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=Path, default=Path("reports/results"))
    parser.add_argument("--out", type=Path, default=Path("reports/pareto.png"))
    args = parser.parse_args()
    plot(args.results, args.out)


if __name__ == "__main__":
    main()
