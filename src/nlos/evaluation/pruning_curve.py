"""How far structured pruning can go: validation F1 against MACs, from the pruning sweep.

Usage: ``uv run python -m nlos.evaluation.pruning_curve`` -> ``reports/pruning_curve.png``.

``nlos.modeling.pipeline --stage compress`` prunes the widest standard candidate at
several keep ratios with three seeds and writes ``reports/results/pruning_sweep.json``.
Each point here is the mean over seeds, with one standard deviation as the error bar.
Vertical lines mark the MAC limit of each level and horizontal lines its F1 minimum.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from nlos.evaluation.evaluate import level_limits, load_levels  # noqa: E402

LINE = "#257de0"
TEXT = "#333333"
MUTED = "#8a8a8a"


def curve_points(sweep: list[dict]) -> list[tuple[int, float, float]]:
    """``(macs, mean F1, std F1)`` per keep ratio, ordered by MACs."""
    points = [(e["macs"], float(np.mean(e["val_f1"])), float(np.std(e["val_f1"]))) for e in sweep]
    return sorted(points)


def _minimums(levels: list[dict]) -> dict[float, str]:
    """The levels that share each F1 minimum, as one label."""
    names: dict[float, list[str]] = {}
    for level in levels:
        names.setdefault(level["f1_min"], []).append(level["name"])
    return {f1_min: ", ".join(group) for f1_min, group in names.items()}


def plot(sweep_path: Path, out: Path) -> None:
    sweep = json.loads(sweep_path.read_text())
    points = curve_points(sweep)
    macs, mean, std = (np.array(column) for column in zip(*points, strict=True))

    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    ax.errorbar(
        macs,
        mean,
        yerr=std,
        color=LINE,
        linewidth=2,
        marker="o",
        markersize=8,
        markeredgecolor="white",
        markeredgewidth=1.5,
        capsize=3,
        elinewidth=1.2,
        zorder=3,
    )
    for entry in sweep:  # above the error bar, so the bar never crosses the label
        ax.annotate(
            f"{entry['keep']:.0%}",
            (entry["macs"], float(np.mean(entry["val_f1"]) + np.std(entry["val_f1"]))),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            color=TEXT,
            fontsize=8,
        )

    levels = level_limits(load_levels())
    for level in levels:  # labels sit low, where no point is, clear of the point labels
        ax.axvline(level["macs_max"], color=MUTED, linestyle="--", linewidth=1, zorder=1)
        ax.annotate(
            f"{level['name']} limit\n{level['macs_max']:,} MACs",
            (level["macs_max"], 0.18),
            xycoords=("data", "axes fraction"),
            xytext=(-4, 0),
            textcoords="offset points",
            ha="right",
            va="center",
            color=MUTED,
            fontsize=8,
        )
    for f1_min, names in sorted(_minimums(levels).items()):
        ax.axhline(f1_min, color=MUTED, linestyle=":", linewidth=1, zorder=1)
        ax.annotate(
            f"F1 minimum {f1_min:.2f} ({names})",
            (1, f1_min),
            xycoords=("axes fraction", "data"),
            xytext=(-4, 3),
            textcoords="offset points",
            ha="right",
            color=MUTED,
            fontsize=8,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1},
            zorder=4,
        )

    ax.set_xscale("log")
    ticks = [5_000, 10_000, 20_000, 50_000, 100_000, 200_000]
    ax.set_xticks(ticks, [f"{t // 1000}k" for t in ticks])
    ax.minorticks_off()
    ax.set_xlabel("MACs (log scale); labels show the share of filters kept", color=TEXT)
    ax.set_ylabel("F1 on validation (.tflite), mean ± std over 3 seeds", color=TEXT)
    ax.set_title("Structured pruning: where F1 starts to drop", color=TEXT)
    ax.grid(True, which="major", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.tick_params(colors=TEXT)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    print(f"wrote {out} ({len(points)} keep ratios)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sweep", type=Path, default=Path("reports/results/pruning_sweep.json"))
    parser.add_argument("--out", type=Path, default=Path("reports/pruning_curve.png"))
    args = parser.parse_args()
    plot(args.sweep, args.out)


if __name__ == "__main__":
    main()
