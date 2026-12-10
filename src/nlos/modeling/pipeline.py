"""Compression pipeline: from the oversized reference to int8 models per level.

Usage::

    uv run --group train python -m nlos.modeling.pipeline            # all stages
    uv run --group train python -m nlos.modeling.pipeline --stage search

Stages, in order (each one reads what the previous wrote):

1. ``baselines``: B1 rule and logistic regression.
2. ``reference``: the uncompressed CNN-BiLSTM-attention model.
3. ``search``: compact family under the Bronze budget; PTQ int8 for every candidate.
4. ``compress``: on the best candidates, QAT vs PTQ and knowledge distillation from the
   reference; and a structured-pruning sweep of the widest standard candidate, from 70 %
   down to 10 % of its filters, with three seeds per ratio (``pruning_sweep.json``).
5. ``final``: per level, the best variant on validation, retrained with three seeds and
   evaluated once on the test set.

Model selection uses the validation set only. Every model is measured with the
evaluator (``nlos.evaluation``); results go to ``reports/results/`` and the chosen
``.tflite`` files to ``reports/models/``.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

from nlos.evaluation.evaluate import evaluate, level_limits, load_levels
from nlos.evaluation.quality import score_metrics, tflite_quality
from nlos.evaluation.static import static_metrics
from nlos.modeling import baselines
from nlos.modeling.config import CompactConfig
from nlos.modeling.distill import fit_distilled
from nlos.modeling.keras import keras
from nlos.modeling.macs import compact_cost
from nlos.modeling.models import build_compact, build_reference
from nlos.modeling.prune import prune_compact
from nlos.modeling.quantize import converter_for, quantization_aware, to_int8_tflite
from nlos.modeling.train import TrainConfig, fit, predict_logits, set_seed
from nlos.preprocessing.dataset import Subset, load_subsets

MODELS = Path("models")
RESULTS = Path("reports/results")
CHOSEN = Path("reports/models")
LENGTH = 152
FINAL_SEEDS = (0, 1, 2)
# Share of the filters of the widest standard candidate that each pruned model keeps.
PRUNE_KEEP = (0.7, 0.6, 0.5, 0.4, 0.3, 0.25, 0.2, 0.1)

SEARCH_SPACE = [
    CompactConfig(filters, kernels, separable)
    for separable in (False, True)
    for filters in (
        (8, 16, 16, 16),
        (16, 32, 32, 32),
        (24, 48, 48, 48),
        (32, 64, 64, 64),
        (8, 16, 16),
        (16, 32, 32),
    )
    for kernels in ((7, 5, 3, 3)[: len(filters)], (9, 7, 5, 3)[: len(filters)])
]


def _save_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n")


def _load_json(path: Path) -> object:
    return json.loads(path.read_text())


def _train_base(config: CompactConfig, train: Subset, val: Subset, seed: int) -> keras.Model:
    """A compact model trained from scratch; the seed covers the initial weights too."""
    set_seed(seed)
    model = build_compact(config, LENGTH)
    fit(model, train.x, train.y, val.x, val.y, TrainConfig(seed=seed))
    return model


def _fine_tune_pruned(
    base: keras.Model,
    base_config: CompactConfig,
    keep: float,
    train: Subset,
    val: Subset,
    seed: int,
) -> tuple[keras.Model, CompactConfig]:
    """Structured pruning of ``base`` to ``keep`` of its filters, then fine-tuning."""
    pruned, pruned_config = prune_compact(base, base_config, keep, LENGTH)
    fine_tune = TrainConfig(epochs=20, learning_rate=5e-4, seed=seed)
    fit(pruned, train.x, train.y, val.x, val.y, fine_tune)
    return pruned, pruned_config


def _record(
    name: str, technique: str, model: bytes, validation: Subset, extra: dict | None = None
) -> dict:
    """Write the .tflite and measure it on validation."""
    path = MODELS / f"{name}.tflite"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(model)
    static = static_metrics(model)
    quality = tflite_quality(model, validation.x, validation.y)
    return {
        "name": name,
        "technique": technique,
        "tflite": str(path),
        **{k: v for k, v in asdict(static).items() if k != "ops"},
        "val_f1_tflite": quality.f1,
        "val_bacc_tflite": quality.balanced_accuracy,
        **(extra or {}),
    }


def stage_baselines(data: dict[str, Subset]) -> None:
    train, test = data["train"], data["test"]
    logistic = baselines.fit_logistic(train.features, train.y)
    results = {
        "B1 rule (8 dB)": asdict(score_metrics(test.y, baselines.b1_scores(test.features))),
        "logistic regression": asdict(
            score_metrics(test.y, baselines.logistic_scores(logistic, test.features))
        ),
    }
    _save_json(RESULTS / "baselines.json", results)
    print(json.dumps(results, indent=2))


def stage_reference(data: dict[str, Subset]) -> None:
    train, val = data["train"], data["validation"]
    path = MODELS / "reference.keras"
    if path.exists():
        print(f"reusing the trained {path}")
        model = keras.models.load_model(path)
    else:
        set_seed(0)
        model = build_reference(LENGTH)
        fit(model, train.x, train.y, val.x, val.y, TrainConfig(epochs=40))
        model.save(path)
    float_f1 = score_metrics(val.y, predict_logits(model, val.x)).f1
    # The uncompressed float32 graph is the reference row of the levels table (score 1).
    row = _record("reference", "reference, float32", converter_for(model).convert(), val)
    row["val_f1_float"] = float_f1
    # Plain PTQ of the reference, kept to show what quantization alone does to it.
    row["ptq_int8"] = _record(
        "reference_ptq", "reference, PTQ int8", to_int8_tflite(model, train.x), val
    )
    _save_json(RESULTS / "reference.json", row)
    print(json.dumps(row, indent=2))


def stage_search(data: dict[str, Subset]) -> None:
    train, val = data["train"], data["validation"]
    bronze = level_limits(load_levels())[0]
    rows = []
    for config in SEARCH_SPACE:
        cost = compact_cost(config, LENGTH)
        if cost.macs > bronze["macs_max"]:
            continue
        model = _train_base(config, train, val, seed=0)
        model.save(MODELS / f"{config.name}.keras")
        float_f1 = score_metrics(val.y, predict_logits(model, val.x)).f1
        row = _record(
            config.name,
            "search, PTQ int8",
            to_int8_tflite(model, train.x),
            val,
            {"config": asdict(config), "val_f1_float": float_f1},
        )
        rows.append(row)
        print(
            f"{config.name:40s} macs {row['macs']:>8,}  size {row['size_bytes']:>6,}  "
            f"val F1 float {float_f1:.4f} int8 {row['val_f1_tflite']:.4f}"
        )
    _save_json(RESULTS / "search.json", rows)


def _config(data: dict) -> CompactConfig:
    return CompactConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in data.items()})


def _fits(row: dict, level: dict) -> bool:
    return (
        row["size_bytes"] <= level["size_max"]
        and row["peak_bytes"] <= level["peak_max"]
        and row["macs"] <= level["macs_max"]
    )


def _best_per_level(rows: list[dict]) -> dict[str, dict]:
    best = {}
    for level in level_limits(load_levels()):
        candidates = [r for r in rows if _fits(r, level)]
        if candidates:
            best[level["name"]] = max(candidates, key=lambda r: r["val_f1_tflite"])
    return best


def _sweep_entry(keep: float, config: CompactConfig, runs: list[dict]) -> dict:
    """One keep ratio of the sweep: its cost and the validation F1 of each seed."""
    return {
        "keep": keep,
        "filters": list(config.filters),
        "macs": runs[0]["macs"],
        "size_bytes": runs[0]["size_bytes"],
        "peak_bytes": runs[0]["peak_bytes"],
        "val_f1": [r["val_f1_tflite"] for r in runs],
    }


def _prune_sweep(widest: dict, train: Subset, val: Subset) -> tuple[list[dict], list[dict]]:
    """Prune ``widest`` at every ``PRUNE_KEEP`` ratio with each of ``FINAL_SEEDS``.

    Returns the seed-0 rows, which join the candidates that levels select from (selection
    stays single-seed, like every other candidate), and the full sweep with all seeds.
    Keep 1.0 is the unpruned base, the first point of the curve.
    """
    config = _config(widest["config"])
    # Seed 0 is the search model; the other seeds are trained here with the same recipe.
    bases = {0: keras.models.load_model(MODELS / f"{config.name}.keras")}
    for seed in FINAL_SEEDS[1:]:
        bases[seed] = _train_base(config, train, val, seed)

    unpruned = [widest] + [
        _record(
            f"{config.name}_seed{seed}",
            "pruning sweep, PTQ int8",
            to_int8_tflite(bases[seed], train.x),
            val,
        )
        for seed in FINAL_SEEDS[1:]
    ]
    sweep = [_sweep_entry(1.0, config, unpruned)]
    rows = []
    for keep in PRUNE_KEEP:
        runs = []
        for seed in FINAL_SEEDS:
            pruned, pruned_config = _fine_tune_pruned(bases[seed], config, keep, train, val, seed)
            name = f"{config.name}_pruned{round(keep * 100)}"
            if seed == 0:
                pruned.save(MODELS / f"{name}.keras")
                row = _record(
                    name,
                    f"structured pruning (keep {keep:.0%}), PTQ int8",
                    to_int8_tflite(pruned, train.x),
                    val,
                    {
                        "config": asdict(pruned_config),
                        "base": config.name,
                        "base_config": asdict(config),
                        "keep": keep,
                    },
                )
                rows.append(row)
            else:
                row = _record(
                    f"{name}_seed{seed}",
                    "pruning sweep, PTQ int8",
                    to_int8_tflite(pruned, train.x),
                    val,
                )
            runs.append(row)
        sweep.append(_sweep_entry(keep, pruned_config, runs))
        f1 = [r["val_f1_tflite"] for r in runs]
        print(
            f"keep {keep:4.0%} filters {pruned_config.filters} macs {runs[0]['macs']:>8,} "
            f"val F1 {np.mean(f1):.4f} ± {np.std(f1):.4f}"
        )
    return rows, sweep


def stage_compress(data: dict[str, Subset]) -> None:
    train, val = data["train"], data["validation"]
    search = _load_json(RESULTS / "search.json")
    reference = keras.models.load_model(MODELS / "reference.keras")
    teacher_train = predict_logits(reference, train.x)
    teacher_val = predict_logits(reference, val.x)
    rows = []
    chosen = {r["name"]: r for r in _best_per_level(search).values()}
    for row in chosen.values():
        config = _config(row["config"])
        base = keras.models.load_model(MODELS / f"{config.name}.keras")
        qat = quantization_aware(base, train.x, train.y, val.x, val.y)
        rows.append(
            _record(
                f"{config.name}_qat",
                "QAT int8",
                to_int8_tflite(qat, train.x),
                val,
                {"config": row["config"], "base": config.name},
            )
        )
        set_seed(0)
        student = build_compact(config, LENGTH)
        fit_distilled(student, train.x, train.y, teacher_train, val.x, val.y, teacher_val)
        rows.append(
            _record(
                f"{config.name}_kd",
                "distillation, PTQ int8",
                to_int8_tflite(student, train.x),
                val,
                {"config": row["config"], "base": config.name},
            )
        )
    # Structured pruning of the widest standard candidate towards the smaller levels.
    widest = max((r for r in search if not r["config"]["separable"]), key=lambda r: r["params"])
    pruned_rows, sweep = _prune_sweep(widest, train, val)
    rows += pruned_rows
    _save_json(RESULTS / "pruning_sweep.json", sweep)
    _save_json(RESULTS / "compress.json", rows)
    for r in rows:
        print(f"{r['name']:45s} {r['technique']:40s} val F1 tflite {r['val_f1_tflite']:.4f}")


def _rebuild(row: dict, seed: int, train: Subset, val: Subset) -> keras.Model:
    """Train the recipe of a selected candidate ``row`` again with ``seed``.

    Each recipe repeats the exact sequence of calls that produced the candidate, so seed 0
    gives back the model selected on validation. Nothing may build or draw random numbers
    between ``set_seed`` and the build it covers.
    """
    technique = row["technique"]
    if technique.startswith("structured pruning"):
        base_config = _config(row["base_config"])
        base = _train_base(base_config, train, val, seed)
        pruned, _ = _fine_tune_pruned(base, base_config, row["keep"], train, val, seed)
        return pruned
    config = _config(row["config"])
    if technique.startswith("distillation"):
        teacher = keras.models.load_model(MODELS / "reference.keras")
        set_seed(seed)
        model = build_compact(config, LENGTH)
        fit_distilled(
            model,
            train.x,
            train.y,
            predict_logits(teacher, train.x),
            val.x,
            val.y,
            predict_logits(teacher, val.x),
            TrainConfig(seed=seed),
        )
        return model
    model = _train_base(config, train, val, seed)
    if technique.startswith("QAT"):
        model = quantization_aware(model, train.x, train.y, val.x, val.y)
    return model


def stage_final(data: dict[str, Subset]) -> None:
    train, val = data["train"], data["validation"]
    rows = _load_json(RESULTS / "search.json") + _load_json(RESULTS / "compress.json")
    final = {}
    for level, row in _best_per_level(rows).items():
        seeds = []
        for seed in FINAL_SEEDS:
            model = _rebuild(row, seed, train, val)
            path = CHOSEN / f"{level.lower()}_seed{seed}.tflite"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(to_int8_tflite(model, train.x))
            seeds.append(evaluate(path))
        (CHOSEN / f"{level.lower()}.tflite").write_bytes(
            (CHOSEN / f"{level.lower()}_seed0.tflite").read_bytes()
        )
        f1 = [s["quality"]["f1"] for s in seeds]
        final[level] = {
            "selected": row["name"],
            "technique": row["technique"],
            "config": row["config"],
            "test_f1_mean": float(np.mean(f1)),
            "test_f1_std": float(np.std(f1)),
            "runs": seeds,
        }
        print(
            f"{level}: {row['name']} ({row['technique']}) "
            f"test F1 {np.mean(f1):.4f} ± {np.std(f1):.4f}"
        )
    _save_json(RESULTS / "final.json", final)


STAGES = {
    "baselines": stage_baselines,
    "reference": stage_reference,
    "search": stage_search,
    "compress": stage_compress,
    "final": stage_final,
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--stage", choices=[*STAGES, "all"], default="all")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args(argv)
    data = load_subsets(args.data_dir)
    for folder in (MODELS, RESULTS, CHOSEN):
        folder.mkdir(parents=True, exist_ok=True)
    for name, stage in STAGES.items():
        if args.stage in (name, "all"):
            print(f"--- stage {name} ---", flush=True)
            stage(data)
    return 0


if __name__ == "__main__":
    sys.exit(main())
