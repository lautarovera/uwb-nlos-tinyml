# CLAUDE.md

Guidance for Claude Code in this repository.

## Purpose

Final assignment of the Embedded AI course (CEIA, FIUBA). It replaces the course's
CIFAR-100 compression competition:

- A UWB LoS/NLoS classifier on the CIR (eWINE dataset) is compressed from an
  oversized reference into int8 `.tflite` models.
- The models run with LiteRT for Microcontrollers and CMSIS-NN on an Arm Cortex-M33
  without DSP (NXP RW612).
- Board timing is out of scope. The firmware is verified on QEMU in CI.

The code is shared with the author's thesis through the `nlos` package.

## Commands

```bash
uv sync                                   # package, evaluator (LiteRT), pytest, ruff
uv sync --group train                     # + TensorFlow 2.21, tf-keras, tfmot
uv run ruff check . && uv run ruff format --check .
uv run pytest                             # TensorFlow tests skip without the train group
uv run --group train pytest               # all tests

uv run python -m nlos.ingestion.download  # eWINE, pinned commit
uv run python -m nlos.ingestion.split     # stratified 70/15/15, seed 42
uv run --group train python -m nlos.modeling.pipeline --stage {baselines,reference,search,compress,final,all}
uv run python -m nlos.evaluation.evaluate reports/models/gold.tflite [--fast] [--json out.json]
uv run python -m nlos.evaluation.pareto   # reports/pareto.png
uv run python -m nlos.evaluation.pruning_curve   # reports/pruning_curve.png
uv run python -m nlos.deployment.vectors reports/models/<level>.tflite firmware/vectors/<level>
firmware/run_qemu.sh <tflite-micro checkout> <out dir>   # needs arm-none-eabi-gcc and qemu-arm
```

## Architecture

| Package | Responsibility |
|---|---|
| `nlos.ingestion` | Download, read and split eWINE; data-quality report |
| `nlos.preprocessing` | Input contract v0 (first-path detector, 152-tap window, noise-floor scaling) and channel features; cached subsets |
| `nlos.modeling` | Baselines, reference and compact models, training, pruning, distillation, PTQ/QAT, `pipeline` with stages |
| `nlos.evaluation` | The evaluator: static metrics, TFLM/CMSIS-NN checks, RW612 budget, quality, levels (`levels.json`), Pareto plot |
| `nlos.deployment` | Firmware test vectors and the CI firmware report |
| `firmware/` | TFLM test application, vectors per level, QEMU script; built in `.github/workflows/firmware.yml` |

Outputs:
- `models/` and `data/processed/` are scratch (gitignored).
- Chosen models (`reports/models/*.tflite`), results JSON and the Pareto plot are committed under `reports/`.

## Invariants

- Select models on validation only. Use the test set once, for the final rows.
- Every reported number comes from `nlos.evaluation.evaluate`, never from hand calculation.
- Levels, the reference size and the reference MACs are read from `src/nlos/evaluation/levels.json`.
  - Every threshold states its origin.
  - Self-chosen budgets are labelled as such.
- No restricted third-party data or documentation in this public repo; eWINE (CC BY 4.0) only.

## Technical gotchas

- **Quantization-aware training:**
  - It needs `tf_keras` with `TF_USE_LEGACY_KERAS=1`. Import TensorFlow through `nlos.modeling.keras`, which sets it.
  - tfmot cannot quantize `Conv1D`, so models use `Conv2D` with `(1, k)` kernels on `[1, L, 1]` inputs.
- **Conversion:** always go through `nlos.modeling.quantize.converter_for`, which uses a fixed batch of 1. A dynamic batch breaks the BiLSTM conversion.
- **Recurrent models in LiteRT:** they keep their state between `invoke()` calls. `tflite_logits` resets variables before every window.
- **Evaluator dependencies:** only `ai-edge-litert` is required, not TensorFlow. Keep TensorFlow imports out of `nlos.evaluation` and `nlos.deployment`.
- **Arm toolchain and QEMU:** they run in GitHub Actions. QEMU user mode is started as `-cpu cortex-m33`, while the compiler targets `cortex-m33+nodsp`.

## Conventions

- **Commits:** Conventional Commits (`type(scope): subject`).
- **Branches:** `feature/<name>` from `main`.
- **Pull requests:** to `main`, merged only after the author approves and CI is green.
- **Language:** code, comments and README.md in English. README.es.md is the Spanish course report; explain jargon there instead of translating it literally.
