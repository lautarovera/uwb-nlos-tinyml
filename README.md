# uwb-nlos-tinyml

**Compressing a UWB line-of-sight classifier until it fits a microcontroller.**

Ultra-wideband (UWB) ranging is accurate to a few centimetres, but only when
the direct path between the two radios is clear. When a wall or a body blocks
it, the radio still reports a distance, just a wrong one. Telling line-of-sight
(LoS) from non-line-of-sight (NLoS) frames lets an application discard or
correct those measurements.

This project trains a neural network that reads the **channel impulse response
(CIR)** of each frame and classifies it as LoS or NLoS. It then **compresses**
the network into an **int8 model** small and fast enough to run with
[LiteRT for Microcontrollers](https://github.com/tensorflow/tflite-micro) and
[CMSIS-NN](https://github.com/ARM-software/CMSIS-NN) on an **Arm Cortex-M33**
host, the NXP RW612, next to an NXP Trimension SR250 UWB radio.

> **Status:** work in progress. The data pipeline is in place; models, results
> and the Pareto front are added as the work advances.

## Why it is hard

- **Memory and compute:** the target is a Cortex-M33 at 260 MHz **without the
  DSP extension**, so CMSIS-NN runs its plain C kernels. The model file must
  stay under **64 kB**, and inference under **10 ms**.
- **The accuracy ceiling:** on the public eWINE dataset, published supervised
  models reach about 81-83 % accuracy, and models 25 times larger than ours do
  not do better. Compression has to keep that level.
- **A strong deterministic baseline:** a fixed 8 dB rule on the ratio between
  window energy and first-path energy needs no training and is hard to beat
  outside the training campaign.

## Approach

```text
eWINE CIR  ->  input contract  ->  uncompressed reference  ->  compression  ->  int8 .tflite  ->  target checks
(42k frames)   (first-path        (~232k parameters,          (architecture     (QAT, full        (size, MACs,
               window, noise-      ~10 M MACs)                 search, pruning,  integer)          arena, operator
               floor scaling)                                  distillation)                       coverage, Cortex-M33
                                                                                                   emulation)
```

Every result comes from one evaluator, never from hand calculation. For each
`.tflite` it reports:

| Stage | What it measures |
|---|---|
| Static | File size, MACs, activation peak and where it occurs |
| Quality | int8 F1, balanced accuracy, AUC and confusion matrix on a frozen test set |
| RW612 memory | Model in flash, tensor arena, code of the inference runtime from an Arm cross-build, stack |
| Target check | Every operator exists in LiteRT for Microcontrollers; which ones use CMSIS-NN; full int8 graph; outputs on an emulated Cortex-M33 match the PC |

## Targets

| Level | Model file | MACs | int8 F1 (eWINE test) |
|---|---:|---:|---:|
| Reference (uncompressed) | about 240 kB (int8) | about 10 M | to be measured |
| Bronze | ≤ 64 kB | to be set from the RW612 budget | ≥ 0.80 |
| Silver | to be set | to be set | ≥ 0.80 |
| Gold | to be set | to be set | ≥ 0.78 |

The levels follow the format of the course assignment and are finalized
together with the course staff. See [docs/PROPOSAL.md](docs/PROPOSAL.md).

## Results

*To be filled in: one row per compression step, with the evaluator output,
and a plot of F1 against the compression score.*

## Repository layout

| Folder | Content |
|---|---|
| `src/nlos/ingestion/` | eWINE download at a pinned commit, reader, reproducible split, data-quality report |
| `src/nlos/preprocessing/` | Chip-agnostic input contract: first-path detector, window, noise-floor scaling |
| `src/nlos/modeling/` | Reference model, compact models, training, pruning, distillation, QAT, export |
| `src/nlos/evaluation/` | The evaluator described above |
| `tests/` | Unit tests, mirroring `src/nlos/` |
| `firmware/` | Arm cross-build and Cortex-M33 emulation harness |
| `data/` | Dataset manifest (the data itself is not committed) |
| `reports/` | Generated reports and figures |
| `docs/` | Proposal and design notes |
| `notebooks/` | Exploratory analysis |

## Reproduce

The project uses [uv](https://docs.astral.sh/uv/) and Python 3.12.
Dependencies are pinned in `uv.lock`.

```bash
uv sync                                     # package + dev tools
uv sync --group train                       # add TensorFlow (training, quantization, conversion)
uv run python -m nlos.ingestion.download    # download and verify eWINE
uv run python -m nlos.ingestion.split       # seeded 70/15/15 split -> data/processed/
uv run python -m nlos.ingestion.quality     # data-quality report -> reports/
uv run ruff check .                         # lint
uv run pytest                               # tests
```

## Context

This repository is the final assignment of the **Embedded AI** course (CEIA,
FIUBA, Universidad de Buenos Aires). It is part of the author's master's thesis
on AI-based NLoS detection for UWB systems, and the code is shared with the
thesis project through the `nlos` package.

## Data

[eWINE UWB LOS/NLOS Data Set](https://github.com/ewine-project/UWB-LOS-NLOS-Data-Set)
by SensorLab, Jožef Stefan Institute, CC BY 4.0. It is downloaded, not
redistributed. See [data/README.md](data/README.md) for the citation.

## License

Apache License 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
