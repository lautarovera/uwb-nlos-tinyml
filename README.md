# uwb-nlos-tinyml

**Compressing a UWB line-of-sight classifier until it fits a microcontroller.**

*[Leer en español](README.es.md): informe breve del trabajo.*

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

> **Status:** third complete run: levels derived from the latency budget, and a
> pruning sweep that shows how far the model can shrink. The Gold model is an
> 8.3 kB int8 file with 51k MACs and test F1 0.825, against 0.847 for a float
> reference 112 times larger. It runs on an emulated Cortex-M33 with the same
> decisions as the PC. It has not been measured on a board yet.

## Why it is hard

- **Memory and compute:** the target is a Cortex-M33 at 260 MHz **without the
  DSP extension**, so CMSIS-NN runs its plain C kernels. The model file must
  stay under **64 kB**, and inference under **10 ms**. Both are budgets the
  author chose for the thesis; no product requirement or datasheet imposes
  them.
- **The accuracy ceiling:** on the public eWINE dataset, with the
  vendor-independent input used here, models plateau around F1 0.83-0.85.
  Much larger models do not do much better.
- **A strong deterministic baseline:** a fixed 8 dB rule on the ratio between
  window energy and first-path energy needs no training. Any model has to
  beat it.

## Approach

```text
eWINE CIR  ->  input contract  ->  uncompressed reference  ->  compression  ->  int8 .tflite  ->  target checks
(42k frames)   (first-path        (CNN + BiLSTM + attention,  (architecture     (PTQ or QAT,      (size, MACs, arena,
               window, noise-      237k parameters,            search, pruning,  full integer)     operator coverage,
               floor scaling)      4.4 M MACs)                 distillation)                       Cortex-M33 emulation)
```

- **Data:** eWINE, 42,000 frames, split 70/15/15 (stratified, seed 42,
  checksum `dce5d40e…`). Models are selected on validation only. The test set
  is used once, for the final rows.
- **Input contract v0:** the model sees 152 CIR taps around the first path:
  10 before and 142 after. The first path comes from the project's own
  detector, not from vendor metadata. The taps are divided by 100 times the
  standard deviation of the noise.
- **Models:** `Conv2D` with `(1, k)` kernels on a `[1, 152, 1]` input. The
  TensorFlow Model Optimization Toolkit cannot quantize `Conv1D`, and the
  `.tflite` graph ends up as the same `CONV_2D` that the microcontroller runs.

Every number below comes from one evaluator, `nlos.evaluation.evaluate`, never
from hand calculation. For each `.tflite` it reports:

| Stage | What it measures |
|---|---|
| Static | File size, parameters, MACs, activation peak and the operator where it occurs |
| Quality | F1 (NLoS class), balanced accuracy, AUC and confusion matrix, with the LiteRT interpreter |
| Target check | Every operator exists in LiteRT for Microcontrollers; which ones use CMSIS-NN; full int8 graph |
| RW612 memory | Model against the 64 kB limit, and latency estimated from MACs (7-12 cycles per MAC at 260 MHz). From the CI firmware report: flash, RAM, measured arena and parity with the PC |

## Levels

The levels follow the format of the course assignment and are defined in
`src/nlos/evaluation/levels.json`. A model reaches a level when it meets every
column of that row, and its graph also runs on TFLM and is fully int8.

| Level | Model file | Latency | MACs (derived) | Activation peak | F1 (test) |
|---|---:|---:|---:|---:|---:|
| Bronze | ≤ 64 kB | ≤ 10 ms | ≤ 216,666 | ≤ 16 kB | ≥ 0.80 |
| Silver | ≤ 32 kB | ≤ 5 ms | ≤ 108,333 | ≤ 8 kB | ≥ 0.80 |
| Gold | ≤ 16 kB | ≤ 2.5 ms | ≤ 54,166 | ≤ 4 kB | ≥ 0.78 |

Where the values come from (details in
[docs/PROPOSAL.md](docs/PROPOSAL.md#levels-decision-and-rationale)):

- **64 kB and 10 ms** are self-chosen budgets; Silver and Gold halve them.
- **MACs** are derived, not chosen: latency × 260 MHz / 12 cycles per MAC, the
  pessimistic end of a 7-12 cycles per MAC estimate for CMSIS-NN without DSP.
- **Activation peak** is a declared budget, not an RW612 limit (960 KiB RAM).
- **F1 0.80** is the thesis minimum; Gold allows 2 points less.

Score = ½·size/size_ref + ½·MACs/MACs_ref. The float32 reference
(957,384 bytes, 4,406,208 MACs) scores 1; lower is better.

## Results

### Final models (test set, 3 seeds)

| Model | Technique | Size | Params | MACs | Peak | F1 | bacc | AUC | Score | Levels |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| B1 rule (8 dB) | fixed threshold | - | - | - | - | 0.683 | 0.689 | 0.746 | - | - |
| Logistic regression | 6 channel features | - | 7 | - | - | 0.731 | 0.743 | 0.822 | - | - |
| Reference, float32 | CNN + BiLSTM + attention | 935 kB | 237,828 | 4,406,208 | 38.0 kB | 0.847 | 0.852 | 0.924 | 1.000 | none |
| Reference, PTQ int8 | post-training quantization | 251 kB | 237,828 | 4,406,208 | 9.5 kB | 0.844 | 0.849 | 0.921 | 0.635 | none |
| **Bronze** | search + QAT | 12.5 kB | 6,433 | 164,768 | 2.4 kB | 0.821 ± 0.009 | 0.831 | 0.902 | 0.025 | Bronze |
| **Silver** | search + structured pruning (60 %) + PTQ | 9.6 kB | 3,444 | 73,017 | 1.4 kB | 0.827 ± 0.004 | 0.837 | 0.908 | 0.013 | Bronze, Silver |
| **Gold** | search + structured pruning (50 %) + PTQ | 8.3 kB | 2,449 | 51,008 | 1.2 kB | 0.825 ± 0.006 | 0.833 | 0.905 | 0.010 | Bronze, Silver, Gold |

- Silver and Gold are different models. Silver is the pruned model closest to
  its own MAC limit (73,017 of 108,333). On test it is 0.2 points above
  Gold, well inside the spread of three seeds: the extra 22k MACs buy no
  measurable quality.
- The reference rows use one seed.
- The baselines work on the same windows: B1 uses the first-path ratio, and
  logistic regression uses six features computed from the window.
- Raw results are in [reports/results/](reports/results/).

### Compression steps (validation set, one seed)

| Step | Best model | Size | MACs | F1 (val) |
|---|---|---:|---:|---:|
| Reference, float32 | CNN + BiLSTM + attention | 935 kB | 4,406,208 | 0.856 |
| Reference, PTQ int8 | same | 251 kB | 4,406,208 | 0.855 |
| Architecture search (16 configurations under 216,666 MACs), PTQ | `std_f16-32-32_k7-5-3` | 12.0 kB | 164,768 | 0.839 |
| QAT of the best search model per level | `std_f16-32-32_k7-5-3` | 12.6 kB | 164,768 | 0.843 |
| Distillation from the reference, PTQ | `std_f16-32-32_k7-5-3` | 11.9 kB | 164,768 | 0.835 |
| Structured L1 pruning, keep 60 % of the filters | from `std_f16-32-32-32_k7-5-3-3` | 9.6 kB | 73,017 | 0.842 |
| Structured L1 pruning, keep 50 % | same | 8.3 kB | 51,008 | 0.836 |
| Structured L1 pruning, keep 25 % | same | 5.7 kB | 13,856 | 0.824 |

![F1 on validation against the compression score](reports/pareto.png)

### How far can it be compressed (validation set, 3 seeds)

Pruning uses the filter criterion of Li et al.,
[Pruning Filters for Efficient ConvNets](https://arxiv.org/abs/1608.08710)
(ICLR 2017). In every layer it removes the filters with the smallest L1 norm,
the sum of their absolute weights. Their feature maps and the kernels of the
next layer that read them go too. The rest of the weights are kept, and the
model is fine-tuned once. Two choices differ from the paper:

- Every layer keeps the same fraction of its filters. The paper instead sets a
  fraction per layer from a sensitivity analysis.
- No layer goes below 4 filters. This floor is self-chosen.

The sweep prunes the same base model at eight keep ratios, with three seeds
each (the 100 % row is the unpruned base):

| Filters kept | MACs | Size | F1 (val), mean ± std |
|---:|---:|---:|---:|
| 100 % | 195,200 | 16.4 kB | 0.8415 ± 0.0042 |
| 70 % | 94,160 | 10.9 kB | 0.8408 ± 0.0012 |
| 60 % | 73,017 | 9.6 kB | 0.8421 ± 0.0004 |
| 50 % | 51,008 | 8.3 kB | 0.8375 ± 0.0042 |
| 40 % | 32,845 | 7.2 kB | 0.8257 ± 0.0007 |
| 30 % | 20,960 | 6.4 kB | 0.8238 ± 0.0051 |
| 25 % | 13,856 | 5.7 kB | 0.8206 ± 0.0026 |
| 20 % | 9,880 | 5.3 kB | 0.8123 ± 0.0016 |
| 10 % | 6,600 | 5.0 kB | 0.7954 ± 0.0085 |

![F1 on validation against MACs for each keep ratio](reports/pruning_curve.png)

Raw values are in
[reports/results/pruning_sweep.json](reports/results/pruning_sweep.json).

### Target checks (GitHub Actions, workflow `Firmware`)

The CI builds each model with LiteRT for Microcontrollers and CMSIS-NN for
`cortex-m33+nodsp`, then runs it on QEMU against 64 stored test windows per
level:

| Level | Arena (measured) | Parity with the PC | Test binary flash / RAM |
|---|---:|---|---:|
| Bronze | 4,516 B | 64/64 decisions, max diff 1 int8 step | 131,657 B / 68,552 B |
| Silver | 3,588 B | 64/64 decisions, max diff 0 | 128,697 B / 68,552 B |
| Gold | 3,124 B | 64/64 decisions, max diff 0 | 127,401 B / 68,552 B |

- **Kernels:** all three graphs use only `CONV_2D` and `FULLY_CONNECTED` on
  CMSIS-NN, and `RESHAPE` on the reference kernel.
- **Binary sizes:** they include the test framework, the semihosting C library
  and a 64 kB static arena. They are upper bounds, not the footprint of the
  final application.
- **Latency:** the RW612 estimate is 4.4-7.6 ms for Bronze, 2.0-3.4 ms for
  Silver and 1.4-2.4 ms for Gold. This is a hand estimate from the MACs; QEMU
  does not measure time.

### What worked and what did not

- **Architecture search did most of the work.** A plain 3-layer CNN keeps
  98 % of the reference validation F1 with 1/27 of its MACs.
- **Structured pruning gave the best trade-off.** Silver and Gold come from
  removing 40 % and 50 % of the filters of the widest standard searched model
  and fine-tuning it. The result has the same architecture as a searched model,
  but starting from the pruned weights gave 0.9 points more on validation than
  training it from scratch. On test, Gold matches Bronze with less than a third
  of its MACs.
- **There is room to compress further, up to a knee.** Validation F1 stays
  between 0.838 and 0.842 from 195k down to 51k MACs, a 3.8 times cut. The
  first clear loss is 1.2 points between 51k and 33k MACs. At 14k MACs F1 is
  0.821 and at 9.9k it is 0.812. At 6.6k MACs, where every layer is at the
  4-filter floor, it is 0.795, below the 0.80 minimum. The file stops
  shrinking at about 5 kB, so below 10k MACs the MACs fall faster than the
  size. The limits: validation only, only the filter count varies, and one
  architecture family.
- **QAT helped on validation, not on test.** It added 0.4 F1 points on
  validation to the largest compact model, so Bronze chose it with one seed.
  On test, with three seeds, it ends at the level of Silver and Gold with two
  to three times the MACs. The selection noise is about as large as the differences
  between the compact models.
- **Distillation did not help here.** Every distilled model landed 0.2-0.4
  points below the same model trained without distillation.
- **PTQ is almost free for these models.** Float and int8 F1 differ by less
  than 0.5 points on every searched model, the reference included.
- **The pipeline caught three bugs:**
  - The LiteRT LSTM keeps its state between calls. Without a reset before each
    window, the reference looked broken and predicted NLoS for every frame. The
    evaluator now resets the state before every window.
  - The reference's BiLSTM does not convert with a dynamic batch. Conversion
    now uses a fixed batch of one, as on the microcontroller.
  - The seed was set when training started, after the model had drawn its
    initial weights. Silver and Gold, with the same recipe and seeds, gave
    different test F1. The seed is now set before each model is built.

## Installing dependencies

### Python environment (all platforms)

1. Install [uv](https://docs.astral.sh/uv/):
   `curl -LsSf https://astral.sh/uv/install.sh | sh`. If Python 3.12 is
   missing, uv installs it.
2. Install the packages:

   ```bash
   uv sync                  # package, evaluator (LiteRT interpreter), pytest, ruff
   uv sync --group train    # adds TensorFlow 2.21, tf-keras and the Model Optimization Toolkit
   ```

The `train` group is needed only to train, quantize and convert models. The
evaluator runs without it.

**GPU (optional):** TensorFlow uses an NVIDIA GPU only with a matching driver
and the CUDA libraries, for example through the `tensorflow[and-cuda]` extra.
Without them, training runs on the CPU. The full pipeline took about 15
minutes on a 16-core PC.

### Arm toolchain and emulator (only to build the firmware locally)

The CI installs these on Ubuntu. On Ubuntu, Debian or WSL:

```bash
sudo apt-get update
sudo apt-get install -y gcc-arm-none-eabi libnewlib-arm-none-eabi qemu-user \
  make git python3-pil python3-numpy
```

On macOS or Windows:

- Get the Arm GNU Toolchain from
  [developer.arm.com](https://developer.arm.com/downloads/-/arm-gnu-toolchain-downloads).
- Get QEMU from [qemu.org](https://www.qemu.org/download/). QEMU user mode
  (`qemu-arm`) runs on Linux only, so on other systems use WSL or a container.

Fetch LiteRT for Microcontrollers at the commit pinned by the evaluator:

```bash
git clone https://github.com/tensorflow/tflite-micro.git tflm
git -C tflm checkout c30ea54c20a5ca2c0ac5d43280c61ceef78e7fb0
```

### Check your setup

```bash
uv run python -c "import ai_edge_litert; print('LiteRT ok')"
uv run --group train python -c "import tensorflow as tf; print(tf.__version__)"
arm-none-eabi-gcc --version | head -n 1
qemu-arm --version | head -n 1
uv run pytest
```

## Reproduce

```bash
uv run python -m nlos.ingestion.download          # download and verify eWINE
uv run python -m nlos.ingestion.split             # seeded 70/15/15 split -> data/processed/
uv run --group train python -m nlos.modeling.pipeline --stage all
                                                  # baselines, reference, search, compress, final
uv run python -m nlos.evaluation.evaluate reports/models/gold.tflite
uv run python -m nlos.evaluation.pareto           # reports/pareto.png
uv run python -m nlos.evaluation.pruning_curve    # reports/pruning_curve.png
uv run python -m nlos.deployment.vectors reports/models/gold.tflite firmware/vectors/gold
firmware/run_qemu.sh tflm firmware-out            # needs the Arm toolchain and QEMU
```

The stages can also run one at a time (`--stage reference`, and so on).
Training uses fixed seeds, but TensorFlow on CPU is not bit-exact across
machines, so expect small differences in the last digit.

## Repository layout

| Folder | Content |
|---|---|
| `src/nlos/ingestion/` | eWINE download at a pinned commit, reader, reproducible split, data-quality report |
| `src/nlos/preprocessing/` | Input contract (first-path detector, window, noise-floor scaling) and channel features |
| `src/nlos/modeling/` | Baselines, reference and compact models, training, pruning, distillation, PTQ and QAT, pipeline |
| `src/nlos/evaluation/` | The evaluator, levels, Pareto plot and pruning curve |
| `src/nlos/deployment/` | Test vectors for the firmware, and the firmware report |
| `firmware/` | LiteRT for Microcontrollers test, vectors per level, QEMU script |
| `tests/` | Unit tests, mirroring `src/nlos/` |
| `reports/` | Results (JSON), chosen models, Pareto plot, pruning curve, data-quality report |
| `data/` | Dataset manifest (the data itself is not committed) |
| `docs/` | Proposal |

## Context

This repository is the final assignment of the **Embedded AI** course (CEIA,
FIUBA, Universidad de Buenos Aires). It is part of the author's master's thesis
on AI-based NLoS detection for UWB systems. The thesis project shares this
code through the `nlos` package. See [docs/PROPOSAL.md](docs/PROPOSAL.md).

## Data

[eWINE UWB LOS/NLOS Data Set](https://github.com/ewine-project/UWB-LOS-NLOS-Data-Set)
by SensorLab, Jožef Stefan Institute, CC BY 4.0. It is downloaded, not
redistributed. The only parts of it in this repository are 64 quantized test
windows per level, in `firmware/vectors/`. See [data/README.md](data/README.md)
for the citation.

## License

Apache License 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
