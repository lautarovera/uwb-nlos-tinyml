# Proposal: Embedded AI final assignment

Own-problem alternative to the course's CIFAR-100 compression competition,
based on the author's master's thesis. Final submission: 16 December 2026.
Presentation and defense: 17 December 2026.

## Scope

In scope:

- **Architecture:** an uncompressed reference model and a family of compact 1D CNNs.
- **Training** on the eWINE dataset with a fixed, stratified 70/15/15 split (seed 42).
- **Comparison with baselines:** the uncompressed reference and two task baselines,
  the fixed 8 dB rule and logistic regression on channel features.
- **Compression:** architecture search under a MAC and memory budget, structured
  channel pruning, knowledge distillation from the reference, and int8 quantization
  (post-training and quantization-aware training, compared).
- **Model selection** on the validation set only; the test set is used once, for
  the final evaluation.
- **Deployment preparation** for LiteRT for Microcontrollers: int8 `.tflite`,
  RW612 memory budget from an Arm cross-build, operator and CMSIS-NN coverage, and
  execution on an emulated Cortex-M33 with output parity against the PC.

Out of scope: running and timing the model on a physical board.

## How it maps to the assignment statement

| Assignment requirement | How this proposal meets it |
|---|---|
| Compress a model with course techniques | Reference of about 237k parameters and 4.4 M MACs compressed with search, pruning, distillation and QAT |
| Metrics computed by a tool, never by hand | `nlos.evaluation`: size, MACs, activation peak, arena, int8 quality, operator check |
| Levels and a Pareto front | Bronze, Silver and Gold rows derived from declared RW612 budgets (see [Levels](#levels-decision-and-rationale)) and a plot of F1 against ½·size/size_ref + ½·MACs/MACs_ref |
| Deployment or hardware benchmark, if possible | Arm cross-build and Cortex-M33 emulation without a board; board latency stays out of scope |
| Reproducibility | Pinned data and dependencies, seeded split and training, a single training command |
| Report showing the path | The repository README, with the evaluator output for each step |
| No test set for selection, no external data or pretrained weights | Selection on validation only; eWINE only |

## Levels: decision and rationale

The format comes from the assignment: three rows, each a point of the Pareto
front, and a model reaches a level only when it meets every column of the row.
Its graph must also run on LiteRT for Microcontrollers and be fully int8. The
values are stored in `src/nlos/evaluation/levels.json`.

| Level | Model file | Latency | MACs (derived) | Activation peak | F1 (test) |
|---|---:|---:|---:|---:|---:|
| Bronze | ≤ 64 kB | ≤ 10 ms | ≤ 216,666 | ≤ 16 kB | ≥ 0.80 |
| Silver | ≤ 32 kB | ≤ 5 ms | ≤ 108,333 | ≤ 8 kB | ≥ 0.80 |
| Gold | ≤ 16 kB | ≤ 2.5 ms | ≤ 54,166 | ≤ 4 kB | ≥ 0.78 |

Where each column comes from:

- **64 kB model file and 10 ms latency:** self-chosen budgets of the thesis
  plan. No product requirement or datasheet imposes them. Silver and Gold
  halve them twice.
- **MACs:** not chosen, but derived from the latency budget:
  `MACs = latency × 260 MHz / 12 cycles per MAC` (`level_limits()` in
  `nlos.evaluation.evaluate`). 260 MHz is the RW612 clock. 12 cycles per MAC is
  the pessimistic end of a 7-12 hand estimate for the CMSIS-NN plain C kernels on
  a Cortex-M33 without DSP, so a level holds without timing the board.
- **Activation peak:** a declared budget, halved like the model file. It is not
  an RW612 constraint: the RW612 has 960 KiB of application RAM.
- **F1 0.80:** the minimum quality of the thesis (ADR-007). Gold allows 2
  points less, as the assignment's Gold (Oro) row trades quality for cost.

**Revision.** The first run used rows with no stated origin (400k, 200k and
100k MACs, halvings of a guess), and its Bronze row missed the 10 ms budget at
12 cycles per MAC. The rows were replaced by the ones above before the second
run. The change follows from the latency budget, not from test results; model
selection stays on validation only.

## Main risk (resolved)

Quantization-aware training with TensorFlow 2.21 and Keras 3: the TensorFlow
Model Optimization Toolkit still relies on `tf_keras` (Keras 2). The spike at the
start settled it:

- **Route taken:** TensorFlow 2.21 with `tf_keras` 2.21 and
  `tensorflow-model-optimization` 0.8.1, run with `TF_USE_LEGACY_KERAS=1`
  (set in `nlos.modeling.keras`). PyTorch was not needed.
- **Constraint found:** the toolkit does not quantize `Conv1D`. The models
  therefore use `Conv2D` with `(1, k)` kernels on `[1, L, 1]` inputs; the
  `.tflite` graph is the same `CONV_2D` that LiteRT for Microcontrollers runs.
- **Conversion with a batch of one:** the converter is fed a concrete function
  with a fixed batch of 1, as on the microcontroller. This also lets the
  reference's bidirectional LSTM fuse into LiteRT LSTM operators.
- TensorFlow does not use the RTX 5080 of the development PC (the CUDA libraries
  are not installed); training runs on the CPU, which is enough for these sizes.

## Timeline

| Dates | Work |
|---|---|
| 30 Nov - 4 Dec | QAT spike, input contract, evaluator, baselines, reference model |
| 5 - 10 Dec | Compression steps, each measured with the evaluator |
| 11 - 14 Dec | Arm cross-build, Cortex-M33 emulation, operator coverage |
| 15 - 16 Dec | Report, figures, slides |
