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
| Levels and a Pareto front | Bronze, Silver and Gold rows (proposed; to agree with the staff) and a plot of F1 against ½·size/size_ref + ½·MACs/MACs_ref |
| Deployment or hardware benchmark, if possible | Arm cross-build and Cortex-M33 emulation without a board; board latency stays out of scope |
| Reproducibility | Pinned data and dependencies, seeded split and training, a single training command |
| Report showing the path | The repository README, with the evaluator output for each step |
| No test set for selection, no external data or pretrained weights | Selection on validation only; eWINE only |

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
