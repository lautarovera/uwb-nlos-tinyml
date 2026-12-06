# Firmware

Arm cross-build and Cortex-M33 emulation harness. It runs in GitHub Actions
(`.github/workflows/firmware.yml`) and can also run locally once the toolchain is
installed (see the main README).

| Path | Content |
|---|---|
| `nlos_inference/nlos_inference_test.cc` | LiteRT for Microcontrollers test: loads the deployed int8 model, registers only `CONV_2D`, `DEPTHWISE_CONV_2D`, `FULLY_CONNECTED` and `RESHAPE`, runs the stored test windows and compares every int8 output with the LiteRT interpreter on the PC. Prints the arena used, measured by TFLM's recording allocator |
| `nlos_inference/Makefile.inc` | Registers the test in the TFLM make build; the model and the vectors become C arrays through TFLM's `generate_cc_arrays.py` |
| `vectors/<level>/` | 64 int8 test windows and the PC's int8 outputs for `reports/models/<level>.tflite`, written by `python -m nlos.deployment.vectors` (committed: the CI has no dataset) |
| `run_qemu.sh` | Copies the example into a tflite-micro checkout, builds it for each level and runs it on QEMU |

## What the build is

- `TARGET=cortex_m_qemu TARGET_ARCH=cortex-m33+nodsp OPTIMIZED_KERNEL_DIR=cmsis_nn`:
  GCC for a Cortex-M33 **without the DSP extension**, as on the NXP RW612, so
  CMSIS-NN uses its plain C kernels.
- QEMU runs it in user mode (`qemu-arm -cpu cortex-m33`) with semihosting output.
  QEMU takes no `+nodsp` suffix; the compiler flag is what keeps DSP instructions out.
- `arm-none-eabi-size` gives flash (text + data) and static RAM (data + bss) of the
  whole test binary. That includes the test framework and the semihosting C
  library, so it is an upper bound of the application footprint.

## What it does not measure

Latency. QEMU does not model the RW612 pipeline, flash wait states or memory
timing, so it says nothing about milliseconds. The evaluator gives a hand estimate
from the MAC count; measuring on the board is out of scope for this assignment.

## Run locally

```bash
git clone https://github.com/tensorflow/tflite-micro.git tflm
git -C tflm checkout c30ea54c20a5ca2c0ac5d43280c61ceef78e7fb0
firmware/run_qemu.sh tflm firmware-out
uv run python -m nlos.evaluation.evaluate reports/models/gold.tflite --fast \
  --firmware-report firmware-out/gold/firmware-report.json
```
