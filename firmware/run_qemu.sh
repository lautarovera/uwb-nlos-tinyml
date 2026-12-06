#!/usr/bin/env bash
# Cross-builds the NLoS inference test for every level in firmware/vectors/ and runs it
# on an emulated Cortex-M33. Writes <out>/<level>/{qemu.log,size.txt,firmware-report.json}.
#
# Usage: firmware/run_qemu.sh <tflite-micro checkout> <out dir>
# Needs arm-none-eabi-gcc (with newlib) and qemu-arm on the PATH; see the README.
#
# The code is built for cortex-m33+nodsp, as the NXP RW612 has no DSP extension, so
# CMSIS-NN uses its plain C kernels. QEMU is started as -cpu cortex-m33 because it
# takes no feature suffix; the compiler flag is what keeps DSP instructions out.
set -euo pipefail

TFLM=$(realpath "$1")
OUT=$(realpath -m "$2")
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
EXAMPLE="$TFLM/tensorflow/lite/micro/examples/nlos_inference"
MAKE_ARGS=(
  -f tensorflow/lite/micro/tools/make/Makefile
  TARGET=cortex_m_qemu
  TARGET_ARCH=cortex-m33+nodsp
  OPTIMIZED_KERNEL_DIR=cmsis_nn
)

rm -rf "$EXAMPLE"
mkdir -p "$EXAMPLE/models"
cp "$REPO/firmware/nlos_inference/Makefile.inc" "$REPO/firmware/nlos_inference/nlos_inference_test.cc" "$EXAMPLE/"

failed=0
for vectors in "$REPO"/firmware/vectors/*/; do
  level=$(basename "$vectors")
  mkdir -p "$OUT/$level"
  cp "$REPO/reports/models/$level.tflite" "$EXAMPLE/models/nlos_model.tflite"
  cp "$vectors"/nlos_*_int8.csv "$EXAMPLE/models/"

  echo "::group::build $level"
  (cd "$TFLM" && make "${MAKE_ARGS[@]}" -j"$(nproc)" nlos_inference_test)
  echo "::endgroup::"
  binary=$(find "$TFLM/gen" -path "*cortex_m_qemu*" -type f -name nlos_inference_test | head -n 1)

  arm-none-eabi-size "$binary" | tee "$OUT/$level/size.txt"
  qemu-arm -cpu cortex-m33 "$binary" 2>&1 | tee "$OUT/$level/qemu.log" || true
  PYTHONPATH="$REPO/src" python3 -m nlos.deployment.firmware_report --level "$level" \
    --log "$OUT/$level/qemu.log" --size "$OUT/$level/size.txt" \
    --out "$OUT/$level/firmware-report.json"
  grep -q "~~~ALL TESTS PASSED~~~" "$OUT/$level/qemu.log" || failed=1
done
exit "$failed"
