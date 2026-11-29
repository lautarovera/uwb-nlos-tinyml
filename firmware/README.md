# Firmware

Arm cross-build and emulation harness used by the evaluator. Planned contents:

- A minimal C/C++ application that links LiteRT for Microcontrollers, the
  CMSIS-NN kernels and an operator resolver holding only the model's operators,
  built with `arm-none-eabi-gcc -mcpu=cortex-m33+nodsp` (the NXP RW612 has no
  DSP extension).
- `arm-none-eabi-size` and the linker map give the flash and RAM footprint;
  `-fstack-usage` gives the stack of the inference call.
- The same build runs on an emulated Cortex-M33 (QEMU `mps2-an505`) on stored
  test vectors, and its outputs are compared with the LiteRT interpreter on the
  PC. Emulation checks that the graph runs on the target instruction set; it
  does not measure board latency.

Requirements: `gcc-arm-none-eabi` and `qemu-system-arm`.
