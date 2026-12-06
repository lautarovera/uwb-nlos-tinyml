/* Copyright 2026 The uwb-nlos-tinyml authors. Licensed under the Apache License 2.0.

Runs the deployed int8 NLoS model with LiteRT for Microcontrollers on stored test
windows and checks it against the int8 outputs of the LiteRT interpreter on the PC.
The CMSIS-NN kernels may round differently from the PC reference kernels, so outputs
may differ by one quantization step; the LoS/NLoS decisions are reported as well.

Printed for the CI report: arena_used_bytes, samples, max_abs_diff, decisions_agree.
*/

#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "tensorflow/lite/micro/examples/nlos_inference/models/nlos_expected_int8_test_data.h"
#include "tensorflow/lite/micro/examples/nlos_inference/models/nlos_inputs_int8_test_data.h"
#include "tensorflow/lite/micro/examples/nlos_inference/models/nlos_model_model_data.h"
#include "tensorflow/lite/micro/micro_log.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/recording_micro_interpreter.h"
#include "tensorflow/lite/micro/testing/micro_test.h"

namespace {

// Every operator a compact model may use; the export script refuses any other.
using NlosOpResolver = tflite::MicroMutableOpResolver<4>;

// Upper bound only: the real use is printed by the recording allocator.
constexpr int kTensorArenaSize = 64 * 1024;
alignas(16) uint8_t tensor_arena[kTensorArenaSize];

// One int8 step of tolerance between CMSIS-NN and the PC reference kernels.
constexpr int kMaxAbsDiff = 1;

TfLiteStatus RegisterOps(NlosOpResolver& resolver) {
  TF_LITE_ENSURE_STATUS(resolver.AddConv2D());
  TF_LITE_ENSURE_STATUS(resolver.AddDepthwiseConv2D());
  TF_LITE_ENSURE_STATUS(resolver.AddFullyConnected());
  TF_LITE_ENSURE_STATUS(resolver.AddReshape());
  return kTfLiteOk;
}

}  // namespace

TF_LITE_MICRO_TESTS_BEGIN

TF_LITE_MICRO_TEST(NlosModelMatchesThePcInterpreter) {
  const tflite::Model* model = tflite::GetModel(g_nlos_model_model_data);
  TF_LITE_MICRO_EXPECT_EQ(static_cast<int>(model->version()), TFLITE_SCHEMA_VERSION);

  NlosOpResolver resolver;
  TF_LITE_MICRO_EXPECT_EQ(RegisterOps(resolver), kTfLiteOk);

  tflite::RecordingMicroInterpreter interpreter(model, resolver, tensor_arena,
                                                kTensorArenaSize);
  TF_LITE_MICRO_EXPECT_EQ(interpreter.AllocateTensors(), kTfLiteOk);

  TfLiteTensor* input = interpreter.input(0);
  TfLiteTensor* output = interpreter.output(0);
  TF_LITE_MICRO_EXPECT_EQ(input->type, kTfLiteInt8);
  TF_LITE_MICRO_EXPECT_EQ(output->type, kTfLiteInt8);

  const int length = static_cast<int>(input->bytes);
  const int samples = static_cast<int>(g_nlos_expected_int8_test_data_size);
  TF_LITE_MICRO_EXPECT_EQ(static_cast<int>(g_nlos_inputs_int8_test_data_size),
                          samples * length);

  // A logit above zero is NLoS; in int8 that is a value above the zero point.
  const int zero_point = output->params.zero_point;
  int max_abs_diff = 0;
  int decisions_agree = 0;
  for (int i = 0; i < samples; ++i) {
    std::memcpy(input->data.int8, &g_nlos_inputs_int8_test_data[i * length],
                length);
    TF_LITE_MICRO_EXPECT_EQ(interpreter.Invoke(), kTfLiteOk);
    const int actual = output->data.int8[0];
    const int expected = g_nlos_expected_int8_test_data[i];
    const int diff = std::abs(actual - expected);
    if (diff > max_abs_diff) {
      max_abs_diff = diff;
    }
    if ((actual > zero_point) == (expected > zero_point)) {
      ++decisions_agree;
    }
  }

  MicroPrintf("arena_used_bytes=%d",
              static_cast<int>(interpreter.arena_used_bytes()));
  MicroPrintf("samples=%d max_abs_diff=%d decisions_agree=%d", samples,
              max_abs_diff, decisions_agree);
  interpreter.GetMicroAllocator().PrintAllocations();

  TF_LITE_MICRO_EXPECT_LE(max_abs_diff, kMaxAbsDiff);
}

TF_LITE_MICRO_TESTS_END
