# LiteRT for Microcontrollers example: runs the deployed NLoS model on stored test
# vectors and compares its int8 outputs with the LiteRT interpreter on the PC.
# The CI copies this folder to tensorflow/lite/micro/examples/nlos_inference/ in a
# pinned tflite-micro checkout, and the model and vectors of one level into models/.

NLOS_INFERENCE_TEST_SRCS := \
$(TENSORFLOW_ROOT)tensorflow/lite/micro/examples/nlos_inference/nlos_inference_test.cc

NLOS_INFERENCE_GENERATOR_INPUTS := \
$(TENSORFLOW_ROOT)tensorflow/lite/micro/examples/nlos_inference/models/nlos_model.tflite \
$(TENSORFLOW_ROOT)tensorflow/lite/micro/examples/nlos_inference/models/nlos_inputs_int8.csv \
$(TENSORFLOW_ROOT)tensorflow/lite/micro/examples/nlos_inference/models/nlos_expected_int8.csv

$(eval $(call microlite_test,nlos_inference_test,\
$(NLOS_INFERENCE_TEST_SRCS),,$(NLOS_INFERENCE_GENERATOR_INPUTS)))
