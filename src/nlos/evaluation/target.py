"""Can the Cortex-M33 target run this graph?

Three checks on the ``.tflite``, before any hardware or emulator is involved:

1. Every operator is registered in LiteRT for Microcontrollers (TFLM).
2. Which operators have a CMSIS-NN kernel and which fall back to the TFLM reference
   kernel. Both run on the RW612; the costly ones should be CMSIS-NN.
3. The graph is fully int8: int8 input and output, symmetric per-channel int8 weights,
   no float tensors and no QUANTIZE/DEQUANTIZE inside the graph.

The operator lists are pinned to tflite-micro commit ``TFLM_COMMIT``
(``micro_mutable_op_resolver.h`` and ``kernels/cmsis_nn``). The firmware build in CI
is the final check: it compiles a resolver with exactly these operators.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from nlos.evaluation import interpreter as litert

TFLM_COMMIT = "c30ea54c20a5ca2c0ac5d43280c61ceef78e7fb0"

TFLM_BUILTINS = frozenset(
    """ABS ADD ADD_N ARG_MAX ARG_MIN ASSIGN_VARIABLE AVERAGE_POOL_2D BATCH_MATMUL
    BATCH_TO_SPACE_ND BROADCAST_ARGS BROADCAST_TO CALL_ONCE CAST CEIL CIRCULAR_BUFFER
    CONCATENATION CONV_2D COS CUMSUM DEPTHWISE_CONV_2D DEPTH_TO_SPACE DEQUANTIZE
    DETECTION_POSTPROCESS DIV ELU EMBEDDING_LOOKUP EQUAL ETHOS_U EXP EXPAND_DIMS FILL
    FLOOR FLOOR_DIV FLOOR_MOD FULLY_CONNECTED GATHER GATHER_ND GREATER GREATER_EQUAL
    HARD_SWISH IF L2_NORMALIZATION L2_POOL_2D LEAKY_RELU LESS LESS_EQUAL LOG LOGICAL_AND
    LOGICAL_NOT LOGICAL_OR LOGISTIC LOG_SOFTMAX MAXIMUM MAX_POOL_2D MEAN MINIMUM
    MIRROR_PAD MUL NEG NOT_EQUAL PACK PAD PADV2 PRELU QUANTIZE READ_VARIABLE REDUCE_MAX
    RELU RELU6 RESHAPE RESIZE_BILINEAR RESIZE_NEAREST_NEIGHBOR REVERSE_V2 ROUND RSQRT
    SELECT_V2 SHAPE SIN SLICE SOFTMAX SPACE_TO_BATCH_ND SPACE_TO_DEPTH SPLIT SPLIT_V
    SQRT SQUARE SQUARED_DIFFERENCE SQUEEZE STRIDED_SLICE SUB SUM SVDF TANH TRANSPOSE
    TRANSPOSE_CONV UNIDIRECTIONAL_SEQUENCE_LSTM UNPACK VAR_HANDLE WHILE ZEROS_LIKE""".split()
)

CMSIS_NN_KERNELS = frozenset(
    """ADD AVERAGE_POOL_2D BATCH_MATMUL CONV_2D DEPTHWISE_CONV_2D FULLY_CONNECTED
    MAXIMUM MAX_POOL_2D MINIMUM MUL PAD SOFTMAX SVDF TRANSPOSE TRANSPOSE_CONV
    UNIDIRECTIONAL_SEQUENCE_LSTM""".split()
)

_WEIGHTED_OPS = frozenset({"CONV_2D", "DEPTHWISE_CONV_2D", "FULLY_CONNECTED"})


@dataclass(frozen=True)
class TargetReport:
    ops: tuple[str, ...]
    unsupported_ops: tuple[str, ...]
    cmsis_nn_ops: tuple[str, ...]
    reference_kernel_ops: tuple[str, ...]
    int8_issues: tuple[str, ...] = field(default_factory=tuple)

    @property
    def runs_on_tflm(self) -> bool:
        return not self.unsupported_ops

    @property
    def fully_int8(self) -> bool:
        return not self.int8_issues


def _weight_issues(op_name: str, weight: dict) -> list[str]:
    """Weights must be symmetric int8; convolutions must also be quantized per channel."""
    q = weight["quantization_parameters"]
    if np.dtype(weight["dtype"]) != np.int8:
        return [f"{op_name} weights are {np.dtype(weight['dtype']).name}"]
    if np.any(q["zero_points"] != 0):
        return [f"{op_name} weights are not symmetric"]
    channels = {"CONV_2D": weight["shape"][0], "DEPTHWISE_CONV_2D": weight["shape"][-1]}
    if op_name in channels and channels[op_name] > 1 and len(q["scales"]) != channels[op_name]:
        return [f"{op_name} weights are per-tensor, not per-channel"]
    return []


def _int8_issues(model: bytes) -> list[str]:
    interp = litert.load(model)
    tensors = litert.tensors(interp)
    issues = []
    for d in interp.get_input_details() + interp.get_output_details():
        if d["dtype"] != np.int8:
            issues.append(f"model I/O tensor '{d['name']}' is {np.dtype(d['dtype']).name}")
    for op in litert.ops(interp):
        name = op["op_name"]
        if name in ("QUANTIZE", "DEQUANTIZE"):
            issues.append(f"{name} inside the graph")
        for t in list(op["inputs"]) + list(op["outputs"]):
            if t >= 0 and np.dtype(tensors[t]["dtype"]) == np.float32:
                issues.append(f"float32 tensor '{tensors[t]['name']}' in {name}")
        if name in _WEIGHTED_OPS:
            issues += _weight_issues(name, tensors[op["inputs"][1]])
    return sorted(set(issues))


def target_report(model: bytes) -> TargetReport:
    names = tuple(op["op_name"] for op in litert.ops(litert.load(model)))
    unique = sorted(set(names))
    return TargetReport(
        ops=names,
        unsupported_ops=tuple(op for op in unique if op not in TFLM_BUILTINS),
        cmsis_nn_ops=tuple(op for op in unique if op in CMSIS_NN_KERNELS),
        reference_kernel_ops=tuple(
            op for op in unique if op in TFLM_BUILTINS and op not in CMSIS_NN_KERNELS
        ),
        int8_issues=tuple(_int8_issues(model)),
    )
