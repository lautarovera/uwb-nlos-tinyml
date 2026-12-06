"""Static metrics of a ``.tflite``: size, parameters, MACs and activation peak.

The definitions follow the course evaluator (``evaluar.py``):

- MACs count the convolutions and fully connected layers (and, for recurrent layers,
  their weight matrices once per time step).
- The activation peak walks the graph in execution order and adds, at each operator,
  the bytes of every tensor that is already produced and still needed later (the model
  input included) plus the outputs of that operator. Elementwise activations and
  reshapes reuse their input buffer, so they add nothing.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from nlos.evaluation import interpreter as litert

IN_PLACE_OPS = frozenset(
    {
        "RELU",
        "RELU6",
        "RELU_N1_TO_1",
        "LEAKY_RELU",
        "LOGISTIC",
        "TANH",
        "HARD_SWISH",
        "RESHAPE",
        "SQUEEZE",
        "EXPAND_DIMS",
    }
)


@dataclass(frozen=True)
class StaticMetrics:
    size_bytes: int
    params: int
    macs: int
    peak_bytes: int
    peak_op: str
    ops: tuple[str, ...]


def _nbytes(tensor: dict) -> int:
    return int(np.prod(tensor["shape"])) * np.dtype(tensor["dtype"]).itemsize


def _op_macs(name: str, outputs: list[dict], constants: list[dict]) -> int:
    out = outputs[0]["shape"]
    if name == "CONV_2D":
        cout, kh, kw, cin = constants[0]["shape"]
        return int(np.prod(out[:-1])) * cout * kh * kw * cin
    if name == "DEPTHWISE_CONV_2D":
        _, kh, kw, cout = constants[0]["shape"]
        return int(np.prod(out[:-1])) * cout * kh * kw
    if name == "FULLY_CONNECTED":
        units, depth = constants[0]["shape"]
        return int(np.prod(out[:-1])) * units * depth
    # Recurrent and other weighted ops: every 2-D weight matrix, once per time step.
    matrices = [c for c in constants if len(c["shape"]) == 2]
    steps = int(out[1]) if len(out) == 3 else 1
    return steps * sum(int(np.prod(c["shape"])) for c in matrices)


def static_metrics(model: bytes) -> StaticMetrics:
    interp = litert.load(model)
    tensors = litert.tensors(interp)
    operators = litert.ops(interp)
    model_inputs = {d["index"] for d in interp.get_input_details()}
    model_outputs = {d["index"] for d in interp.get_output_details()}
    produced = model_inputs | {t for op in operators for t in op["outputs"]}
    constant_ids = {t for op in operators for t in op["inputs"] if t >= 0 and t not in produced}

    # Map each activation tensor to the buffer it occupies (in-place ops share it).
    buffer_of: dict[int, int] = {t: t for t in model_inputs}
    for op in operators:
        runtime_inputs = [t for t in op["inputs"] if t in buffer_of]
        for t in op["outputs"]:
            in_place = op["op_name"] in IN_PLACE_OPS and runtime_inputs
            buffer_of[t] = buffer_of[runtime_inputs[0]] if in_place else t
    last_use: dict[int, int] = {}
    for i, op in enumerate(operators):
        for t in op["inputs"]:
            if t in buffer_of:
                last_use[buffer_of[t]] = i
    for t in model_outputs:
        last_use[buffer_of[t]] = len(operators)

    macs, peak, peak_op, born = 0, 0, "", {buffer_of[t]: -1 for t in model_inputs}
    for i, op in enumerate(operators):
        constants = [tensors[t] for t in op["inputs"] if t in constant_ids]
        macs += int(_op_macs(op["op_name"], [tensors[t] for t in op["outputs"]], constants))
        for t in op["outputs"]:
            born.setdefault(buffer_of[t], i)
        live = {b for b, start in born.items() if start <= i and last_use.get(b, start) >= i}
        total = sum(_nbytes(tensors[b]) for b in live)
        if total > peak:
            peak, peak_op = total, f"{op['op_name']} (op {i})"

    # Counted per use: the converter may share identical constants (e.g. zero biases).
    params = sum(
        int(np.prod(tensors[t]["shape"]))
        for op in operators
        if op["op_name"] not in IN_PLACE_OPS
        for t in op["inputs"]
        if t in constant_ids
    )
    names = tuple(op["op_name"] for op in operators)
    return StaticMetrics(len(model), params, macs, peak, peak_op, names)
