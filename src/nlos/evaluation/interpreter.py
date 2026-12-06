"""LiteRT interpreter access without default delegates, so the graph is seen as written."""

from __future__ import annotations

from typing import Any

# The standalone LiteRT package: the evaluator runs without TensorFlow.
from ai_edge_litert.interpreter import Interpreter, OpResolverType


def load(model: bytes) -> Interpreter:
    interpreter = Interpreter(
        model_content=model,
        experimental_op_resolver_type=OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES,
    )
    interpreter.allocate_tensors()
    return interpreter


def ops(interpreter: Interpreter) -> list[dict[str, Any]]:
    """Operators in execution order: name, input and output tensor indices."""
    return interpreter._get_ops_details()  # noqa: SLF001 - no public API for the op list


def tensors(interpreter: Interpreter) -> dict[int, dict[str, Any]]:
    return {t["index"]: t for t in interpreter.get_tensor_details()}
