"""Classification quality of a ``.tflite`` run with the LiteRT interpreter."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, roc_auc_score

from nlos.evaluation import interpreter as litert


@dataclass(frozen=True)
class Quality:
    f1: float
    balanced_accuracy: float
    auc: float
    confusion: tuple[tuple[int, int], tuple[int, int]]  # rows: true LoS, NLoS


def score_metrics(y: np.ndarray, scores: np.ndarray) -> Quality:
    """Metrics for decision scores where NLoS means ``score > 0``."""
    predicted = (scores > 0).astype(int)
    matrix = confusion_matrix(y, predicted, labels=[0, 1])
    return Quality(
        f1=float(f1_score(y, predicted)),
        balanced_accuracy=float(balanced_accuracy_score(y, predicted)),
        auc=float(roc_auc_score(y, scores)),
        confusion=tuple(tuple(int(v) for v in row) for row in matrix),
    )


def tflite_logits(model: bytes, x: np.ndarray) -> np.ndarray:
    """Output logits for windows ``x`` [n, length], dequantized when the model is int8."""
    interp = litert.load(model)
    inp, out = interp.get_input_details()[0], interp.get_output_details()[0]
    in_scale, in_zero = inp["quantization"]
    out_scale, out_zero = out["quantization"]
    samples = x[:, None, :, None].astype(np.float32)
    if inp["dtype"] == np.int8:
        samples = np.clip(np.round(samples / in_scale + in_zero), -128, 127).astype(np.int8)
    logits = np.empty(len(x), dtype=np.float32)
    for i, sample in enumerate(samples):
        # LSTM operators keep their state in variable tensors: every window starts clean.
        interp.reset_all_variables()
        interp.set_tensor(inp["index"], sample[None])
        interp.invoke()
        value = interp.get_tensor(out["index"]).reshape(-1)[0]
        logits[i] = (float(value) - out_zero) * out_scale if out["dtype"] == np.int8 else value
    return logits


def tflite_quality(model: bytes, x: np.ndarray, y: np.ndarray) -> Quality:
    return score_metrics(y, tflite_logits(model, x))
