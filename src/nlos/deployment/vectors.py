"""Test vectors for the firmware harness: int8 test windows and the PC's int8 outputs.

Usage::

    uv run python -m nlos.deployment.vectors reports/models/gold.tflite firmware/vectors/gold

Writes ``nlos_inputs_int8.csv`` and ``nlos_expected_int8.csv`` (one line each, the
format of TFLM's ``generate_cc_arrays.py``). They are committed because the CI has no
access to the dataset; the CI copies them, with the model, into the TFLM example.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from nlos.evaluation import interpreter as litert
from nlos.preprocessing.dataset import load_subsets

# Operators registered by firmware/nlos_inference/nlos_inference_test.cc.
FIRMWARE_OPS = frozenset({"CONV_2D", "DEPTHWISE_CONV_2D", "FULLY_CONNECTED", "RESHAPE"})
DEFAULT_SAMPLES = 64
SAMPLE_SEED = 0


def check_firmware_ops(model: bytes) -> None:
    """Fail early if the model needs an operator the firmware does not register."""
    missing = {op["op_name"] for op in litert.ops(litert.load(model))} - FIRMWARE_OPS
    if missing:
        raise ValueError(f"operators not registered in the firmware: {sorted(missing)}")


def int8_vectors(model: bytes, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Quantized inputs [n, length] and the int8 output of the PC interpreter [n]."""
    interp = litert.load(model)
    inp, out = interp.get_input_details()[0], interp.get_output_details()[0]
    scale, zero = inp["quantization"]
    inputs = np.clip(np.round(x / scale + zero), -128, 127).astype(np.int8)
    expected = np.empty(len(x), dtype=np.int8)
    for i, window in enumerate(inputs):
        interp.set_tensor(inp["index"], window.reshape(inp["shape"]))
        interp.invoke()
        expected[i] = interp.get_tensor(out["index"]).reshape(-1)[0]
    return inputs, expected


def _write_csv_line(path: Path, values: np.ndarray) -> None:
    path.write_text(",".join(str(int(v)) for v in values.reshape(-1)) + "\n")


def export_vectors(
    model_path: Path,
    out_dir: Path,
    samples: int = DEFAULT_SAMPLES,
    data_dir: Path = Path("data"),
) -> None:
    model = model_path.read_bytes()
    check_firmware_ops(model)
    test = load_subsets(data_dir)["test"]
    chosen = np.random.default_rng(SAMPLE_SEED).choice(len(test.y), samples, replace=False)
    inputs, expected = int8_vectors(model, test.x[np.sort(chosen)])
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_csv_line(out_dir / "nlos_inputs_int8.csv", inputs)
    _write_csv_line(out_dir / "nlos_expected_int8.csv", expected)
    print(f"{samples} test windows of length {inputs.shape[1]} written to {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("model", type=Path)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--samples", type=int, default=DEFAULT_SAMPLES)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args()
    export_vectors(args.model, args.out_dir, args.samples, args.data_dir)


if __name__ == "__main__":
    main()
