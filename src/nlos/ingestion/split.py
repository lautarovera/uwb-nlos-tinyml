"""Reproducible stratified train/validation/test split of the eWINE samples.

The split is stratified by class (LOS/NLOS) and fully determined by the seed. Its
SHA-256 checksum over the index arrays identifies it, so two runs can be compared
and every experiment can record which split it used.

Usage::

    uv run python -m nlos.ingestion.split --seed 42   # writes data/processed/split_seed42.npz
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

from nlos.ingestion.reader import read_ewine

DEFAULT_SEED = 42
DEFAULT_FRACTIONS = (0.70, 0.15, 0.15)
MAX_CLASS_RATIO_GAP = 0.01  # HU1: subsets keep the class ratio within 1 percentage point


@dataclass(frozen=True)
class Split:
    """Sorted sample indices of each subset."""

    train: np.ndarray
    validation: np.ndarray
    test: np.ndarray

    @property
    def subsets(self) -> dict[str, np.ndarray]:
        return {"train": self.train, "validation": self.validation, "test": self.test}

    @property
    def checksum(self) -> str:
        digest = hashlib.sha256()
        for name, indices in self.subsets.items():
            digest.update(name.encode())
            digest.update(np.asarray(indices, dtype=np.int64).tobytes())
        return digest.hexdigest()

    def save(self, path: Path, seed: int) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, seed=seed, **self.subsets)

    @classmethod
    def load(cls, path: Path) -> Split:
        with np.load(path) as arrays:
            return cls(arrays["train"], arrays["validation"], arrays["test"])


def stratified_split(
    labels: np.ndarray,
    seed: int = DEFAULT_SEED,
    fractions: tuple[float, float, float] = DEFAULT_FRACTIONS,
) -> Split:
    train_fraction, validation_fraction, test_fraction = fractions
    if min(fractions) <= 0 or not np.isclose(sum(fractions), 1.0):
        raise ValueError(f"fractions must be positive and sum to 1, got {fractions}")

    indices = np.arange(len(labels))
    train, rest = train_test_split(
        indices, train_size=train_fraction, stratify=labels, random_state=seed
    )
    validation, test = train_test_split(
        rest,
        test_size=test_fraction / (validation_fraction + test_fraction),
        stratify=labels[rest],
        random_state=seed,
    )
    return Split(np.sort(train), np.sort(validation), np.sort(test))


def class_ratio_gaps(labels: np.ndarray, split: Split) -> dict[str, float]:
    """Absolute difference between each subset's NLOS ratio and the overall ratio."""
    overall = labels.mean()
    return {name: abs(labels[indices].mean() - overall) for name, indices in split.subsets.items()}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args(argv)

    labels = read_ewine(args.data_dir / "raw").label
    split = stratified_split(labels, seed=args.seed)
    output = args.data_dir / "processed" / f"split_seed{args.seed}.npz"
    split.save(output, seed=args.seed)

    gaps = class_ratio_gaps(labels, split)
    for name, indices in split.subsets.items():
        ratio = labels[indices].mean()
        print(f"{name:<10} {len(indices):>6} samples  NLOS ratio {ratio:.4f}  gap {gaps[name]:.4f}")
    print(f"checksum {split.checksum}")
    print(f"wrote {output}")

    if max(gaps.values()) > MAX_CLASS_RATIO_GAP:
        print(f"class ratio gap above {MAX_CLASS_RATIO_GAP}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
