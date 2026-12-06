"""Model-ready eWINE subsets: contract inputs, features and labels per split.

The first call reads the raw CSVs and caches the result in ``data/processed/``; later
calls load the cache. The cache name records the contract and the split checksum.
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from nlos.ingestion.reader import read_ewine
from nlos.ingestion.split import DEFAULT_SEED, Split, stratified_split
from nlos.preprocessing.contract import DEFAULT_CONTRACT, InputContract, build_inputs
from nlos.preprocessing.features import channel_features

SUBSETS = ("train", "validation", "test")


@dataclass(frozen=True)
class Subset:
    x: np.ndarray  # contract windows, float32 [n, length]
    features: np.ndarray  # channel features, float32 [n, 6]
    y: np.ndarray  # 1 = NLOS, int8 [n]


def _load_split(data_dir: Path, labels: np.ndarray, seed: int) -> Split:
    path = data_dir / "processed" / f"split_seed{seed}.npz"
    if path.exists():
        return Split.load(path)
    return stratified_split(labels, seed=seed)


def _cache_path(data_dir: Path, contract: InputContract, split: Split) -> Path:
    key = hashlib.sha256(f"{asdict(contract)}{split.checksum}".encode()).hexdigest()[:12]
    return data_dir / "processed" / f"inputs_{key}.npz"


def load_subsets(
    data_dir: Path = Path("data"),
    contract: InputContract = DEFAULT_CONTRACT,
    seed: int = DEFAULT_SEED,
) -> dict[str, Subset]:
    """Train, validation and test subsets for the given contract and split seed."""
    data = read_ewine(data_dir / "raw")
    split = _load_split(data_dir, data.label, seed)
    cache = _cache_path(data_dir, contract, split)
    if cache.exists():
        stored = np.load(cache)
        x, features = stored["x"], stored["features"]
    else:
        x, _ = build_inputs(data.cir, contract)
        features = channel_features(x, contract)
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, x=x, features=features)
    indices = split.subsets
    return {
        name: Subset(
            x=x[indices[name]], features=features[indices[name]], y=data.label[indices[name]]
        )
        for name in SUBSETS
    }
