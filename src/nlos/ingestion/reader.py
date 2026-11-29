"""Read the seven eWINE CSV files into labeled CIR arrays.

The reader only parses and validates: it does not normalize the CIR (division by
RXPACC, alignment and scaling belong to the preprocessing stage). Columns are
always accessed by name, never by position.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from nlos.ingestion.schema import (
    CIR_COLUMNS,
    EXPECTED_COLUMNS,
    FILE_NAMES,
    LABEL_COLUMN,
    METADATA_COLUMNS,
)

SOURCE_PART_COLUMN = "source_part"


class DatasetFormatError(Exception):
    """The eWINE files are missing or do not have the expected layout."""


@dataclass(frozen=True)
class EwineData:
    """eWINE samples in file order.

    cir: CIR magnitude, shape (n_samples, 1016), float32, as stored (not normalized).
    label: 1 for NLOS, 0 for LOS, shape (n_samples,), int8.
    metadata: the 14 non-label metadata columns plus ``source_part`` (1..7).
    """

    cir: np.ndarray
    label: np.ndarray
    metadata: pd.DataFrame

    def __len__(self) -> int:
        return len(self.label)


def read_ewine(raw_dir: Path) -> EwineData:
    missing = [name for name in FILE_NAMES if not (raw_dir / name).is_file()]
    if missing:
        raise DatasetFormatError(f"missing eWINE files in {raw_dir}: {', '.join(missing)}")

    frames = [_read_part(raw_dir / name) for name in FILE_NAMES]
    data = pd.concat(frames, ignore_index=True)
    metadata = data[list(METADATA_COLUMNS[1:])].copy()
    metadata[SOURCE_PART_COLUMN] = np.repeat(
        np.arange(1, len(frames) + 1, dtype=np.int8), [len(frame) for frame in frames]
    )
    return EwineData(
        cir=data[list(CIR_COLUMNS)].to_numpy(dtype=np.float32),
        label=_parse_label(data[LABEL_COLUMN]),
        metadata=metadata,
    )


def _read_part(path: Path) -> pd.DataFrame:
    header = pd.read_csv(path, nrows=0).columns
    if len(header) != len(EXPECTED_COLUMNS):
        raise DatasetFormatError(
            f"{path.name}: expected {len(EXPECTED_COLUMNS)} columns, found {len(header)}"
        )
    unexpected = [name for name, want in zip(header, EXPECTED_COLUMNS, strict=True) if name != want]
    if unexpected:
        raise DatasetFormatError(f"{path.name}: unexpected column names {unexpected[:5]}")
    return pd.read_csv(path, dtype=np.float32)


def _parse_label(column: pd.Series) -> np.ndarray:
    invalid = ~column.isin([0.0, 1.0])
    if invalid.any():
        raise DatasetFormatError(
            f"{LABEL_COLUMN} must be 0 or 1; found {column[invalid].unique()[:5]}"
        )
    return column.to_numpy(dtype=np.int8)
