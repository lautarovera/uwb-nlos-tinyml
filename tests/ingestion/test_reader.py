from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nlos.ingestion.reader import SOURCE_PART_COLUMN, DatasetFormatError, read_ewine
from nlos.ingestion.schema import CIR_LENGTH, EXPECTED_COLUMNS, FILE_NAMES

ROWS_PER_PART = 4


def synthetic_part(part: int, rows: int = ROWS_PER_PART) -> pd.DataFrame:
    """Rows with the real eWINE column layout; label alternates, CIR encodes (part, row)."""
    values = np.zeros((rows, len(EXPECTED_COLUMNS)))
    values[:, 0] = np.arange(rows) % 2
    values[:, 15:] = part * 1000 + np.arange(rows)[:, None]
    return pd.DataFrame(values, columns=EXPECTED_COLUMNS)


def write_synthetic_dataset(raw_dir: Path) -> None:
    for part, name in enumerate(FILE_NAMES, start=1):
        synthetic_part(part).to_csv(raw_dir / name, index=False, float_format="%.2f")


def test_reads_all_parts_with_expected_shapes_and_types(tmp_path: Path) -> None:
    write_synthetic_dataset(tmp_path)

    data = read_ewine(tmp_path)

    n_samples = ROWS_PER_PART * len(FILE_NAMES)
    assert len(data) == n_samples
    assert data.cir.shape == (n_samples, CIR_LENGTH)
    assert data.cir.dtype == np.float32
    assert data.label.dtype == np.int8
    assert set(data.label) == {0, 1}
    assert "NLOS" not in data.metadata.columns
    assert len(data.metadata.columns) == 15


def test_keeps_file_order_and_records_source_part(tmp_path: Path) -> None:
    write_synthetic_dataset(tmp_path)

    data = read_ewine(tmp_path)

    expected_parts = np.repeat(np.arange(1, len(FILE_NAMES) + 1), ROWS_PER_PART)
    np.testing.assert_array_equal(data.metadata[SOURCE_PART_COLUMN], expected_parts)
    assert data.cir[ROWS_PER_PART, 0] == 2000.0  # first row of part 2


def test_aborts_when_a_file_is_missing(tmp_path: Path) -> None:
    write_synthetic_dataset(tmp_path)
    (tmp_path / FILE_NAMES[4]).unlink()

    with pytest.raises(DatasetFormatError, match=f"missing eWINE files.*{FILE_NAMES[4]}"):
        read_ewine(tmp_path)


def test_aborts_on_unexpected_column_count(tmp_path: Path) -> None:
    write_synthetic_dataset(tmp_path)
    synthetic_part(3).iloc[:, :-1].to_csv(tmp_path / FILE_NAMES[2], index=False)

    with pytest.raises(DatasetFormatError, match=f"{FILE_NAMES[2]}: expected 1031 columns"):
        read_ewine(tmp_path)


def test_aborts_on_unexpected_column_name(tmp_path: Path) -> None:
    write_synthetic_dataset(tmp_path)
    synthetic_part(1).rename(columns={"RXPACC": "RX_PACC"}).to_csv(
        tmp_path / FILE_NAMES[0], index=False
    )

    with pytest.raises(DatasetFormatError, match="unexpected column names.*RX_PACC"):
        read_ewine(tmp_path)


def test_aborts_on_invalid_label(tmp_path: Path) -> None:
    write_synthetic_dataset(tmp_path)
    broken = synthetic_part(6)
    broken.loc[0, "NLOS"] = 2
    broken.to_csv(tmp_path / FILE_NAMES[5], index=False)

    with pytest.raises(DatasetFormatError, match="NLOS must be 0 or 1"):
        read_ewine(tmp_path)
