import numpy as np
import pandas as pd
import pytest

from nlos.ingestion.download import Manifest
from nlos.ingestion.quality import (
    SAMPLES_PER_PART,
    label_by_config,
    per_part_summary,
    render_markdown,
    run_checks,
)
from nlos.ingestion.reader import SOURCE_PART_COLUMN, EwineData
from nlos.ingestion.schema import CIR_LENGTH, FILE_NAMES, METADATA_COLUMNS

N_PARTS = len(FILE_NAMES)


def clean_data() -> EwineData:
    """A dataset that passes every check: balanced, unique rows, valid metadata."""
    n = SAMPLES_PER_PART * N_PARTS
    rng = np.random.default_rng(0)
    metadata = pd.DataFrame(
        {name: np.ones(n) for name in METADATA_COLUMNS[1:]}, dtype=np.float32
    ).assign(
        FP_IDX=np.float32(745),
        RXPACC=np.float32(512),
        CH=np.float32(2),
        PRFR=np.float32(64),
        BITRATE=np.float32(110),
        PREAM_LEN=np.float32(1024),
        FRAME_LEN=np.float32(27),
    )
    metadata[SOURCE_PART_COLUMN] = np.repeat(
        np.arange(1, N_PARTS + 1, dtype=np.int8), SAMPLES_PER_PART
    )
    return EwineData(
        cir=rng.random((n, CIR_LENGTH), dtype=np.float32),
        label=(np.arange(n) % 2).astype(np.int8),
        metadata=metadata,
    )


def failed(data: EwineData) -> set[str]:
    return {check.name for check in run_checks(data) if not check.passed}


def test_clean_dataset_passes_every_check() -> None:
    assert failed(clean_data()) == set()


def test_detects_duplicate_samples() -> None:
    data = clean_data()
    data.cir[1] = data.cir[3]  # rows 1 and 3 share the label, so they become identical

    assert failed(data) == {"no duplicate samples"}


def test_detects_non_finite_values() -> None:
    data = clean_data()
    data.cir[10, 5] = np.nan

    assert "no NaN or infinite values" in failed(data)


def test_detects_zero_rxpacc() -> None:
    data = clean_data()
    data.metadata.loc[7, "RXPACC"] = 0

    assert failed(data) == {"RXPACC > 0 (safe to divide the CIR by it)"}


@pytest.mark.parametrize("fp_idx", [745.5, -1, CIR_LENGTH])
def test_detects_invalid_first_path_index(fp_idx: float) -> None:
    data = clean_data()
    data.metadata.loc[0, "FP_IDX"] = fp_idx

    assert failed(data) == {f"FP_IDX is an integer index in [0, {CIR_LENGTH})"}


def test_detects_class_imbalance_in_one_file() -> None:
    data = clean_data()
    data.label[:SAMPLES_PER_PART] = 1  # file 1 becomes all NLOS

    assert "NLOS ratio per file within 0.5 ± 0.02" in failed(data)


def test_detects_non_constant_channel() -> None:
    data = clean_data()
    data.metadata.loc[0, "CH"] = 5

    assert failed(data) == {"CH is constant"}


def test_report_lists_checks_and_one_row_per_file() -> None:
    data = clean_data()
    manifest = Manifest("owner/repo", "abc123", "2026-10-24", ())

    report = render_markdown(
        run_checks(data), per_part_summary(data), label_by_config(data), manifest
    )

    assert "commit `abc123`" in report
    assert "| no duplicate samples | PASS |" in report
    assert (
        sum(
            line.startswith(f"| {part} | ")
            for line in report.splitlines()
            for part in range(1, N_PARTS + 1)
        )
        == N_PARTS
    )


def test_label_by_config_exposes_a_leaking_configuration() -> None:
    data = clean_data()
    data.metadata.loc[data.label == 1, "PREAM_LEN"] = 1536  # long preamble only for NLOS

    table = label_by_config(data)

    assert table.loc["PREAM_LEN=1536", "nlos_ratio"] == 1.0
    assert table.loc["PREAM_LEN=1024", "nlos_ratio"] == 0.0
    assert table.loc["FRAME_LEN=27", "samples"] == len(data)
