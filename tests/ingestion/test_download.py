import hashlib
from pathlib import Path

import pytest

from nlos.ingestion.download import (
    Manifest,
    ManifestMismatchError,
    build_manifest,
    sha256_of,
    verify,
)
from nlos.ingestion.schema import FILE_NAMES


def write_fake_dataset(raw_dir: Path) -> None:
    for index, name in enumerate(FILE_NAMES):
        (raw_dir / name).write_text(f"NLOS,RANGE\n{index},1.0\n")


def test_sha256_matches_hashlib(tmp_path: Path) -> None:
    path = tmp_path / "file.bin"
    path.write_bytes(b"ewine" * 1000)

    assert sha256_of(path) == hashlib.sha256(b"ewine" * 1000).hexdigest()


def test_manifest_round_trips_through_json(tmp_path: Path) -> None:
    write_fake_dataset(tmp_path)
    manifest = build_manifest(tmp_path, commit="abc123")

    assert Manifest.from_json(manifest.to_json()) == manifest
    assert [record.name for record in manifest.files] == list(FILE_NAMES)


def test_verify_accepts_unchanged_dataset(tmp_path: Path) -> None:
    write_fake_dataset(tmp_path)

    verify(tmp_path, build_manifest(tmp_path))


def test_verify_reports_missing_file(tmp_path: Path) -> None:
    write_fake_dataset(tmp_path)
    manifest = build_manifest(tmp_path)
    (tmp_path / FILE_NAMES[3]).unlink()

    with pytest.raises(ManifestMismatchError, match=f"missing: .*{FILE_NAMES[3]}"):
        verify(tmp_path, manifest)


def test_verify_reports_altered_file(tmp_path: Path) -> None:
    write_fake_dataset(tmp_path)
    manifest = build_manifest(tmp_path)
    (tmp_path / FILE_NAMES[0]).write_text("tampered\n")

    with pytest.raises(ManifestMismatchError, match=f"mismatch: .*{FILE_NAMES[0]}"):
        verify(tmp_path, manifest)
