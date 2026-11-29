"""Download the eWINE dataset at a pinned upstream commit and verify it.

The seven CSV files are fetched from the upstream GitHub repository at a fixed
commit, so every machine downloads exactly the same bytes. A committed manifest
(``data/manifest.json``) records the SHA-256 and size of each file; later runs
verify the local copy against it.

Usage::

    uv run python -m nlos.ingestion.download                   # download + verify
    uv run python -m nlos.ingestion.download --write-manifest  # (re)create the manifest
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path

from nlos.ingestion.schema import FILE_NAMES

UPSTREAM_REPO = "ewine-project/UWB-LOS-NLOS-Data-Set"
UPSTREAM_COMMIT = "9a7e755a5a2ed2e2656bea89d8d0d74d7093553d"
RAW_URL = "https://raw.githubusercontent.com/{repo}/{commit}/dataset/{name}"

_CHUNK_BYTES = 1 << 20


class ManifestMismatchError(Exception):
    """The local dataset does not match the committed manifest."""


@dataclass(frozen=True)
class FileRecord:
    name: str
    sha256: str
    size_bytes: int


@dataclass(frozen=True)
class Manifest:
    source_repo: str
    commit: str
    downloaded_on: str
    files: tuple[FileRecord, ...]

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2) + "\n"

    @classmethod
    def from_json(cls, text: str) -> Manifest:
        raw = json.loads(text)
        files = tuple(FileRecord(**record) for record in raw["files"])
        return cls(raw["source_repo"], raw["commit"], raw["downloaded_on"], files)


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def describe(path: Path) -> FileRecord:
    return FileRecord(path.name, sha256_of(path), path.stat().st_size)


def build_manifest(raw_dir: Path, commit: str = UPSTREAM_COMMIT) -> Manifest:
    files = tuple(describe(raw_dir / name) for name in FILE_NAMES)
    return Manifest(UPSTREAM_REPO, commit, date.today().isoformat(), files)


def verify(raw_dir: Path, manifest: Manifest) -> None:
    """Raise ManifestMismatchError listing every missing or altered file."""
    problems = []
    for record in manifest.files:
        path = raw_dir / record.name
        if not path.is_file():
            problems.append(f"missing: {path}")
        elif describe(path) != record:
            problems.append(f"checksum or size mismatch: {path}")
    if problems:
        details = "\n  ".join(problems)
        raise ManifestMismatchError(f"eWINE dataset does not match the manifest:\n  {details}")


def fetch(url: str, dest: Path) -> None:
    """Download url to dest through a temporary file, so a failed run leaves no partial file."""
    partial = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url) as response, partial.open("wb") as handle:
        while chunk := response.read(_CHUNK_BYTES):
            handle.write(chunk)
    partial.replace(dest)


def download_missing(raw_dir: Path, commit: str = UPSTREAM_COMMIT) -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)
    for name in FILE_NAMES:
        dest = raw_dir / name
        if dest.is_file():
            continue
        print(f"downloading {name}")
        fetch(RAW_URL.format(repo=UPSTREAM_REPO, commit=commit, name=name), dest)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument(
        "--write-manifest",
        action="store_true",
        help="create or overwrite data/manifest.json from the downloaded files",
    )
    args = parser.parse_args(argv)

    raw_dir = args.data_dir / "raw"
    manifest_path = args.data_dir / "manifest.json"
    download_missing(raw_dir)

    if args.write_manifest:
        manifest_path.write_text(build_manifest(raw_dir).to_json())
        print(f"wrote {manifest_path}")
        return 0

    try:
        verify(raw_dir, Manifest.from_json(manifest_path.read_text()))
    except (FileNotFoundError, ManifestMismatchError) as error:
        print(error, file=sys.stderr)
        return 1
    print(f"eWINE dataset verified against {manifest_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
