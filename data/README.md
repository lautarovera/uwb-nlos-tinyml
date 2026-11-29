# Data

Source: [eWINE UWB LOS/NLOS Data Set](https://github.com/ewine-project/UWB-LOS-NLOS-Data-Set),
SensorLab, Jožef Stefan Institute, licensed under CC BY 4.0.

Raw files go in `data/raw/` and derived tensors in `data/processed/`. Both are
excluded from Git.

## Download and versioning

```bash
uv run python -m nlos.ingestion.download
```

The command downloads the seven CSV files from the upstream repository at a
pinned commit into `data/raw/` and verifies them against `manifest.json`. The
manifest is committed and records, for each file, its SHA-256 checksum and size,
together with the upstream commit and the download date. The command exits with
an error that lists every missing or altered file.

Pass `--write-manifest` only when the pinned commit changes on purpose. The new
manifest must be committed together with that change.

## Train/validation/test split

```bash
uv run python -m nlos.ingestion.split --seed 42
```

The command writes the index arrays to `data/processed/split_seed42.npz`. The
split is 70/15/15, stratified by class and fully determined by the seed. Every
subset keeps the overall NLOS ratio within 1 percentage point; otherwise the
command exits with an error.

The SHA-256 checksum over the index arrays identifies the split. With the
pinned dataset and `uv.lock`, seed 42 must print:

```
checksum dce5d40efd78317696c590db5605a0405ad7db9a8fd987ad43d5c51f578c5e31
train       29399 samples
validation   6300 samples
test         6301 samples
```

A different checksum means that the data, the seed or the library versions
changed.

## Data-quality report

```bash
uv run python -m nlos.ingestion.quality
```

The command checks the downloaded files (sample counts, class balance, missing
or duplicate values, value ranges, constant radio settings) and writes
`reports/data_quality.md`.

## Attribution

Attribution required by the authors: K. Bregar, A. Hrovat and M. Mohorčič,
"NLOS channel detection with multilayer perceptron in low-rate personal area
networks for indoor localization accuracy improvement", Proc. 8th Jožef Stefan
International Postgraduate School Students' Conference, Ljubljana, 2016.
