from pathlib import Path

import numpy as np
import pytest

from nlos.ingestion.split import MAX_CLASS_RATIO_GAP, Split, class_ratio_gaps, stratified_split

N_SAMPLES = 2000


def labels_with_ratio(nlos_ratio: float) -> np.ndarray:
    labels = np.zeros(N_SAMPLES, dtype=np.int8)
    labels[: int(N_SAMPLES * nlos_ratio)] = 1
    return np.random.default_rng(0).permutation(labels)


def test_same_seed_gives_identical_split_and_checksum() -> None:
    labels = labels_with_ratio(0.5)

    first, second = stratified_split(labels, seed=7), stratified_split(labels, seed=7)

    assert first.checksum == second.checksum
    for name in first.subsets:
        np.testing.assert_array_equal(first.subsets[name], second.subsets[name])


def test_different_seed_gives_different_checksum() -> None:
    labels = labels_with_ratio(0.5)

    assert stratified_split(labels, seed=1).checksum != stratified_split(labels, seed=2).checksum


def test_subsets_are_disjoint_and_cover_every_sample() -> None:
    split = stratified_split(labels_with_ratio(0.5))

    combined = np.concatenate(list(split.subsets.values()))
    assert len(combined) == N_SAMPLES
    np.testing.assert_array_equal(np.sort(combined), np.arange(N_SAMPLES))


def test_subset_sizes_follow_the_fractions() -> None:
    split = stratified_split(labels_with_ratio(0.5), fractions=(0.7, 0.15, 0.15))

    assert [len(indices) for indices in split.subsets.values()] == [1400, 300, 300]


@pytest.mark.parametrize("nlos_ratio", [0.5, 0.3])
def test_every_subset_keeps_the_class_ratio_within_one_point(nlos_ratio: float) -> None:
    labels = labels_with_ratio(nlos_ratio)

    gaps = class_ratio_gaps(labels, stratified_split(labels))

    assert max(gaps.values()) <= MAX_CLASS_RATIO_GAP


def test_save_and_load_preserve_the_checksum(tmp_path: Path) -> None:
    split = stratified_split(labels_with_ratio(0.5), seed=3)
    path = tmp_path / "processed" / "split_seed3.npz"

    split.save(path, seed=3)

    assert Split.load(path).checksum == split.checksum


@pytest.mark.parametrize("fractions", [(0.7, 0.2, 0.2), (0.8, 0.2, 0.0)])
def test_rejects_invalid_fractions(fractions: tuple[float, float, float]) -> None:
    with pytest.raises(ValueError, match="fractions"):
        stratified_split(labels_with_ratio(0.5), fractions=fractions)
