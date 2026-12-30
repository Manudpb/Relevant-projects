"""Unit tests that do not need the (large) Netflix rating file."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lsh_netflix.config import LSHConfig  # noqa: E402
from lsh_netflix.lsh import candidate_pairs  # noqa: E402
from lsh_netflix.similarity import jaccard  # noqa: E402


def test_jaccard_of_identical_sets_is_one():
    movies = np.array([1, 2, 3], dtype=np.uint32)
    assert jaccard(movies, movies) == pytest.approx(1.0)


def test_jaccard_of_disjoint_sets_is_zero():
    assert jaccard(np.array([1, 2]), np.array([3, 4])) == pytest.approx(0.0)


def test_jaccard_half_overlap():
    # |A n B| = 2, |A u B| = 6 -> 1/3
    left = np.array([1, 2, 3, 4], dtype=np.uint32)
    right = np.array([3, 4, 5, 6], dtype=np.uint32)
    assert jaccard(left, right) == pytest.approx(1 / 3)


def test_config_rejects_inconsistent_banding():
    with pytest.raises(ValueError):
        LSHConfig(data_path=Path("x.npy"), signature_length=100, bands=20, rows_per_band=6)


def test_collision_probability_is_monotonic():
    config = LSHConfig(data_path=Path("x.npy"))
    assert config.collision_probability(0.2) < config.collision_probability(0.8)


def test_identical_signatures_become_a_candidate_pair():
    # Users 0 and 1 share every band; user 2 shares none.
    signatures = np.array(
        [[1, 1, 1, 1], [1, 1, 1, 1], [9, 9, 9, 9]],
        dtype=np.uint32,
    )
    pairs = candidate_pairs(signatures, bands=2, rows_per_band=2, max_bucket_size=100)
    assert pairs.tolist() == [[0, 1]]


def test_oversized_buckets_are_skipped():
    signatures = np.ones((5, 4), dtype=np.uint32)
    pairs = candidate_pairs(signatures, bands=2, rows_per_band=2, max_bucket_size=3)
    assert pairs.shape == (0, 2)
