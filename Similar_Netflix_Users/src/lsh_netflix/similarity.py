"""Two-stage verification of candidate pairs.

Stage 1 is cheap and vectorised: the fraction of matching signature entries
estimates the Jaccard similarity for a whole batch of pairs at once. Stage 2
computes the exact Jaccard similarity, but only for pairs that survive stage 1.

The estimate threshold (0.4) sits deliberately below the reporting threshold
(0.5) so that estimation noise -- standard deviation ``sqrt(J(1-J)/n)``, about
0.05 at ``J = 0.5`` with ``n = 100`` -- does not discard true positives before
they are checked exactly.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator

import numpy as np

from .data import RatingData
from .minhash import estimate_similarity

logger = logging.getLogger(__name__)


def jaccard(movies_a: np.ndarray, movies_b: np.ndarray) -> float:
    """Exact Jaccard similarity of two sorted, duplicate-free movie id arrays."""
    intersection = np.intersect1d(movies_a, movies_b, assume_unique=True).size
    union = movies_a.size + movies_b.size - intersection
    return intersection / union if union else 0.0


def _batches(array: np.ndarray, batch_size: int) -> Iterator[np.ndarray]:
    for start in range(0, array.shape[0], batch_size):
        yield array[start : start + batch_size]


def verify_pairs(
    data: RatingData,
    signatures: np.ndarray,
    pairs: np.ndarray,
    estimate_threshold: float = 0.4,
    similarity_threshold: float = 0.5,
    batch_size: int = 100_000,
) -> list[tuple[int, int]]:
    """Return the 1-based user pairs whose exact Jaccard similarity clears the bar."""
    similar: list[tuple[int, int]] = []

    for batch_index, batch in enumerate(_batches(pairs, batch_size)):
        left, right = batch[:, 0], batch[:, 1]
        estimates = estimate_similarity(signatures, left, right)
        keep = np.where(estimates >= estimate_threshold)[0]
        if keep.size == 0:
            continue

        for index in keep:
            u1, u2 = int(left[index]), int(right[index])
            movies_1, movies_2 = data.movies_of(u1), data.movies_of(u2)
            if movies_1.size == 0 or movies_2.size == 0:
                continue
            if jaccard(movies_1, movies_2) > similarity_threshold:
                # Report ids in the 1-based space of the source file.
                similar.append((u1 + 1, u2 + 1))

        logger.info(
            "Batch %d: %d/%d pairs passed the estimate, %d similar pairs so far",
            batch_index + 1,
            keep.size,
            batch.shape[0],
            len(similar),
        )

    return similar
