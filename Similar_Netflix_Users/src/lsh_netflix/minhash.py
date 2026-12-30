"""MinHash signature computation.

A MinHash signature approximates the Jaccard similarity of two sets without
materialising their intersection and union. For each of ``n`` random
permutations of the movie universe, a user's signature entry is the smallest
rank among the movies that user rated, so

    P(signature_i(A) == signature_i(B)) == J(A, B)

which makes the fraction of matching signature entries an unbiased estimator of
the Jaccard similarity with variance ``J(1 - J) / n``.
"""

from __future__ import annotations

import logging

import numpy as np

from .data import RatingData

logger = logging.getLogger(__name__)


def build_permutation_ranks(
    n_movies: int, signature_length: int, rng: np.random.RandomState | None = None
) -> np.ndarray:
    """Return a ``(signature_length, n_movies)`` array of movie ranks.

    ``ranks[i, m]`` is the position of movie ``m`` under the ``i``-th random
    permutation, so taking a minimum over a user's movies is a MinHash.

    ``RandomState`` (rather than the newer ``Generator``) is used deliberately:
    it reproduces the permutation stream behind the seed-by-seed results in the
    report.
    """
    rng = rng or np.random.RandomState()
    permutations = np.empty((signature_length, n_movies), dtype=np.uint32)
    for i in range(signature_length):
        permutations[i] = rng.permutation(n_movies).astype(np.uint32)
        if (i + 1) % 10 == 0 or i == 0:
            logger.debug("Generated permutation %d/%d", i + 1, signature_length)
    return np.argsort(permutations, axis=1).astype(np.uint32)


def compute_signatures(
    data: RatingData, signature_length: int, ranks: np.ndarray
) -> np.ndarray:
    """Compute the ``(n_users, signature_length)`` MinHash signature matrix.

    Users who rated nothing keep the sentinel value ``n_movies``, which cannot
    collide with a real rank.
    """
    signatures = np.full(
        (data.n_users, signature_length), data.n_movies, dtype=np.uint32
    )
    for i in range(signature_length):
        if (i + 1) % 10 == 0 or i == 0:
            logger.info("Hashing with function %d/%d", i + 1, signature_length)
        hash_ranks = ranks[i]
        for user_id in range(data.n_users):
            movies = data.movies_of(user_id)
            if movies.size:
                signatures[user_id, i] = hash_ranks[movies].min()
    return signatures


def estimate_similarity(
    signatures: np.ndarray, left: np.ndarray, right: np.ndarray
) -> np.ndarray:
    """Estimated Jaccard similarity for aligned arrays of user ids."""
    matches = signatures[left] == signatures[right]
    return matches.sum(axis=1) / signatures.shape[1]
