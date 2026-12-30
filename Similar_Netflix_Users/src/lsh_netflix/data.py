"""Loading and representing the Netflix user-movie rating data.

The raw file is a NumPy array of ``(user_id, movie_id, rating)`` rows with
1-based ids. Two representations are built from it:

* a ``scipy.sparse`` CSR matrix (users x movies) for fast row slicing, and
* a dense ``(n_users, max_movies + 1)`` index array whose first column holds the
  number of movies a user rated and whose remaining columns hold the movie ids.

The second structure is what the MinHash and verification stages iterate over:
it trades some memory for branch-free, allocation-free access per user.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

logger = logging.getLogger(__name__)


@dataclass
class RatingData:
    """User-movie interactions in the two representations used downstream."""

    #: Binary user x movie interaction matrix.
    matrix: csr_matrix
    #: ``(n_users, max_movies + 1)``; column 0 is the rated-movie count.
    user_movies: np.ndarray

    @property
    def n_users(self) -> int:
        return self.matrix.shape[0]

    @property
    def n_movies(self) -> int:
        return self.matrix.shape[1]

    def movies_of(self, user_id: int) -> np.ndarray:
        """Sorted movie ids rated by ``user_id`` (0-based)."""
        count = self.user_movies[user_id, 0]
        return self.user_movies[user_id, 1 : count + 1]


def load_ratings(path: str | Path) -> RatingData:
    """Load the rating file and build both interaction representations.

    The file is memory-mapped so the full 65M-row array is never held in RAM.
    """
    path = Path(path)
    logger.info("Loading ratings from %s", path)
    data = np.load(path, mmap_mode="r")

    # The published file uses 1-based ids; shift to 0-based.
    user_ids = data[:, 0].astype(np.int32) - 1
    movie_ids = data[:, 1].astype(np.int32) - 1
    n_users = int(user_ids.max()) + 1
    n_movies = int(movie_ids.max()) + 1
    logger.info("%d users, %d movies, %d ratings", n_users, n_movies, len(user_ids))

    # Ratings are discarded: Jaccard similarity only needs "has rated".
    values = np.ones(len(user_ids), dtype=np.int8)
    matrix = csr_matrix((values, (user_ids, movie_ids)), shape=(n_users, n_movies))

    user_movies = _build_user_movie_index(matrix)
    return RatingData(matrix=matrix, user_movies=user_movies)


def _build_user_movie_index(matrix: csr_matrix) -> np.ndarray:
    """Flatten a CSR matrix into a ``(n_users, max_movies + 1)`` index array."""
    n_users = matrix.shape[0]
    counts = matrix.indptr[1:] - matrix.indptr[:-1]
    max_movies = int(counts.max())

    user_movies = np.zeros((n_users, max_movies + 1), dtype=np.uint32)
    user_movies[:, 0] = counts
    for user_id in range(n_users):
        start, end = matrix.indptr[user_id], matrix.indptr[user_id + 1]
        if end > start:
            user_movies[user_id, 1 : end - start + 1] = matrix.indices[start:end]
    logger.info("Built user-movie index (max %d movies per user)", max_movies)
    return user_movies
