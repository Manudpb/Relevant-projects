"""Locality-Sensitive Hashing banding.

The signature matrix is split into ``b`` bands of ``r`` rows. Users whose
sub-signature is identical within a band land in the same bucket and every pair
inside a bucket becomes a candidate. Two users with Jaccard similarity ``s``
collide in at least one band with probability ``1 - (1 - s**r)**b``, which for
``b = 20, r = 5`` is a steep S-curve centred just under 0.5 -- the similarity
threshold this project targets.

Candidate pairs are accumulated in a Python list and only then converted to a
NumPy array for deduplication; a ``set`` of tuples costs several times the
memory at these volumes (tens of millions of pairs).
"""

from __future__ import annotations

import hashlib
import logging
from collections import defaultdict
from itertools import combinations

import numpy as np

logger = logging.getLogger(__name__)


def _band_hashes(band_signatures: np.ndarray) -> list[str]:
    """Hash each row of a band to a bucket key.

    MD5 of the raw bytes is used rather than Python's ``hash`` so bucket
    assignment is stable across processes and seeds.
    """
    return [
        hashlib.md5(row.tobytes()).hexdigest()  # noqa: S324 - bucket key, not a credential
        for row in band_signatures
    ]


def candidate_pairs(
    signatures: np.ndarray,
    bands: int,
    rows_per_band: int,
    max_bucket_size: int,
) -> np.ndarray:
    """Return the deduplicated ``(n_candidates, 2)`` array of candidate pairs."""
    pairs: list[tuple[int, int]] = []
    n_users = signatures.shape[0]

    for band in range(bands):
        start = band * rows_per_band
        band_signatures = signatures[:, start : start + rows_per_band]

        buckets: dict[str, list[int]] = defaultdict(list)
        for user_id, key in enumerate(_band_hashes(band_signatures)):
            buckets[key].append(user_id)

        skipped = 0
        for bucket_users in buckets.values():
            size = len(bucket_users)
            if size <= 1:
                continue
            if size >= max_bucket_size:
                # A huge bucket contributes O(size^2) pairs for little signal.
                skipped += 1
                continue
            pairs.extend(
                (min(u1, u2), max(u1, u2)) for u1, u2 in combinations(bucket_users, 2)
            )

        logger.info(
            "Band %d/%d: %d buckets, %d skipped, %d candidate pairs so far",
            band + 1,
            bands,
            len(buckets),
            skipped,
            len(pairs),
        )
        del buckets

    if not pairs:
        logger.warning("No candidate pairs generated for %d users", n_users)
        return np.empty((0, 2), dtype=np.uint32)

    as_array = np.array(pairs, dtype=np.uint32)
    del pairs
    unique = np.unique(as_array, axis=0)
    logger.info("Reduced to %d unique candidate pairs", unique.shape[0])
    return unique
