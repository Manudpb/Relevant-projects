"""Configuration for the LSH pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class LSHConfig:
    """Parameters that control the MinHash + LSH pipeline.

    The defaults are the configuration reported as optimal in the paper
    (``docs/LSH-Netflix-report.pdf``): it offers the best balance between the
    number of candidate pairs generated, similar pairs recovered and runtime.
    """

    #: Path to the ``user_movie_rating.npy`` array (columns: user, movie, rating).
    data_path: Path
    #: Where the ``user1,user2`` pairs are written.
    output_path: Path = Path("result.txt")
    #: Seed for the random permutations used by MinHash.
    seed: int = 359
    #: Number of hash functions, i.e. the MinHash signature length (n).
    signature_length: int = 100
    #: Number of LSH bands (b). Must satisfy ``bands * rows == signature_length``.
    bands: int = 20
    #: Number of signature rows per band (r).
    rows_per_band: int = 5
    #: Buckets at least this large are skipped to avoid a combinatorial blow-up.
    max_bucket_size: int = 2000
    #: Candidate pairs below this *estimated* similarity skip the exact check.
    estimate_threshold: float = 0.4
    #: Pairs above this *exact* Jaccard similarity are reported as similar.
    similarity_threshold: float = 0.5
    #: Candidate pairs are verified in batches of this size.
    verification_batch_size: int = 100_000

    def __post_init__(self) -> None:
        if self.bands * self.rows_per_band != self.signature_length:
            raise ValueError(
                f"bands * rows_per_band ({self.bands} * {self.rows_per_band}) must equal "
                f"signature_length ({self.signature_length})"
            )

    def collision_probability(self, similarity: float) -> float:
        """P(two users with this Jaccard similarity share a bucket in >=1 band)."""
        return 1.0 - (1.0 - similarity**self.rows_per_band) ** self.bands
