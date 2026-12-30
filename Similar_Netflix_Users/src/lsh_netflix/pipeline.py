"""End-to-end pipeline: ratings in, similar user pairs out."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import LSHConfig
from .data import load_ratings
from .lsh import candidate_pairs
from .minhash import build_permutation_ranks, compute_signatures
from .similarity import verify_pairs

logger = logging.getLogger(__name__)


@dataclass
class PipelineResult:
    """Summary of one run, mirroring the tables in the report."""

    config: LSHConfig
    n_candidate_pairs: int
    n_similar_pairs: int
    stage_seconds: dict[str, float]

    @property
    def total_seconds(self) -> float:
        return sum(self.stage_seconds.values())

    def summary(self) -> str:
        lines = [
            "=== Summary of results ===",
            f"Random seed:            {self.config.seed}",
            f"Signature length (n):   {self.config.signature_length}",
            f"Bands (b):              {self.config.bands}",
            f"Rows per band (r):      {self.config.rows_per_band}",
            f"Max bucket size:        {self.config.max_bucket_size}",
            f"Candidate pairs:        {self.n_candidate_pairs:,}",
            f"Similar pairs (J>{self.config.similarity_threshold}):  {self.n_similar_pairs:,}",
        ]
        lines += [f"  {stage:<22}{seconds:8.2f}s" for stage, seconds in self.stage_seconds.items()]
        lines.append(f"  {'total':<22}{self.total_seconds:8.2f}s")
        return "\n".join(lines)


def write_pairs(pairs: list[tuple[int, int]], path: str | Path) -> None:
    """Write ``user1,user2`` per line, as expected by the assignment checker."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for u1, u2 in pairs:
            handle.write(f"{u1},{u2}\n")
    logger.info("Wrote %d pairs to %s", len(pairs), path)


def run(config: LSHConfig) -> PipelineResult:
    """Run the full MinHash + LSH pipeline and write the result file."""
    timings: dict[str, float] = {}

    def timed(stage: str, fn):
        start = time.time()
        value = fn()
        timings[stage] = time.time() - start
        logger.info("%s finished in %.2fs", stage, timings[stage])
        return value

    rng = np.random.RandomState(config.seed)

    data = timed("load data", lambda: load_ratings(config.data_path))
    ranks = timed(
        "permutations",
        lambda: build_permutation_ranks(data.n_movies, config.signature_length, rng),
    )
    signatures = timed(
        "minhash signatures",
        lambda: compute_signatures(data, config.signature_length, ranks),
    )
    del ranks

    pairs = timed(
        "lsh banding",
        lambda: candidate_pairs(
            signatures,
            bands=config.bands,
            rows_per_band=config.rows_per_band,
            max_bucket_size=config.max_bucket_size,
        ),
    )
    similar = timed(
        "verification",
        lambda: verify_pairs(
            data,
            signatures,
            pairs,
            estimate_threshold=config.estimate_threshold,
            similarity_threshold=config.similarity_threshold,
            batch_size=config.verification_batch_size,
        ),
    )

    write_pairs(similar, config.output_path)
    return PipelineResult(
        config=config,
        n_candidate_pairs=int(pairs.shape[0]),
        n_similar_pairs=len(similar),
        stage_seconds=timings,
    )
