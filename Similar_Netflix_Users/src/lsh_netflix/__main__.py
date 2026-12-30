"""Command-line entry point: ``python -m lsh_netflix --data user_movie_rating.npy``."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from .config import LSHConfig
from .pipeline import run


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lsh_netflix",
        description="Find Netflix user pairs with Jaccard similarity above a threshold.",
    )
    parser.add_argument(
        "--data",
        type=Path,
        required=True,
        help="Path to user_movie_rating.npy (columns: user id, movie id, rating).",
    )
    parser.add_argument(
        "--output", type=Path, default=Path("result.txt"), help="Where to write the pairs."
    )
    parser.add_argument("--seed", type=int, default=359, help="Seed for the permutations.")
    parser.add_argument(
        "--signature-length", type=int, default=100, help="Number of hash functions (n)."
    )
    parser.add_argument("--bands", type=int, default=20, help="Number of LSH bands (b).")
    parser.add_argument(
        "--rows-per-band", type=int, default=5, help="Signature rows per band (r)."
    )
    parser.add_argument(
        "--max-bucket-size",
        type=int,
        default=2000,
        help="Skip buckets of at least this size to bound the pair explosion.",
    )
    parser.add_argument(
        "--estimate-threshold",
        type=float,
        default=0.4,
        help="Estimated-similarity cut-off before the exact check.",
    )
    parser.add_argument(
        "--similarity-threshold",
        type=float,
        default=0.5,
        help="Exact Jaccard similarity above which a pair is reported.",
    )
    parser.add_argument(
        "--log-level", default="INFO", help="Python logging level (default: INFO)."
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=args.log_level.upper(), format="%(asctime)s %(levelname)-7s %(message)s"
    )

    config = LSHConfig(
        data_path=args.data,
        output_path=args.output,
        seed=args.seed,
        signature_length=args.signature_length,
        bands=args.bands,
        rows_per_band=args.rows_per_band,
        max_bucket_size=args.max_bucket_size,
        estimate_threshold=args.estimate_threshold,
        similarity_threshold=args.similarity_threshold,
    )
    result = run(config)
    print(result.summary())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
