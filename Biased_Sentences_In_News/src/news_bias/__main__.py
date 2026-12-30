"""Command-line interface.

Examples::

    python -m news_bias --list
    python -m news_bias --experiment prioritise-preknow --lim data/Sora_LREC2020_biasedsentences.csv
    python -m news_bias --experiment babe-only --babe data/final_labels_SG2.xlsx
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from .experiments import EXPERIMENTS, run_experiment
from .training import TrainingConfig


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="news_bias",
        description="Fine-tune BERT for four-point news bias classification.",
    )
    parser.add_argument(
        "--experiment",
        choices=sorted(EXPERIMENTS),
        help="Which label-aggregation experiment to run.",
    )
    parser.add_argument(
        "--list", action="store_true", help="List the experiments and their reported accuracy."
    )
    parser.add_argument(
        "--lim", type=Path, help="Path to Sora_LREC2020_biasedsentences.csv."
    )
    parser.add_argument("--babe", type=Path, help="Path to the BABE .xlsx file.")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument(
        "--no-early-stopping",
        action="store_true",
        help="Train for the full number of epochs regardless of validation loss.",
    )
    parser.add_argument("--log-level", default="INFO")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=args.log_level.upper(), format="%(asctime)s %(levelname)-7s %(message)s"
    )

    if args.list or not args.experiment:
        print(f"{'experiment':<22}{'classes':<9}{'reported':<10}description")
        for experiment in EXPERIMENTS.values():
            reported = (
                f"{experiment.reported_accuracy:.2f}"
                if experiment.reported_accuracy is not None
                else "-"
            )
            print(
                f"{experiment.name:<22}{experiment.num_classes:<9}{reported:<10}"
                f"{experiment.description}"
            )
        return 0 if args.list else 1

    config = TrainingConfig(
        batch_size=args.batch_size,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        early_stopping_patience=None if args.no_early_stopping else 3,
    )

    experiment = EXPERIMENTS[args.experiment]
    result = run_experiment(experiment, args.lim, args.babe, config)

    print(f"\n{experiment.name}: {result}")
    if experiment.reported_accuracy is not None:
        print(f"reported in docs/: {experiment.reported_accuracy:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
