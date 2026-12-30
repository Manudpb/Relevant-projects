"""Command-line interface.

Examples::

    python -m vision_tuning mlp --dataset fashion-mnist
    python -m vision_tuning mlp --dataset cifar10 --best-only
    python -m vision_tuning cnn --dataset cifar10 --only base shallow residual
    python -m vision_tuning clock --data ../data --head multihead
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from .data import DATASETS
from .experiments import run_clock, run_cnn_zoo, run_mlp_sweep
from .models.clock import ClockHead
from .models.cnn_zoo import CNN_ZOO


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vision_tuning",
        description="MLP / CNN architecture sweeps and the clock-reading transfer model.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--log-level", default="INFO")

    subparsers = parser.add_subparsers(dest="suite", required=True)

    mlp_parser = subparsers.add_parser("mlp", help="MLP parameter-count sweep.")
    mlp_parser.add_argument("--dataset", choices=sorted(DATASETS), default="fashion-mnist")
    mlp_parser.add_argument("--epochs", type=int, default=20)
    mlp_parser.add_argument(
        "--best-only",
        action="store_true",
        help="Run only the three architectures that won on Fashion-MNIST.",
    )
    mlp_parser.add_argument(
        "--no-extremes",
        action="store_true",
        help="Skip the deliberately tiny and huge models.",
    )

    cnn_parser = subparsers.add_parser("cnn", help="CNN architecture zoo.")
    cnn_parser.add_argument("--dataset", choices=sorted(DATASETS), default="fashion-mnist")
    cnn_parser.add_argument("--epochs", type=int, default=30)
    cnn_parser.add_argument(
        "--only",
        nargs="+",
        choices=sorted(CNN_ZOO),
        help="Train only these architectures (default: all of them).",
    )

    clock_parser = subparsers.add_parser("clock", help="Clock reading with VGG16 transfer learning.")
    clock_parser.add_argument(
        "--data", type=Path, required=True, help="Directory with images.npy and labels.npy."
    )
    clock_parser.add_argument(
        "--head",
        choices=[head.value for head in ClockHead],
        default=ClockHead.MULTIHEAD.value,
    )
    clock_parser.add_argument("--epochs", type=int, default=30)
    clock_parser.add_argument("--batch-size", type=int, default=128)
    clock_parser.add_argument(
        "--augmentation-factor",
        type=int,
        default=25,
        help="How many times to grow the training set (25 needs ~22 GB of VRAM).",
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=args.log_level.upper(), format="%(asctime)s %(levelname)-7s %(message)s"
    )

    if args.suite == "mlp":
        run_mlp_sweep(
            dataset=args.dataset,
            epochs=args.epochs,
            output_dir=args.output_dir,
            include_extremes=not args.no_extremes,
            best_only=args.best_only,
        )
    elif args.suite == "cnn":
        run_cnn_zoo(
            dataset=args.dataset,
            epochs=args.epochs,
            output_dir=args.output_dir,
            only=args.only,
        )
    else:
        run_clock(
            data_dir=args.data,
            head=ClockHead(args.head),
            epochs=args.epochs,
            batch_size=args.batch_size,
            augmentation_factor=args.augmentation_factor,
            output_dir=args.output_dir,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
