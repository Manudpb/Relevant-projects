"""Command-line interface for the MOMENT crowd-flow experiments.

Examples::

    # NYC Bike, 24x24 grid, 10 epochs, negative-prediction penalty
    python -m crowd_flow --dataset nyc-bike --trips ../data/merged_data_201404_09.csv \
        --grid 24 24 --epochs 10 --loss mse-penalty

    # TaxiBJ inflow, one epoch
    python -m crowd_flow --dataset taxibj --taxibj-dir ../data/taxibj --epochs 1

    # The OpenCity NYC_BIKE-3 benchmark, 2020 slice
    python -m crowd_flow --dataset opencity --npz ../data/NYC_BIKE-3.npz --year-2020
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np

from .datasets import nyc_bike, opencity, taxibj
from .engine import evaluate, train
from .losses import LOSSES
from .model import build_moment, pick_device
from .visualize import negative_fraction, plot_true_vs_predicted, window_to_map

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="crowd_flow",
        description="Fine-tune MOMENT for grid-based crowd flow prediction.",
    )
    parser.add_argument(
        "--dataset", choices=("nyc-bike", "taxibj", "opencity"), required=True
    )

    parser.add_argument("--trips", type=Path, help="NYC Bike merged trip CSV.")
    parser.add_argument(
        "--grid",
        type=int,
        nargs=2,
        default=(24, 24),
        metavar=("HEIGHT", "WIDTH"),
        help="Grid size for the NYC Bike dataset (the paper used 16x8 and 24x24).",
    )
    parser.add_argument("--taxibj-dir", type=Path, help="Directory with the BJ*.h5 files.")
    parser.add_argument("--npz", type=Path, help="OpenCity NYC_BIKE-3 .npz file.")
    parser.add_argument(
        "--year-2020", action="store_true", help="Use only the 2020 slice of the OpenCity data."
    )

    parser.add_argument("--context-length", type=int, default=512)
    parser.add_argument(
        "--horizon", type=int, default=48, help="Forecast horizon in 30-minute steps (48 = 1 day)."
    )
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--loss", choices=sorted(LOSSES), default="mse")
    parser.add_argument(
        "--penalty-factor",
        type=float,
        default=1e-5,
        help="Weight of the negative-prediction penalty (only for --loss mse-penalty).",
    )
    parser.add_argument(
        "--train-timesteps",
        type=int,
        help="Explicit train/test cut (the NYC Bike runs used 7344 = April-August).",
    )
    parser.add_argument("--train-fraction", type=float, default=0.8)
    parser.add_argument("--inflow-only", action="store_true", help="Drop the outflow channel.")
    parser.add_argument("--cpu", action="store_true", help="Force CPU even if CUDA is present.")
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs"), help="Where plots are written."
    )
    parser.add_argument("--log-level", default="INFO")
    return parser


def load_series(args: argparse.Namespace) -> tuple[np.ndarray, tuple[int, int]]:
    """Load the requested dataset as ``(series, grid_shape)``."""
    if args.dataset == "nyc-bike":
        if not args.trips:
            raise SystemExit("--trips is required for --dataset nyc-bike")
        height, width = args.grid
        trips = nyc_bike.load_trips(str(args.trips))
        grid = nyc_bike.grid_spec_from_trips(trips, height=height, width=width)
        tensor, _ = nyc_bike.build_flow_tensor(trips, grid)
        series = tensor[:, :, :, 0] if args.inflow_only else tensor
        return series, (height, width)

    if args.dataset == "taxibj":
        if not args.taxibj_dir:
            raise SystemExit("--taxibj-dir is required for --dataset taxibj")
        flows_per_year, _ = taxibj.load_taxibj(args.taxibj_dir)
        years = taxibj.inflow_only(flows_per_year) if args.inflow_only else flows_per_year
        # Years are concatenated along the time axis into one series.
        return np.concatenate(years, axis=0), (32, 32)

    if not args.npz:
        raise SystemExit("--npz is required for --dataset opencity")
    data = opencity.load_npz(args.npz)
    if args.year_2020:
        data = opencity.slice_year_2020(data)
    series = opencity.inflow(data) if args.inflow_only else data
    return series, opencity.GRID_SHAPE


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=args.log_level.upper(), format="%(asctime)s %(levelname)-7s %(message)s"
    )

    from .windows import make_loaders

    series, grid_shape = load_series(args)
    logger.info("Series shape: %s", series.shape)

    train_loader, test_loader = make_loaders(
        series,
        context_length=args.context_length,
        forecast_horizon=args.horizon,
        batch_size=args.batch_size,
        train_fraction=args.train_fraction,
        train_timesteps=args.train_timesteps,
    )

    device = pick_device(prefer_cuda=not args.cpu)
    model = build_moment(forecast_horizon=args.horizon)

    criterion = (
        LOSSES[args.loss](penalty_factor=args.penalty_factor)
        if args.loss == "mse-penalty"
        else LOSSES[args.loss]()
    )

    train(
        model,
        train_loader,
        device,
        criterion,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
    )
    metrics, targets, predictions = evaluate(model, test_loader, device)

    print(f"\n{args.dataset}: {metrics}")
    print(f"negative predictions: {negative_fraction(predictions):.2%}")

    # Compare the last forecast step of the first test window.
    if args.inflow_only:
        last_step = args.horizon - 1
        plot_path = plot_true_vs_predicted(
            window_to_map(targets[0], last_step, grid_shape),
            window_to_map(predictions[0], last_step, grid_shape),
            args.output_dir / f"{args.dataset}_inflow_t{last_step}.png",
            title=f"inflow (+{last_step + 1} steps)",
        )
        print(f"wrote {plot_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
