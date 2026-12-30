"""Command-line interface.

Examples::

    python -m hybrid_recsys --model bert4rec --data ../data --epochs 10
    python -m hybrid_recsys --model ncf --data ../data --epochs 3 --submission submission.csv
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

from .data import load_dataset, sparsity_report
from .datasets import MAX_SEQ_LEN, MaskedSequenceDataset, NegativeSamplingDataset
from .engine import (
    TrainingConfig,
    recommend_pointwise,
    recommend_sequential,
    set_seed,
    train_pointwise_model,
    train_sequence_model,
    write_submission,
)
from .evaluation import (
    evaluate_pointwise_model,
    evaluate_sequence_model,
    sample_evaluation_candidates,
)
from .models import NCF, BERT4Rec

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hybrid_recsys",
        description="Train and evaluate hybrid BERT4Rec / NCF recommenders.",
    )
    parser.add_argument("--model", choices=("bert4rec", "ncf"), required=True)
    parser.add_argument(
        "--data",
        type=Path,
        required=True,
        help="Directory with train.csv, test.csv and item_meta.csv.",
    )
    parser.add_argument("--epochs", type=int, help="Default: 10 for BERT4Rec, 3 for NCF.")
    parser.add_argument("--batch-size", type=int, help="Default: 128 (BERT4Rec) / 256 (NCF).")
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument(
        "--num-negatives", type=int, default=10, help="Training negatives per positive (NCF)."
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--submission",
        type=Path,
        help="Write Kaggle top-10 predictions here (needs sample_submission.csv in --data).",
    )
    parser.add_argument("--cpu", action="store_true", help="Force CPU even if CUDA is present.")
    parser.add_argument("--log-level", default="INFO")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=args.log_level.upper(), format="%(asctime)s %(levelname)-7s %(message)s"
    )
    set_seed(args.seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    )
    dataset = load_dataset(args.data)
    logger.info("Sparsity: %s", sparsity_report(dataset))

    is_sequential = args.model == "bert4rec"
    config = TrainingConfig(
        epochs=args.epochs or (10 if is_sequential else 3),
        batch_size=args.batch_size or (128 if is_sequential else 256),
        learning_rate=args.learning_rate,
        seed=args.seed,
    )

    if is_sequential:
        train_loader = DataLoader(
            MaskedSequenceDataset(dataset.train, dataset.mask_index),
            batch_size=config.batch_size,
            shuffle=True,
        )
        model = BERT4Rec(dataset.num_items, dataset.features)
        train_sequence_model(model, train_loader, dataset.num_items, config, device)

        test_loader = DataLoader(
            MaskedSequenceDataset(dataset.test, dataset.mask_index, mask_all=True),
            batch_size=config.batch_size,
        )
        metrics = evaluate_sequence_model(
            model, test_loader, dataset.num_real_items, device=device
        )
    else:
        train_loader = DataLoader(
            NegativeSamplingDataset(
                dataset.train, dataset.num_real_items, num_negatives=args.num_negatives
            ),
            batch_size=config.batch_size,
            shuffle=True,
        )
        model = NCF(dataset.num_users, dataset.num_items, dataset.features)
        train_pointwise_model(model, train_loader, config, device)

        candidates = sample_evaluation_candidates(
            dataset.test, dataset.user_history(), dataset.num_real_items
        )
        metrics = evaluate_pointwise_model(model, candidates, device=device)

    print(f"\n{args.model}: {metrics}")

    if args.submission:
        sample = pd.read_csv(args.data / "sample_submission.csv")
        history = dataset.user_history()
        user_index = dict(
            zip(
                sample["user_id"],
                dataset.user_encoder.transform(sample["user_id"]),
                strict=True,
            )
        )

        recommendations: dict[int, list[int]] = {}
        for user_id, user_idx in user_index.items():
            seen = history.get(user_idx, set())
            if is_sequential:
                sequence = (
                    dataset.train[dataset.train["user_idx"] == user_idx]
                    .sort_values("timestamp")["item_idx"]
                    .tolist()
                )
                recommendations[user_id] = recommend_sequential(
                    model, sequence, dataset.mask_index, MAX_SEQ_LEN, device=device
                )
            else:
                recommendations[user_id] = recommend_pointwise(
                    model, int(user_idx), dataset.num_real_items, seen, device=device
                )

        write_submission(dataset, recommendations, str(args.submission))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
