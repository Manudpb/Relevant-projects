"""Ranking evaluation with sampled negatives.

Scoring every item for every user is infeasible at 65K items, so both models are
evaluated the standard way: rank each held-out positive against 99 sampled
negatives the user has not interacted with, then compute NDCG@10 and Recall@10
over those 100-item lists.
"""

from __future__ import annotations

import logging
import random
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .datasets import IGNORE_INDEX

logger = logging.getLogger(__name__)

#: Negatives sampled per positive at evaluation time.
NUM_NEGATIVES = 99


@dataclass
class RankingMetrics:
    """Ranking quality over the sampled candidate lists."""

    ndcg_at_10: float
    recall_at_10: float
    num_evaluated: int

    def __str__(self) -> str:
        return (
            f"NDCG@10 {self.ndcg_at_10:.4f} | Recall@10 {self.recall_at_10:.4f} "
            f"({self.num_evaluated} targets)"
        )


def _ndcg_at_k(rank_of_positive: int, k: int = 10) -> float:
    """NDCG@k for a single relevant item at ``rank_of_positive`` (0-based).

    With exactly one relevant item the ideal DCG is 1, so NDCG reduces to
    ``1 / log2(rank + 2)`` when the item is inside the cut-off and 0 otherwise.
    """
    if rank_of_positive >= k:
        return 0.0
    return 1.0 / np.log2(rank_of_positive + 2)


@torch.no_grad()
def evaluate_sequence_model(
    model: torch.nn.Module,
    loader: DataLoader,
    num_real_items: int,
    num_negatives: int = NUM_NEGATIVES,
    k: int = 10,
    device: torch.device | None = None,
) -> RankingMetrics:
    """Evaluate BERT4Rec: rank each masked target against sampled negatives."""
    device = device or torch.device("cpu")
    model = model.to(device).eval()

    ndcgs: list[float] = []
    hits = 0

    for inputs, labels in loader:
        logits = model(inputs.to(device)).cpu()

        for batch_index, sequence_labels in enumerate(labels.tolist()):
            for position, true_item in enumerate(sequence_labels):
                if true_item == IGNORE_INDEX:
                    continue

                negatives = random.sample(range(num_real_items), num_negatives + 1)
                negatives = [item for item in negatives if item != true_item][:num_negatives]
                candidates = [true_item, *negatives]

                scores = logits[batch_index, position, candidates].numpy()
                # Rank of the positive, which sits at candidate index 0.
                rank = int((scores > scores[0]).sum())

                ndcgs.append(_ndcg_at_k(rank, k))
                hits += int(rank < k)

    total = len(ndcgs)
    return RankingMetrics(
        ndcg_at_10=float(np.mean(ndcgs)) if total else 0.0,
        recall_at_10=hits / total if total else 0.0,
        num_evaluated=total,
    )


def sample_evaluation_candidates(
    test: pd.DataFrame,
    user_history: dict[int, set[int]],
    num_items: int,
    num_negatives: int = NUM_NEGATIVES,
) -> dict[int, list[tuple[int, list[int]]]]:
    """For each test positive, sample negatives the user has never interacted with."""
    candidates: dict[int, list[tuple[int, list[int]]]] = {}

    for user_idx, group in test.groupby("user_idx"):
        seen = user_history.get(user_idx, set())
        per_user: list[tuple[int, list[int]]] = []

        for positive in group["item_idx"].tolist():
            negatives: set[int] = set()
            while len(negatives) < num_negatives:
                candidate = random.randrange(num_items)
                if candidate not in seen and candidate != positive:
                    negatives.add(candidate)
            per_user.append((int(positive), list(negatives)))

        candidates[int(user_idx)] = per_user

    return candidates


@torch.no_grad()
def evaluate_pointwise_model(
    model: torch.nn.Module,
    candidates: dict[int, list[tuple[int, list[int]]]],
    k: int = 10,
    device: torch.device | None = None,
) -> RankingMetrics:
    """Evaluate NCF over the pre-sampled candidate lists."""
    device = device or torch.device("cpu")
    model = model.to(device).eval()

    ndcgs: list[float] = []
    hits = 0

    for user_idx, per_user in candidates.items():
        for positive, negatives in per_user:
            items = [positive, *negatives]
            user_tensor = torch.full((len(items),), user_idx, dtype=torch.long, device=device)
            item_tensor = torch.tensor(items, dtype=torch.long, device=device)

            scores = model(user_tensor, item_tensor).cpu().numpy()
            rank = int((scores > scores[0]).sum())

            ndcgs.append(_ndcg_at_k(rank, k))
            hits += int(rank < k)

    total = len(ndcgs)
    return RankingMetrics(
        ndcg_at_10=float(np.mean(ndcgs)) if total else 0.0,
        recall_at_10=hits / total if total else 0.0,
        num_evaluated=total,
    )
