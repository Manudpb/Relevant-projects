"""Training loops and top-10 recommendation."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch import nn, optim
from torch.utils.data import DataLoader

from .data import Dataset
from .datasets import IGNORE_INDEX

logger = logging.getLogger(__name__)


@dataclass
class TrainingConfig:
    """Hyperparameters shared by both models (defaults as reported)."""

    epochs: int = 10
    batch_size: int = 128
    learning_rate: float = 1e-3
    seed: int = 42


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and torch so a run can be reproduced."""
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_sequence_model(
    model: nn.Module,
    loader: DataLoader,
    num_items: int,
    config: TrainingConfig,
    device: torch.device | None = None,
) -> list[float]:
    """Train BERT4Rec with masked-item cross-entropy."""
    device = device or torch.device("cpu")
    model = model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=config.learning_rate)
    criterion = nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX)

    losses: list[float] = []
    for epoch in range(config.epochs):
        model.train()
        batch_losses: list[float] = []

        for inputs, labels in loader:
            inputs, labels = inputs.to(device), labels.to(device)
            logits = model(inputs)

            loss = criterion(logits.reshape(-1, num_items), labels.reshape(-1))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            batch_losses.append(loss.item())

        losses.append(float(np.mean(batch_losses)))
        logger.info("epoch %d/%d train loss %.4f", epoch + 1, config.epochs, losses[-1])

    return losses


def train_pointwise_model(
    model: nn.Module,
    loader: DataLoader,
    config: TrainingConfig,
    device: torch.device | None = None,
) -> list[float]:
    """Train NCF with binary cross-entropy over positives and sampled negatives."""
    device = device or torch.device("cpu")
    model = model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=config.learning_rate)
    # The model returns logits, so the loss applies the sigmoid itself -- this is
    # numerically safer than Sigmoid followed by BCELoss.
    criterion = nn.BCEWithLogitsLoss()

    losses: list[float] = []
    for epoch in range(config.epochs):
        model.train()
        batch_losses: list[float] = []

        for users, items, labels in loader:
            users, items, labels = users.to(device), items.to(device), labels.to(device)
            predictions = model(users, items)

            loss = criterion(predictions, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            batch_losses.append(loss.item())

        losses.append(float(np.mean(batch_losses)))
        logger.info("epoch %d/%d train loss %.4f", epoch + 1, config.epochs, losses[-1])

    return losses


@torch.no_grad()
def recommend_pointwise(
    model: nn.Module,
    user_idx: int,
    num_items: int,
    seen: set[int],
    k: int = 10,
    device: torch.device | None = None,
) -> list[int]:
    """Top-``k`` unseen items for one user, scored by NCF."""
    device = device or torch.device("cpu")
    candidates = [item for item in range(num_items) if item not in seen]

    users = torch.full((len(candidates),), user_idx, dtype=torch.long, device=device)
    items = torch.tensor(candidates, dtype=torch.long, device=device)
    scores = model(users, items).cpu().numpy()

    top = np.argsort(-scores)[:k]
    return [candidates[index] for index in top]


@torch.no_grad()
def recommend_sequential(
    model: nn.Module,
    history: list[int],
    mask_index: int,
    max_seq_len: int,
    k: int = 10,
    device: torch.device | None = None,
) -> list[int]:
    """Top-``k`` next items for one user, scored by BERT4Rec.

    The user's history is followed by a ``[MASK]`` token; the model's prediction
    at that position is the next-item distribution. Items the user has already
    interacted with are excluded.
    """
    device = device or torch.device("cpu")
    sequence = [*history, mask_index][-max_seq_len:]
    sequence = [0] * (max_seq_len - len(sequence)) + sequence

    tensor = torch.tensor([sequence], dtype=torch.long, device=device)
    logits = model(tensor)[0, sequence.index(mask_index)]

    if history:
        logits[list(set(history))] = float("-inf")
    # The mask token itself is never a valid recommendation.
    logits[mask_index] = float("-inf")

    return torch.topk(logits, k).indices.cpu().tolist()


def write_submission(
    dataset: Dataset,
    recommendations: dict[int, list[int]],
    output_path: str,
) -> None:
    """Write the Kaggle submission: one comma-separated top-10 list per user."""
    rows = []
    for user_id, item_indices in recommendations.items():
        item_ids = dataset.item_encoder.inverse_transform(item_indices)
        rows.append(
            {
                "ID": user_id,
                "user_id": user_id,
                "item_id": ",".join(map(str, item_ids)),
            }
        )

    pd.DataFrame(rows).to_csv(output_path, index=False)
    logger.info("Wrote %d recommendations to %s", len(rows), output_path)
