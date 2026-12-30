"""Torch datasets for the two training objectives.

The two models learn from the same interactions in fundamentally different ways:

* **BERT4Rec** sees a *sequence* per user and learns to fill in masked positions.
* **NCF** sees independent ``(user, item, label)`` triples with sampled negatives
  and learns a pointwise score.

That difference is what the headline result turns on: sequences are informative
only for users with history, and 94.6% of users here have a single interaction.
"""

from __future__ import annotations

import random

import pandas as pd
import torch
from torch.utils.data import Dataset as TorchDataset

#: Sequence length BERT4Rec is trained on (left-padded with 0).
MAX_SEQ_LEN = 10
#: Probability of masking a position during training.
MASK_PROB = 0.15
#: Label value ignored by the cross-entropy loss.
IGNORE_INDEX = -100


class MaskedSequenceDataset(TorchDataset):
    """User item sequences with randomly (or fully) masked positions.

    ``mask_all=True`` is used at evaluation time: every real position becomes a
    prediction target instead of a random 15%.
    """

    def __init__(
        self,
        frame: pd.DataFrame,
        mask_index: int,
        max_seq_len: int = MAX_SEQ_LEN,
        mask_prob: float = MASK_PROB,
        mask_all: bool = False,
    ) -> None:
        self.samples: list[tuple[list[int], list[int]]] = []
        self.max_seq_len = max_seq_len

        for _, group in frame.groupby("user_id"):
            items = group.sort_values("timestamp")["item_idx"].tolist()
            if len(items) < 2:
                continue

            items = items[-max_seq_len:]
            # Left-pad with 0 so every sequence has the same length.
            sequence = [0] * (max_seq_len - len(items)) + items

            inputs = sequence.copy()
            labels = [IGNORE_INDEX] * max_seq_len
            for position, item in enumerate(sequence):
                if item == 0:
                    continue
                if mask_all or random.random() < mask_prob:
                    labels[position] = item
                    inputs[position] = mask_index

            if any(label != IGNORE_INDEX for label in labels):
                self.samples.append((inputs, labels))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        inputs, labels = self.samples[index]
        return (
            torch.tensor(inputs, dtype=torch.long),
            torch.tensor(labels, dtype=torch.long),
        )


class NegativeSamplingDataset(TorchDataset):
    """``(user, item, label)`` triples: each positive plus ``num_negatives`` negatives."""

    def __init__(
        self, frame: pd.DataFrame, num_items: int, num_negatives: int = 10
    ) -> None:
        self.num_items = num_items
        interacted = set(zip(frame["user_idx"], frame["item_idx"], strict=True))
        self.data: list[tuple[int, int, float]] = []

        for user, item in zip(frame["user_idx"], frame["item_idx"], strict=True):
            self.data.append((int(user), int(item), 1.0))
            for _ in range(num_negatives):
                # Rejection-sample an item the user has not interacted with.
                candidate = random.randrange(num_items)
                while (user, candidate) in interacted:
                    candidate = random.randrange(num_items)
                self.data.append((int(user), candidate, 0.0))

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        user, item, label = self.data[index]
        return (
            torch.tensor(user, dtype=torch.long),
            torch.tensor(item, dtype=torch.long),
            torch.tensor(label, dtype=torch.float32),
        )
