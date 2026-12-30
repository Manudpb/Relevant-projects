"""The two hybrid architectures.

Both combine collaborative signal (learned user/item embeddings) with content
signal (title TF-IDF, category embedding, scaled rating), but they consume them
differently:

* :class:`BERT4Rec` concatenates item features onto the transformer output at
  each sequence position, so content informs a *sequential* prediction.
* :class:`NCF` concatenates them onto the user-item embedding pair, so content
  informs a *pointwise* score -- which is what still works when a user has no
  sequence at all.

Item feature tensors are passed in as buffers rather than read from module-level
globals, so a model can be moved to a device or reused with another dataset.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn

from .data import CATEGORY_EMBEDDING_DIM, ItemFeatures
from .datasets import MAX_SEQ_LEN


class _ContentFeatures(nn.Module):
    """Holds the item content tensors as buffers and embeds the category."""

    def __init__(self, features: ItemFeatures) -> None:
        super().__init__()
        self.register_buffer("title", features.title, persistent=False)
        self.register_buffer("category", features.category, persistent=False)
        self.register_buffer("rating", features.rating, persistent=False)
        self.category_embedding = nn.Embedding(
            features.num_categories, CATEGORY_EMBEDDING_DIM
        )
        self.title_dim = features.title_dim

    @property
    def width(self) -> int:
        """Total width of the concatenated content vector."""
        return self.title_dim + CATEGORY_EMBEDDING_DIM + 1

    def forward(self, item_idx: torch.Tensor) -> torch.Tensor:
        return torch.cat(
            [
                self.title[item_idx],
                self.category_embedding(self.category[item_idx]),
                self.rating[item_idx],
            ],
            dim=-1,
        )


class BERT4Rec(nn.Module):
    """Transformer encoder trained with masked-item prediction."""

    def __init__(
        self,
        num_items: int,
        features: ItemFeatures,
        emb_dim: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        max_seq_len: int = MAX_SEQ_LEN,
    ) -> None:
        super().__init__()
        self.item_embedding = nn.Embedding(num_items, emb_dim)
        self.position_embedding = nn.Embedding(max_seq_len, emb_dim)
        self.content = _ContentFeatures(features)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=emb_dim, nhead=n_heads, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.output = nn.Linear(emb_dim + self.content.width, num_items)

    def forward(self, sequence: torch.Tensor) -> torch.Tensor:
        positions = torch.arange(sequence.size(1), device=sequence.device).unsqueeze(0)
        embedded = self.item_embedding(sequence) + self.position_embedding(positions)

        encoded = self.transformer(embedded)
        combined = torch.cat([encoded, self.content(sequence)], dim=2)
        return self.output(combined)


class NCF(nn.Module):
    """Neural collaborative filtering with item content features."""

    def __init__(
        self,
        num_users: int,
        num_items: int,
        features: ItemFeatures,
        emb_dim: int = 64,
        hidden_layers: Sequence[int] = (128, 64),
    ) -> None:
        super().__init__()
        self.user_embedding = nn.Embedding(num_users, emb_dim)
        self.item_embedding = nn.Embedding(num_items, emb_dim)
        self.content = _ContentFeatures(features)

        layers: list[nn.Module] = []
        width = emb_dim * 2 + self.content.width
        for hidden in hidden_layers:
            layers.extend([nn.Linear(width, hidden), nn.ReLU()])
            width = hidden
        self.mlp = nn.Sequential(*layers)
        self.output = nn.Linear(width, 1)

    def forward(self, user_idx: torch.Tensor, item_idx: torch.Tensor) -> torch.Tensor:
        combined = torch.cat(
            [
                self.user_embedding(user_idx),
                self.item_embedding(item_idx),
                self.content(item_idx),
            ],
            dim=1,
        )
        # Logits, not probabilities: the loss applies the sigmoid itself.
        return self.output(self.mlp(combined)).squeeze(-1)
