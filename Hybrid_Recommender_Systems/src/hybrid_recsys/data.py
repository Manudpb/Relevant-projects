"""Interaction data and item-side features.

The dataset is extremely sparse: ~346K interactions over 323K users and 65K
items, with 94.6% of users having exactly one interaction. Collaborative signal
alone is therefore not enough for most users, which is why both models are
*hybrid*: every item carries content features (TF-IDF of its title, an encoded
category, and its scaled average rating) that the model can fall back on when a
user has almost no history.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder, MinMaxScaler

logger = logging.getLogger(__name__)

#: Number of TF-IDF features kept from item titles.
TITLE_FEATURES = 100
#: Width of the learned category embedding.
CATEGORY_EMBEDDING_DIM = 8


def deduplicate_user_sequence(frame: pd.DataFrame) -> pd.DataFrame:
    """Keep each user's first interaction with any given item, in time order.

    Repeat interactions carry no extra signal for implicit-feedback ranking and
    would let a model "predict" an item the user has already consumed.
    """
    return (
        frame.sort_values("timestamp")
        .drop_duplicates(subset=["user_id", "item_id"], keep="first")
        .reset_index(drop=True)
    )


@dataclass
class ItemFeatures:
    """Content features per item index, aligned with the item encoder."""

    title: torch.Tensor  # (num_items, TITLE_FEATURES)
    category: torch.Tensor  # (num_items,) long
    rating: torch.Tensor  # (num_items, 1)
    num_categories: int

    @property
    def title_dim(self) -> int:
        return int(self.title.shape[1])

    def to(self, device: torch.device) -> ItemFeatures:
        return ItemFeatures(
            title=self.title.to(device),
            category=self.category.to(device),
            rating=self.rating.to(device),
            num_categories=self.num_categories,
        )


@dataclass
class Dataset:
    """Everything the models need: encoded interactions, encoders and features."""

    train: pd.DataFrame
    test: pd.DataFrame
    item_encoder: LabelEncoder
    user_encoder: LabelEncoder
    features: ItemFeatures
    #: Item count *including* the BERT4Rec mask token, which is the last index.
    num_items: int
    num_users: int

    @property
    def mask_index(self) -> int:
        """Index of the ``[MASK]`` token used by BERT4Rec."""
        return self.num_items - 1

    @property
    def num_real_items(self) -> int:
        """Item count excluding the mask token."""
        return self.num_items - 1

    def user_history(self) -> dict[int, set[int]]:
        """Per-user set of training item indices, for excluding seen items."""
        return self.train.groupby("user_idx")["item_idx"].apply(set).to_dict()


def build_item_features(item_meta: pd.DataFrame, num_items: int) -> ItemFeatures:
    """Build the per-item content feature tensors from the metadata table."""
    tfidf = TfidfVectorizer(max_features=TITLE_FEATURES)
    title_matrix = tfidf.fit_transform(item_meta["title"].fillna("")).toarray()

    category_encoder = LabelEncoder()
    categories = category_encoder.fit_transform(item_meta["main_category"].fillna("Unknown"))
    ratings = MinMaxScaler().fit_transform(item_meta[["average_rating"]].fillna(0))

    title = torch.zeros((num_items, title_matrix.shape[1]), dtype=torch.float32)
    category = torch.zeros((num_items,), dtype=torch.long)
    rating = torch.zeros((num_items, 1), dtype=torch.float32)

    # Scatter by item index; items missing from the metadata keep zero features.
    indices = torch.as_tensor(item_meta["item_idx"].to_numpy(), dtype=torch.long)
    title[indices] = torch.as_tensor(title_matrix, dtype=torch.float32)
    category[indices] = torch.as_tensor(categories, dtype=torch.long)
    rating[indices] = torch.as_tensor(ratings, dtype=torch.float32)

    logger.info(
        "Built item features: %d titles x %d TF-IDF terms, %d categories",
        num_items,
        title.shape[1],
        len(category_encoder.classes_),
    )
    return ItemFeatures(
        title=title,
        category=category,
        rating=rating,
        num_categories=len(category_encoder.classes_),
    )


def load_dataset(data_dir: str | Path) -> Dataset:
    """Load ``train.csv``, ``test.csv`` and ``item_meta.csv`` from ``data_dir``."""
    data_dir = Path(data_dir)
    train = pd.read_csv(data_dir / "train.csv")
    test = pd.read_csv(data_dir / "test.csv")
    # The metadata export has malformed rows; skipping them loses a few items.
    item_meta = pd.read_csv(
        data_dir / "item_meta.csv", engine="python", on_bad_lines="skip"
    )

    train = deduplicate_user_sequence(train)
    test = deduplicate_user_sequence(test)
    logger.info(
        "Interactions: %d train, %d test, %d items with metadata",
        len(train),
        len(test),
        len(item_meta),
    )

    user_encoder = LabelEncoder().fit(
        pd.concat([train["user_id"], test["user_id"]]).unique()
    )
    item_encoder = LabelEncoder().fit(
        pd.concat([train["item_id"], test["item_id"], item_meta["item_id"]]).unique()
    )

    for frame in (train, test):
        frame["user_idx"] = user_encoder.transform(frame["user_id"])
        frame["item_idx"] = item_encoder.transform(frame["item_id"])
    item_meta["item_idx"] = item_encoder.transform(item_meta["item_id"])

    # The mask token lives one past the last real item.
    num_items = len(item_encoder.classes_) + 1
    features = build_item_features(item_meta, num_items)

    return Dataset(
        train=train,
        test=test,
        item_encoder=item_encoder,
        user_encoder=user_encoder,
        features=features,
        num_items=num_items,
        num_users=len(user_encoder.classes_),
    )


def sparsity_report(dataset: Dataset) -> dict[str, float]:
    """The numbers that explain why this problem is hard."""
    counts = dataset.train.groupby("user_idx").size()
    return {
        "interactions": float(len(dataset.train)),
        "users": float(dataset.num_users),
        "items": float(dataset.num_real_items),
        "single_interaction_user_share": float((counts == 1).mean()),
        "mean_interactions_per_user": float(counts.mean()),
    }
