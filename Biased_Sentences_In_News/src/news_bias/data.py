"""Loading and label aggregation for the biased-news datasets.

Two datasets are used:

* **Lim et al. (2020)** -- 46 news articles, 215 bias labels on a four-point
  scale (Neutral / Slightly biased / Biased / Very biased). Crucially, each
  label records whether the annotator already knew about the news event
  (``preknow = yes|no``). Several annotators rate the same article, so one
  article has several (possibly disagreeing) labels.
* **BABE** (Spinde et al., 2021) -- ~3,500 sentences on a three-point scale,
  used as extra training data because the first dataset is tiny.

The central modelling question is how to collapse several annotator labels for
one article into a single training label. Each strategy in
:data:`AGGREGATIONS` is one answer to that question.

Label convention: this module always emits **0-based** labels
(0 = Neutral ... 3 = Very biased), matching a 4-way softmax head. The source CSV
stores ``article_bias`` as 1-4.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

#: Human-readable class names, indexed by the 0-based label.
CLASS_NAMES = ("Neutral", "Slightly biased", "Biased", "Very biased")

#: The article text is stored as 20 separate sentence columns, s0..s19.
SENTENCE_COLUMNS = tuple(f"s{i}" for i in range(20))

#: BABE's three opinion labels mapped onto the coarse 3-point scale.
BABE_LABEL_MAP = {
    "Entirely factual": 0,
    "Somewhat factual but also opinionated": 1,
    "Expresses writer’s opinion": 2,
    "Expresses writer's opinion": 2,
}

#: Collapsing the 4-point scale to BABE's 3-point scale (Biased + Very biased merge).
FOUR_TO_THREE = {1: 0, 2: 1, 3: 2, 4: 2}


@dataclass
class LabelledText:
    """Texts and 0-based integer labels, ready to be batched."""

    texts: pd.Series
    labels: pd.Series

    def __len__(self) -> int:
        return len(self.texts)

    def class_counts(self) -> pd.Series:
        return self.labels.value_counts().sort_index()


def load_lim_dataset(path: str | Path) -> pd.DataFrame:
    """Load the Lim et al. CSV and add the reconstructed ``full_article`` column."""
    frame = pd.read_csv(path)
    frame["full_article"] = _join_sentences(frame)
    logger.info(
        "Loaded %d annotator rows over %d articles",
        len(frame),
        frame["id_article"].nunique(),
    )
    return frame


def _join_sentences(frame: pd.DataFrame) -> pd.Series:
    """Concatenate the s0..s19 sentence columns into one article string."""
    joined = frame[list(SENTENCE_COLUMNS)].fillna("").agg(" ".join, axis=1)
    # The first sentence carries a "[0]: " annotation marker in the source file.
    return joined.str.replace("[0]: ", "", regex=False)


def _majority(series: pd.Series) -> float | None:
    """Most frequent value, or None when the group is empty."""
    mode = series.mode()
    return mode.iloc[0] if not mode.empty else None


def _per_article_majorities(frame: pd.DataFrame) -> pd.DataFrame:
    """Per-article majority label for each annotator-knowledge group."""
    grouped = frame.groupby(["id_article", "preknow"])["article_bias"].agg(_majority)
    wide = grouped.unstack("preknow")
    for column in ("yes", "no"):
        if column not in wide:
            wide[column] = pd.NA
    return wide.rename(columns={"yes": "preknow_yes", "no": "preknow_no"})


def _articles(frame: pd.DataFrame) -> pd.DataFrame:
    """One row per article: id, title, event and text."""
    return (
        frame[["id_article", "doctitle", "full_article", "id_event"]]
        .drop_duplicates(subset="id_article")
        .set_index("id_article")
    )


# --- Aggregation strategies ----------------------------------------------


def aggregate_prioritise_preknow(frame: pd.DataFrame) -> LabelledText:
    """Trust informed annotators: use ``preknow=yes``, fall back to ``preknow=no``.

    Lim et al. report that annotators who already knew the event label more
    consistently. 43 of the 46 articles have at least one such annotator; the
    other 3 fall back to the uninformed majority.

    Side effect worth knowing: informed annotators almost never chose "Very
    biased", so that class disappears entirely after this aggregation.
    """
    majorities = _per_article_majorities(frame)
    labels = majorities["preknow_yes"].fillna(majorities["preknow_no"])
    return _assemble(frame, labels)


def aggregate_weighted(weight_yes: float = 0.5, weight_no: float = 0.5) -> Callable[[pd.DataFrame], LabelledText]:
    """Blend both groups' majority labels, then round to the nearest class.

    Because roughly 75% of labels come from uninformed annotators, a 0.5/0.5
    weighting already tilts towards the informed group per *article*. The
    reported experiments used (0.5, 0.5) and (0.8, 0.2).

    Note: articles missing one group's majority contribute 0 for that term, as
    in the original experiments, which pulls those articles towards "Neutral".
    """

    def aggregate(frame: pd.DataFrame) -> LabelledText:
        majorities = _per_article_majorities(frame)
        blended = (
            weight_yes * majorities["preknow_yes"].fillna(0).astype(float)
            + weight_no * majorities["preknow_no"].fillna(0).astype(float)
        ).round()
        return _assemble(frame, blended)

    return aggregate


def aggregate_ignore_preknow(frame: pd.DataFrame) -> LabelledText:
    """Discard the knowledge status: every annotator row is a training example.

    This keeps all 215 labels (the same article appears several times, sometimes
    with conflicting labels) rather than collapsing to 46 articles.
    """
    labels = frame["article_bias"].astype(int) - 1
    return LabelledText(texts=frame["full_article"], labels=labels)


def aggregate_majority(frame: pd.DataFrame) -> LabelledText:
    """One label per article: the most frequent label across all annotators."""
    labels = frame.groupby("id_article")["article_bias"].agg(_majority)
    return _assemble(frame, labels)


AGGREGATIONS: dict[str, Callable[[pd.DataFrame], LabelledText]] = {
    "prioritise-preknow": aggregate_prioritise_preknow,
    "weighted-50-50": aggregate_weighted(0.5, 0.5),
    "weighted-80-20": aggregate_weighted(0.8, 0.2),
    "ignore-preknow": aggregate_ignore_preknow,
    "majority": aggregate_majority,
}


def _assemble(frame: pd.DataFrame, labels: pd.Series) -> LabelledText:
    """Join per-article labels to article texts and shift labels to 0-based."""
    articles = _articles(frame)
    labels = labels.dropna()
    aligned = articles.loc[labels.index]
    return LabelledText(
        texts=aligned["full_article"].reset_index(drop=True),
        labels=(labels.astype(int) - 1).reset_index(drop=True),
    )


# --- BABE -----------------------------------------------------------------


def load_babe(path: str | Path) -> LabelledText:
    """Load the BABE sentences, dropping rows the annotators could not agree on."""
    frame = pd.read_excel(path)
    frame = frame[frame["label_opinion"] != "No agreement"]
    labels = frame["label_opinion"].map(BABE_LABEL_MAP)

    unmapped = labels.isna().sum()
    if unmapped:
        logger.warning("Dropping %d BABE rows with an unrecognised label", unmapped)
    keep = labels.notna()

    logger.info("Loaded %d BABE sentences", int(keep.sum()))
    return LabelledText(
        texts=frame.loc[keep, "text"].reset_index(drop=True),
        labels=labels[keep].astype(int).reset_index(drop=True),
    )


def to_three_point_scale(data: LabelledText) -> LabelledText:
    """Collapse the 4-point labels to BABE's 3-point scale.

    Needed to train on BABE and test on Lim et al.: "Biased" and "Very biased"
    both map to BABE's "Expresses writer's opinion".
    """
    # Labels are 0-based here, so shift back to the 1-4 scale FOUR_TO_THREE uses.
    mapped = (data.labels + 1).map(FOUR_TO_THREE)
    return LabelledText(texts=data.texts, labels=mapped.astype(int))
