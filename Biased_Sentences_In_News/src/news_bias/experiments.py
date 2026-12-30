"""The experiment grid from the report, as runnable configurations.

Each entry pairs a label-aggregation strategy (or a dataset combination) with
the accuracy the BERT model reached in the report, so a re-run can be compared
against the published number directly.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from pathlib import Path

from .data import (
    AGGREGATIONS,
    LabelledText,
    load_babe,
    load_lim_dataset,
    to_three_point_scale,
)
from .training import RunResult, TrainingConfig, make_splits, train_and_evaluate

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Experiment:
    """One row of the results table."""

    name: str
    description: str
    #: Key into :data:`news_bias.data.AGGREGATIONS`, or None when BABE-only.
    aggregation: str | None
    #: Whether the BABE dataset is needed.
    uses_babe: bool = False
    #: Train on BABE, test on the Lim articles (cross-dataset generalisation).
    train_on_babe_test_on_lim: bool = False
    num_classes: int = 4
    #: Accuracy reported for the BERT model in docs/.
    reported_accuracy: float | None = None


EXPERIMENTS: dict[str, Experiment] = {
    "prioritise-preknow": Experiment(
        name="prioritise-preknow",
        description="Use informed annotators' majority label, fall back to uninformed.",
        aggregation="prioritise-preknow",
        reported_accuracy=0.60,
    ),
    "weighted-50-50": Experiment(
        name="weighted-50-50",
        description="Blend both annotator groups' majorities with equal weight.",
        aggregation="weighted-50-50",
        reported_accuracy=0.59,
    ),
    "weighted-80-20": Experiment(
        name="weighted-80-20",
        description="Blend both groups, weighting informed annotators 0.8 to 0.2.",
        aggregation="weighted-80-20",
        reported_accuracy=0.61,
    ),
    "ignore-preknow": Experiment(
        name="ignore-preknow",
        description="Ignore annotator knowledge: train on all 215 raw labels.",
        aggregation="ignore-preknow",
        reported_accuracy=0.42,
    ),
    "babe-to-lim": Experiment(
        name="babe-to-lim",
        description="Train on BABE, test on the Lim articles (3-point scale).",
        aggregation="majority",
        uses_babe=True,
        train_on_babe_test_on_lim=True,
        num_classes=3,
        reported_accuracy=0.33,
    ),
    "babe-only": Experiment(
        name="babe-only",
        description="Train and test on BABE alone (3-point scale).",
        aggregation=None,
        uses_babe=True,
        num_classes=3,
        reported_accuracy=0.71,
    ),
}


def load_experiment_data(
    experiment: Experiment,
    lim_path: str | Path | None = None,
    babe_path: str | Path | None = None,
) -> tuple[LabelledText, LabelledText | None]:
    """Return ``(training_data, fixed_test_set)`` for an experiment.

    ``fixed_test_set`` is None when the experiment splits its training data in
    the usual 80/10/10 way; it is set only for the cross-dataset experiment,
    where the whole Lim dataset serves as the test set.
    """
    if experiment.uses_babe:
        if babe_path is None:
            raise ValueError(f"Experiment {experiment.name!r} needs --babe")
        babe = load_babe(babe_path)

        if not experiment.train_on_babe_test_on_lim:
            return babe, None

        if lim_path is None:
            raise ValueError(f"Experiment {experiment.name!r} needs --lim as the test set")
        lim_frame = load_lim_dataset(lim_path)
        lim = AGGREGATIONS[experiment.aggregation or "majority"](lim_frame)
        return babe, to_three_point_scale(lim)

    if lim_path is None:
        raise ValueError(f"Experiment {experiment.name!r} needs --lim")
    frame = load_lim_dataset(lim_path)
    data = AGGREGATIONS[experiment.aggregation or "majority"](frame)
    logger.info("Label distribution:\n%s", data.class_counts())
    return data, None


def run_experiment(
    experiment: Experiment,
    lim_path: str | Path | None = None,
    babe_path: str | Path | None = None,
    config: TrainingConfig | None = None,
) -> RunResult:
    """Run one experiment end to end and return its result."""
    config = replace(
        config or TrainingConfig(), num_classes=experiment.num_classes
    )
    data, fixed_test = load_experiment_data(experiment, lim_path, babe_path)

    if fixed_test is not None:
        # No validation split: the Lim dataset is held out entirely as the test set.
        return train_and_evaluate(train=data, test=fixed_test, config=config)

    splits = make_splits(data, config)
    return train_and_evaluate(
        train=splits.train,
        test=splits.test,
        validation=splits.validation,
        config=config,
    )
