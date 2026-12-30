"""Training, evaluation and split management for the arithmetic tasks.

The experiments deliberately vary the *test* fraction (50%, 90%, ...) rather
than holding it fixed. With 20,000 possible queries, a 90% test split leaves
only 2,000 training examples, which is where it becomes visible that the models
are learning per-operation patterns rather than arithmetic: accuracy collapses
for operation types that happen to be rare in the smaller training set.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

logger = logging.getLogger(__name__)


@dataclass
class Splits:
    """One train/test split, keeping the raw query strings for analysis."""

    x_train: np.ndarray
    x_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    queries_train: np.ndarray
    queries_test: np.ndarray


def make_splits(
    inputs: np.ndarray,
    targets: np.ndarray,
    queries: np.ndarray,
    test_size: float = 0.9,
    seed: int = 42,
) -> Splits:
    """Split inputs, targets and query strings together."""
    x_train, x_test, y_train, y_test, queries_train, queries_test = train_test_split(
        inputs, targets, queries, test_size=test_size, random_state=seed, shuffle=True
    )
    logger.info(
        "Split: %d train / %d test (test_size=%.2f)", len(x_train), len(x_test), test_size
    )
    return Splits(x_train, x_test, y_train, y_test, queries_train, queries_test)


@dataclass
class SequenceResult:
    """Accuracy of a sequence model, per character and per whole answer."""

    name: str
    character_accuracy: float
    sequence_accuracy: float
    history: dict[str, list[float]]

    def __str__(self) -> str:
        return (
            f"{self.name}: {self.sequence_accuracy:.3f} exact answers, "
            f"{self.character_accuracy:.3f} per character"
        )


def train_sequence_model(
    model,
    splits: Splits,
    epochs: int = 30,
    batch_size: int = 64,
) -> SequenceResult:
    """Fit a text/image -> text model and score it on exact-answer accuracy."""
    history = model.fit(
        splits.x_train,
        splits.y_train,
        batch_size=batch_size,
        epochs=epochs,
        verbose=2,
    )

    predictions = model.predict(splits.x_test, verbose=0)
    predicted_chars = np.argmax(predictions, axis=-1)
    target_chars = np.argmax(splits.y_test, axis=-1)

    character_accuracy = float((predicted_chars == target_chars).mean())
    # The metric that actually matters: every character of the answer right.
    sequence_accuracy = float((predicted_chars == target_chars).all(axis=1).mean())

    result = SequenceResult(
        name=model.name,
        character_accuracy=character_accuracy,
        sequence_accuracy=sequence_accuracy,
        history={key: [float(v) for v in values] for key, values in history.history.items()},
    )
    logger.info("%s", result)
    return result


def train_image_decoder(
    model,
    splits: Splits,
    epochs: int = 30,
    batch_size: int = 64,
    branched: bool = False,
) -> dict[str, list[float]]:
    """Fit a text -> image model.

    The branched model has one output per digit, so its targets have to be
    handed over as a list of three image stacks rather than one tensor.
    """
    targets = (
        [splits.y_train[:, index] for index in range(splits.y_train.shape[1])]
        if branched
        else splits.y_train
    )
    history = model.fit(
        splits.x_train, targets, batch_size=batch_size, epochs=epochs, verbose=2
    )
    return {key: [float(v) for v in values] for key, values in history.history.items()}


def plot_generated_answers(
    model,
    splits: Splits,
    output_path: str | Path,
    num_examples: int = 5,
    branched: bool = False,
) -> Path:
    """Save predicted answer images next to the true ones."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    predictions = model.predict(splits.x_test[:num_examples], verbose=0)
    if branched:
        predictions = np.stack(predictions, axis=1)
    predictions = np.squeeze(predictions)
    truth = np.squeeze(splits.y_test[:num_examples])

    figure, axes = plt.subplots(num_examples, 2, figsize=(8, 2 * num_examples))
    for row in range(num_examples):
        axes[row, 0].imshow(np.hstack(truth[row]), cmap="gray")
        axes[row, 0].set_title(f"True ({splits.queries_test[row]})", fontsize=9)
        axes[row, 1].imshow(np.hstack(predictions[row]), cmap="gray")
        axes[row, 1].set_title("Predicted", fontsize=9)
        for column in range(2):
            axes[row, column].axis("off")

    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)
    return output_path
