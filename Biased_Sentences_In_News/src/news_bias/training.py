"""Dataset construction, training and evaluation."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import tensorflow as tf
from sklearn.model_selection import train_test_split

from .data import LabelledText
from .model import build_classifier, compile_classifier

logger = logging.getLogger(__name__)


@dataclass
class TrainingConfig:
    """Hyperparameters of a fine-tuning run (defaults as reported)."""

    batch_size: int = 8
    epochs: int = 20
    learning_rate: float = 1e-5
    dropout: float = 0.1
    num_classes: int = 4
    #: Fraction held out of training, split evenly into validation and test.
    holdout_size: float = 0.2
    early_stopping_patience: int | None = 3
    random_state: int = 42
    encoder_name: str | None = None


@dataclass
class Splits:
    """An 80/10/10 train / validation / test split."""

    train: LabelledText
    validation: LabelledText
    test: LabelledText

    def sizes(self) -> dict[str, int]:
        return {
            "train": len(self.train),
            "validation": len(self.validation),
            "test": len(self.test),
        }


@dataclass
class RunResult:
    """Outcome of one fine-tuning run."""

    test_accuracy: float
    test_loss: float
    history: dict[str, list[float]] = field(default_factory=dict)

    def __str__(self) -> str:
        return f"test accuracy {self.test_accuracy:.2f} (loss {self.test_loss:.4f})"


def make_splits(data: LabelledText, config: TrainingConfig) -> Splits:
    """Split into 80% train and two 10% halves for validation and test."""
    train_texts, rest_texts, train_labels, rest_labels = train_test_split(
        data.texts,
        data.labels,
        test_size=config.holdout_size,
        random_state=config.random_state,
    )
    val_texts, test_texts, val_labels, test_labels = train_test_split(
        rest_texts, rest_labels, test_size=0.5, random_state=config.random_state
    )
    splits = Splits(
        train=LabelledText(train_texts, train_labels),
        validation=LabelledText(val_texts, val_labels),
        test=LabelledText(test_texts, test_labels),
    )
    logger.info("Split sizes: %s", splits.sizes())
    return splits


def to_tf_dataset(
    data: LabelledText, batch_size: int, shuffle: bool = False
) -> tf.data.Dataset:
    """Wrap texts and labels in a batched, prefetched ``tf.data.Dataset``."""
    dataset = tf.data.Dataset.from_tensor_slices((data.texts.values, data.labels.values))
    if shuffle:
        dataset = dataset.shuffle(len(data))
    return dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def train_and_evaluate(
    train: LabelledText,
    test: LabelledText,
    validation: LabelledText | None = None,
    config: TrainingConfig | None = None,
) -> RunResult:
    """Fine-tune the classifier on ``train`` and report accuracy on ``test``."""
    config = config or TrainingConfig()

    model = build_classifier(
        num_classes=config.num_classes,
        dropout=config.dropout,
        **({"encoder_name": config.encoder_name} if config.encoder_name else {}),
    )
    compile_classifier(model, learning_rate=config.learning_rate)
    model.summary(print_fn=logger.info)

    callbacks = []
    # Early stopping needs a validation signal to monitor.
    if config.early_stopping_patience and validation is not None:
        callbacks.append(
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=config.early_stopping_patience,
                restore_best_weights=True,
            )
        )

    history = model.fit(
        to_tf_dataset(train, config.batch_size, shuffle=True),
        validation_data=(
            to_tf_dataset(validation, config.batch_size) if validation is not None else None
        ),
        epochs=config.epochs,
        callbacks=callbacks,
    )

    loss, accuracy = model.evaluate(to_tf_dataset(test, config.batch_size))
    logger.info("Test accuracy: %.2f", accuracy)
    return RunResult(
        test_accuracy=float(accuracy),
        test_loss=float(loss),
        history={key: [float(v) for v in values] for key, values in history.history.items()},
    )
