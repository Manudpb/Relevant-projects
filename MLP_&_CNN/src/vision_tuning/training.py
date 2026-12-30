"""Compile, fit and evaluate a classifier, recording what the sweep compares."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from .data import Split

logger = logging.getLogger(__name__)


@dataclass
class ModelResult:
    """One row of the architecture comparison."""

    name: str
    test_loss: float
    test_accuracy: float
    num_parameters: int
    history: dict[str, list[float]] = field(default_factory=dict)

    def __str__(self) -> str:
        return (
            f"{self.name}: accuracy {self.test_accuracy:.4f}, loss {self.test_loss:.4f}, "
            f"{self.num_parameters:,} parameters"
        )


def compile_classifier(model, learning_rate: float | None = None):
    """Compile with Adam and sparse categorical cross-entropy."""
    from tensorflow.keras.optimizers import Adam

    model.compile(
        optimizer=Adam(learning_rate=learning_rate) if learning_rate else Adam(),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def train_and_evaluate(
    model,
    split: Split,
    epochs: int = 30,
    batch_size: int | None = None,
    callbacks: list | None = None,
    learning_rate: float | None = None,
) -> ModelResult:
    """Fit on the training split, score on the test split."""
    compile_classifier(model, learning_rate)

    history = model.fit(
        split.x_train,
        split.y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_data=(split.x_val, split.y_val),
        callbacks=callbacks or [],
        verbose=2,
    )
    test_loss, test_accuracy = model.evaluate(split.x_test, split.y_test, verbose=0)

    result = ModelResult(
        name=model.name,
        test_loss=float(test_loss),
        test_accuracy=float(test_accuracy),
        num_parameters=int(model.count_params()),
        history={key: [float(v) for v in values] for key, values in history.history.items()},
    )
    logger.info("%s", result)
    return result


def classification_report(model, split: Split) -> str:
    """Per-class precision/recall plus the confusion matrix, as text."""
    import numpy as np
    from sklearn.metrics import classification_report as sk_report
    from sklearn.metrics import confusion_matrix

    predictions = np.argmax(model.predict(split.x_test, verbose=0), axis=1)
    matrix = confusion_matrix(split.y_test, predictions)
    report = sk_report(split.y_test, predictions, target_names=list(split.class_names))
    return f"{matrix}\n\n{report}"
