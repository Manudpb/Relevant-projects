"""The three experiment suites: MLP sweep, CNN zoo, and clock reading."""

from __future__ import annotations

import logging
from pathlib import Path

from .data import DATASETS, Split
from .models.clock import ClockHead, build_clock_model, default_callbacks
from .models.cnn_zoo import CNN_ZOO, learning_rate_schedule
from .models.mlp import (
    BEST_ON_FASHION_MNIST,
    HIGH_PARAMETER_WIDTHS,
    LOW_PARAMETER_WIDTHS,
    SWEEP_WIDTHS,
    Regularization,
    build_mlp,
)
from .reporting import (
    plot_parameters_vs_metric,
    plot_training_history,
    print_table,
    write_results_csv,
)
from .training import ModelResult, train_and_evaluate

logger = logging.getLogger(__name__)


def load_split(dataset: str) -> Split:
    """Load one of the benchmark datasets by name."""
    try:
        return DATASETS[dataset]()
    except KeyError:
        raise ValueError(
            f"Unknown dataset {dataset!r}; choose from {sorted(DATASETS)}"
        ) from None


def run_mlp_sweep(
    dataset: str = "fashion-mnist",
    epochs: int = 20,
    output_dir: str | Path = "outputs",
    include_extremes: bool = True,
    best_only: bool = False,
) -> list[ModelResult]:
    """Sweep MLP width, depth and regularisation over the parameter-count range.

    ``best_only`` runs just the three architectures that won on Fashion-MNIST --
    the transfer check that asks whether those choices still hold on CIFAR-10.
    """
    split = load_split(dataset)
    output_dir = Path(output_dir)
    results: list[ModelResult] = []

    if best_only:
        configurations = list(BEST_ON_FASHION_MNIST)
    else:
        configurations = [
            (widths, regularization)
            for widths in SWEEP_WIDTHS
            for regularization in Regularization
        ]
        if include_extremes:
            configurations += [
                (widths, Regularization.NONE)
                for widths in (*LOW_PARAMETER_WIDTHS, *HIGH_PARAMETER_WIDTHS)
            ]

    for widths, regularization in configurations:
        model = build_mlp(
            widths,
            regularization,
            input_shape=split.input_shape,
            num_classes=split.num_classes,
        )
        result = train_and_evaluate(model, split, epochs=epochs)
        results.append(result)
        plot_training_history(
            result.history, output_dir / f"mlp_{dataset}_{result.name}.png", title=result.name
        )

    write_results_csv(results, output_dir / f"mlp_{dataset}_results.csv")
    plot_parameters_vs_metric(
        results,
        output_dir / f"mlp_{dataset}_params_vs_loss.png",
        metric="test_loss",
        title=f"MLP test loss vs parameter count ({dataset})",
    )
    print_table(results)
    return results


def run_cnn_zoo(
    dataset: str = "fashion-mnist",
    epochs: int = 30,
    output_dir: str | Path = "outputs",
    only: list[str] | None = None,
) -> list[ModelResult]:
    """Train every architecture in the zoo (or the subset named in ``only``)."""
    split = load_split(dataset)
    output_dir = Path(output_dir)
    names = only or list(CNN_ZOO)
    results: list[ModelResult] = []

    for name in names:
        if name not in CNN_ZOO:
            raise ValueError(f"Unknown architecture {name!r}; choose from {sorted(CNN_ZOO)}")

        logger.info("Training %s on %s", name, dataset)
        model = CNN_ZOO[name](input_shape=split.input_shape, num_classes=split.num_classes)

        # The deep network needs the step-decay schedule to train at all.
        callbacks = None
        if name == "deep":
            from tensorflow.keras.callbacks import LearningRateScheduler

            callbacks = [LearningRateScheduler(learning_rate_schedule)]

        result = train_and_evaluate(model, split, epochs=epochs, callbacks=callbacks)
        results.append(result)
        plot_training_history(
            result.history, output_dir / f"cnn_{dataset}_{name}.png", title=result.name
        )

    write_results_csv(results, output_dir / f"cnn_{dataset}_results.csv")
    for metric in ("test_loss", "test_accuracy"):
        plot_parameters_vs_metric(
            results,
            output_dir / f"cnn_{dataset}_params_vs_{metric}.png",
            metric=metric,
            title=f"CNN {metric.replace('_', ' ')} vs parameter count ({dataset})",
        )
    print_table(results)
    return results


def run_clock(
    data_dir: str | Path,
    head: ClockHead = ClockHead.MULTIHEAD,
    epochs: int = 30,
    batch_size: int = 128,
    augmentation_factor: int = 25,
    output_dir: str | Path = "outputs",
) -> float:
    """Train one clock-reading model and report its mean CSD in minutes."""
    import numpy as np

    from .clock_data import (
        augment_per_label,
        load_clock_data,
        one_hot_heads,
        to_decimal_hours,
        to_minutes,
        to_rgb,
    )
    from .metrics import heads_to_minutes, mean_common_sense_difference

    output_dir = Path(output_dir)
    split = load_clock_data(data_dir)

    train_images, train_labels = augment_per_label(
        split.x_train, split.y_train, scale_factor=augmentation_factor
    )
    x_train = to_rgb(train_images)
    x_val = to_rgb(split.x_val)
    x_test = to_rgb(split.x_test)

    model = build_clock_model(head=head, image_size=split.image_size)
    callbacks = default_callbacks(str(output_dir / f"clock_{head.value}.keras"))

    if head is ClockHead.MULTIHEAD:
        train_hours, train_minutes = one_hot_heads(train_labels)
        val_hours, val_minutes = one_hot_heads(split.y_val)

        history = model.fit(
            x_train,
            {"hour_output": train_hours, "minute_output": train_minutes},
            epochs=epochs,
            batch_size=batch_size,
            validation_data=(x_val, {"hour_output": val_hours, "minute_output": val_minutes}),
            callbacks=callbacks,
            verbose=2,
        )
        hour_probabilities, minute_probabilities = model.predict(x_test, verbose=0)
        predicted_minutes = heads_to_minutes(hour_probabilities, minute_probabilities)

    elif head is ClockHead.MULTIHEAD_REGRESSION:
        train_hours, _ = one_hot_heads(train_labels)
        val_hours, _ = one_hot_heads(split.y_val)

        history = model.fit(
            x_train,
            {"hour_output": train_hours, "minute_output": train_labels[:, 1]},
            epochs=epochs,
            batch_size=batch_size,
            validation_data=(
                x_val,
                {"hour_output": val_hours, "minute_output": split.y_val[:, 1]},
            ),
            callbacks=callbacks,
            verbose=2,
        )
        hour_probabilities, minute_predictions = model.predict(x_test, verbose=0)
        predicted_minutes = (
            np.argmax(hour_probabilities, axis=1) * 60 + minute_predictions.ravel()
        )

    elif head is ClockHead.CLASSIFICATION:
        from tensorflow.keras.utils import to_categorical

        history = model.fit(
            x_train,
            to_categorical(to_minutes(train_labels), num_classes=720),
            epochs=epochs,
            batch_size=batch_size,
            validation_data=(x_val, to_categorical(to_minutes(split.y_val), num_classes=720)),
            callbacks=callbacks,
            verbose=2,
        )
        predicted_minutes = np.argmax(model.predict(x_test, verbose=0), axis=1)

    else:
        encode = (
            to_decimal_hours if head is ClockHead.REGRESSION_DECIMAL else to_minutes
        )
        history = model.fit(
            x_train,
            encode(train_labels),
            epochs=epochs,
            batch_size=batch_size,
            validation_data=(x_val, encode(split.y_val)),
            callbacks=callbacks,
            verbose=2,
        )
        predictions = model.predict(x_test, verbose=0).ravel()
        # Decimal hours have to come back to minutes before scoring.
        predicted_minutes = (
            predictions * 60 if head is ClockHead.REGRESSION_DECIMAL else predictions
        )

    csd = mean_common_sense_difference(to_minutes(split.y_test), predicted_minutes)
    plot_training_history(
        {key: [float(v) for v in values] for key, values in history.history.items()},
        output_dir / f"clock_{head.value}_history.png",
        title=f"clock {head.value}",
    )

    print(f"\nclock {head.value}: mean common-sense difference {csd:.2f} minutes")
    return csd
