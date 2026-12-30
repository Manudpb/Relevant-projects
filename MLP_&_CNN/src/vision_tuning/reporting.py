"""Plots and tables for the architecture comparison."""

from __future__ import annotations

import csv
from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Figures are written to disk so sweeps run headless.
import matplotlib.pyplot as plt  # noqa: E402

from .training import ModelResult  # noqa: E402


def plot_training_history(history: dict[str, list[float]], output_path: str | Path, title: str = "") -> Path:
    """Accuracy and loss, training vs validation, side by side."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    epochs = range(1, len(history.get("loss", [])) + 1)
    figure, (accuracy_axis, loss_axis) = plt.subplots(1, 2, figsize=(12, 5))

    if "accuracy" in history:
        accuracy_axis.plot(epochs, history["accuracy"], "bo-", label="Training")
    if "val_accuracy" in history:
        accuracy_axis.plot(epochs, history["val_accuracy"], "ro-", label="Validation")
    accuracy_axis.set_title(f"{title} accuracy".strip())
    accuracy_axis.set_xlabel("Epoch")
    accuracy_axis.set_ylabel("Accuracy")
    accuracy_axis.grid(True)
    accuracy_axis.legend()

    loss_axis.plot(epochs, history.get("loss", []), "bo-", label="Training")
    if "val_loss" in history:
        loss_axis.plot(epochs, history["val_loss"], "ro-", label="Validation")
    loss_axis.set_title(f"{title} loss".strip())
    loss_axis.set_xlabel("Epoch")
    loss_axis.set_ylabel("Loss")
    loss_axis.grid(True)
    loss_axis.legend()

    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)
    return output_path


def plot_parameters_vs_metric(
    results: Sequence[ModelResult],
    output_path: str | Path,
    metric: str = "test_loss",
    title: str = "",
    annotate: bool = True,
) -> Path:
    """Scatter a metric against parameter count on a log x-axis.

    This is the figure that shows the U-shape: loss falls as capacity grows,
    bottoms out, then rises again once the model has enough parameters to
    memorise the training set.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    ordered = sorted(results, key=lambda result: result.num_parameters)
    parameters = [result.num_parameters for result in ordered]
    values = [getattr(result, metric) for result in ordered]

    figure, axis = plt.subplots(figsize=(10, 6))
    axis.plot(parameters, values, color="gray", linestyle="-", alpha=0.5)
    axis.scatter(parameters, values, color="tab:blue")

    if annotate:
        for result, parameter, value in zip(ordered, parameters, values, strict=True):
            axis.annotate(result.name, (parameter, value), fontsize=8, ha="right")

    axis.set_xscale("log")
    axis.set_xlabel("Number of parameters (log scale)")
    axis.set_ylabel(metric.replace("_", " ").title())
    axis.set_title(title or f"{metric.replace('_', ' ').title()} vs parameter count")
    axis.grid(True, alpha=0.3)

    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)
    return output_path


def write_results_csv(results: Sequence[ModelResult], output_path: str | Path) -> Path:
    """Write the comparison table, ordered by parameter count."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["model", "num_parameters", "test_loss", "test_accuracy"])
        for result in sorted(results, key=lambda item: item.num_parameters):
            writer.writerow(
                [result.name, result.num_parameters, result.test_loss, result.test_accuracy]
            )
    return output_path


def print_table(results: Sequence[ModelResult], top: int | None = None) -> None:
    """Print the results sorted by accuracy, best first."""
    ordered = sorted(results, key=lambda result: result.test_accuracy, reverse=True)
    if top:
        ordered = ordered[:top]

    print(f"\n{'model':<28}{'params':>12}{'loss':>10}{'accuracy':>10}")
    for result in ordered:
        print(
            f"{result.name:<28}{result.num_parameters:>12,}"
            f"{result.test_loss:>10.4f}{result.test_accuracy:>10.4f}"
        )
