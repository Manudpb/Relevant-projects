"""Heatmaps of true and predicted flows.

The error metrics hide *where* the model goes wrong. Side-by-side heatmaps of a
single timestep show the pattern that the numbers do not: predictions line up
well in high-activity cells at peak hours, and drift negative in quiet cells at
night.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")  # Figures are written to disk, not displayed.
import matplotlib.pyplot as plt  # noqa: E402


def plot_flow_map(
    flow: np.ndarray,
    output_path: str | Path,
    title: str = "Inflow",
    cmap: str = "Blues",
) -> Path:
    """Plot one ``(H, W)`` flow map."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    figure, axis = plt.subplots(figsize=(8, 6))
    image = axis.imshow(flow, cmap=cmap, origin="lower")
    axis.set_title(title)
    axis.set_xlabel("Grid longitude")
    axis.set_ylabel("Grid latitude")
    figure.colorbar(image, ax=axis, label="Count")
    figure.savefig(output_path, bbox_inches="tight", dpi=150)
    plt.close(figure)
    return output_path


def plot_true_vs_predicted(
    true_flow: np.ndarray,
    predicted_flow: np.ndarray,
    output_path: str | Path,
    title: str = "",
) -> Path:
    """Plot true and predicted maps side by side on a shared colour scale."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # A shared scale is what makes the two panels comparable at a glance.
    vmin = float(min(true_flow.min(), predicted_flow.min()))
    vmax = float(max(true_flow.max(), predicted_flow.max()))

    figure, axes = plt.subplots(1, 2, figsize=(12, 5))
    for axis, flow, label in zip(axes, (true_flow, predicted_flow), ("True", "Predicted")):
        image = axis.imshow(flow, cmap="Blues", origin="lower", vmin=vmin, vmax=vmax)
        axis.set_title(f"{label} {title}".strip())
        axis.set_xlabel("Grid longitude")
        axis.set_ylabel("Grid latitude")
        figure.colorbar(image, ax=axis, label="Count")

    figure.tight_layout()
    figure.savefig(output_path, bbox_inches="tight", dpi=150)
    plt.close(figure)
    return output_path


def window_to_map(
    window: np.ndarray, timestep: int, grid_shape: tuple[int, int]
) -> np.ndarray:
    """Pull one forecast timestep out of a ``(channels, horizon)`` window.

    ``window`` is one sample of the model output, so channels are grid cells;
    this reshapes them back into the ``grid_shape`` map.
    """
    return window[:, timestep].reshape(grid_shape)


def negative_fraction(predictions: np.ndarray) -> float:
    """Share of predicted values below zero -- the headline failure mode."""
    return float((predictions < 0).mean())
