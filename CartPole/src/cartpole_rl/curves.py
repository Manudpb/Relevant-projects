"""Learning curves.

Every algorithm here is run five times and reported as a curve, because single
RL runs differ enough that one run says very little. Curves are plotted per run
plus a mean, and smoothed with a moving average.

Note on averaging: runs end at different episode counts (a run that learns
faster reaches the step budget in fewer, longer episodes), so the mean is taken
over the shortest run's length.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")  # Curves are written to disk so runs work headless.
import matplotlib.pyplot as plt  # noqa: E402

#: One run is a list of (cumulative environment steps, episode return).
RunRecord = list[tuple[int, float]]


def moving_average(values, window: int = 50) -> np.ndarray:
    """Centred moving average; returns ``len(values) - window + 1`` points."""
    values = np.asarray(values, dtype=float)
    if len(values) < window:
        return values
    return np.convolve(values, np.ones(window) / window, mode="valid")


def _mean_over_shortest(series: list[np.ndarray]) -> np.ndarray:
    shortest = min(len(item) for item in series)
    return np.mean([item[:shortest] for item in series], axis=0)


def plot_learning_curves(
    records: list[RunRecord],
    output_path: str | Path,
    title: str,
    smooth_window: int = 10,
) -> Path:
    """Plot raw and smoothed return-vs-steps curves for every run plus the mean."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    figure, (raw_axis, smooth_axis) = plt.subplots(2, 1, figsize=(12, 10))

    steps_per_run = [np.array([step for step, _ in record]) for record in records]
    returns_per_run = [np.array([value for _, value in record]) for record in records]

    for index, (steps, returns) in enumerate(zip(steps_per_run, returns_per_run, strict=True)):
        raw_axis.plot(steps, returns, alpha=0.6, label=f"Run {index + 1}")
    raw_axis.plot(
        _mean_over_shortest(steps_per_run),
        _mean_over_shortest(returns_per_run),
        color="black",
        linewidth=3,
        label="Mean return",
    )
    raw_axis.set_xlabel("Global training steps")
    raw_axis.set_ylabel("Episode return")
    raw_axis.set_title(f"{title}: learning curve")
    raw_axis.legend()

    smoothed_steps = [moving_average(steps, smooth_window) for steps in steps_per_run]
    smoothed_returns = [moving_average(returns, smooth_window) for returns in returns_per_run]
    for index, (steps, returns) in enumerate(
        zip(smoothed_steps, smoothed_returns, strict=True)
    ):
        smooth_axis.plot(steps, returns, alpha=0.6, label=f"Run {index + 1}")
    smooth_axis.plot(
        _mean_over_shortest(smoothed_steps),
        _mean_over_shortest(smoothed_returns),
        color="black",
        linewidth=3,
        label="Mean return",
    )
    smooth_axis.set_xlabel("Global training steps")
    smooth_axis.set_ylabel(f"Episode return (moving average, window {smooth_window})")
    smooth_axis.set_title(f"{title}: smoothed learning curve")
    smooth_axis.legend()

    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)
    return output_path


def plot_comparison(
    labelled_records: dict[str, list[RunRecord]],
    output_path: str | Path,
    title: str,
    smooth_window: int = 10,
) -> Path:
    """Plot one smoothed mean curve per variant -- the DQN ablation figure."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    figure, axis = plt.subplots(figsize=(12, 6))
    for label, records in labelled_records.items():
        smoothed_steps = [
            moving_average([step for step, _ in record], smooth_window) for record in records
        ]
        smoothed_returns = [
            moving_average([value for _, value in record], smooth_window) for record in records
        ]
        axis.plot(
            _mean_over_shortest(smoothed_steps),
            _mean_over_shortest(smoothed_returns),
            linewidth=2,
            label=label,
        )

    axis.set_xlabel("Global training steps")
    axis.set_ylabel("Episode return (smoothed)")
    axis.set_title(title)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)
    return output_path


def summarise(records: list[RunRecord], last_fraction: float = 0.1) -> dict[str, float]:
    """Mean return over the final ``last_fraction`` of each run, averaged over runs."""
    finals = []
    for record in records:
        returns = [value for _, value in record]
        tail = max(1, int(len(returns) * last_fraction))
        finals.append(float(np.mean(returns[-tail:])))
    return {
        "final_return_mean": float(np.mean(finals)),
        "final_return_std": float(np.std(finals)),
        "episodes_mean": float(np.mean([len(record) for record in records])),
    }
