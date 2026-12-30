"""Turning a flow series into context/forecast windows for MOMENT.

MOMENT expects ``(batch, channels, context_length)`` input and predicts
``(batch, channels, forecast_horizon)``. Windows are cut with a stride equal to
the forecast horizon, so no target timestep appears in two windows -- the split
between train and test stays clean even though the windows overlap in context.
"""

from __future__ import annotations

import logging

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

logger = logging.getLogger(__name__)


def make_windows(
    series: np.ndarray, context_length: int, forecast_horizon: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Cut ``series`` into ``(context, target)`` tensors.

    ``series`` is ``(timesteps, channels)`` or ``(timesteps, H, W)``; everything
    after the time axis is flattened into channels.
    """
    flat = series.reshape(series.shape[0], -1)
    contexts, targets = [], []

    last_start = flat.shape[0] - context_length - forecast_horizon
    for start in range(0, last_start, forecast_horizon):
        contexts.append(flat[start : start + context_length])
        targets.append(
            flat[start + context_length : start + context_length + forecast_horizon]
        )

    if not contexts:
        raise ValueError(
            f"Series of length {flat.shape[0]} is too short for context "
            f"{context_length} + horizon {forecast_horizon}"
        )

    # (n_windows, time, channels) -> model expects (n_windows, channels, time),
    # so the permutation happens in the training loop, once per batch.
    return (
        torch.tensor(np.stack(contexts), dtype=torch.float32),
        torch.tensor(np.stack(targets), dtype=torch.float32),
    )


def make_loader(
    series: np.ndarray,
    context_length: int,
    forecast_horizon: int,
    batch_size: int,
    shuffle: bool,
) -> DataLoader:
    """Build a ``DataLoader`` of ``(context, target, input_mask)`` triples."""
    contexts, targets = make_windows(series, context_length, forecast_horizon)
    # MOMENT takes a per-timestep mask; every context timestep is observed here.
    mask = torch.ones(contexts.shape[:2], dtype=torch.float32)
    logger.info(
        "%d windows of %s -> %s", contexts.shape[0], tuple(contexts.shape[1:]), tuple(targets.shape[1:])
    )
    return DataLoader(
        TensorDataset(contexts, targets, mask), batch_size=batch_size, shuffle=shuffle
    )


def split_series(series: np.ndarray, train_fraction: float = 0.8) -> tuple[np.ndarray, np.ndarray]:
    """Chronological train/test split -- never shuffled, this is a forecast task."""
    cutoff = int(series.shape[0] * train_fraction)
    return series[:cutoff], series[cutoff:]


def split_series_at(series: np.ndarray, train_timesteps: int) -> tuple[np.ndarray, np.ndarray]:
    """Split at an explicit timestep.

    The NYC Bike experiments train on April-August (7,344 timesteps) and test on
    September, which is this split rather than a percentage.
    """
    return series[:train_timesteps], series[train_timesteps:]


def make_loaders(
    series: np.ndarray,
    context_length: int = 512,
    forecast_horizon: int = 48,
    batch_size: int = 4,
    train_fraction: float = 0.8,
    train_timesteps: int | None = None,
) -> tuple[DataLoader, DataLoader]:
    """Build the train and test loaders for one flow series."""
    if train_timesteps is not None:
        train_series, test_series = split_series_at(series, train_timesteps)
    else:
        train_series, test_series = split_series(series, train_fraction)

    train_loader = make_loader(
        train_series, context_length, forecast_horizon, batch_size, shuffle=True
    )
    test_loader = make_loader(
        test_series, context_length, forecast_horizon, batch_size, shuffle=False
    )
    return train_loader, test_loader
