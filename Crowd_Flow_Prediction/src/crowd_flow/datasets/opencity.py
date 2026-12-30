"""The NYC_BIKE-3 benchmark bundled with OpenCity.

OpenCity ships its datasets as ``.npz`` archives with a ``data`` array of shape
``(timesteps, regions, channels)`` -- for NYC_BIKE-3 that is 540 regions
(a 20x27 grid) with inflow and outflow channels at 30-minute resolution,
covering 2016-2020.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

#: Shape of the region grid, for reshaping a region vector back into a map.
GRID_SHAPE = (20, 27)
SLOTS_PER_DAY = 48

#: Days per year from 2016 up to (not including) 2020 -- 2016 is a leap year.
DAYS_BEFORE_2020 = 366 + 365 + 365 + 365
#: 2020 is a leap year.
DAYS_IN_2020 = 366


def load_npz(path: str | Path) -> np.ndarray:
    """Load the ``data`` array: ``(timesteps, regions, channels)``."""
    archive = np.load(Path(path))
    data = archive["data"]
    logger.info("Loaded OpenCity data with shape %s", data.shape)
    return data


def inflow(data: np.ndarray) -> np.ndarray:
    """Inflow channel only: ``(timesteps, regions)``."""
    return data[:, :, 0]


def outflow(data: np.ndarray) -> np.ndarray:
    """Outflow channel only: ``(timesteps, regions)``."""
    return data[:, :, 1]


def slice_year_2020(data: np.ndarray) -> np.ndarray:
    """Slice out 2020 from the 2016-2020 series."""
    start = DAYS_BEFORE_2020 * SLOTS_PER_DAY
    end = (DAYS_BEFORE_2020 + DAYS_IN_2020) * SLOTS_PER_DAY
    return data[start:end]


def to_grid(region_vector: np.ndarray, grid_shape: tuple[int, int] = GRID_SHAPE) -> np.ndarray:
    """Reshape one timestep's region vector back into a 2D map for plotting."""
    return region_vector.reshape(grid_shape)
