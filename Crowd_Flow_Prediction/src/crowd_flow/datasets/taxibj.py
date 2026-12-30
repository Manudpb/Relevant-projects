"""TaxiBJ: 30-minute inflow/outflow grids over Beijing.

The published dataset ships as one HDF5 file per year (2013-2016), each holding
a ``(timesteps, 2, 32, 32)`` array -- two channels (inflow, outflow) over a
32x32 grid -- plus a timestamp per step encoded as ``YYYYMMDDII`` where ``II`` is
the 1-based slot within the day.

Loading follows the reference preprocessing from the ST-ResNet codebase: days
without all T slots are dropped, so every retained day is complete.
"""

from __future__ import annotations

import logging
from pathlib import Path

import h5py
import numpy as np

logger = logging.getLogger(__name__)

#: 30-minute slots per day.
SLOTS_PER_DAY = 48

#: The four yearly files, as published.
YEAR_FILES = tuple(f"BJ{year}_M32x32_T30_InOut.h5" for year in range(13, 17))


def load_h5(path: str | Path) -> tuple[np.ndarray, list[str]]:
    """Read one TaxiBJ HDF5 file into ``(flows, timestamps)``."""
    with h5py.File(path, "r") as handle:
        data = handle["data"][:]
        timestamps = [
            stamp.decode() if isinstance(stamp, bytes) else str(stamp)
            for stamp in handle["date"][:]
        ]
    return data, timestamps


def remove_incomplete_days(
    data: np.ndarray, timestamps: list[str], slots_per_day: int = SLOTS_PER_DAY
) -> tuple[np.ndarray, list[str]]:
    """Drop every day that does not have all ``slots_per_day`` time slots.

    A day qualifies only if its first slot is 1 and the slot ``slots_per_day - 1``
    steps later is the last slot of that same day.
    """
    complete_days: list[str] = []
    incomplete_days: list[str] = []

    index = 0
    while index < len(timestamps):
        if int(timestamps[index][8:]) != 1:
            index += 1
        elif (
            index + slots_per_day - 1 < len(timestamps)
            and int(timestamps[index + slots_per_day - 1][8:]) == slots_per_day
        ):
            complete_days.append(timestamps[index][:8])
            index += slots_per_day
        else:
            incomplete_days.append(timestamps[index][:8])
            index += 1

    if incomplete_days:
        logger.info("Dropping %d incomplete days", len(incomplete_days))

    keep_days = set(complete_days)
    keep = [i for i, stamp in enumerate(timestamps) if stamp[:8] in keep_days]
    return data[keep], [timestamps[i] for i in keep]


def load_taxibj(
    directory: str | Path,
    slots_per_day: int = SLOTS_PER_DAY,
    n_flows: int = 2,
) -> tuple[list[np.ndarray], list[list[str]]]:
    """Load every yearly file in ``directory``.

    Returns one ``(timesteps, n_flows, 32, 32)`` array per year, with negative
    values clipped to zero (a handful appear in the published data).
    """
    directory = Path(directory)
    flows_per_year: list[np.ndarray] = []
    timestamps_per_year: list[list[str]] = []

    for filename in YEAR_FILES:
        path = directory / filename
        if not path.exists():
            logger.warning("Skipping missing file %s", path)
            continue

        logger.info("Loading %s", path)
        data, timestamps = load_h5(path)
        data, timestamps = remove_incomplete_days(data, timestamps, slots_per_day)

        data = data[:, :n_flows]
        data[data < 0] = 0.0

        flows_per_year.append(data)
        timestamps_per_year.append(timestamps)

    if not flows_per_year:
        raise FileNotFoundError(f"No TaxiBJ files found in {directory}")
    return flows_per_year, timestamps_per_year


def inflow_only(flows_per_year: list[np.ndarray]) -> list[np.ndarray]:
    """Keep just the inflow channel: ``(timesteps, 32, 32)`` per year."""
    return [year[:, 0, :, :] for year in flows_per_year]
