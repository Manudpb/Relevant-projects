"""NYC Citi Bike trips -> grid-based crowd flow tensors.

The raw trip records have a start and end station with latitude/longitude. To
compare against grid-based models such as ST-ResNet, the city is divided into an
``H x W`` grid over the station bounding box and, for each 30-minute interval,
every trip contributes one *outflow* count to its start cell and one *inflow*
count to its end cell.

The result is a ``(timesteps, H, W, 2)`` tensor (inflow, outflow), matching the
representation ST-ResNet uses.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

#: The published file switches datetime format partway through, at this row.
FORMAT_SWITCH_ROW = 4_406_108
EARLY_FORMAT = "%Y-%m-%d %H:%M:%S"
LATE_FORMAT = "%m/%d/%Y %H:%M:%S"

START_LAT, START_LON = "start station latitude", "start station longitude"
END_LAT, END_LON = "end station latitude", "end station longitude"


@dataclass(frozen=True)
class GridSpec:
    """The lat/lon bounding box and its division into cells."""

    min_lat: float
    max_lat: float
    min_lon: float
    max_lon: float
    height: int
    width: int

    @property
    def lat_step(self) -> float:
        return (self.max_lat - self.min_lat) / self.height

    @property
    def lon_step(self) -> float:
        return (self.max_lon - self.min_lon) / self.width

    def cells(self, latitudes: np.ndarray, longitudes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Vectorised lat/lon -> (row, col), clamped to the grid bounds."""
        rows = ((latitudes - self.min_lat) / self.lat_step).astype(int)
        cols = ((longitudes - self.min_lon) / self.lon_step).astype(int)
        return (
            np.clip(rows, 0, self.height - 1),
            np.clip(cols, 0, self.width - 1),
        )


def load_trips(path: str, switch_row: int = FORMAT_SWITCH_ROW) -> pd.DataFrame:
    """Load the merged trip CSV, normalising its two different time formats."""
    frame = pd.read_csv(path)
    logger.info("Loaded %d trips", len(frame))

    early = frame.iloc[:switch_row].copy()
    late = frame.iloc[switch_row:].copy()
    early["starttime"] = pd.to_datetime(early["starttime"], format=EARLY_FORMAT)
    late["starttime"] = pd.to_datetime(late["starttime"], format=LATE_FORMAT)

    trips = pd.concat([early, late], ignore_index=True)
    trips["time_interval"] = trips["starttime"].dt.floor("30min")
    return trips


def grid_spec_from_trips(trips: pd.DataFrame, height: int = 24, width: int = 24) -> GridSpec:
    """Derive the bounding box from the station coordinates themselves."""
    latitudes = [
        trips[START_LAT].min(),
        trips[START_LAT].max(),
        trips[END_LAT].min(),
        trips[END_LAT].max(),
    ]
    longitudes = [
        trips[START_LON].min(),
        trips[START_LON].max(),
        trips[END_LON].min(),
        trips[END_LON].max(),
    ]
    return GridSpec(
        min_lat=min(latitudes),
        max_lat=max(latitudes),
        min_lon=min(longitudes),
        max_lon=max(longitudes),
        height=height,
        width=width,
    )


def build_flow_tensor(
    trips: pd.DataFrame, grid: GridSpec
) -> tuple[np.ndarray, list[pd.Timestamp]]:
    """Aggregate trips into ``(timesteps, H, W, 2)`` inflow/outflow counts.

    Counting is vectorised per interval with ``np.add.at`` rather than iterating
    over rows: the published file holds millions of trips.
    """
    intervals = sorted(trips["time_interval"].unique())
    tensor = np.zeros((len(intervals), grid.height, grid.width, 2), dtype=np.float32)
    position = {interval: i for i, interval in enumerate(intervals)}

    for interval, group in trips.groupby("time_interval"):
        index = position[interval]
        start_rows, start_cols = grid.cells(
            group[START_LAT].to_numpy(), group[START_LON].to_numpy()
        )
        end_rows, end_cols = grid.cells(group[END_LAT].to_numpy(), group[END_LON].to_numpy())

        # Channel 0 is inflow (arrivals), channel 1 is outflow (departures).
        np.add.at(tensor[index, :, :, 0], (end_rows, end_cols), 1)
        np.add.at(tensor[index, :, :, 1], (start_rows, start_cols), 1)

    logger.info(
        "Built flow tensor %s over %d intervals", tensor.shape, len(intervals)
    )
    return tensor, list(intervals)


def flatten_grid(tensor: np.ndarray) -> np.ndarray:
    """``(T, H, W, C)`` -> ``(T, H*W, C)``: one channel per grid cell.

    MOMENT treats each grid cell as an independent time-series channel, so the
    spatial layout is flattened before the model sees it.
    """
    timesteps, height, width, channels = tensor.shape
    return tensor.reshape(timesteps, height * width, channels)
