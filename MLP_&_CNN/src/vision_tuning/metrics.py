"""The common-sense difference (CSD) metric for clock reading.

Plain error is wrong for a clock face: 11:59 and 12:01 are two minutes apart,
not 718. CSD takes the shorter way round the dial,

    CSD(true, pred) = min(|true - pred|, 720 - |true - pred|)

so the error is always between 0 and 360 minutes and respects the cyclical
nature of the task. Every clock model is scored with it, whichever way its head
is posed, which is what makes the four variants comparable at all.
"""

from __future__ import annotations

import numpy as np

MINUTES_PER_DIAL = 720


def common_sense_difference(true_minutes, predicted_minutes) -> np.ndarray:
    """Per-sample CSD in minutes, as an array."""
    difference = np.abs(
        np.asarray(true_minutes, dtype=float) - np.asarray(predicted_minutes, dtype=float)
    )
    return np.minimum(difference, MINUTES_PER_DIAL - difference)


def mean_common_sense_difference(true_minutes, predicted_minutes) -> float:
    """Mean CSD in minutes -- the headline number for the clock task."""
    return float(np.mean(common_sense_difference(true_minutes, predicted_minutes)))


def heads_to_minutes(hour_probabilities, minute_probabilities) -> np.ndarray:
    """Multi-head softmax outputs -> minutes since 12:00."""
    hours = np.argmax(hour_probabilities, axis=1)
    minutes = np.argmax(minute_probabilities, axis=1)
    return hours * 60 + minutes
