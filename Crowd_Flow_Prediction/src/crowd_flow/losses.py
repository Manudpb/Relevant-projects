"""Loss functions, including the penalty for physically impossible predictions.

A forecast head trained with plain MSE happily predicts negative crowd counts,
which cannot happen: nobody can enter a cell a negative number of times. The
problem is worst in low-activity cells and off-peak hours, where the target is
near zero and the error is symmetric around it.

:class:`MSEWithNegativePenalty` adds a term proportional to the *number* of
negative predictions, nudging the model towards the non-negative orthant without
clipping the output (which would kill the gradient).
"""

from __future__ import annotations

import torch
from torch import nn


class MSEWithNegativePenalty(nn.Module):
    """MSE plus ``penalty_factor * (number of negative predictions)``."""

    def __init__(self, penalty_factor: float = 1e-5) -> None:
        super().__init__()
        self.mse = nn.MSELoss()
        self.penalty_factor = penalty_factor

    def forward(self, predicted: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        negative_count = (predicted < 0).sum().float()
        return self.mse(predicted, target) + negative_count * self.penalty_factor


#: Loss functions selectable from the command line.
LOSSES = {
    "mse": nn.MSELoss,
    "mae": nn.L1Loss,
    "mse-penalty": MSEWithNegativePenalty,
}
