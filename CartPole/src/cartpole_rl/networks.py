"""Networks shared by the algorithms.

Every agent here uses a small MLP over the 4-dimensional CartPole state. The
only differences are the output head (Q-values, action probabilities or a single
state value) and, for the double-Q critic, the number of heads.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn


def mlp_trunk(input_dim: int, hidden_sizes: Sequence[int]) -> nn.Sequential:
    """ReLU MLP trunk; ``hidden_sizes`` is the per-layer width."""
    layers: list[nn.Module] = []
    previous = input_dim
    for width in hidden_sizes:
        layers.extend([nn.Linear(previous, width), nn.ReLU()])
        previous = width
    return nn.Sequential(*layers)


class QNetwork(nn.Module):
    """State-action value network: state -> one Q-value per action."""

    def __init__(self, input_dim: int, output_dim: int, hidden_sizes: Sequence[int] = (128,)):
        super().__init__()
        self.trunk = mlp_trunk(input_dim, hidden_sizes)
        self.head = nn.Linear(hidden_sizes[-1], output_dim)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.head(self.trunk(state))


class PolicyNetwork(nn.Module):
    """Categorical policy: state -> action probabilities."""

    def __init__(self, input_dim: int, output_dim: int, hidden_sizes: Sequence[int] = (128,)):
        super().__init__()
        self.trunk = mlp_trunk(input_dim, hidden_sizes)
        self.head = nn.Linear(hidden_sizes[-1], output_dim)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return torch.softmax(self.head(self.trunk(state)), dim=-1)


class ValueNetwork(nn.Module):
    """State value network: state -> V(s)."""

    def __init__(self, input_dim: int, hidden_sizes: Sequence[int] = (128,)):
        super().__init__()
        self.trunk = mlp_trunk(input_dim, hidden_sizes)
        self.head = nn.Linear(hidden_sizes[-1], 1)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.head(self.trunk(state))


class DoubleQNetwork(nn.Module):
    """Two independent Q-heads, each with its own trunk.

    Taking the minimum of the two estimates is what limits the overestimation
    bias that a single Q-network accumulates through its own max operator.
    """

    def __init__(self, input_dim: int, output_dim: int, hidden_sizes: Sequence[int] = (128,)):
        super().__init__()
        self.q1 = QNetwork(input_dim, output_dim, hidden_sizes)
        self.q2 = QNetwork(input_dim, output_dim, hidden_sizes)

    def forward(self, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.q1(state), self.q2(state)
