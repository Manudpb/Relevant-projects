"""Experience replay.

Consecutive transitions in an episode are highly correlated, which makes the
gradient estimates of an online update strongly biased. Sampling uniformly from
a buffer of past transitions breaks that correlation -- one of the two
ingredients (with the target network) that stabilise DQN training.
"""

from __future__ import annotations

import random
from collections import deque

import numpy as np
import torch

Transition = tuple[np.ndarray, int, float, np.ndarray, float]


class ReplayBuffer:
    """Fixed-capacity FIFO buffer of transitions."""

    def __init__(self, capacity: int) -> None:
        self.buffer: deque[Transition] = deque(maxlen=capacity)

    def push(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: float,
    ) -> None:
        self.buffer.append((state, action, reward, next_state, done))

    def sample(
        self, batch_size: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Uniformly sample a batch as stacked tensors."""
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch, strict=True)
        return (
            torch.as_tensor(np.array(states), dtype=torch.float32),
            torch.as_tensor(actions, dtype=torch.long),
            torch.as_tensor(rewards, dtype=torch.float32),
            torch.as_tensor(np.array(next_states), dtype=torch.float32),
            torch.as_tensor(dones, dtype=torch.float32),
        )

    def __len__(self) -> int:
        return len(self.buffer)
