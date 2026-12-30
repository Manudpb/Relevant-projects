"""REINFORCE: Monte Carlo policy gradient.

The simplest policy-gradient method: play a full episode, compute the realised
return from each timestep, and push the log-probability of every action taken in
proportion to that return. No critic, no bootstrapping -- the return estimate is
unbiased but high variance, which is why the returns are standardised before
they are used as weights.

In CartPole, where episodes are short and cheap, that unbiasedness turns out to
beat the lower-variance bootstrapped alternatives.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import gymnasium as gym
import numpy as np
import torch
from torch import optim

from .curves import RunRecord
from .networks import PolicyNetwork

logger = logging.getLogger(__name__)

#: The four architectures compared in the report, selectable by index.
NETWORK_SIZES: tuple[tuple[int, ...], ...] = ((64,), (128,), (128, 64), (128, 64, 32))


@dataclass
class ReinforceConfig:
    """Hyperparameters of a REINFORCE run (defaults as reported)."""

    hidden_sizes: tuple[int, ...] = (128,)
    gamma: float = 0.99
    learning_rate: float = 1e-3
    num_runs: int = 5
    max_steps: int = 10**6
    seed: int | None = None


def select_action(policy: PolicyNetwork, state: np.ndarray) -> tuple[int, torch.Tensor]:
    """Sample an action and return it with its log-probability."""
    state_tensor = torch.as_tensor(state, dtype=torch.float32).unsqueeze(0)
    distribution = torch.distributions.Categorical(policy(state_tensor))
    action = distribution.sample()
    return int(action.item()), distribution.log_prob(action)


def compute_returns(rewards: list[float], gamma: float) -> torch.Tensor:
    """Discounted return from each timestep to the end of the episode.

    Computed backwards in O(T) rather than the O(T^2) double loop.
    """
    returns = np.empty(len(rewards), dtype=np.float32)
    running = 0.0
    for index in range(len(rewards) - 1, -1, -1):
        running = rewards[index] + gamma * running
        returns[index] = running
    return torch.from_numpy(returns)


def train(config: ReinforceConfig | None = None) -> list[RunRecord]:
    """Train ``config.num_runs`` agents until the global step budget is spent."""
    config = config or ReinforceConfig()
    if config.seed is not None:
        np.random.seed(config.seed)
        torch.manual_seed(config.seed)

    env = gym.make("CartPole-v1")
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    records: list[RunRecord] = []
    for run in range(config.num_runs):
        policy = PolicyNetwork(state_dim, action_dim, config.hidden_sizes)
        optimizer = optim.Adam(policy.parameters(), lr=config.learning_rate)

        total_steps = 0
        record: RunRecord = []

        while total_steps < config.max_steps:
            state, _ = env.reset()
            log_probs: list[torch.Tensor] = []
            rewards: list[float] = []
            done = False

            while not done:
                total_steps += 1
                action, log_prob = select_action(policy, state)
                state, reward, terminated, truncated, _ = env.step(action)
                done = terminated or truncated or total_steps >= config.max_steps

                log_probs.append(log_prob)
                rewards.append(float(reward))

            returns = compute_returns(rewards, config.gamma)
            # Standardising the returns is the variance reduction that makes
            # plain REINFORCE trainable at this learning rate.
            returns = (returns - returns.mean()) / (returns.std() + 1e-9)

            loss = -(torch.stack(log_probs).reshape(-1) * returns).sum()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            record.append((total_steps, sum(rewards)))
            if len(record) % 50 == 0:
                logger.info(
                    "run %d/%d step %d/%d return %.0f",
                    run + 1,
                    config.num_runs,
                    total_steps,
                    config.max_steps,
                    record[-1][1],
                )

        records.append(record)

    env.close()
    return records
