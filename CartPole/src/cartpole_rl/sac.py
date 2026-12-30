"""Soft Actor-Critic for the discrete CartPole action space.

SAC adds entropy regularisation to the actor-critic objective: the agent is
rewarded for keeping its policy stochastic, with the trade-off controlled by the
temperature ``alpha``. Exploration therefore comes from the objective itself
rather than from an epsilon schedule bolted on top.

Two critic variants:

* **single Q** -- one Q-network.
* **double Q** -- two independent Q-heads whose *minimum* forms the target
  (the "clipped double-Q" trick), which curbs the overestimation bias a single
  network accumulates through its own max operator.
"""

from __future__ import annotations

import logging
import random
from dataclasses import dataclass

import gymnasium as gym
import numpy as np
import torch
from torch import nn, optim
from torch.distributions import Categorical

from .buffers import ReplayBuffer
from .curves import RunRecord
from .networks import DoubleQNetwork, PolicyNetwork, QNetwork

logger = logging.getLogger(__name__)


@dataclass
class SACConfig:
    """Hyperparameters of a SAC run (defaults as reported)."""

    #: Entropy temperature. The report sweeps 0.2, 0.5, 0.8, 1.0.
    alpha: float = 0.8
    #: Use the clipped double-Q critic instead of a single Q-network.
    double_q: bool = False
    gamma: float = 0.99
    learning_rate: float = 1e-3
    hidden_sizes: tuple[int, ...] = (128,)
    batch_size: int = 64
    buffer_capacity: int = 10_000
    #: Gradient update every k-th environment step.
    update_every: int = 10
    num_runs: int = 5
    max_steps: int = 10**6
    seed: int | None = None

    @property
    def variant(self) -> str:
        return "double-Q" if self.double_q else "single-Q"


def select_action(actor: PolicyNetwork, state: np.ndarray) -> int:
    """Sample from the current policy (SAC explores through its entropy term)."""
    with torch.no_grad():
        state_tensor = torch.as_tensor(state, dtype=torch.float32).unsqueeze(0)
        return int(Categorical(actor(state_tensor)).sample().item())


def _soft_value(
    probabilities: torch.Tensor, q_values: torch.Tensor, alpha: float
) -> torch.Tensor:
    """Entropy-regularised state value: ``sum_a pi(a|s) (Q(s,a) - alpha log pi(a|s))``."""
    log_probabilities = torch.log(probabilities + 1e-8)
    return (probabilities * (q_values - alpha * log_probabilities)).sum(dim=1)


def _update(
    actor: PolicyNetwork,
    critic: nn.Module,
    actor_optimizer: optim.Optimizer,
    critic_optimizer: optim.Optimizer,
    buffer: ReplayBuffer,
    config: SACConfig,
) -> None:
    """One SAC update step on a replay minibatch."""
    states, actions, rewards, next_states, dones = buffer.sample(config.batch_size)

    # --- critic ---
    with torch.no_grad():
        next_probabilities = actor(next_states)
        if config.double_q:
            q1_next, q2_next = critic(next_states)
            # Clipped double-Q: the pessimistic estimate of each action's value.
            next_q = torch.min(q1_next, q2_next)
        else:
            next_q = critic(next_states)
        soft_q = _soft_value(next_probabilities, next_q, config.alpha)
        target_q = rewards + config.gamma * (1 - dones) * soft_q

    if config.double_q:
        q1_current, q2_current = critic(states)
        q1_action = q1_current.gather(1, actions.unsqueeze(1)).squeeze(1)
        q2_action = q2_current.gather(1, actions.unsqueeze(1)).squeeze(1)
        critic_loss = nn.functional.mse_loss(q1_action, target_q) + nn.functional.mse_loss(
            q2_action, target_q
        )
    else:
        q_action = critic(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        critic_loss = nn.functional.mse_loss(q_action, target_q)

    critic_optimizer.zero_grad()
    critic_loss.backward()
    critic_optimizer.step()

    # --- actor ---
    probabilities = actor(states)
    log_probabilities = torch.log(probabilities + 1e-8)
    if config.double_q:
        q1_values, q2_values = critic(states)
        q_values = torch.min(q1_values, q2_values)
    else:
        q_values = critic(states)

    actor_loss = (
        probabilities * (config.alpha * log_probabilities - q_values.detach())
    ).sum(dim=1).mean()

    actor_optimizer.zero_grad()
    actor_loss.backward()
    actor_optimizer.step()


def train(config: SACConfig | None = None) -> list[RunRecord]:
    """Train ``config.num_runs`` agents until the global step budget is spent."""
    config = config or SACConfig()
    if config.seed is not None:
        random.seed(config.seed)
        np.random.seed(config.seed)
        torch.manual_seed(config.seed)

    env = gym.make("CartPole-v1")
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    records: list[RunRecord] = []
    for run in range(config.num_runs):
        # Fresh networks and a fresh buffer per run, so runs stay independent.
        actor = PolicyNetwork(state_dim, action_dim, config.hidden_sizes)
        critic: nn.Module = (
            DoubleQNetwork(state_dim, action_dim, config.hidden_sizes)
            if config.double_q
            else QNetwork(state_dim, action_dim, config.hidden_sizes)
        )
        actor_optimizer = optim.Adam(actor.parameters(), lr=config.learning_rate)
        critic_optimizer = optim.Adam(critic.parameters(), lr=config.learning_rate)
        buffer = ReplayBuffer(config.buffer_capacity)

        total_steps = 0
        record: RunRecord = []

        while total_steps < config.max_steps:
            state, _ = env.reset()
            episode_return = 0.0
            done = False

            while not done:
                action = select_action(actor, state)
                next_state, reward, terminated, truncated, _ = env.step(action)
                done = terminated or truncated

                buffer.push(state, action, float(reward), next_state, float(done))
                state = next_state
                episode_return += reward
                total_steps += 1

                if len(buffer) >= config.batch_size and total_steps % config.update_every == 0:
                    _update(
                        actor, critic, actor_optimizer, critic_optimizer, buffer, config
                    )

                if total_steps >= config.max_steps:
                    done = True

            record.append((total_steps, episode_return))
            if len(record) % 50 == 0:
                logger.info(
                    "[SAC %s alpha=%.2f] run %d/%d step %d/%d return %.0f",
                    config.variant,
                    config.alpha,
                    run + 1,
                    config.num_runs,
                    total_steps,
                    config.max_steps,
                    episode_return,
                )

        records.append(record)

    env.close()
    return records
