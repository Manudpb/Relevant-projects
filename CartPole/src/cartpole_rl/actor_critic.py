"""Actor-Critic (AC) and Advantage Actor-Critic (A2C).

Both methods replace REINFORCE's full-episode return with an ``n``-step
bootstrapped estimate: sum the next ``n`` rewards and add the critic's value of
the state ``n`` steps ahead. The two differ only in what weights the policy
gradient:

* **AC** uses the bootstrapped return itself.
* **A2C** uses the *advantage* ``Q_n(s, a) - V(s)``, optionally standardised.

Standardising the advantage is what makes A2C competitive here; without it the
two behave almost identically.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import gymnasium as gym
import numpy as np
import torch
from torch import nn, optim

from .curves import RunRecord
from .networks import PolicyNetwork, ValueNetwork

logger = logging.getLogger(__name__)

#: One step of an episode: state, action, reward, log-probability of the action.
Step = tuple[np.ndarray, int, float, torch.Tensor]


@dataclass
class ActorCriticConfig:
    """Hyperparameters of an AC / A2C run (defaults as reported)."""

    #: Bootstrap depth n. The report sweeps 1, 5, 10, 50, 100.
    n_step: int = 5
    #: True selects A2C (advantage weighting), False plain actor-critic.
    use_advantage: bool = True
    #: Standardise the advantage before the policy update (A2C only).
    normalize_advantage: bool = True
    gamma: float = 0.99
    learning_rate: float = 1e-3
    hidden_sizes: tuple[int, ...] = (128,)
    num_runs: int = 5
    max_steps: int = 10**6
    seed: int | None = None

    @property
    def algorithm(self) -> str:
        return "A2C" if self.use_advantage else "AC"


def select_action(policy: PolicyNetwork, state: np.ndarray) -> tuple[int, torch.Tensor]:
    """Sample an action and return it with its log-probability."""
    state_tensor = torch.as_tensor(state, dtype=torch.float32).unsqueeze(0)
    distribution = torch.distributions.Categorical(policy(state_tensor))
    action = distribution.sample()
    return int(action.item()), distribution.log_prob(action)


def compute_n_step_returns(
    trace: list[Step], critic: ValueNetwork, gamma: float, n_step: int
) -> torch.Tensor:
    """``n``-step bootstrapped return for every timestep of an episode.

    Beyond the end of the episode there is nothing to bootstrap from, so the
    tail steps fall back to the plain discounted reward sum.
    """
    states = torch.as_tensor(
        np.array([step[0] for step in trace]), dtype=torch.float32
    )
    rewards = np.array([step[2] for step in trace], dtype=np.float32)

    with torch.no_grad():
        values = critic(states).squeeze(-1).numpy()

    length = len(trace)
    returns = np.zeros(length, dtype=np.float32)
    for t in range(length):
        horizon = min(n_step, length - t)
        discounts = gamma ** np.arange(horizon, dtype=np.float32)
        returns[t] = float(np.dot(discounts, rewards[t : t + horizon]))
        if t + n_step < length:
            returns[t] += (gamma**n_step) * values[t + n_step]

    return torch.from_numpy(returns)


def train(config: ActorCriticConfig | None = None) -> list[RunRecord]:
    """Train ``config.num_runs`` agents until the global step budget is spent."""
    config = config or ActorCriticConfig()
    if config.seed is not None:
        np.random.seed(config.seed)
        torch.manual_seed(config.seed)

    env = gym.make("CartPole-v1")
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    records: list[RunRecord] = []
    for run in range(config.num_runs):
        actor = PolicyNetwork(state_dim, action_dim, config.hidden_sizes)
        critic = ValueNetwork(state_dim, config.hidden_sizes)
        actor_optimizer = optim.Adam(actor.parameters(), lr=config.learning_rate)
        critic_optimizer = optim.Adam(critic.parameters(), lr=config.learning_rate)

        total_steps = 0
        record: RunRecord = []

        while total_steps < config.max_steps:
            state, _ = env.reset()
            trace: list[Step] = []
            done = False

            while not done:
                total_steps += 1
                action, log_prob = select_action(actor, state)
                next_state, reward, terminated, truncated, _ = env.step(action)
                done = terminated or truncated or total_steps >= config.max_steps

                trace.append((state, action, float(reward), log_prob))
                state = next_state

            returns = compute_n_step_returns(trace, critic, config.gamma, config.n_step)
            returns = (returns - returns.mean()) / (returns.std() + 1e-9)

            states = torch.as_tensor(
                np.array([step[0] for step in trace]), dtype=torch.float32
            )

            # --- critic: regress V(s) onto the bootstrapped returns ---
            values = critic(states).squeeze(-1)
            critic_loss = nn.functional.mse_loss(values, returns)
            critic_optimizer.zero_grad()
            critic_loss.backward()
            critic_optimizer.step()

            # --- actor: weight log-probabilities by return or advantage ---
            if config.use_advantage:
                with torch.no_grad():
                    baseline = critic(states).squeeze(-1)
                weights = returns - baseline
                if config.normalize_advantage:
                    weights = (weights - weights.mean()) / (weights.std() + 1e-9)
            else:
                weights = returns

            log_probs = torch.stack([step[3] for step in trace]).reshape(-1)
            actor_loss = -(log_probs * weights).sum()
            actor_optimizer.zero_grad()
            actor_loss.backward()
            actor_optimizer.step()

            record.append((total_steps, sum(step[2] for step in trace)))
            if len(record) % 50 == 0:
                logger.info(
                    "[%s n=%d] run %d/%d step %d/%d return %.0f",
                    config.algorithm,
                    config.n_step,
                    run + 1,
                    config.num_runs,
                    total_steps,
                    config.max_steps,
                    record[-1][1],
                )

        records.append(record)

    env.close()
    return records
