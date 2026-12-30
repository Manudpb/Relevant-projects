"""Deep Q-Networks and the Experience Replay / Target Network ablation.

Four variants of the same agent, selected by two independent switches:

======  ======  ==================================================
replay  target  variant
======  ======  ==================================================
no      no      naive DQN -- updates on the latest transition only
yes     no      ER -- breaks the correlation between consecutive states
no      yes     TN -- stops the regression target from moving each step
yes     yes     ER + TN -- the standard DQN recipe
======  ======  ==================================================

Each switch addresses a *different* source of instability, which is why the
combination works better than either alone: replay fixes correlated samples,
the target network fixes a moving optimisation target.
"""

from __future__ import annotations

import itertools
import logging
import random
from dataclasses import dataclass, field

import gymnasium as gym
import numpy as np
import torch
from torch import nn, optim

from .buffers import ReplayBuffer
from .curves import RunRecord
from .networks import QNetwork

logger = logging.getLogger(__name__)


@dataclass
class DQNConfig:
    """Hyperparameters of a DQN run (defaults as reported)."""

    use_replay: bool = True
    use_target_network: bool = True
    gamma: float = 0.99
    learning_rate: float = 1e-3
    hidden_sizes: tuple[int, ...] = (128,)
    epsilon_start: float = 1.0
    epsilon_min: float = 0.01
    epsilon_decay: float = 0.99
    num_episodes: int = 1000
    num_runs: int = 5
    batch_size: int = 100
    buffer_size: int = 10_000
    target_update_freq: int = 10
    #: Update every k-th environment step (the ablation sweeps 1, 5, 10).
    update_ratio: int = 1
    seed: int | None = None

    @property
    def variant(self) -> str:
        if self.use_replay and self.use_target_network:
            return "ER + TN"
        if self.use_replay:
            return "ER"
        if self.use_target_network:
            return "TN"
        return "naive"


#: The four variants compared in the report.
VARIANTS: dict[str, dict[str, bool]] = {
    "naive": {"use_replay": False, "use_target_network": False},
    "er": {"use_replay": True, "use_target_network": False},
    "tn": {"use_replay": False, "use_target_network": True},
    "er-tn": {"use_replay": True, "use_target_network": True},
}


def select_action(model: nn.Module, state: np.ndarray, epsilon: float, action_dim: int) -> int:
    """Epsilon-greedy action selection."""
    if random.random() < epsilon:
        return random.randrange(action_dim)
    with torch.no_grad():
        state_tensor = torch.as_tensor(state, dtype=torch.float32).unsqueeze(0)
        return int(torch.argmax(model(state_tensor)).item())


def _online_update(
    model: nn.Module,
    target_model: nn.Module,
    optimizer: optim.Optimizer,
    loss_fn: nn.Module,
    transition: tuple[np.ndarray, int, float, np.ndarray, float],
    gamma: float,
) -> None:
    """One-transition update (no replay)."""
    state, action, reward, next_state, done = transition
    state_tensor = torch.as_tensor(state, dtype=torch.float32).unsqueeze(0)
    next_state_tensor = torch.as_tensor(next_state, dtype=torch.float32).unsqueeze(0)

    with torch.no_grad():
        bootstrap = torch.max(target_model(next_state_tensor)).item()
    target = reward + gamma * bootstrap * (1.0 - done)

    q_value = model(state_tensor)[0, action]
    loss = loss_fn(q_value, torch.tensor(target, dtype=torch.float32))

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()


def _batch_update(
    model: nn.Module,
    target_model: nn.Module,
    optimizer: optim.Optimizer,
    loss_fn: nn.Module,
    buffer: ReplayBuffer,
    batch_size: int,
    gamma: float,
) -> None:
    """Minibatch update sampled from the replay buffer."""
    states, actions, rewards, next_states, dones = buffer.sample(batch_size)

    with torch.no_grad():
        next_q_values = target_model(next_states).max(1)[0]
    targets = rewards + gamma * next_q_values * (1 - dones)

    q_values = model(states).gather(1, actions.unsqueeze(1)).squeeze(1)
    loss = loss_fn(q_values, targets)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()


def train(config: DQNConfig | None = None) -> list[RunRecord]:
    """Train ``config.num_runs`` independent agents; return their episode records."""
    config = config or DQNConfig()
    if config.seed is not None:
        random.seed(config.seed)
        np.random.seed(config.seed)
        torch.manual_seed(config.seed)

    env = gym.make("CartPole-v1")
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    records: list[RunRecord] = []
    for run in range(config.num_runs):
        # Every run starts from scratch: fresh networks, buffer and epsilon.
        model = QNetwork(state_dim, action_dim, config.hidden_sizes)
        target_model = QNetwork(state_dim, action_dim, config.hidden_sizes)
        target_model.load_state_dict(model.state_dict())
        target_model.eval()

        optimizer = optim.Adam(model.parameters(), lr=config.learning_rate)
        loss_fn = nn.MSELoss()
        buffer = ReplayBuffer(config.buffer_size)

        epsilon = config.epsilon_start
        total_steps = 0
        record: RunRecord = []

        for episode in range(config.num_episodes):
            state, _ = env.reset()
            episode_return = 0.0
            done = False
            steps_in_episode = 0

            while not done:
                action = select_action(model, state, epsilon, action_dim)
                next_state, reward, terminated, truncated, _ = env.step(action)
                done = terminated or truncated

                episode_return += reward
                total_steps += 1
                steps_in_episode += 1

                transition = (state, action, float(reward), next_state, float(done))
                if config.use_replay:
                    buffer.push(*transition)
                    if len(buffer) >= config.batch_size:
                        _batch_update(
                            model,
                            # Without a target network the model bootstraps off itself.
                            target_model if config.use_target_network else model,
                            optimizer,
                            loss_fn,
                            buffer,
                            config.batch_size,
                            config.gamma,
                        )
                elif steps_in_episode % config.update_ratio == 0:
                    _online_update(
                        model,
                        target_model if config.use_target_network else model,
                        optimizer,
                        loss_fn,
                        transition,
                        config.gamma,
                    )

                state = next_state

            if config.use_target_network and episode % config.target_update_freq == 0:
                target_model.load_state_dict(model.state_dict())

            epsilon = max(config.epsilon_min, epsilon * config.epsilon_decay)
            record.append((total_steps, episode_return))

            if (episode + 1) % 50 == 0:
                logger.info(
                    "[%s] run %d/%d episode %d/%d return %.0f epsilon %.3f",
                    config.variant,
                    run + 1,
                    config.num_runs,
                    episode + 1,
                    config.num_episodes,
                    episode_return,
                    epsilon,
                )

        records.append(record)

    env.close()
    return records


@dataclass
class AblationGrid:
    """The hyperparameter sweep from the report (3^4 = 81 configurations)."""

    learning_rates: tuple[float, ...] = (1e-3, 1e-4, 1e-5)
    update_ratios: tuple[int, ...] = (1, 5, 10)
    network_sizes: tuple[int, ...] = (32, 64, 128)
    epsilon_decays: tuple[float, ...] = (0.995, 0.99, 0.985)
    base: DQNConfig = field(
        default_factory=lambda: DQNConfig(
            use_replay=False, use_target_network=False, num_runs=1
        )
    )

    def configs(self):
        """Yield one :class:`DQNConfig` per point of the grid."""
        from dataclasses import replace

        for learning_rate, update_ratio, width, epsilon_decay in itertools.product(
            self.learning_rates, self.update_ratios, self.network_sizes, self.epsilon_decays
        ):
            yield replace(
                self.base,
                learning_rate=learning_rate,
                update_ratio=update_ratio,
                hidden_sizes=(width,),
                epsilon_decay=epsilon_decay,
            )


def run_ablation(grid: AblationGrid | None = None) -> list[tuple[DQNConfig, float]]:
    """Run the hyperparameter sweep; returns ``(config, mean return)`` per point."""
    grid = grid or AblationGrid()
    results: list[tuple[DQNConfig, float]] = []

    for config in grid.configs():
        logger.info(
            "Sweep: lr=%s update_ratio=%s width=%s eps_decay=%s",
            config.learning_rate,
            config.update_ratio,
            config.hidden_sizes[0],
            config.epsilon_decay,
        )
        records = train(config)
        mean_return = float(np.mean([value for _, value in records[0]]))
        logger.info("Mean return: %.2f", mean_return)
        results.append((config, mean_return))

    return sorted(results, key=lambda item: item[1], reverse=True)
