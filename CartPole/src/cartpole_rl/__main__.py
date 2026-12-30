"""Command-line interface for the CartPole experiments.

Examples::

    python -m cartpole_rl dqn --variant er-tn
    python -m cartpole_rl dqn --compare-variants
    python -m cartpole_rl reinforce --network-size 2
    python -m cartpole_rl a2c --n-step 5
    python -m cartpole_rl sac --alpha 0.8 --double-q
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import asdict, replace
from pathlib import Path

from . import actor_critic, dqn, reinforce, sac
from .curves import plot_comparison, plot_learning_curves, summarise

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cartpole_rl",
        description="Reinforcement learning on CartPole: DQN, REINFORCE, AC/A2C and SAC.",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs"), help="Where curves are written."
    )
    parser.add_argument("--runs", type=int, default=5, help="Independent runs to average over.")
    parser.add_argument("--seed", type=int, help="Seed for Python, NumPy and torch.")
    parser.add_argument("--log-level", default="INFO")

    subparsers = parser.add_subparsers(dest="algorithm", required=True)

    dqn_parser = subparsers.add_parser("dqn", help="Deep Q-Network and its ablations.")
    dqn_parser.add_argument(
        "--variant", choices=sorted(dqn.VARIANTS), default="er-tn", help="Which DQN variant."
    )
    dqn_parser.add_argument("--episodes", type=int, default=1000)
    dqn_parser.add_argument("--learning-rate", type=float, default=1e-3)
    dqn_parser.add_argument("--epsilon-decay", type=float, default=0.99)
    dqn_parser.add_argument(
        "--compare-variants",
        action="store_true",
        help="Train all four variants and plot them on one figure.",
    )
    dqn_parser.add_argument(
        "--ablation",
        action="store_true",
        help="Run the 81-point hyperparameter sweep instead of a single training run.",
    )

    reinforce_parser = subparsers.add_parser("reinforce", help="Monte Carlo policy gradient.")
    reinforce_parser.add_argument(
        "--network-size",
        type=int,
        default=1,
        choices=range(len(reinforce.NETWORK_SIZES)),
        help="Index into [64], [128], [128,64], [128,64,32].",
    )
    reinforce_parser.add_argument("--max-steps", type=int, default=10**6)

    for name, use_advantage in (("ac", False), ("a2c", True)):
        ac_parser = subparsers.add_parser(
            name,
            help=(
                "Advantage actor-critic." if use_advantage else "Actor-critic (no advantage)."
            ),
        )
        ac_parser.add_argument("--n-step", type=int, default=5, help="Bootstrap depth n.")
        ac_parser.add_argument("--max-steps", type=int, default=10**6)
        ac_parser.add_argument(
            "--no-normalize-advantage",
            action="store_true",
            help="Skip standardising the advantage (A2C only).",
        )
        ac_parser.set_defaults(use_advantage=use_advantage)

    sac_parser = subparsers.add_parser("sac", help="Soft Actor-Critic.")
    sac_parser.add_argument("--alpha", type=float, default=0.8, help="Entropy temperature.")
    sac_parser.add_argument(
        "--double-q", action="store_true", help="Use the clipped double-Q critic."
    )
    sac_parser.add_argument("--max-steps", type=int, default=10**6)

    return parser


def _save_summary(name: str, records, output_dir: Path, config) -> None:
    """Write the curve plot and a small JSON summary next to it."""
    plot_path = plot_learning_curves(records, output_dir / f"{name}.png", title=name)
    summary = {"config": asdict(config), **summarise(records)}
    (output_dir / f"{name}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"{name}: final return {summary['final_return_mean']:.1f} "
          f"(+/- {summary['final_return_std']:.1f} over {len(records)} runs)")
    print(f"wrote {plot_path}")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=args.log_level.upper(), format="%(asctime)s %(levelname)-7s %(message)s"
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.algorithm == "dqn":
        if args.ablation:
            results = dqn.run_ablation()
            best_config, best_return = results[0]
            print(f"Best mean return {best_return:.1f} with lr={best_config.learning_rate}, "
                  f"update_ratio={best_config.update_ratio}, "
                  f"width={best_config.hidden_sizes[0]}, eps_decay={best_config.epsilon_decay}")
            return 0

        base = dqn.DQNConfig(
            num_episodes=args.episodes,
            num_runs=args.runs,
            learning_rate=args.learning_rate,
            epsilon_decay=args.epsilon_decay,
            seed=args.seed,
        )

        if args.compare_variants:
            all_records = {}
            for variant, switches in dqn.VARIANTS.items():
                config = replace(base, **switches)
                logger.info("Training DQN variant %s", config.variant)
                all_records[config.variant] = dqn.train(config)
                _save_summary(f"dqn_{variant}", all_records[config.variant], args.output_dir, config)
            plot_path = plot_comparison(
                all_records,
                args.output_dir / "dqn_variants.png",
                title="DQN: experience replay and target network",
            )
            print(f"wrote {plot_path}")
            return 0

        config = replace(base, **dqn.VARIANTS[args.variant])
        _save_summary(f"dqn_{args.variant}", dqn.train(config), args.output_dir, config)
        return 0

    if args.algorithm == "reinforce":
        config = reinforce.ReinforceConfig(
            hidden_sizes=reinforce.NETWORK_SIZES[args.network_size],
            num_runs=args.runs,
            max_steps=args.max_steps,
            seed=args.seed,
        )
        _save_summary(
            f"reinforce_net{args.network_size}", reinforce.train(config), args.output_dir, config
        )
        return 0

    if args.algorithm in ("ac", "a2c"):
        config = actor_critic.ActorCriticConfig(
            n_step=args.n_step,
            use_advantage=args.use_advantage,
            normalize_advantage=not args.no_normalize_advantage,
            num_runs=args.runs,
            max_steps=args.max_steps,
            seed=args.seed,
        )
        _save_summary(
            f"{args.algorithm}_n{args.n_step}", actor_critic.train(config), args.output_dir, config
        )
        return 0

    config = sac.SACConfig(
        alpha=args.alpha,
        double_q=args.double_q,
        num_runs=args.runs,
        max_steps=args.max_steps,
        seed=args.seed,
    )
    name = f"sac_{'double' if args.double_q else 'single'}q_alpha{args.alpha}"
    _save_summary(name, sac.train(config), args.output_dir, config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
