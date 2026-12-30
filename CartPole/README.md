# Reinforcement Learning on CartPole: From DQN to Soft Actor-Critic

Five algorithm families implemented from scratch and benchmarked on
`CartPole-v1`, progressing from value-based to policy-gradient to
entropy-regularised methods. Each one is run five times and reported as a
learning curve, because single RL runs differ enough that one run says very
little.

Three course reports, Leiden University:
[`docs/DQN-report.pdf`](docs/DQN-report.pdf),
[`docs/Policy-Gradient-report.pdf`](docs/Policy-Gradient-report.pdf),
[`docs/SAC-report.pdf`](docs/SAC-report.pdf).

## What each experiment shows

### 1. DQN: replay and target networks fix *different* problems

| Variant | Experience replay | Target network | Behaviour |
| --- | --- | --- | --- |
| naive | – | – | Unstable and slow: correlated updates, target moves every step |
| ER | ✔ | – | Much faster learning, but noticeable fluctuation |
| TN | – | ✔ | More stable, but slower |
| **ER + TN** | ✔ | ✔ | **Best balance** of stability and return |

The two mechanisms are not redundant: replay decorrelates consecutive
transitions, while the target network stops the regression target from moving
under the optimiser at every step. The hyperparameter sweep (81 configurations
over learning rate, update ratio, network width and epsilon decay) found
`lr=1e-3, update_ratio=1, width=128, eps_decay=0.99` best, at a mean return of
140.2 — with learning rate and exploration decay dominating, and network width
barely mattering on a problem this simple.

### 2. Policy gradients: Monte Carlo beats bootstrapping here

Mean return over 5 runs:

| Algorithm | Configuration | Mean return |
| --- | --- | --- |
| REINFORCE | [64] | 386.3 |
| **REINFORCE** | **[128]** | **399.8** |
| REINFORCE | [128, 64] | 329.8 |
| REINFORCE | [128, 64, 32] | 301.8 |
| AC | n = 5 | 222.0 |
| AC | n = 15 | 243.3 |
| AC | n = 20 | 229.0 |
| A2C | raw advantage | 174.8 |
| A2C | normalised, n = 30 | 345.0 |
| **A2C** | **normalised, n = 50** | **390.6** |

- **REINFORCE wins**, which is the opposite of the usual expectation. Monte Carlo
  returns are unbiased but high variance; CartPole episodes are so cheap that
  full-episode sampling is affordable, and the variance never becomes the
  bottleneck it would be in a costlier environment.
- **Normalising the advantage is what makes A2C work at all.** With raw advantages
  it fails to converge (174.8) — large advantage values act like an inflated
  learning rate and cause continuous overcorrection. Standardised, the same
  algorithm reaches 390.6, nearly matching REINFORCE without needing full
  episodes.
- **Shallow networks beat deep ones** across the board — a single 128-unit hidden
  layer has ample capacity here and is far easier to train.

### 3. Soft Actor-Critic: entropy temperature and the double-Q trick

| Variant | alpha | Mean return |
| --- | --- | --- |
| SAC single-Q | 0.05 | 159 |
| SAC single-Q | 0.2 | 177 |
| SAC single-Q | 0.4 | 210.3 |
| SAC single-Q | 0.8 | 224.4 |
| **SAC double-Q** | **0.8** | **284.1** |

Higher entropy temperatures consistently help: a softer policy explores more
early and settles at a higher return. The clipped double-Q critic adds a further
27% on top of the best single-Q configuration, converging faster and with lower
variance, as expected from curbing the overestimation bias.

**The open problem:** every configuration becomes unstable in the second half of
training. Entropy regularisation keeps forcing exploration after the policy has
already converged, injecting stochasticity exactly when it is no longer useful.
The fix is an annealed alpha — which the compute budget did not allow testing.

## Layout

```
CartPole/
├── README.md
├── requirements.txt
├── docs/
│   ├── DQN-report.pdf
│   ├── Policy-Gradient-report.pdf
│   └── SAC-report.pdf
└── src/cartpole_rl/
    ├── networks.py       # Q, policy, value and double-Q MLPs
    ├── buffers.py        # experience replay
    ├── curves.py         # learning curves, variant comparison, summaries
    ├── dqn.py            # DQN with replay/target switches + the 81-point sweep
    ├── reinforce.py      # Monte Carlo policy gradient
    ├── actor_critic.py   # AC and A2C (n-step returns, advantage weighting)
    ├── sac.py            # SAC with single or clipped double-Q critic
    └── __main__.py       # command-line interface
```

The original coursework was six standalone scripts with the agent, its
hyperparameters, the training loop and the plotting code inlined — the DQN file
alone defined the same network class five times. This version keeps the
algorithms but parameterises what used to be copy-paste: the four DQN variants
are two boolean switches, AC and A2C are one `use_advantage` flag, and single-
and double-Q SAC share one update function.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

```bash
cd src

# DQN: one variant, or all four on one comparison figure
python -m cartpole_rl dqn --variant er-tn
python -m cartpole_rl dqn --compare-variants
python -m cartpole_rl dqn --ablation          # the 81-configuration sweep

# Policy gradients
python -m cartpole_rl reinforce --network-size 1      # [128], the best one
python -m cartpole_rl ac  --n-step 15
python -m cartpole_rl a2c --n-step 50
python -m cartpole_rl a2c --n-step 50 --no-normalize-advantage   # the failure case

# Soft Actor-Critic
python -m cartpole_rl sac --alpha 0.8
python -m cartpole_rl sac --alpha 0.8 --double-q
```

Every run writes a learning-curve PNG and a JSON summary (mean final return,
standard deviation across runs, episode count) to `outputs/`. Pass `--seed` for
reproducible runs and `--runs` to change how many runs are averaged.

## Differences from the original coursework code

Two defects in the original scripts are fixed here, so re-running will not
reproduce the published numbers exactly:

- The double-Q critic took `torch.min(q1_next_value, q1_next_value)` — the
  minimum of the first head with itself, so the second head never affected the
  target. It now uses both heads, as the clipped double-Q trick intends.
- In the double-Q script the networks and optimisers were created *outside* the
  run loop, so the five "independent" runs continued training the same agent.
  Each run now starts from fresh networks and a fresh buffer.

The SAC actor loss also now detaches the critic's Q-values, and the REINFORCE
return computation is a single backward pass instead of the original O(T²)
double loop.
