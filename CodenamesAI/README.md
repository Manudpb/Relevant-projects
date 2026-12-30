# CodenamesAI: Agents, Tournaments and Believability

A full suite of AI agents for **both** roles in Codenames — the Codemaster who
gives clues and the Guesser who interprets them — spanning static word
embeddings (GloVe), transformer sentence embeddings (SBERT), and search-based
reasoning (Monte Carlo Tree Search, Tree of Thoughts, Curriculum Learning).
Agents are evaluated head-to-head in a round-robin tournament with proper
statistics, and there is a GUI for watching, playing against, or running
tournaments between them in real time.

Full write-up: [`docs/Codenames-AI-report.pdf`](docs/Codenames-AI-report.pdf).

## Evaluation design

- **380-game round-robin tournament**: 5 Codemasters (MCTS, EMD, SBERT, CL, TOT)
  × 4 Guessers (EMD, SBERT, MCTS, Naive) = 20 team configurations, with
  systematic alternation of the starting team and deterministic seeding for
  reproducibility.
- **TrueSkill ratings** rather than raw win rates, so a team's rating accounts
  for the strength of the opponents it actually faced and carries its own
  uncertainty.
- **Wilson 95% confidence intervals** on win rates, which behave properly at
  these sample sizes where a naive binomial interval does not, plus permutation
  tests and bootstrap sampling for comparisons that make no normality
  assumption.
- **Believability analysis** over 4,817 recorded clues, scoring how human-like
  each agent's clues look.

## Results

| Rank | Team | Win rate | W–L | TrueSkill | Wilson 95% CI |
| --- | --- | --- | --- | --- | --- |
| 1 | **MCTS Codemaster + Naive Guesser** | **89.5%** | 34–4 | 41.2 | [0.847, 0.931] |
| 2 | MCTS Codemaster + EMD Guesser | 84.2% | 32–6 | 39.7 | [0.782, 0.891] |
| 3 | TOT Codemaster + EMD Guesser | 81.6% | 31–7 | 38.4 | [0.751, 0.870] |
| 4 | TOT Codemaster + Naive Guesser | 76.3% | 29–9 | 36.8 | [0.693, 0.824] |
| 5 | EMD Codemaster + EMD Guesser | 65.8% | 25–13 | 32.1 | [0.577, 0.733] |

**1. Strategic simulation beats semantic sophistication.** The MCTS Codemaster
uses *the same GloVe embeddings* as the baseline EMD agent — the only difference
is that it simulates and evaluates the consequences of a candidate clue instead
of just measuring similarity. It won 73.6% of its games overall and 89.5% when
optimally paired, outperforming the transformer-based SBERT agent. The
bottleneck in clue-giving is not how well you measure meaning; it is whether you
check what the clue will cause.

**2. Complexity should be distributed asymmetrically across a team.** Pairing a
sophisticated Codemaster with a deliberately simple ("naive") Guesser produced
the strongest positive synergy (**+0.283** over what the two agents'
individual abilities predict), while pairing two sophisticated agents often
produced *negative* synergy (MCTS + MCTS: **−0.126**). A strategic clue-giver
needs a predictable interpreter; two independent sophisticated reasoners
second-guess each other.

**3. Believability emerges from effectiveness.** Across 4,817 clues, an agent's
competitive win rate correlates strongly with how human-like its clues were
judged to be (**r = 0.742, p < 0.001**). Human-looking behaviour did not have to
be engineered in — optimising for strategic effectiveness produced it.

## Agents

| Agent | Approach |
| --- | --- |
| `MCTS` | Monte Carlo Tree Search over candidate clues and their likely guesses |
| `EMD` | GloVe word embeddings, similarity-based (the baseline) |
| `SBERT` | Sentence-transformer embeddings |
| `CL` | Curriculum learning over progressively harder boards |
| `TOT` | Tree of Thoughts deliberation over clue candidates |
| `Naive` | Simple similarity guesser, used as a predictable partner |

## Layout

```
CodenamesAI/
├── README.md
├── requirements.txt
├── docs/
│   ├── Codenames-AI-report.pdf
│   └── USAGE-original.md        # original usage notes shipped with the code
├── results/
│   ├── bot_results.txt          # per-game records
│   ├── bot_results_new_style.txt
│   └── tournaments/             # 44 tournament exports (rankings, JSON, believability)
└── codenames/
    ├── codenames_gui.py         # GUI: play, watch, or run tournaments
    ├── game.py                  # game state, board, turn logic, result logging
    ├── tournament.py            # round-robin manager, TrueSkill, clue records
    ├── believability_tournament.py  # believability scoring and analysis
    ├── model_manager.py         # lazy, cached loading of GloVe / SBERT models
    ├── run_game.py              # single game from the command line
    ├── run_enhanced_tournament.py
    └── players/
        ├── codemaster.py, guesser.py          # abstract bases
        ├── codemaster{MCTS,_EMD,_SBERT,_CL,_TOT}.py
        ├── guesser{_MCTS,_SBERT,_naive,EMD}.py
        └── cm_wordlist.txt                    # clue vocabulary
```

**Note on the layout:** the agents and the word list were restored to the
`players/` package the code expects. The copy in this repository had been
flattened, so `players.codemaster` imports, the dynamic agent loading in the GUI
(`"players.codemasterMCTS.CodemasterMCTS"`) and the word-list lookup in
`game.py` all pointed at paths that no longer existed. Compiled `.pyc` files and
a stale GUI backup were also removed, and tournament exports moved into
`results/`.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Python 3.8+. The embedding models (GloVe via gensim, SBERT via
sentence-transformers) are downloaded on first use and cached by
`model_manager.py`.

## Usage

Run from this directory, so that `results/` resolves correctly:

```bash
# GUI: pick agents per team, set a seed, watch the board update live
python codenames/codenames_gui.py

# A single game between two agent pairings
python codenames/run_game.py players.codemasterMCTS.CodemasterMCTS \
    players.guesser_naive.NaiveGuesser \
    players.codemaster_EMD.CodemasterEmbeddings \
    players.guesserEMD.GuesserEmbeddings --seed 42

# Tournament runners
python codenames/run_enhanced_tournament.py
```

The GUI is the practical entry point: it configures tournaments, tracks live
progress, and exports rankings and believability analyses into `results/`.
