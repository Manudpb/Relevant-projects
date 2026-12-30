# Finding Similar Netflix Users with MinHash + LSH

Identifying pairs of Netflix users with near-identical taste, where "similar"
means a Jaccard similarity above 0.5 over the sets of movies they rated.

The dataset holds roughly **100,000 users, 17,770 movies and 65 million ratings**.
Comparing every pair of users means about **5 billion** similarity computations,
which is not feasible. This project instead implements **MinHash signatures plus
Locality-Sensitive Hashing (LSH)**: signatures reduce each user to 100 integers
whose agreement rate is an unbiased estimator of Jaccard similarity, and LSH
banding narrows 5 billion possible pairs down to tens of millions of candidates
that are actually worth verifying.

Course: *Advances in Data Mining*, Leiden University (December 2024).
Full write-up: [`docs/LSH-Netflix-report.pdf`](docs/LSH-Netflix-report.pdf).

## How it works

| Stage | Module | What happens |
| --- | --- | --- |
| 1. Load | `data.py` | Memory-map the rating array; build a CSR interaction matrix and a dense per-user movie index. |
| 2. MinHash | `minhash.py` | Draw `n = 100` random permutations of the movie universe; each signature entry is the minimum rank among a user's rated movies. |
| 3. Band | `lsh.py` | Split the signature into `b = 20` bands of `r = 5` rows, MD5-hash each band into buckets, and emit every pair inside a bucket as a candidate. |
| 4. Verify | `similarity.py` | Vectorised estimate first (keep pairs at `>= 0.4`), then exact Jaccard; report pairs above `0.5`. |

Two design choices carry most of the performance:

- **List, then NumPy, not a `set`.** Candidate pairs are collected in a plain
  list and deduplicated with `np.unique`. A Python `set` of tuples costs several
  times the memory at tens of millions of pairs; peak RAM stays around 6 GB.
- **A lower estimate threshold than the reporting threshold.** The MinHash
  estimator has standard deviation `sqrt(J(1-J)/n)` ≈ 0.05 at `J = 0.5` with
  `n = 100`, so screening at 0.4 avoids discarding true positives through
  estimation noise alone, while the exact check at 0.5 keeps precision intact.
- **MD5 for bucket keys** rather than Python's `hash`, so bucket assignment is
  reproducible across processes and seeds.

## Results

With the chosen configuration (`n = 100`, `b = 20`, `r = 5`, max bucket size
2000), across five random seeds:

| Seed | Candidate pairs | Similar pairs (J > 0.5) | Time (s) |
| --- | --- | --- | --- |
| 3350 | 28,598,508 | 697 | 295 |
| 2336 | 15,723,382 | 367 | 159 |
| 1556 | 27,027,286 | 552 | 302 |
| 2355 | 36,388,140 | 570 | 436 |
| 2923 | 26,173,475 | 538 | 281 |
| **Average** | **26,782,158** | **544** | **294** |

Parameter sweeps showed the expected trade-off: raising `b` or the signature
length finds more similar pairs but inflates the candidate set and runtime
(e.g. `n = 80, b = 5` found 0 pairs; `n = 100, b = 20` found ~456 at 287 s;
relaxing the bucket cap pushed 21.8M candidates and 756 pairs at 395 s).
Notably, the *number of similar pairs stays stable across seeds* even though the
candidate count varies by more than 2x — the parameter choice, not luck, is what
determines recall.

## Layout

```
Similar_Netflix_Users/
├── README.md
├── requirements.txt
├── docs/
│   └── LSH-Netflix-report.pdf   # full paper with all parameter tables
├── src/lsh_netflix/
│   ├── config.py                # LSHConfig: parameters + banding validation
│   ├── data.py                  # rating file -> CSR matrix + user-movie index
│   ├── minhash.py               # permutations, signatures, similarity estimate
│   ├── lsh.py                   # banding and candidate generation
│   ├── similarity.py            # two-stage verification, exact Jaccard
│   ├── pipeline.py              # orchestration + per-stage timings
│   └── __main__.py              # command-line interface
└── tests/
    └── test_lsh_netflix.py      # unit tests that need no dataset
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

The rating file (`user_movie_rating.npy`) is not in this repository — it is a
~500 MB array of `(user_id, movie_id, rating)` rows from the Netflix Prize data
and must be supplied locally.

```bash
# Default configuration (the one reported in the paper)
python -m lsh_netflix --data /path/to/user_movie_rating.npy --output result.txt

# Reproduce a different row of the parameter sweep
python -m lsh_netflix \
    --data /path/to/user_movie_rating.npy \
    --seed 1556 --signature-length 80 --bands 16 --rows-per-band 5 \
    --max-bucket-size 300
```

Run from the `src/` directory, or add it to `PYTHONPATH`:

```bash
PYTHONPATH=src python -m lsh_netflix --data /path/to/user_movie_rating.npy
```

Output is one pair per line, with the original 1-based user ids:

```
12,8761
304,91022
```

## Tests

```bash
pip install pytest
pytest tests/
```

## Authors

Monish Shah, Manuel Pérez Belizón, Uzer Ahmed.
