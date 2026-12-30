# Hybrid Recommenders: BERT4Rec vs. NCF on Extremely Sparse Data

Two hybrid recommender systems built and compared on the same interaction data:
a transformer trained with masked-item prediction (**BERT4Rec**) and a
**Neural Collaborative Filtering** model trained on pointwise labels with
sampled negatives. Both are extended with item metadata — TF-IDF of the title,
an encoded category and the scaled average rating — so they can still say
something useful about a user with almost no history.

The data makes that necessary: **346K interactions over 323K users and 65K
items, with 94.6% of users having exactly one interaction**. Pure collaborative
filtering has almost nothing to work with for most of the user base.

Full write-up: [`docs/Hybrid-Recommenders-report.pdf`](docs/Hybrid-Recommenders-report.pdf).

## The interesting result: the two metrics disagree

| Model | NDCG@10 (full test set) | Recall@10 (Kaggle subset) |
| --- | --- | --- |
| BERT4Rec | **0.45** | 0.0123 |
| NCF | 0.24 | **0.019** (0.0201 after tuning the embedding size) |

The rankings invert depending on which population you score on, and the reason
is instructive rather than accidental:

- **BERT4Rec wins on the full test set** because the full distribution contains
  users with real histories, and a sequence model can exploit them.
- **NCF wins on the competition subset**, which appears to over-represent
  cold-start users. With a short or empty sequence, BERT4Rec has nothing to
  condition on, while NCF's metadata path still produces a sensible score.
- **The takeaway is about evaluation, not architecture.** A model comparison on
  this kind of data says as much about the sparsity and composition of the test
  population as it does about the models. Reporting one metric on one subset
  would have supported either conclusion.

Hyperparameter tuning on NCF's embedding size (32 / 64 / 128) favoured the
largest, lifting the leaderboard score from 0.0190 to 0.0201.

## How the two models use the same features differently

```
                        ┌─ item embedding ─┐
BERT4Rec:  sequence ──► transformer ──────►├─ + title TF-IDF, category, rating ──► softmax over items
                                           └─ (per sequence position)

NCF:       (user, item) ──► user emb + item emb ─┬─ + title TF-IDF, category, rating ──► MLP ──► score
                                                 └─ (per candidate item)
```

Content features enter BERT4Rec *per sequence position*, which helps only when
there is a sequence; they enter NCF *per candidate item*, which works even for a
user seen once.

## Layout

```
Hybrid_Recommender_Systems/
├── README.md
├── requirements.txt
├── docs/
│   └── Hybrid-Recommenders-report.pdf
└── src/hybrid_recsys/
    ├── data.py         # loading, deduplication, encoders, item content features
    ├── datasets.py     # masked-sequence dataset and negative-sampling dataset
    ├── models.py       # BERT4Rec and NCF, sharing one content-feature module
    ├── engine.py       # training loops, top-10 recommendation, submission writer
    ├── evaluation.py   # NDCG@10 / Recall@10 against 99 sampled negatives
    └── __main__.py     # command-line interface
```

Notable changes from the original coursework scripts: the item feature tensors
are module buffers passed into the models instead of globals read from inside
`forward`, deduplication is a vectorised `drop_duplicates` instead of a
row-by-row loop, NCF emits logits and trains with `BCEWithLogitsLoss` rather
than `Sigmoid` + `BCELoss`, and NDCG is computed in closed form for the
single-relevant-item case rather than through `sklearn` per candidate list.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Data

Not redistributed here. The pipeline expects, in one directory:

| File | Columns used |
| --- | --- |
| `train.csv` / `test.csv` | `user_id`, `item_id`, `timestamp` |
| `item_meta.csv` | `item_id`, `title`, `main_category`, `average_rating` |
| `sample_submission.csv` | `user_id` (only needed for `--submission`) |

## Usage

```bash
cd src

# BERT4Rec: 10 epochs, masked-item prediction
python -m hybrid_recsys --model bert4rec --data ../data --epochs 10

# NCF: 3 epochs, 10 negatives per positive
python -m hybrid_recsys --model ncf --data ../data --epochs 3 --num-negatives 10

# Also write Kaggle top-10 predictions
python -m hybrid_recsys --model ncf --data ../data --submission submission.csv
```

Both commands print NDCG@10 and Recall@10 on the test set.

## Author

Manuel Pérez Belizón.
