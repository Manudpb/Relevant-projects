# Biased Sentences in News: Does Annotator Knowledge Help?

Bias in news reporting distorts what readers come to believe, and most bias
classifiers are trained on a single label per article. But annotators do not all
start from the same place: some already know the event being reported, others do
not — and they systematically disagree. In the Lim et al. (2020) dataset,
annotators who already knew the event almost never rated an article "Very
biased", while uninformed annotators did so often.

This project asks whether **folding that annotator knowledge status into the
training labels improves bias classification**, using a fine-tuned small BERT
and GPT-4o mini on a four-point scale (Neutral / Slightly biased / Biased /
Very biased).

Course: *Text Mining*, Leiden University (March 2025).
Full write-up: [`docs/Biased-Sentences-In-News-report.pdf`](docs/Biased-Sentences-In-News-report.pdf).

## The core problem: one article, many labels

The dataset has 46 articles and 215 labels, split into annotators with
(`preknow=yes`, 59 labels) and without (`preknow=no`, 156 labels) prior
knowledge of the event. Collapsing those into one label per article is a
modelling decision, not a preprocessing detail, so each strategy is implemented
as a named aggregation in `data.py`:

| Strategy | What it does | Consequence |
| --- | --- | --- |
| `prioritise-preknow` | Informed annotators' majority, falling back to uninformed for the 3 articles without one | "Very biased" disappears entirely — informed annotators rarely used it |
| `weighted-50-50` / `weighted-80-20` | Weighted blend of both groups' majorities, rounded | Keeps all four classes; articles missing a group are pulled towards Neutral |
| `ignore-preknow` | Every annotator row is its own training example | 215 examples instead of 46, with contradictory labels for the same text |
| `majority` | Plain majority across all annotators | More articles land in "Biased" |

Because 46 articles is far too few to train on, the **BABE** dataset
(~3,500 sentences, Spinde et al. 2021) is used as additional data, with its
three opinion labels mapped onto the coarse 3-point version of this scale.

## Results (BERT, test accuracy)

| Aggregation | Accuracy |
| --- | --- |
| Prioritise `preknow=yes` | 0.60 |
| Weighted (0.5 / 0.5) | 0.59 |
| **Weighted (0.8 / 0.2)** | **0.61** |
| Ignore `preknow` | 0.42 |
| Train on BABE, test on Lim | 0.33 |
| BABE only | 0.71 |

GPT-4o mini, for comparison: 0.4 fine-tuned with `prioritise-preknow`, 0.2 with
weighted or no aggregation, **0.5 zero-shot without any fine-tuning**, and 0.7
once BABE was added.

**Two findings:**

1. **Annotator knowledge does help** — weighting informed annotators higher beats
   ignoring the knowledge status by ~19 accuracy points (0.61 vs 0.42). That
   supports Lim et al.'s claim that informed annotators label more consistently.
2. **But dataset size dominates it.** Training on BABE alone (0.71) beats every
   aggregation strategy on the original data, and zero-shot GPT-4o mini (0.5)
   beat its own fine-tuned versions on the small dataset — fine-tuning on 46
   articles actively hurt. The cross-dataset run (0.33) also shows the two
   datasets capture different kinds of bias, so extra data is not interchangeable.

## Model

A thin head on a TF Hub BERT encoder (`small_bert/bert_en_uncased_L-4_H-512_A-8`):
string input → preprocessing → encoder → dropout(0.1) → dense softmax. Only
~2k of the ~28.8M parameters are in the head. Trained with Adam at 1e-5, sparse
categorical cross-entropy, 20 epochs with early stopping, 80/10/10 split.

## Layout

```
Biased_Sentences_In_News/
├── README.md
├── requirements.txt
├── docs/
│   └── Biased-Sentences-In-News-report.pdf
├── src/news_bias/
│   ├── data.py          # dataset loading + the label aggregation strategies
│   ├── model.py         # TF Hub encoder handles, classifier construction
│   ├── training.py      # splits, tf.data pipelines, fit/evaluate
│   ├── experiments.py   # the experiment grid with reported accuracies
│   └── __main__.py      # command-line interface
└── tools/
    └── prepare_gpt_finetune.py   # build the OpenAI chat-completions JSONL
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The TF Hub preprocessing layer needs `tensorflow-text` built against the same
TensorFlow minor version — the pins in `requirements.txt` are the combination
these experiments ran on.

## Data

Neither dataset is redistributed here:

- **Lim et al. (2020)**, `Sora_LREC2020_biasedsentences.csv` — from
  *Annotating and Analyzing Biased Sentences in News Articles using Crowdsourcing*
  (LREC 2020).
- **BABE**, `final_labels_SG2.xlsx` — from
  *Neural Media Bias Detection Using Distant Supervision With BABE*
  (Findings of EMNLP 2021).

## Usage

```bash
cd src

# See the experiment grid and the accuracy each one reached
python -m news_bias --list

# Reproduce a single row
python -m news_bias --experiment weighted-80-20 \
    --lim ../data/Sora_LREC2020_biasedsentences.csv

# Train on BABE, test on the original articles
python -m news_bias --experiment babe-to-lim \
    --lim ../data/Sora_LREC2020_biasedsentences.csv \
    --babe ../data/final_labels_SG2.xlsx
```

For the GPT arm, build the fine-tuning file and upload it with the OpenAI CLI
or SDK:

```bash
python tools/prepare_gpt_finetune.py \
    --lim data/Sora_LREC2020_biasedsentences.csv \
    --aggregation prioritise-preknow --output gpt_train.jsonl
```

## Authors

Manuel Pérez Belizón, Wan Rong Shen.
