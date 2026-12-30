# Architecture Tuning for MLPs and CNNs, and a Clock-Reading CNN

Two connected halves:

1. **Systematic architecture tuning.** Sweep MLP and CNN architectures across
   four orders of magnitude of parameter count on Fashion-MNIST, then re-run the
   best choices on CIFAR-10 to see whether the conclusions transfer to data with
   much higher within-class variance.
2. **A concrete task.** Read the time from images of analog clocks using VGG16
   transfer learning, comparing four ways of posing the problem and scoring all
   of them with a metric that respects the cyclical nature of a clock face.

Full write-up: [`docs/MLP-CNN-report.pdf`](docs/MLP-CNN-report.pdf).

## Part 1: what the sweeps show

**MLPs** span 1,600 parameters (one 2-unit hidden layer) to 11.3M (15 hidden
layers), each with no regularisation, L2, or dropout. Plotting test loss against
parameter count produces the expected U-shape — but a *flat-bottomed* one: every
model except the very simplest and the very largest lands in the same broad
valley. The practical implication is that rough tuning (getting into the valley
by parameter count) comes first, and fine tuning (dropout, L2) is what then moves
the needle inside it.

**CNNs**: ten architectures, each a controlled variation on the textbook
baseline — channel progression, kernel size, depth, pooling method, and the two
parameter-count extremes.

| Model (Fashion-MNIST) | Parameters | Accuracy | Loss |
| --- | --- | --- | --- |
| Shallow (2 conv layers) | 2,586,966 | **0.92** | 0.4710 |
| Channel decrease | 1,443,446 | **0.92** | 0.3794 |
| Channel increase | 1,702,390 | 0.91 | 0.6053 |

Most other variants landed at 89–90%. Two failed outright at ~10% (chance): the
7,800-parameter single-filter model, as expected, and — less expected — the
plain 10-layer deep CNN, whose gradients did not survive the depth. Adding
residual connections to the same depth fixed that. Kernel size and pooling
method barely mattered.

**Transferring to CIFAR-10** is where it gets interesting. All three winners
lose accuracy, but not equally: the two channel-progression models drop ~13.5%,
while the shallow model drops ~26% (92% → 67%). The channel-decreasing model
beats the shallow one by 12 accuracy points *with 600,000 fewer parameters*.

> **On higher-variance data, architecture takes precedence over raw parameter
> count.** Capacity is not the constraint — structure is.

## Part 2: reading an analog clock

18,000 grayscale 150×150 clock faces labelled with `(hour, minute)`, with a
frozen VGG16 trunk (last three layers trainable) and four ways of posing the
target. All are scored with the **common-sense difference (CSD)**:

```
CSD(true, pred) = min(|true − pred|, 720 − |true − pred|)
```

which takes the shorter way round the dial, so 11:59 and 12:01 are 2 minutes
apart rather than 718.

| Head | CSD (minutes) |
| --- | --- |
| **Multi-head (12 hours × 60 minutes, both softmax)** | **1.02** |
| 720-way classification | 2.88 |
| Multi-head (hour classification + minute regression) | 7.41 |
| Single-output regression | 14.52 |

**1.02 minutes is about one minute and one second — roughly human-level** for
heavily sheared and rotated clock faces. Why the multi-head formulation wins:

- **Regression fights the task.** A single continuous output has to learn a
  target that jumps from 719 back to 0, and nothing in the MAE loss tells it the
  dial wraps. CSD would be the right loss, but it is not practically
  differentiable, so MAE is the closest usable proxy — and the gap shows.
- **720-way classification wastes structure.** Each minute of each hour is an
  unrelated class, so the model cannot share anything between 1:15 and 2:15.
- **Splitting hours from minutes gives each head a well-posed problem.** The hour
  head reaches 99% accuracy; the minute head reaches ~75%, which also seems to
  be VGG16's ceiling for the minute hand as a feature — the 720-class model hit
  the same ~75%. That asymmetry is why the minute head gets an extra dense layer
  and heavier dropout.
- **Augmentation must respect the label.** Rotating a clock face changes the time
  it shows, so augmentation is applied *per label group*, keeping each group's
  label, which teaches image-level invariance without corrupting the target.

A pseudo-bootstrap re-run with a different seed (424 instead of 42, re-splitting
the data) gave CSD 1.03, suggesting the result is not an artefact of a lucky
split.

## Layout

```
MLP_and_CNN/
├── README.md
├── requirements.txt
├── docs/
│   └── MLP-CNN-report.pdf
└── src/vision_tuning/
    ├── data.py          # Fashion-MNIST and CIFAR-10 loaders with a shared Split type
    ├── models/
    │   ├── mlp.py       # MLP builder + the width/regularisation sweep definitions
    │   ├── cnn_zoo.py   # 12 named architectures, all parameterised by input shape
    │   └── clock.py     # VGG16 trunk + the four clock-reading heads
    ├── clock_data.py    # clock dataset, per-label augmentation, label encodings
    ├── metrics.py       # common-sense difference
    ├── training.py      # compile / fit / evaluate, ModelResult
    ├── reporting.py     # history plots, parameter-vs-metric plots, result tables
    ├── experiments.py   # the three experiment suites
    └── __main__.py      # command-line interface
```

The original coursework was four Colab exports in which each architecture was a
copy-pasted block of `Sequential([...])` followed by its own `fit`, `evaluate`
and plotting code, with later analysis reaching models through `globals()`. Here
the architectures are a registry of builders, every model goes through the same
`train_and_evaluate`, and results are collected as data rather than variable
names.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Fashion-MNIST and CIFAR-10 download automatically through Keras. The clock
dataset is not redistributed here — point `--data` at a directory containing
`images.npy` and `labels.npy`.

## Usage

```bash
cd src

# Part 1: the sweeps
python -m vision_tuning mlp --dataset fashion-mnist
python -m vision_tuning mlp --dataset cifar10 --best-only     # the transfer check
python -m vision_tuning cnn --dataset fashion-mnist
python -m vision_tuning cnn --dataset cifar10 --only shallow channel-decrease channel-increase

# Part 2: clock reading
python -m vision_tuning clock --data ../data --head multihead
python -m vision_tuning clock --data ../data --head classification
python -m vision_tuning clock --data ../data --head regression-minutes
```

Each run writes per-model history plots, a results CSV and the
parameter-count figures to `outputs/`, and prints the comparison table.

**Runtime warning:** the MLP sweep takes about an hour, the CNN zoo about 1.5
hours, and the clock model about an hour on an A100 — with
`--augmentation-factor 25` it needs roughly 22 GB of VRAM. Lower that factor to
fit a smaller GPU.
