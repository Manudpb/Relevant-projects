# Crowd Flow Prediction with Time-Series Foundation Models

Traditional crowd flow models such as **ST-ResNet** are trained per city, on
hand-engineered inputs: closeness/period/trend branches plus external features
like weather and holidays. They work, but they do not transfer — a new city, a
new event type, or a missing weather feed means retraining.

This project tests whether a **general time-series foundation model** can do the
job instead. MOMENT-1-large is fine-tuned with its encoder frozen (only the
linear forecasting head trains), given nothing but the flow history — no
weather, no holidays, no spatial graph — and compared against ST-ResNet on the
same grid-based data. OpenCity, an urban-specific foundation model, is evaluated
alongside it in zero-shot and fine-tuned settings.

Course paper, Leiden University (2024).
Full write-up: [`docs/Crowd-Flow-Foundation-Models-paper.pdf`](docs/Crowd-Flow-Foundation-Models-paper.pdf).

## Data representation

Every dataset is reduced to the same shape: the city is split into an `H x W`
grid and, per 30-minute interval, each trip adds one **outflow** count to its
origin cell and one **inflow** count to its destination cell. The grid is then
flattened so MOMENT sees each cell as an independent channel:

```
trips ──► (T, H, W, 2) inflow/outflow grid ──► (T, H*W, 2) ──► windows (context 512 → horizon 48)
```

| Dataset | Source | Grid | Notes |
| --- | --- | --- | --- |
| NYC Citi Bike | trip records, Apr–Sep 2014 | 16×8 and 24×24 | Train Apr–Aug (7,344 steps), test Sep (1,440 steps) |
| TaxiBJ | published HDF5, 2013–2016 | 32×32 | Days with fewer than 48 slots are dropped |
| NYC_BIKE-3 | OpenCity benchmark `.npz` | 540 regions (20×27) | 20/20/60 train/val/test split, per the OpenCity paper |

## Results

ST-ResNet baseline: **RMSE 6.33**.

**MOMENT** (NYC Bike):

| Grid | Epochs | Negative penalty | Test RMSE | Test MAE |
| --- | --- | --- | --- | --- |
| 32×32 | 1 | no | 31.63 | 18.25 |
| 16×8 | 1 | no | 5.82 | 2.93 |
| 24×24 | 1 | no | 5.28 | 2.00 |
| **24×24** | **10** | **no** | **1.62** | **0.63** |
| 24×24 | 10 | yes | 1.83 | 0.62 |

**OpenCity** (540 regions):

| Epochs | Setup | Test RMSE | Test MAE |
| --- | --- | --- | --- |
| 0 | zero-shot | 11.61 | 6.33 |
| 1 | fine-tune | 10.46 | 5.82 |
| 2 | fine-tune | 8.28 | 4.20 |
| 3 | fine-tune | 6.45 | 3.10 |

**What this shows:**

- **A general foundation model beats the domain-specific baseline**, and does it
  without weather, holiday or spatial features. A single epoch of head-only
  training already improves on ST-ResNet's RMSE — by ~8% on a 16×8 grid (5.82 vs
  6.33) and ~17% on 24×24 — and ten epochs reach RMSE 1.62.
- **Grid resolution matters more than it looks.** The same model went from RMSE
  31.63 to 5.28 purely by changing the grid from 32×32 to 24×24 for this city —
  too fine a grid spreads sparse bike trips across mostly-empty cells.
- **OpenCity generalises impressively but trails MOMENT here.** With no training
  at all it reaches RMSE 11.61, and three epochs bring it to 6.45 — on par with
  ST-ResNet. It beats ST-ResNet on MAE while losing on RMSE, which fits a model
  pretrained against an MAE objective.
- **The failure mode is physical, not statistical.** MOMENT predicts *negative*
  crowd counts in low-activity cells and off-peak hours, which cannot happen.
  Adding a penalty term proportional to the number of negative predictions
  improves MAE slightly (0.63 → 0.62) and visibly cleans up the quiet-hour maps,
  at a small cost in RMSE.

## Layout

```
Crowd_Flow_Prediction/
├── README.md
├── requirements.txt
├── docs/
│   └── Crowd-Flow-Foundation-Models-paper.pdf
└── src/crowd_flow/
    ├── datasets/
    │   ├── taxibj.py     # HDF5 loading, incomplete-day removal
    │   ├── nyc_bike.py   # trips -> grid tensor (vectorised with np.add.at)
    │   └── opencity.py   # NYC_BIKE-3 .npz, 2020 slice, region <-> grid
    ├── windows.py        # context/forecast windows, chronological splits, loaders
    ├── model.py          # MOMENT-1-large in forecasting mode, device selection
    ├── losses.py         # MSE, MAE, and MSE + negative-prediction penalty
    ├── engine.py         # training loop, prediction, RMSE/MAE
    ├── visualize.py      # true-vs-predicted heatmaps on a shared colour scale
    └── __main__.py       # command-line interface
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install git+https://github.com/moment-timeseries-foundation-model/moment.git
```

A GPU is strongly recommended — the reported runs used a Tesla T4 (16 GB).

## Data

None of the datasets are redistributed here:

- **NYC Citi Bike** trip records (Apr–Sep 2014), merged into one CSV; trips
  under 60 seconds removed as false starts.
- **TaxiBJ**: `BJ13..BJ16_M32x32_T30_InOut.h5`, as used by the ST-ResNet paper.
- **NYC_BIKE-3**: from the [OpenCity](https://github.com/HKUDS/OpenCity) release.

## Usage

```bash
cd src

# The best reported configuration
python -m crowd_flow --dataset nyc-bike --trips ../data/merged_data_201404_09.csv \
    --grid 24 24 --epochs 10 --horizon 48 --train-timesteps 7344 --inflow-only

# With the negative-prediction penalty
python -m crowd_flow --dataset nyc-bike --trips ../data/merged_data_201404_09.csv \
    --grid 24 24 --epochs 10 --loss mse-penalty --inflow-only

# Long-horizon variant (10 days ahead)
python -m crowd_flow --dataset nyc-bike --trips ../data/... --horizon 480

# TaxiBJ and the OpenCity benchmark
python -m crowd_flow --dataset taxibj --taxibj-dir ../data/taxibj --inflow-only
python -m crowd_flow --dataset opencity --npz ../data/NYC_BIKE-3.npz --year-2020 --inflow-only
```

OpenCity itself is run from its own repository (`model/Run.py`, `-mode test` for
zero-shot and `-mode eval` for fine-tuning); this package covers the data
preparation and the MOMENT arm of the comparison.

## Authors

Wan Rong Shen, Manuel Pérez Belizón.
