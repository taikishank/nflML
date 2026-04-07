# NFL Pre-Snap Play Predictor — Project Brief

## Overview

A pre-snap play prediction model for NFL football, engineered as production-quality software. The ML problem is genuinely interesting; the codebase is what makes it a portfolio piece worth showing to software engineers.

**Core question the model answers:** Given the situation before a play snaps — down, distance, field position, score, quarter, personnel grouping, formation — what offensive play concept is the offense most likely to run?

---

## The Problem

NFL offensive coordinators are creatures of habit. Their tendencies are real, measurable, and exploitable. This project builds a system that learns those tendencies and surfaces them as probabilistic predictions before the ball is snapped.

### Play Concept Classes (Target Variable)

| Label | Description |
|---|---|
| `run` | Standard rushing play |
| `screen` | Short, lateral pass behind the line |
| `play_action` | Run fake followed by pass |
| `rpo` | Run-pass option, decided post-snap |
| `deep_shot` | Downfield pass attempt (15+ yards) |
| `quick_game` | Short, quick-developing pass concept |

### Key Features (Pre-Snap Inputs)

| Feature | Notes |
|---|---|
| Down & distance | Core situational driver |
| Field position | Red zone, midfield, own territory |
| Score differential | Game script — trailing teams pass more |
| Quarter | Late-game behavior shifts significantly |
| Personnel grouping | 11, 12, 21, 22, etc. |
| Formation | Shotgun, under center, pistol, wildcat |
| Coordinator identity | The core insight: who is calling plays? |

---

## Architecture

### Two-Layer Model Design

**Layer 1 — Coordinator Fingerprinting (Who are they?)**

Builds a stable identity profile for each offensive coordinator using season-level aggregate data. Answers: is this coordinator pass-heavy? Motion-heavy? Play-action dependent? A run-first traditionalist?

- Approach: clustering (k-means or hierarchical) or multi-label classification
- Output: a coordinator embedding / identity vector that feeds Layer 2
- Interesting question to explore: *do coordinator tendencies follow them when they change teams?*

**Layer 2 — Situational Prediction (What will they do right now?)**

Given the full pre-snap context AND the coordinator's identity from Layer 1, predicts probability distribution over play concepts.

- Approach: XGBoost multiclass classifier (baseline), with room to extend to LSTM/transformer for sequence modeling
- Input: situational features + coordinator identity vector
- Output: `{run: 0.42, play_action: 0.28, quick_game: 0.18, screen: 0.08, deep_shot: 0.04}`
- Explainability: SHAP values show *why* the model made each prediction — essential for trust

### Stretch Goal: Sequence Modeling

Coordinators set up plays with earlier calls. A screen on 1st down makes a deep shot on 2nd down more likely. Capturing within-drive play history via LSTM or a transformer is a natural extension once the baseline is solid.

---

## Engineering Standards

This project is built to the standard a strong software engineer would expect — not just a notebook that works on one laptop.

### Repo Structure

```
nfl-play-predictor/
├── README.md                  # Clear, honest, explains what the model can/can't do
├── pyproject.toml             # Proper dependency management
├── Makefile                   # Reproducible pipeline: make data → features → train → evaluate
├── .github/
│   └── workflows/
│       └── ci.yml             # GitHub Actions — green checkmark on every commit
├── configs/
│   └── model.yaml             # Config-driven — no magic numbers hardcoded
├── src/
│   ├── data/                  # Ingestion & cleaning
│   │   ├── fetch.py           # Pull from nfl_data_py
│   │   └── clean.py           # Normalize, validate, handle missing values
│   ├── features/              # Feature engineering (unit tested)
│   │   ├── situational.py     # Down/distance, field position, game script
│   │   ├── personnel.py       # Personnel grouping parsing
│   │   └── coordinator.py     # Coordinator identity features
│   ├── models/                # Training & evaluation
│   │   ├── train.py
│   │   ├── evaluate.py        # Calibration curves, not just accuracy
│   │   └── fingerprint.py     # Layer 1 coordinator clustering
│   └── predict/               # Clean inference interface
│       ├── schema.py          # Pydantic input/output models
│       └── predictor.py       # predict(situation: GameSituation) -> PlayProbabilities
├── tests/
│   ├── test_features.py       # Unit tests on feature engineering logic
│   └── test_predict.py        # Inference interface tests
└── notebooks/
    └── exploration.ipynb      # EDA only — not the source of truth
```

### Key Engineering Decisions

**Reproducibility**
- Full pipeline runnable via `make` — anyone can clone and reproduce results
- DVC or versioned data artifacts so model training is traceable
- Config-driven training — hyperparameters in YAML, not hardcoded

**Testing**
- Unit tests on feature engineering logic — the part most ML projects skip
- Pytest + GitHub Actions CI on every commit
- Feature tests catch the silent bugs that corrupt model training

**Type Safety**
- Typed with `mypy`
- Pydantic models for all inference inputs and outputs — no raw dicts crossing module boundaries

**Honest Evaluation**
- Time-based train/test split — NOT random shuffle (random split causes data leakage across weeks/seasons)
- Calibration curves alongside accuracy metrics — a well-calibrated 65% confidence matters
- Evaluation reported per-coordinator and per-play-concept, not just aggregate

**Inference Interface**
```python
from src.predict import Predictor, GameSituation

predictor = Predictor.load("models/v1/")

situation = GameSituation(
    team="KC",
    coordinator="Reid",
    down=2,
    yards_to_go=8,
    field_position=42,
    score_differential=-3,
    quarter=3,
    personnel="11",
    formation="shotgun"
)

result = predictor.predict(situation)
# PlayProbabilities(
#   play_action=0.38, run=0.24, quick_game=0.21,
#   screen=0.10, deep_shot=0.05, rpo=0.02
# )
```

---

## Data

**Source:** [`nfl_data_py`](https://github.com/nflverse/nfl_data_py) — the community-standard Python wrapper for nflfastR data.

- Play-by-play data back to 1999
- Includes: down, distance, field position, score, quarter, personnel grouping, formation, play type, yards gained
- Free, well-documented, actively maintained
- Used by the serious NFL analytics community — using it signals ecosystem familiarity

```python
import nfl_data_py as nfl

pbp = nfl.import_pbp_data(years=range(2016, 2025))
```

---

## Build Phases

| Phase | Deliverable | Done When |
|---|---|---|
| **1. Data pipeline** | Clean, versioned play-by-play data | `make data` runs end-to-end, output is validated |
| **2. Feature engineering** | Tested feature module | All features documented, unit tests passing |
| **3. Baseline model** | XGBoost + evaluation report | Beats naive baseline, calibration curves look reasonable |
| **4. Coordinator layer** | Identity-conditioned predictions | Layer 1 fingerprints visualized and interpretable |
| **5. Inference module** | `predict()` interface | Pydantic-typed, tested, clean public API surface |
| **6. Repo polish** | CI, README, reproducibility | Anyone can clone and run `make all` successfully |

**Estimated sessions:** ~6 focused sessions to something genuinely impressive.

---

## Evaluation Strategy

### Baseline to Beat
Predict the most common play type for that down-and-distance combination across the whole dataset. This is a real, non-trivial baseline — the model needs to clearly outperform it.

### Metrics
- **Multiclass log-loss** — penalizes confident wrong predictions
- **Top-1 accuracy** — did the model's highest-probability prediction match?
- **Calibration** — when the model says 70%, does it happen ~70% of the time?
- **Per-coordinator breakdown** — where does the model struggle?

### What Good Looks Like
The model should be notably better on coordinators with strong, consistent tendencies (e.g., run-heavy offenses, specific play-action heavy coordinators) and honest about uncertainty for unpredictable coordinators.

---

## Portfolio Notes

This project demonstrates:

- **ML engineering discipline** — pipeline, testing, reproducibility, typed interfaces
- **Domain knowledge** — time-based splits, calibration, honest evaluation
- **Interesting problem framing** — coordinator identity as a feature is a non-obvious insight
- **Clean code** — modular, documented, CI-passing

It's a meaningfully stronger signal than a standard classification project because the domain is legible to anyone, the engineering decisions are visible and defensible, and the feature engineering requires genuine thought.
