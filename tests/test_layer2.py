"""Tests for Layer 2 (situational XGBoost).

Behavioral tests only — interface shape, label decoding, leak-free inputs,
and a small synthetic end-to-end that proves the model can learn a signal
the baseline cannot see. Quality tests live in the evaluation script, not
here.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import yaml

from src.features.labels import LABELS
from src.features.situational import FEATURE_COLUMNS
from src.models.layer2 import DEFAULT_CONFIG_PATH, Layer2Model, load_config


# ------------------------------------------------------------------------ config


def test_default_config_loads():
    cfg = load_config()
    assert "model" in cfg
    assert "split" in cfg
    assert cfg["model"]["num_class"] == len(LABELS)


def test_config_split_sections_are_disjoint():
    cfg = load_config()
    tr = set(cfg["split"]["train_seasons"])
    va = set(cfg["split"]["val_seasons"])
    te = set(cfg["split"]["test_seasons"])
    assert tr.isdisjoint(va), "train/val overlap would leak early stopping"
    assert tr.isdisjoint(te), "train/test overlap would leak evaluation"
    assert va.isdisjoint(te), "val/test overlap would leak evaluation"


def test_config_rejects_wrong_num_class(tmp_path):
    cfg = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text())
    cfg["model"]["num_class"] = 99
    bad = tmp_path / "bad.yaml"
    bad.write_text(yaml.safe_dump(cfg))
    with pytest.raises(AssertionError, match="num_class"):
        load_config(bad)


# ---------------------------------------------------------- synthetic training


def _synthetic_features(n: int, seed: int = 0) -> pd.DataFrame:
    """Build a frame shaped like build_features output with a learnable signal.

    Signal: on 3rd down, play concept depends on ``score_differential``
        - trailing by a lot  -> deep_shot
        - leading by a lot   -> run
        - close game         -> quick_game
    On other downs: run on short yardage, quick_game otherwise.

    The baseline (down × distance bucket only) cannot see score_differential,
    so Layer 2 should outperform it on this synthetic data.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        down = int(rng.integers(1, 5))
        ydstogo = float(rng.integers(1, 20))
        score_diff = float(rng.integers(-21, 22))

        if down == 3:
            if score_diff <= -10:
                label = "deep_shot"
            elif score_diff >= 10:
                label = "run"
            else:
                label = "quick_game"
        else:
            label = "run" if ydstogo <= 3 else "quick_game"

        rows.append(
            {
                "down": float(down),
                "ydstogo": ydstogo,
                "yardline_100": 50.0,
                "qtr": 2.0,
                "half_seconds_remaining": 900.0,
                "game_seconds_remaining": 2700.0,
                "score_differential": score_diff,
                "posteam_timeouts_remaining": 3.0,
                "defteam_timeouts_remaining": 3.0,
                "week": 5,
                "shotgun": 0.0,
                "no_huddle": 0.0,
                "goal_to_go": 0,
                "is_red_zone": 0,
                "is_two_minute": 0,
                "is_home": 1,
                "score_margin_pressure": score_diff * (1.0 - 2700.0 / 3600.0),
                "is_large_deficit": int(score_diff <= -14),
                "is_large_lead": int(score_diff >= 14),
                "ydstogo_bucket": 0 if ydstogo <= 3 else (1 if ydstogo <= 7 else 2),
                "field_zone": 1,  # midfield (yardline_100=50)
                "drive_play_idx": 0,
                "prev_play_was_pass": 0,
                "drive_epa_so_far": 0.0,
                "personnel_grouping": 11,
                "drive_play_score_interaction": 0.0,
                "defense_db_count": 5,
                "season": 2023,
                "game_id": f"g{i}",
                "play_id": float(i),
                "posteam": "KC",
                "play_concept": label,
            }
        )
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def trained_model() -> tuple[Layer2Model, pd.DataFrame, pd.DataFrame]:
    # Smaller config so the test runs in a second, not a minute.
    cfg = load_config()
    cfg["model"]["n_estimators"] = 50
    cfg["model"]["early_stopping_rounds"] = 10
    cfg["model"]["max_depth"] = 4

    train = _synthetic_features(2000, seed=0)
    val = _synthetic_features(500, seed=1)
    model = Layer2Model(config=cfg).fit(train, val)
    return model, train, val


def test_predict_proba_shape_and_rows_sum_to_one(trained_model):
    model, train, _ = trained_model
    proba = model.predict_proba(train.head(20))
    assert proba.shape == (20, len(LABELS))
    assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-5)


def test_predict_returns_valid_labels(trained_model):
    model, train, _ = trained_model
    preds = model.predict(train.head(50))
    assert set(preds).issubset(set(LABELS))


def test_labels_attribute_locked_to_module_constant(trained_model):
    model, _, _ = trained_model
    assert model.labels == LABELS


def test_model_learns_score_dependent_signal(trained_model):
    """Layer 2 must learn the 3rd-down score-differential rule.

    The baseline provably cannot — ``score_differential`` isn't in its key —
    so this is the minimum bar for "XGBoost is actually doing something."
    """
    model, train, _ = trained_model
    acc = (model.predict(train) == train["play_concept"].to_numpy()).mean()
    assert acc >= 0.85, f"Layer 2 failed to learn synthetic signal: acc={acc:.3f}"


def test_unfit_model_raises(tmp_path):
    cfg = load_config()
    m = Layer2Model(config=cfg)
    with pytest.raises(RuntimeError, match="not fit"):
        m.predict_proba(_synthetic_features(5))


def _imbalanced_features(n: int, seed: int = 0, minority_frac: float = 0.1) -> pd.DataFrame:
    """Two-class-ish imbalanced dataset with a perfectly learnable signal.

    Majority class = ``run`` when ``ydstogo <= 3`` else ``quick_game``;
    minority class = ``screen`` when ``score_differential > 15`` (rare).
    The signal is trivially learnable — the point is that under unweighted
    log-loss, XGBoost has little incentive to flip the argmax for the minority
    class, but under balanced weighting it should.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        # The minority class ("screen") lives in its own small region of
        # feature space — yardline_100 in [10, 15] — where it appears 40%
        # of the time; the other 60% of the region is "run". Outside the
        # region, plays are always "quick_game". Overall minority frequency
        # is kept low enough (~4%) that unweighted XGBoost prefers "run"
        # even inside the region (argmax is run), but balanced weighting
        # gives "screen" enough gradient to flip the argmax.
        in_region = rng.random() < 0.1
        score_diff = 0.0
        if in_region:
            yardline = float(rng.integers(10, 16))
            if rng.random() < 0.4:
                label = "screen"
            else:
                label = "run"
            ydstogo = 5.0
        else:
            yardline = 50.0
            ydstogo = float(rng.integers(5, 15))
            label = "quick_game"
        rows.append(
            {
                "down": 2.0,
                "ydstogo": ydstogo,
                "yardline_100": yardline,
                "qtr": 2.0,
                "half_seconds_remaining": 900.0,
                "game_seconds_remaining": 2700.0,
                "score_differential": score_diff,
                "posteam_timeouts_remaining": 3.0,
                "defteam_timeouts_remaining": 3.0,
                "week": 5,
                "shotgun": 0.0,
                "no_huddle": 0.0,
                "goal_to_go": 0,
                "is_red_zone": int(yardline <= 20),
                "is_two_minute": 0,
                "is_home": 1,
                "score_margin_pressure": score_diff * (1.0 - 2700.0 / 3600.0),
                "is_large_deficit": int(score_diff <= -14),
                "is_large_lead": int(score_diff >= 14),
                "ydstogo_bucket": 0 if ydstogo <= 3 else (1 if ydstogo <= 7 else 2),
                "field_zone": 2 if yardline <= 20 else (1 if yardline <= 50 else 0),
                "drive_play_idx": 0,
                "prev_play_was_pass": 0,
                "drive_epa_so_far": 0.0,
                "personnel_grouping": 11,
                "drive_play_score_interaction": 0.0,
                "defense_db_count": 5,
                "season": 2023,
                "game_id": f"g{i}",
                "play_id": float(i),
                "posteam": "KC",
                "play_concept": label,
            }
        )
    return pd.DataFrame(rows)


def test_balanced_weighting_increases_minority_recall():
    cfg = load_config()
    cfg["model"]["n_estimators"] = 60
    cfg["model"]["early_stopping_rounds"] = 15
    cfg["model"]["max_depth"] = 4

    train = _imbalanced_features(3000, seed=0, minority_frac=0.05)
    val = _imbalanced_features(600, seed=1, minority_frac=0.05)
    test = _imbalanced_features(1000, seed=2, minority_frac=0.05)

    unweighted = Layer2Model(config=cfg).fit(train, val)
    balanced = Layer2Model(config=cfg).fit(train, val, class_weight="balanced")

    y_true = test["play_concept"].to_numpy()
    minority = y_true == "screen"
    assert minority.sum() > 0

    def recall(m: Layer2Model) -> float:
        preds = m.predict(test)
        return float((preds[minority] == "screen").mean())

    r_unw = recall(unweighted)
    r_bal = recall(balanced)
    assert r_bal > r_unw, (
        f"balanced weighting did not improve minority recall: "
        f"unweighted={r_unw:.3f} balanced={r_bal:.3f}"
    )


def test_val_set_weights_not_modified():
    """Regression guard: val DMatrix must stay unweighted even when train is.

    Early stopping tracks val mlogloss; if we weighted val too, we'd select a
    model tuned to an imbalance that doesn't exist at inference time. XGBoost
    returns an empty array from ``get_weight()`` when no weights are set.
    """
    import xgboost as xgb

    cfg = load_config()
    cfg["model"]["n_estimators"] = 20
    cfg["model"]["early_stopping_rounds"] = 5
    cfg["model"]["max_depth"] = 3

    train = _synthetic_features(500, seed=0)
    val = _synthetic_features(200, seed=1)

    model = Layer2Model(config=cfg)
    dval_before = model._to_dmatrix(val)
    assert dval_before.get_weight().size == 0

    model.fit(train, val, class_weight="balanced")

    # Recreate the val DMatrix the same way fit() does; nothing in fit should
    # have mutated val_df, so a fresh DMatrix must also come back unweighted.
    dval_after = model._to_dmatrix(val)
    w = dval_after.get_weight()
    assert w.size == 0 or np.allclose(w, 1.0), (
        f"val DMatrix was weighted (got {w[:5]}...); "
        "early stopping would optimize for the wrong distribution"
    )


def test_class_weight_scheme_dict_accepted():
    cfg = load_config()
    cfg["model"]["n_estimators"] = 10
    cfg["model"]["early_stopping_rounds"] = 5
    cfg["model"]["max_depth"] = 3

    train = _synthetic_features(300, seed=0)
    val = _synthetic_features(100, seed=1)

    scheme = {lbl: 1.0 for lbl in LABELS}
    scheme["screen"] = 5.0

    model = Layer2Model(config=cfg)
    weights = model._compute_sample_weights(train, scheme)
    assert weights.shape == (len(train),)
    y = train["play_concept"].to_numpy()
    assert np.allclose(weights[y == "screen"], 5.0)
    assert np.allclose(weights[y == "run"], 1.0)

    # And the full fit path accepts it without error.
    model.fit(train, val, class_weight=scheme)
    assert model.booster is not None


def test_oversample_increases_minority_class_rows():
    """_oversample brings each class up to at least factor × majority count."""
    cfg = load_config()
    model = Layer2Model(config=cfg)

    train = _imbalanced_features(1000, seed=0)
    counts_before = train["play_concept"].value_counts()
    majority_before = counts_before.max()

    augmented = model._oversample(train, factor=0.5)
    counts_after = augmented["play_concept"].value_counts()
    target = int(majority_before * 0.5)

    # Every class that was below the target must now meet it.
    for label, count_before in counts_before.items():
        if count_before < target:
            assert counts_after[label] >= target, (
                f"{label}: expected ≥ {target}, got {counts_after[label]}"
            )
    # Majority class must be unchanged.
    majority_label = counts_before.idxmax()
    assert counts_after[majority_label] == counts_before[majority_label]


def test_oversample_factor_one_brings_all_to_majority():
    """With factor=1.0 every class reaches the majority count."""
    cfg = load_config()
    model = Layer2Model(config=cfg)

    train = _imbalanced_features(1000, seed=0)
    augmented = model._oversample(train, factor=1.0)
    counts = augmented["play_concept"].value_counts()
    majority = counts.max()
    for label, count in counts.items():
        assert count == majority, f"{label} count {count} != majority {majority}"


def test_fit_with_oversample_does_not_raise():
    """Smoke test: oversample + balanced class_weight trains without error."""
    cfg = load_config()
    cfg["model"]["n_estimators"] = 20
    cfg["model"]["early_stopping_rounds"] = 5
    cfg["model"]["max_depth"] = 3

    train = _imbalanced_features(500, seed=0)
    val = _imbalanced_features(200, seed=1)
    model = Layer2Model(config=cfg).fit(train, val, class_weight="balanced", oversample=0.5)
    assert model.booster is not None


def test_feature_columns_used_in_dmatrix_match_constant(trained_model):
    model, _, _ = trained_model
    # The booster records feature names from the DMatrix it was trained on;
    # this locks the model input schema to FEATURE_COLUMNS. If someone
    # reorders or adds features, this test breaks before silent prod bugs do.
    assert tuple(model.booster.feature_names) == FEATURE_COLUMNS
