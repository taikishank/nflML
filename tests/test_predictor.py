"""Tests for the Pydantic-typed Predictor interface.

These are behavioral tests: schema validation, type safety, and interface
contract. They do NOT re-test model quality — that lives in the evaluation
scripts.

All tests use a tiny synthetic model to avoid the training overhead of the
real dataset.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.features.labels import LABELS
from src.features.situational import FEATURE_COLUMNS
from src.predict import GameSituation, PlayProbabilities, Predictor
from src.predict.predictor import _situation_to_row


# ----------------------------------------------------------------- fixtures


def _make_situation(**overrides) -> GameSituation:
    """Return a valid GameSituation with sensible defaults."""
    defaults = dict(
        down=2,
        ydstogo=7,
        yardline_100=45,
        qtr=3,
        half_seconds_remaining=900,
        game_seconds_remaining=1800,
        score_differential=3,
        posteam_timeouts_remaining=2,
        defteam_timeouts_remaining=1,
        week=10,
        shotgun=1,
        no_huddle=0,
        goal_to_go=0,
        drive_play_idx=2,
        prev_play_was_pass=1,
        drive_epa_so_far=0.4,
        personnel_grouping=11,
        defense_db_count=5,
        is_home=1,
    )
    defaults.update(overrides)
    return GameSituation(**defaults)


class _StubModel:
    """Minimal model stub: returns uniform probabilities."""

    labels = LABELS

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        n = len(df)
        return np.full((n, len(LABELS)), 1.0 / len(LABELS), dtype=np.float32)


# ----------------------------------------------------------------- GameSituation validation


def test_valid_situation_constructs():
    s = _make_situation()
    assert s.down == 2
    assert s.ydstogo == 7


def test_invalid_down_raises():
    with pytest.raises(Exception):
        _make_situation(down=0)
    with pytest.raises(Exception):
        _make_situation(down=5)


def test_invalid_yardline_raises():
    with pytest.raises(Exception):
        _make_situation(yardline_100=0)
    with pytest.raises(Exception):
        _make_situation(yardline_100=100)


def test_clock_inconsistency_raises():
    with pytest.raises(Exception):
        _make_situation(half_seconds_remaining=2000, game_seconds_remaining=1000)


def test_personnel_grouping_minus_one_allowed():
    # −1 means "unavailable"; the model handles it as a real numeric value.
    s = _make_situation(personnel_grouping=-1)
    assert s.personnel_grouping == -1


# ----------------------------------------------------------------- Predictor interface


def test_predictor_returns_play_probabilities():
    predictor = Predictor(model=_StubModel())
    result = predictor.predict(_make_situation())
    assert isinstance(result, PlayProbabilities)


def test_probabilities_sum_to_one():
    predictor = Predictor(model=_StubModel())
    result = predictor.predict(_make_situation())
    total = sum(result.probabilities.values())
    assert abs(total - 1.0) < 1e-5


def test_all_labels_present_in_output():
    predictor = Predictor(model=_StubModel())
    result = predictor.predict(_make_situation())
    assert set(result.probabilities.keys()) == set(LABELS)


def test_top_concept_is_highest_probability():
    predictor = Predictor(model=_StubModel())
    result = predictor.predict(_make_situation())
    # Stub returns uniform; top_concept may be any label but must match max.
    assert result.probabilities[result.top_concept] == max(result.probabilities.values())


def test_property_accessors():
    predictor = Predictor(model=_StubModel())
    result = predictor.predict(_make_situation())
    # Each property should return the same value as the dict lookup.
    assert result.run == result.probabilities["run"]
    assert result.screen == result.probabilities["screen"]
    assert result.play_action == result.probabilities["play_action"]
    assert result.rpo == result.probabilities["rpo"]
    assert result.deep_shot == result.probabilities["deep_shot"]
    assert result.quick_game == result.probabilities["quick_game"]


def test_two_minute_situation_predicts():
    """End-of-half scenario should not error."""
    predictor = Predictor(model=_StubModel())
    result = predictor.predict(
        _make_situation(
            half_seconds_remaining=90,
            game_seconds_remaining=90,
            no_huddle=1,
            score_differential=-7,
        )
    )
    assert result.top_concept in LABELS


def test_red_zone_situation_predicts():
    predictor = Predictor(model=_StubModel())
    result = predictor.predict(_make_situation(yardline_100=10, goal_to_go=1))
    assert result.top_concept in LABELS


def test_no_huddle_situation_predicts():
    predictor = Predictor(model=_StubModel())
    result = predictor.predict(_make_situation(no_huddle=1))
    assert result.top_concept in LABELS


def test_feature_columns_match_expected_count():
    """The row produced by _situation_to_row must contain all FEATURE_COLUMNS."""
    row = _situation_to_row(_make_situation())
    missing = [c for c in FEATURE_COLUMNS if c not in row.index]
    assert missing == [], f"Missing feature columns in row: {missing}"


def test_situation_to_row_matches_build_features():
    """Derived features in _situation_to_row must agree with build_features.

    This is the regression test §26.5 calls for: if someone changes a
    derivation in situational.py without updating _situation_to_row (or vice
    versa), this test will catch the drift before it silently corrupts
    inference.

    We build a minimal PBP DataFrame that satisfies build_features() and use
    it for a single play that is the second play of its drive (so
    drive_play_idx = 1 and prev_play_was_pass / drive_epa_so_far are
    non-trivial).  The GameSituation mirrors those computed values explicitly
    as the caller would supply them at inference time.
    """
    from src.features.situational import build_features

    # Situation: 2nd-and-7, midfield, Q3, home team trailing by 3.
    sit = _make_situation(
        down=2,
        ydstogo=7,
        yardline_100=45,
        qtr=3,
        half_seconds_remaining=900,
        game_seconds_remaining=1800,
        score_differential=-3,
        posteam_timeouts_remaining=2,
        defteam_timeouts_remaining=1,
        week=10,
        shotgun=1,
        no_huddle=0,
        goal_to_go=0,
        drive_play_idx=1,        # second play of the drive
        prev_play_was_pass=1,    # prior play was a pass
        drive_epa_so_far=0.4,    # EPA from prior play
        personnel_grouping=11,
        defense_db_count=5,
        is_home=1,
    )

    # Construct a two-play PBP stub so build_features computes history correctly.
    # Play 1 is the prior play (a pass with epa=0.4); play 2 is the play we want.
    pbp = pd.DataFrame(
        [
            {
                # play 1 — prior play
                "game_id": "2025_01_TEST",
                "fixed_drive": 1,
                "play_id": 1.0,
                "down": 1.0,
                "ydstogo": 10.0,
                "yardline_100": 50.0,
                "qtr": 3,
                "half_seconds_remaining": 930.0,
                "game_seconds_remaining": 1830.0,
                "score_differential": -3.0,
                "posteam_timeouts_remaining": 2,
                "defteam_timeouts_remaining": 1,
                "week": 10,
                "shotgun": 0,
                "no_huddle": 0,
                "goal_to_go": 0,
                "posteam": "KC",
                "home_team": "KC",
                "season": 2025,
                "play_concept": "run",
                "offensive_coordinator": "Reid",
                "qb_dropback": 1.0,   # was a pass
                "epa": 0.4,
                "offense_personnel": "1 RB, 1 TE, 3 WR",
                "defense_personnel": "1 DL, 4 LB, 5 DB, 1 OL",
            },
            {
                # play 2 — the play we are predicting
                "game_id": "2025_01_TEST",
                "fixed_drive": 1,
                "play_id": 2.0,
                "down": 2.0,
                "ydstogo": 7.0,
                "yardline_100": 45.0,
                "qtr": 3,
                "half_seconds_remaining": 900.0,
                "game_seconds_remaining": 1800.0,
                "score_differential": -3.0,
                "posteam_timeouts_remaining": 2,
                "defteam_timeouts_remaining": 1,
                "week": 10,
                "shotgun": 1,
                "no_huddle": 0,
                "goal_to_go": 0,
                "posteam": "KC",
                "home_team": "KC",
                "season": 2025,
                "play_concept": "quick_game",
                "offensive_coordinator": "Reid",
                "qb_dropback": 0.0,
                "epa": 0.0,
                "offense_personnel": "1 RB, 1 TE, 3 WR",
                "defense_personnel": "1 DL, 4 LB, 5 DB, 1 OL",
            },
        ]
    )

    features = build_features(pbp)
    # build_features sorts by (game_id, fixed_drive, play_id), so play 2 is last.
    bf_row = features[features["play_id"] == 2.0].iloc[0]
    sr_row = _situation_to_row(sit)

    derived_cols = [
        "is_red_zone",
        "is_two_minute",
        "is_home",
        "score_margin_pressure",
        "is_large_deficit",
        "is_large_lead",
        "ydstogo_bucket",
        "field_zone",
        "drive_play_idx",
        "prev_play_was_pass",
        "drive_epa_so_far",
        "drive_play_score_interaction",
        "personnel_grouping",
        "defense_db_count",
    ]

    for col in derived_cols:
        assert float(bf_row[col]) == pytest.approx(float(sr_row[col]), abs=1e-4), (
            f"Mismatch on '{col}': build_features={bf_row[col]!r}, "
            f"_situation_to_row={sr_row[col]!r}"
        )


# ----------------------------------------------------------------- save / load


def _make_tiny_df(n: int = 60) -> pd.DataFrame:
    """Build a tiny synthetic feature DataFrame suitable for training.

    Uses the exact FEATURE_COLUMNS schema so Layer2Model and ThresholdClassifier
    can call predict_proba without KeyError.  Labels are cycled across all six
    classes so every class has support for threshold tuning.
    """
    rng = np.random.default_rng(0)
    rows = []
    for i in range(n):
        row = {col: float(rng.integers(0, 5)) for col in FEATURE_COLUMNS}
        row["play_concept"] = LABELS[i % len(LABELS)]
        row["season"] = 2023
        row["game_id"] = f"game_{i}"
        row["play_id"] = float(i)
        row["posteam"] = "KC"
        row["offensive_coordinator"] = "Reid"
        rows.append(row)
    return pd.DataFrame(rows)


def test_save_raises_for_stub_model(tmp_path):
    """save() must reject a non-ThresholdClassifier model."""
    predictor = Predictor(model=_StubModel())
    with pytest.raises(TypeError):
        predictor.save(tmp_path / "out")


def test_save_and_load_round_trip(tmp_path):
    """save() + load() must produce a Predictor that gives the same prediction."""
    from src.models.layer2 import Layer2Model, load_config
    from src.models.threshold import ThresholdClassifier

    df = _make_tiny_df(n=120)
    cfg = load_config()
    # Override to a tiny booster so the test finishes quickly.
    cfg["model"]["n_estimators"] = 5
    cfg["model"].pop("early_stopping_rounds", None)

    layer2 = Layer2Model(config=cfg).fit(df, class_weight="balanced")
    tc = ThresholdClassifier(layer2).fit(df)
    predictor = Predictor(model=tc)

    save_dir = tmp_path / "predictor_v1"
    predictor.save(save_dir)

    # Verify the three expected files were written.
    assert (save_dir / "booster.ubj").exists()
    assert (save_dir / "thresholds.npy").exists()
    assert (save_dir / "meta.json").exists()

    loaded = Predictor.load(save_dir)

    # Both predictors must return the same top_concept for the same input.
    situation = _make_situation()
    original_result = predictor.predict(situation)
    loaded_result = loaded.predict(situation)
    assert loaded_result.top_concept == original_result.top_concept
    assert loaded_result.probabilities == pytest.approx(
        original_result.probabilities, abs=1e-5
    )
