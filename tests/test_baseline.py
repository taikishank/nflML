"""Tests for the down-and-distance majority-class baseline."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.features.labels import LABELS
from src.models.baseline import (
    BaselineModel,
    distance_bucket,
    evaluate,
    evaluate_per_group,
    time_split,
)


def _make_df(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows)


def test_distance_bucket_boundaries():
    s = pd.Series([1, 3, 4, 6, 7, 10, 11, 25])
    got = distance_bucket(s).tolist()
    assert got == ["short", "short", "medium", "medium", "long", "long", "very_long", "very_long"]


def test_fit_learns_majority_per_bucket():
    # 3rd-and-long: mostly quick_game; 1st-and-10: mostly run.
    rows = (
        [{"down": 3, "ydstogo": 8, "play_concept": "quick_game"}] * 8
        + [{"down": 3, "ydstogo": 8, "play_concept": "run"}] * 2
        + [{"down": 1, "ydstogo": 10, "play_concept": "run"}] * 7
        + [{"down": 1, "ydstogo": 10, "play_concept": "quick_game"}] * 3
    )
    model = BaselineModel().fit(_make_df(rows))

    pred = model.predict(_make_df([
        {"down": 3, "ydstogo": 8},
        {"down": 1, "ydstogo": 10},
    ]))
    assert list(pred) == ["quick_game", "run"]


def test_predict_proba_sums_to_one_and_is_calibrated():
    rows = (
        [{"down": 2, "ydstogo": 5, "play_concept": "run"}] * 6
        + [{"down": 2, "ydstogo": 5, "play_concept": "play_action"}] * 4
    )
    model = BaselineModel().fit(_make_df(rows))
    proba = model.predict_proba(_make_df([{"down": 2, "ydstogo": 5}]))

    assert proba.shape == (1, len(LABELS))
    assert pytest.approx(proba.sum(), abs=1e-9) == 1.0
    run_idx = LABELS.index("run")
    pa_idx = LABELS.index("play_action")
    assert pytest.approx(proba[0, run_idx], abs=1e-9) == 0.6
    assert pytest.approx(proba[0, pa_idx], abs=1e-9) == 0.4


def test_unseen_bucket_falls_back_to_prior():
    # Train only has 1st-and-10 (all run). A 4th-and-25 at predict time
    # should fall back to the global prior (which here is also 100% run).
    rows = [{"down": 1, "ydstogo": 10, "play_concept": "run"}] * 5
    model = BaselineModel().fit(_make_df(rows))
    proba = model.predict_proba(_make_df([{"down": 4, "ydstogo": 25}]))
    assert proba[0, LABELS.index("run")] == 1.0


def test_time_split_has_no_season_overlap():
    df = pd.DataFrame({"season": [2022, 2023, 2024, 2025], "x": [1, 2, 3, 4]})
    train, test = time_split(df, train_seasons=(2022, 2023, 2024), test_seasons=(2025,))
    assert set(train.season) == {2022, 2023, 2024}
    assert set(test.season) == {2025}
    assert set(train.season).isdisjoint(set(test.season))


def test_evaluate_log_loss_is_lexicographically_correct():
    """Regression test for a sklearn log_loss column-ordering bug.

    sklearn.metrics.log_loss silently ignores the ``labels=`` argument for
    column mapping and assumes y_proba columns are in lexicographic order.
    ``evaluate`` must reorder internally. If someone "simplifies" that
    reorder away, this test fails with a wildly wrong log-loss value.
    """
    # Perfect predictions on a single class — log loss should be ~0, not ~3.9.
    rows = [{"down": 1, "ydstogo": 10, "play_concept": "run"}] * 5
    model = BaselineModel().fit(_make_df(rows))
    metrics = evaluate(model, _make_df(rows))
    assert metrics["log_loss"] < 0.01, f"log_loss={metrics['log_loss']} (likely column-order bug)"


def test_evaluate_reports_support_and_recall():
    train_rows = (
        [{"down": 1, "ydstogo": 10, "play_concept": "run"}] * 10
        + [{"down": 3, "ydstogo": 8, "play_concept": "quick_game"}] * 10
    )
    test_rows = (
        [{"down": 1, "ydstogo": 10, "play_concept": "run"}] * 3
        + [{"down": 1, "ydstogo": 10, "play_concept": "quick_game"}] * 1
        + [{"down": 3, "ydstogo": 8, "play_concept": "quick_game"}] * 2
    )
    model = BaselineModel().fit(_make_df(train_rows))
    metrics = evaluate(model, _make_df(test_rows))

    assert metrics["n"] == 6
    # 3 + 2 correct out of 6.
    assert metrics["top1_accuracy"] == pytest.approx(5 / 6)
    assert metrics["per_class"]["run"]["support"] == 3
    assert metrics["per_class"]["run"]["recall"] == 1.0
    assert metrics["per_class"]["quick_game"]["support"] == 3
    assert metrics["per_class"]["quick_game"]["recall"] == pytest.approx(2 / 3)


def test_evaluate_per_group_splits_by_coordinator():
    # Two coordinators. "Pred" is idiosyncratic: on 1st-and-10 they throw
    # quick_game (baseline argmax will be wrong). "Boring" matches the
    # baseline exactly.
    train_rows = (
        [{"down": 1, "ydstogo": 10, "play_concept": "run"}] * 20
        + [{"down": 1, "ydstogo": 10, "play_concept": "quick_game"}] * 5
    )
    model = BaselineModel().fit(_make_df(train_rows))

    test_rows = (
        [
            {
                "down": 1,
                "ydstogo": 10,
                "play_concept": "quick_game",
                "offensive_coordinator": "Pred",
            }
        ]
        * 60
        + [
            {
                "down": 1,
                "ydstogo": 10,
                "play_concept": "run",
                "offensive_coordinator": "Boring",
            }
        ]
        * 60
    )
    table = evaluate_per_group(
        model, _make_df(test_rows), "offensive_coordinator", min_support=10
    )

    assert list(table.columns) == [
        "offensive_coordinator",
        "n",
        "top1_accuracy",
        "log_loss",
    ]
    assert set(table["offensive_coordinator"]) == {"Pred", "Boring"}
    by_oc = table.set_index("offensive_coordinator")
    # Boring matches baseline argmax (run) perfectly; Pred never does.
    assert by_oc.loc["Boring", "top1_accuracy"] == pytest.approx(1.0)
    assert by_oc.loc["Pred", "top1_accuracy"] == pytest.approx(0.0)
    # Sorted ascending by log loss -> Boring is row 0.
    assert table.iloc[0]["offensive_coordinator"] == "Boring"


def test_evaluate_per_group_drops_small_groups():
    train_rows = [{"down": 1, "ydstogo": 10, "play_concept": "run"}] * 10
    model = BaselineModel().fit(_make_df(train_rows))
    test_rows = [
        {
            "down": 1,
            "ydstogo": 10,
            "play_concept": "run",
            "offensive_coordinator": "Tiny",
        }
    ] * 5
    table = evaluate_per_group(
        model, _make_df(test_rows), "offensive_coordinator", min_support=50
    )
    assert len(table) == 0
    assert list(table.columns) == [
        "offensive_coordinator",
        "n",
        "top1_accuracy",
        "log_loss",
    ]
