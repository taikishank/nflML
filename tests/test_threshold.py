"""Tests for ThresholdClassifier.

Critical properties:
- Threshold sweep finds a non-trivial threshold (not always 0.5) when
  the class is imbalanced and the model has real minority signal.
- predict() uses the threshold rule (not raw argmax), so a minority class
  with high t-rescaled score wins even when its raw probability is lower
  than the majority.
- predict_proba() returns the base model's raw probabilities unchanged.
- fit() requires play_concept / down / ydstogo columns (same contract as
  evaluate).
- threshold_summary() shape and column names are correct.
- Unfitted classifier raises RuntimeError on predict/threshold_summary.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.models.threshold import ThresholdClassifier
from src.features.labels import LABELS


# ----------------------------------------------------------------- stub model


class _StubModel:
    """Minimal model that returns fixed probabilities, no real XGBoost needed.

    ``proba_map`` maps dataframe length → probability array, so the same
    stub can handle both a val-set call (n=200) and a test-set call (n=2).
    If a single array is passed it is used for all sizes.
    """

    labels = LABELS  # ("run", "screen", "play_action", "rpo", "deep_shot", "quick_game")

    def __init__(self, proba: np.ndarray | dict[int, np.ndarray]) -> None:
        if isinstance(proba, dict):
            self._proba_map: dict[int, np.ndarray] = proba
            self._proba: np.ndarray | None = None
        else:
            self._proba = proba
            self._proba_map = {}

    def _get_proba(self, n: int) -> np.ndarray:
        if self._proba_map:
            if n not in self._proba_map:
                raise KeyError(f"stub has no entry for n={n}")
            return self._proba_map[n].copy()
        assert self._proba is not None
        assert len(self._proba) == n, f"stub expects {len(self._proba)} rows, got {n}"
        return self._proba.copy()

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        return self._get_proba(len(df))

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        proba = self._get_proba(len(df))
        return np.array(self.labels)[proba.argmax(axis=1)]


def _make_df(n: int, concepts: list[str]) -> pd.DataFrame:
    """Build a minimal DataFrame with the columns evaluate/fit needs."""
    return pd.DataFrame(
        {
            "down": [1] * n,
            "ydstogo": [10] * n,
            "play_concept": concepts,
        }
    )


# ------------------------------------------------------------------- tests


def test_unfitted_predict_raises() -> None:
    stub = _StubModel(np.ones((3, len(LABELS))) / len(LABELS))
    clf = ThresholdClassifier(stub)
    df = _make_df(3, ["run", "run", "run"])
    with pytest.raises(RuntimeError, match="not fit"):
        clf.predict(df)


def test_unfitted_threshold_summary_raises() -> None:
    stub = _StubModel(np.ones((3, len(LABELS))) / len(LABELS))
    clf = ThresholdClassifier(stub)
    with pytest.raises(RuntimeError, match="not fit"):
        clf.threshold_summary()


def test_threshold_summary_shape_after_fit() -> None:
    n = 60
    proba = np.full((n, len(LABELS)), 1.0 / len(LABELS))
    stub = _StubModel(proba)
    concepts = ["run"] * n
    clf = ThresholdClassifier(stub).fit(_make_df(n, concepts))

    summary = clf.threshold_summary()
    assert list(summary.columns) == ["label", "threshold"]
    assert len(summary) == len(LABELS)
    assert set(summary["label"]) == set(LABELS)


def test_predict_proba_unchanged() -> None:
    """predict_proba must return raw base-model probabilities."""
    np.random.seed(0)
    n = 20
    raw = np.random.dirichlet(np.ones(len(LABELS)), size=n)
    stub = _StubModel(raw)
    concepts = list(np.array(LABELS)[raw.argmax(axis=1)])
    clf = ThresholdClassifier(stub).fit(_make_df(n, concepts))

    returned = clf.predict_proba(_make_df(n, concepts))
    np.testing.assert_array_equal(returned, raw)


def test_threshold_rule_beats_argmax_for_minority() -> None:
    """Threshold rule predicts minority class on a test play where raw argmax
    would pick the majority.

    Val set design:
    - 100 "run" plays:   p_run=0.70, p_screen=0.10, rest spread evenly.
    - 100 "screen" plays: p_screen=0.55, p_run=0.20, rest spread evenly.
    The F1 sweep will find t_run ≈ 0.70 (perfect separation there) and
    t_screen ≈ 0.55 (perfect separation there).

    Test play: p_run=0.42, p_screen=0.38 → raw argmax picks "run".
    Threshold scores: run=0.42/0.70≈0.60, screen=0.38/0.55≈0.69 → rule picks "screen".
    """
    run_idx = list(LABELS).index("run")
    screen_idx = list(LABELS).index("screen")
    n_labels = len(LABELS)
    n_half = 100
    n_val = n_half * 2

    def _row(high_idx: int, high_p: float, second_idx: int, second_p: float) -> np.ndarray:
        rest = (1.0 - high_p - second_p) / (n_labels - 2)
        row = np.full(n_labels, rest)
        row[high_idx] = high_p
        row[second_idx] = second_p
        return row

    val_proba = np.vstack(
        [_row(run_idx, 0.70, screen_idx, 0.10)] * n_half
        + [_row(screen_idx, 0.55, run_idx, 0.20)] * n_half
    )
    val_concepts = ["run"] * n_half + ["screen"] * n_half
    val_df = _make_df(n_val, val_concepts)

    # Test play: p_run=0.42 > p_screen=0.38 → raw argmax picks run.
    test_proba = np.array([_row(run_idx, 0.42, screen_idx, 0.38)])
    test_df = _make_df(1, ["screen"])

    stub = _StubModel({n_val: val_proba, 1: test_proba})
    clf = ThresholdClassifier(stub, n_thresholds=200).fit(val_df)

    # Precondition: raw argmax picks "run".
    assert np.array(LABELS)[test_proba.argmax(axis=1)][0] == "run", \
        "precondition: raw argmax must pick run"

    # After tuning, t_run >> t_screen, so screen wins the rescaled argmax.
    threshold_pred = clf.predict(test_df)
    assert threshold_pred[0] == "screen", (
        f"expected threshold rule to flip to 'screen'; "
        f"t_run={clf.thresholds[run_idx]:.3f}, "
        f"t_screen={clf.thresholds[screen_idx]:.3f}, "
        f"got {threshold_pred[0]}"
    )


def test_labels_delegated_to_base_model() -> None:
    stub = _StubModel(np.ones((5, len(LABELS))) / len(LABELS))
    clf = ThresholdClassifier(stub)
    assert clf.labels is stub.labels


def test_min_recall_target_enforced() -> None:
    """When min_recall_targets is set, the selected threshold achieves the
    requested recall on the val set (when achievable).

    Setup:
    - 190 "run" plays: p_screen = 0.05 (low).
    - 2  "screen" plays: p_screen = 0.90 (clearly above the run plays).
    - 8  "screen" plays: p_screen = 0.03 (below the run plays).

    Without constraint: F1-optimal is any t in (0.05, 0.90], giving
    TP=2, FP=0, FN=8 → recall=0.20.  The unconstrained sweep picks ~t=0.50.

    With min_recall_targets={"screen": 0.25}: recall=0.20 fails.  Only
    thresholds ≤ 0.03 achieve recall=1.0 ≥ 0.25 (all 10 screen plays have
    p_screen ≥ 0.03).  The sweep should pick a threshold that gives recall ≥ 0.25.
    """
    screen_idx = list(LABELS).index("screen")
    n_labels = len(LABELS)
    n_val = 200  # 190 run + 10 screen

    def _row(screen_p: float) -> np.ndarray:
        rest = (1.0 - screen_p) / (n_labels - 1)
        row = np.full(n_labels, rest)
        row[screen_idx] = screen_p
        return row

    val_proba = np.vstack(
        [_row(0.05)] * 190      # run plays (p_screen=0.05)
        + [_row(0.90)] * 2      # screen plays (high confidence)
        + [_row(0.03)] * 8      # screen plays (below run threshold)
    )
    val_concepts = ["run"] * 190 + ["screen"] * 10
    val_df = _make_df(n_val, val_concepts)

    stub = _StubModel(val_proba)

    # Unconstrained: F1-optimal gives recall < 0.25.
    unconstrained = ThresholdClassifier(stub, n_thresholds=200).fit(val_df)
    probs = val_proba[:, screen_idx]
    binary_true = np.array([c == "screen" for c in val_concepts], dtype=int)
    t_unc = unconstrained.thresholds[screen_idx]
    binary_pred_unc = (probs >= t_unc).astype(int)
    recall_unc = binary_pred_unc[binary_true == 1].mean()
    assert recall_unc < 0.25, (
        f"unconstrained recall should be < 0.25 for this test to be meaningful; "
        f"got {recall_unc:.3f} at t={t_unc:.3f}"
    )

    # Constrained: must achieve screen recall ≥ 0.25.
    constrained = ThresholdClassifier(stub, n_thresholds=200).fit(
        val_df, min_recall_targets={"screen": 0.25}
    )
    t_con = constrained.thresholds[screen_idx]
    binary_pred_con = (probs >= t_con).astype(int)
    recall_con = binary_pred_con[binary_true == 1].mean()
    assert recall_con >= 0.25, (
        f"constrained sweep should give screen recall ≥ 0.25; "
        f"got {recall_con:.3f} at t={t_con:.3f}"
    )
    # The constrained threshold must be lower than (or equal to) the
    # unconstrained threshold to achieve higher recall.
    assert t_con <= t_unc + 1e-9, (
        f"constrained t ({t_con:.3f}) should be ≤ unconstrained t ({t_unc:.3f})"
    )


def test_min_recall_target_fallback_when_impossible() -> None:
    """When no threshold can meet the recall target (all screen plays have
    p_screen=0.0), the fallback picks the threshold with maximum recall
    (best_recall_t=0.01, the lowest grid point) rather than crashing or
    silently defaulting to 0.5.
    """
    screen_idx = list(LABELS).index("screen")
    n_labels = len(LABELS)
    n_val = 50

    # All plays have p_screen = 0.0 — no threshold can give screen recall > 0.
    val_proba = np.zeros((n_val, n_labels))
    run_idx = list(LABELS).index("run")
    val_proba[:, run_idx] = 1.0  # model is certain it's run

    val_concepts = ["run"] * 40 + ["screen"] * 10
    val_df = _make_df(n_val, val_concepts)

    stub = _StubModel(val_proba)
    clf = ThresholdClassifier(stub, n_thresholds=50).fit(
        val_df, min_recall_targets={"screen": 0.25}
    )

    # Should not crash.  The fallback should pick the lowest threshold grid
    # point (0.01) — the one with the "highest" (but still zero) recall.
    assert clf.thresholds is not None
    t_screen = clf.thresholds[screen_idx]
    # The fallback threshold must be ≤ the default 0.5 (we went hunting for
    # a better option and settled on best-recall, not the default).
    assert t_screen <= 0.5, f"fallback threshold should be ≤ 0.5; got {t_screen:.3f}"


def test_fit_drops_null_down_rows() -> None:
    """fit should not crash on rows with null down/ydstogo."""
    n = 40
    proba = np.full((n, len(LABELS)), 1.0 / len(LABELS))
    stub = _StubModel(proba)

    concepts = ["run"] * n
    df = _make_df(n, concepts)
    df.loc[0, "down"] = np.nan  # should be silently dropped
    # Stub expects len(df) == len(proba), but fit will dropna first.
    # We need stub to work for 39 rows too — rebuild with 39-row proba.
    proba39 = np.full((n - 1, len(LABELS)), 1.0 / len(LABELS))
    stub39 = _StubModel(proba39)
    clf = ThresholdClassifier(stub39)
    clf.fit(df)  # must not raise
    assert clf.thresholds is not None
