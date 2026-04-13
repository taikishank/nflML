"""Tests for reliability diagram computation.

Strategy: feed synthetic inputs where the correct answer is known by
construction. A perfectly-calibrated classifier has observed frequency ==
mean predicted probability in every populated bin; a perfectly-wrong one
(probability 1 on the wrong class) has observed == 0 in the top bin and
ECE == 1 on that class.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.models.calibration import (
    ClassReliability,
    expected_calibration_error,
    reliability_diagram,
)


LABELS = ["run", "pass", "screen"]


def _onehot(idx: int, n: int) -> np.ndarray:
    v = np.zeros(n)
    v[idx] = 1.0
    return v


def test_perfectly_calibrated_binary():
    # Two classes, predicted probability p, true label drawn so that the
    # empirical frequency of class 1 equals p exactly within each bin.
    # Construction: for each p in {0.05, 0.15, ..., 0.95}, create 100
    # samples where exactly round(p*100) are positive.
    rng = np.random.default_rng(0)
    probs = []
    truths = []
    for p in np.arange(0.05, 1.0, 0.1):
        n_pos = int(round(p * 100))
        for _ in range(n_pos):
            probs.append([1 - p, p])
            truths.append(1)
        for _ in range(100 - n_pos):
            probs.append([1 - p, p])
            truths.append(0)
    y_proba = np.array(probs)
    y_true = np.array(truths)

    rel = reliability_diagram(y_true, y_proba, ["neg", "pos"], n_bins=10)

    pos = rel["pos"]
    populated = pos.count > 0
    # Every populated bin should have observed == mean predicted exactly.
    np.testing.assert_allclose(
        pos.observed_frequency[populated],
        pos.mean_predicted[populated],
        atol=1e-12,
    )
    assert expected_calibration_error(pos) == pytest.approx(0.0, abs=1e-12)


def test_perfectly_wrong_is_maximally_miscalibrated():
    # Model says class 0 with probability 1.0, truth is always class 1.
    n = 50
    y_true = np.ones(n, dtype=int)
    y_proba = np.tile([1.0, 0.0], (n, 1))

    rel = reliability_diagram(y_true, y_proba, ["a", "b"], n_bins=10)

    # Class "a": all mass in the top bin, observed frequency 0.
    a = rel["a"]
    assert a.count[-1] == n
    assert a.count[:-1].sum() == 0
    assert a.mean_predicted[-1] == pytest.approx(1.0)
    assert a.observed_frequency[-1] == pytest.approx(0.0)
    assert expected_calibration_error(a) == pytest.approx(1.0)

    # Class "b": all mass in the bottom bin, observed frequency 1.
    b = rel["b"]
    assert b.count[0] == n
    assert b.mean_predicted[0] == pytest.approx(0.0)
    assert b.observed_frequency[0] == pytest.approx(1.0)
    assert expected_calibration_error(b) == pytest.approx(1.0)


def test_empty_bins_are_nan_with_zero_count():
    # Only predict probabilities in the 0.4-0.5 range; all other bins empty.
    n = 20
    y_true = np.zeros(n, dtype=int)
    y_proba = np.column_stack([np.full(n, 0.45), np.full(n, 0.55)])

    rel = reliability_diagram(y_true, y_proba, ["x", "y"], n_bins=10)

    x = rel["x"]
    # Bin index 4 covers [0.4, 0.5).
    assert x.count[4] == n
    for b in range(10):
        if b == 4:
            assert not np.isnan(x.mean_predicted[b])
            assert not np.isnan(x.observed_frequency[b])
        else:
            assert x.count[b] == 0
            assert np.isnan(x.mean_predicted[b])
            assert np.isnan(x.observed_frequency[b])


def test_probability_one_lands_in_final_bin():
    # Edge case: p == 1.0 should not fall off the end of np.digitize.
    y_true = np.array([0, 1])
    y_proba = np.array([[1.0, 0.0], [0.0, 1.0]])
    rel = reliability_diagram(y_true, y_proba, ["a", "b"], n_bins=10)
    assert rel["a"].count[-1] == 1
    assert rel["b"].count[-1] == 1
    # And both are perfectly calibrated in their single populated bin.
    assert expected_calibration_error(rel["a"]) == pytest.approx(0.0)
    assert expected_calibration_error(rel["b"]) == pytest.approx(0.0)


def test_shape_validation():
    with pytest.raises(ValueError, match="2-D"):
        reliability_diagram(np.array([0]), np.array([0.5]), ["a"])
    with pytest.raises(ValueError, match="n_samples"):
        reliability_diagram(
            np.array([0, 1]), np.array([[0.5, 0.5]]), ["a", "b"]
        )
    with pytest.raises(ValueError, match="labels"):
        reliability_diagram(
            np.array([0]), np.array([[0.5, 0.5]]), ["only_one"]
        )
    with pytest.raises(ValueError, match="n_bins"):
        reliability_diagram(
            np.array([0]), np.array([[1.0, 0.0]]), ["a", "b"], n_bins=0
        )


def test_returns_class_reliability_instances():
    y_true = np.array([0, 1, 2])
    y_proba = np.array(
        [
            [0.8, 0.1, 0.1],
            [0.2, 0.7, 0.1],
            [0.1, 0.2, 0.7],
        ]
    )
    rel = reliability_diagram(y_true, y_proba, LABELS, n_bins=5)
    assert set(rel.keys()) == set(LABELS)
    for r in rel.values():
        assert isinstance(r, ClassReliability)
        assert r.bin_lower.shape == (5,)
        assert r.bin_upper.shape == (5,)
        assert r.count.shape == (5,)
