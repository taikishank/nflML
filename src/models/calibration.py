"""Reliability diagrams for multiclass play-concept classifiers.

The brief wants calibration curves, not just aggregate top-1 and log loss.
With six model variants whose balanced-loss log-loss numbers are close,
"which one is actually better calibrated" is no longer obvious from
top-line metrics — we need per-class reliability data.

This module is deliberately plotting-free: it returns the binned calibration
arrays as plain numpy, and any plotting layer (matplotlib notebook, report
generator) is a thin consumer of that data. Keeping it numeric also makes it
trivially unit-testable against synthetic perfectly-calibrated and
perfectly-wrong inputs.

Multiclass reliability is computed one-vs-rest: for each class ``c``, bin
plays by predicted ``P(y=c)`` and compare the bin's mean predicted
probability to the empirical frequency of ``y == c`` in that bin.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ClassReliability:
    """Binned reliability data for a single class (one-vs-rest).

    All arrays have length ``n_bins``. Empty bins are reported with
    ``count == 0`` and ``nan`` for ``mean_predicted`` / ``observed_frequency``
    so downstream code can skip them without having to re-derive the mask.
    """

    label: str
    bin_lower: np.ndarray
    bin_upper: np.ndarray
    count: np.ndarray
    mean_predicted: np.ndarray
    observed_frequency: np.ndarray


def reliability_diagram(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    labels: list[str],
    n_bins: int = 10,
) -> dict[str, ClassReliability]:
    """Compute per-class binned calibration data (one-vs-rest).

    Parameters
    ----------
    y_true:
        Integer class indices, shape ``(n_samples,)``. Values must be in
        ``range(len(labels))``.
    y_proba:
        Predicted probabilities, shape ``(n_samples, n_classes)``. Rows
        should sum to ~1 but this is not enforced — callers may pass raw
        per-class scores if they know what they're doing.
    labels:
        Class names, ordered to match the columns of ``y_proba``.
    n_bins:
        Number of equal-width bins over ``[0, 1]``. Default 10 matches the
        convention in scikit-learn's ``calibration_curve``.

    Returns
    -------
    dict mapping each label to its :class:`ClassReliability`.
    """
    y_true = np.asarray(y_true)
    y_proba = np.asarray(y_proba, dtype=float)

    if y_proba.ndim != 2:
        raise ValueError(f"y_proba must be 2-D, got shape {y_proba.shape}")
    if y_proba.shape[0] != y_true.shape[0]:
        raise ValueError(
            f"y_true and y_proba disagree on n_samples: "
            f"{y_true.shape[0]} vs {y_proba.shape[0]}"
        )
    if y_proba.shape[1] != len(labels):
        raise ValueError(
            f"y_proba has {y_proba.shape[1]} columns but labels has "
            f"{len(labels)} entries"
        )
    if n_bins < 1:
        raise ValueError(f"n_bins must be >= 1, got {n_bins}")

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_lower = edges[:-1]
    bin_upper = edges[1:]

    out: dict[str, ClassReliability] = {}
    for c, label in enumerate(labels):
        p = y_proba[:, c]
        positive = (y_true == c).astype(float)

        # np.digitize with right=False puts p==1.0 into bin n_bins (out of
        # range), so clip into the final bin.
        idx = np.digitize(p, edges, right=False) - 1
        idx = np.clip(idx, 0, n_bins - 1)

        count = np.zeros(n_bins, dtype=np.int64)
        mean_pred = np.full(n_bins, np.nan)
        obs_freq = np.full(n_bins, np.nan)

        for b in range(n_bins):
            mask = idx == b
            n = int(mask.sum())
            count[b] = n
            if n > 0:
                mean_pred[b] = p[mask].mean()
                obs_freq[b] = positive[mask].mean()

        out[label] = ClassReliability(
            label=label,
            bin_lower=bin_lower.copy(),
            bin_upper=bin_upper.copy(),
            count=count,
            mean_predicted=mean_pred,
            observed_frequency=obs_freq,
        )

    return out


def expected_calibration_error(rel: ClassReliability) -> float:
    """Sample-weighted gap between mean predicted and observed frequency.

    Standard ECE: ``sum_b (n_b / N) * |mean_pred_b - obs_freq_b|`` over
    non-empty bins. Returns 0.0 if every bin is empty (degenerate input).
    """
    mask = rel.count > 0
    if not mask.any():
        return 0.0
    total = rel.count[mask].sum()
    weights = rel.count[mask] / total
    gaps = np.abs(rel.mean_predicted[mask] - rel.observed_frequency[mask])
    return float((weights * gaps).sum())
