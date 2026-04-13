"""Per-class threshold tuning for multiclass classifiers.

Motivation
----------
Under standard loss, the XGBoost model almost never predicts screen, RPO, or
play_action — they are small classes (5–13% of plays) and the argmax always
picks the majority class when probabilities are similar.  The balanced-loss
model pushes minority-class probabilities up, but the argmax still allocates
most predictions to run/quick_game.

Threshold tuning breaks the "one threshold fits all" argmax by finding a
per-class cutoff that balances precision vs recall for each class.  At
inference the decision rule is:

    predict class c  =  argmax_c  P(c) / t_c

where t_c is the learned threshold for class c.  Dividing by the threshold
rescales the probability space so that a minority class with t_c = 0.08 is
on equal footing with a majority class whose t_c = 0.45 — the model no
longer has to "beat" the majority baseline to win the argmax.

Threshold selection
-------------------
We sweep each class's threshold independently on the **validation set** (not
the test set) to maximise per-class F1.  A joint sweep over all thresholds
simultaneously would require O(k^G) grid evaluations (k classes, G grid
points each) and risks overfitting to the val set correlation structure.
The independent per-class sweep is cheap, interpretable, and standard.

Usage
-----
    tuner = ThresholdClassifier(base_model).fit(val_df)
    metrics = evaluate(tuner, test_df)   # evaluate() calls tuner.predict()

Notes
-----
- ``predict_proba`` returns the *raw* underlying probabilities so that
  log-loss comparisons remain calibrated.
- ``predict`` applies the threshold rule.
- The ``evaluate`` helper in baseline.py has been updated to call
  ``model.predict(df)`` instead of doing its own argmax, so
  ThresholdClassifier integrates with no changes to the evaluation pipeline.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


class ThresholdClassifier:
    """Wrap any trained model and apply per-class threshold tuning.

    Parameters
    ----------
    base_model
        Any model exposing ``.labels``, ``.predict_proba(df)``.
    n_thresholds : int
        Number of grid points per class (default 100).  Fine enough for
        five-decimal-point F1 differences to be stable.
    """

    def __init__(self, base_model, n_thresholds: int = 100) -> None:
        self.base_model = base_model
        self.n_thresholds = n_thresholds
        self.thresholds: np.ndarray | None = None  # shape (n_classes,)

    @property
    def labels(self) -> tuple[str, ...]:
        return self.base_model.labels

    def fit(
        self,
        val_df: pd.DataFrame,
        min_recall_targets: dict[str, float] | None = None,
    ) -> "ThresholdClassifier":
        """Find per-class thresholds that maximise per-class F1 on val_df.

        Each class is swept independently: for threshold t ∈ (0, 1) we
        compute F1(class=c) treating "P(c) > t" as a binary positive
        prediction.  We then pick t_c = argmax_t F1(c, t).

        For classes listed in ``min_recall_targets``, the sweep is constrained:
        only thresholds that achieve recall ≥ target are considered.  If no
        threshold meets the constraint, the threshold with the highest recall
        is chosen as a fallback (so the constraint is honoured as closely as
        possible without crashing).

        Parameters
        ----------
        val_df
            Validation set used for threshold selection (must not be the test
            set — that would leak threshold choices into evaluation).
        min_recall_targets
            Optional dict mapping class label to minimum required recall on
            ``val_df``.  E.g. ``{"screen": 0.25}`` forces the screen threshold
            low enough that ≥ 25 % of true screen plays are predicted as screen.

        The resulting thresholds are stored in ``self.thresholds`` as a
        1-D array ordered to match ``self.labels``.
        """
        val_df = val_df.dropna(subset=["down", "ydstogo", "play_concept"]).copy()
        y_true = val_df["play_concept"].to_numpy()
        y_proba = self.base_model.predict_proba(val_df)  # (n, n_classes)

        min_recall_targets = min_recall_targets or {}
        n_classes = len(self.labels)
        best_thresholds = np.empty(n_classes, dtype=np.float64)

        for i, label in enumerate(self.labels):
            probs = y_proba[:, i]
            binary_true = (y_true == label).astype(int)
            recall_target = min_recall_targets.get(label)

            best_f1 = 0.0   # default: keep t=0.5 if no threshold beats zero F1
            best_t = 0.5
            # Fallback for recall-constrained sweeps: track the threshold
            # with the highest recall observed in case no t meets the target.
            best_recall_t = 0.01
            best_recall_seen = 0.0

            for t in np.linspace(0.01, 0.99, self.n_thresholds):
                binary_pred = (probs >= t).astype(int)
                tp = int((binary_pred & binary_true).sum())
                fp = int((binary_pred & (1 - binary_true)).sum())
                fn = int(((1 - binary_pred) & binary_true).sum())

                precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
                recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
                f1 = (
                    2 * precision * recall / (precision + recall)
                    if (precision + recall) > 0
                    else 0.0
                )

                if recall_target is not None:
                    # Track the best-recall threshold for fallback.
                    if recall > best_recall_seen:
                        best_recall_seen = recall
                        best_recall_t = t
                    # Constrained: only accept t if recall meets the target.
                    if recall >= recall_target and f1 > best_f1 and f1 > 0.0:
                        best_f1 = f1
                        best_t = t
                else:
                    if f1 > best_f1 and f1 > 0.0:
                        best_f1 = f1
                        best_t = t

            # If recall-constrained and no threshold met the target, fall back
            # to the threshold with the maximum observed recall.
            if recall_target is not None and best_f1 == 0.0:
                best_t = best_recall_t

            best_thresholds[i] = best_t

        self.thresholds = best_thresholds
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        """Return raw probabilities from the base model (unchanged)."""
        return self.base_model.predict_proba(df)

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Predict using the threshold-rescaled argmax rule.

        For each play, computes ``score_c = P(c) / t_c`` for every class c
        and returns the class with the highest score.  Dividing by the
        threshold rescales minority classes upward so they can win the
        argmax when their probability exceeds a lower bar than the majority.

        Requires ``fit`` to have been called first.
        """
        if self.thresholds is None:
            raise RuntimeError("ThresholdClassifier is not fit — call .fit(val_df) first")
        proba = self.base_model.predict_proba(df)  # (n, n_classes)
        # Broadcast divide: (n, k) / (k,)
        scores = proba / self.thresholds[np.newaxis, :]
        return np.array(self.labels)[scores.argmax(axis=1)]

    def threshold_summary(self) -> pd.DataFrame:
        """Return a DataFrame showing the learned threshold per class."""
        if self.thresholds is None:
            raise RuntimeError("ThresholdClassifier is not fit")
        return pd.DataFrame(
            {"label": list(self.labels), "threshold": self.thresholds}
        )
