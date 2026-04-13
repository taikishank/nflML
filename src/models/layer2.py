"""Layer 2 — situational XGBoost classifier over play concepts.

Consumes the features built by ``src.features.situational.build_features`` and
predicts one of the six play concepts defined in ``src.features.labels``. All
hyperparameters live in ``configs/layer2.yaml``; changing the model means
changing the config, not the code.

Exposes the same ``.labels`` / ``.predict_proba`` / ``.predict`` interface as
``BaselineModel`` so the shared ``evaluate`` helper treats both models
identically. That makes the baseline/Layer-2 comparison a one-line diff.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
import yaml

from ..features.labels import LABELS, build_labeled_dataset
from ..features.situational import FEATURE_COLUMNS, build_features
from .baseline import BaselineModel, evaluate

DEFAULT_CONFIG_PATH = Path("configs/layer2.yaml")


def load_config(path: str | Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Load the YAML config and sanity-check its structure."""
    with open(path) as f:
        cfg = yaml.safe_load(f)

    assert "model" in cfg and "split" in cfg, f"{path} missing required sections"
    assert cfg["model"]["num_class"] == len(LABELS), (
        f"num_class={cfg['model']['num_class']} does not match len(LABELS)={len(LABELS)}"
    )
    for key in ("train_seasons", "val_seasons", "test_seasons"):
        assert key in cfg["split"], f"split.{key} missing"
    return cfg


@dataclass
class Layer2Model:
    """XGBoost multiclass wrapper with a baseline-compatible interface.

    ``feature_columns`` defaults to the core situational feature set, but the
    Layer 1 + Layer 2 integration passes an extended tuple that also includes
    the coordinator fingerprint embedding columns and ``has_fingerprint``.
    """

    config: dict[str, Any] = field(default_factory=load_config)
    labels: tuple[str, ...] = LABELS
    feature_columns: tuple[str, ...] = FEATURE_COLUMNS
    booster: xgb.Booster | None = None
    best_iteration: int | None = None

    # Private: map from string label to int class id, locked to ``self.labels``.
    def _label_to_int(self, y: pd.Series) -> np.ndarray:
        mapping = {lbl: i for i, lbl in enumerate(self.labels)}
        arr = y.map(mapping)
        if arr.isna().any():
            bad = y[arr.isna()].unique().tolist()
            raise ValueError(f"unknown labels in y: {bad}")
        return arr.to_numpy(dtype=np.int32)

    def _to_dmatrix(self, df: pd.DataFrame, with_label: bool = True) -> xgb.DMatrix:
        X = df[list(self.feature_columns)].to_numpy(dtype=np.float32)
        label = self._label_to_int(df["play_concept"]) if with_label else None
        return xgb.DMatrix(X, label=label, feature_names=list(self.feature_columns))

    def fit(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame | None = None,
        class_weight: str | dict | None = None,
        oversample: float | None = None,
    ) -> "Layer2Model":
        """Train on ``train_df``; use ``val_df`` for early stopping if given.

        ``class_weight`` enables per-sample weighting on the training set only.
        ``"balanced"`` computes inverse-frequency weights (normalized so mean
        weight = 1); a dict of ``{label: weight}`` applies an explicit mapping.
        The validation set is deliberately left unweighted — early stopping
        must track real log loss on the true class distribution, otherwise
        model selection optimizes for a distribution that doesn't exist at
        inference time.

        ``oversample`` is a float in (0, 1]. When set, each class whose count
        falls below ``oversample * majority_count`` is upsampled (with
        replacement) until it reaches that threshold. Combines naturally with
        ``class_weight="balanced"``; the two levers are independent — oversampling
        changes the raw data distribution seen by the tree-building algorithm,
        while class weighting changes the gradient contribution per sample.
        The val set is never oversampled.
        """
        if oversample is not None:
            train_df = self._oversample(train_df, float(oversample))

        m = dict(self.config["model"])
        m.pop("class_weight", None)  # consumed by the fit kwarg, not XGBoost
        m.pop("oversample", None)    # consumed by the fit kwarg, not XGBoost
        n_rounds = int(m.pop("n_estimators"))
        early_stopping = int(m.pop("early_stopping_rounds", 0)) or None

        dtrain = self._to_dmatrix(train_df)
        if class_weight is not None:
            weights = self._compute_sample_weights(train_df, class_weight)
            dtrain.set_weight(weights)

        evals = [(dtrain, "train")]
        if val_df is not None:
            # NOTE: val DMatrix is intentionally unweighted — see docstring.
            evals.append((self._to_dmatrix(val_df), "val"))

        self.booster = xgb.train(
            params=m,
            dtrain=dtrain,
            num_boost_round=n_rounds,
            evals=evals,
            early_stopping_rounds=early_stopping if val_df is not None else None,
            verbose_eval=50,
        )
        self.best_iteration = getattr(self.booster, "best_iteration", None)
        return self

    def _compute_sample_weights(
        self, df: pd.DataFrame, scheme: str | dict
    ) -> np.ndarray:
        y = df["play_concept"].to_numpy()
        if scheme == "balanced":
            counts = pd.Series(y).value_counts()
            # Inverse-frequency, normalized so mean weight over training rows
            # is ~1. Keeps the effective learning rate in the same ballpark
            # as the unweighted recipe.
            per_class = (len(y) / (len(counts) * counts)).to_dict()
        elif isinstance(scheme, dict):
            per_class = scheme
        else:
            raise ValueError(f"unknown class_weight scheme: {scheme!r}")
        return np.array([per_class.get(lbl, 1.0) for lbl in y], dtype=np.float32)

    def _oversample(self, df: pd.DataFrame, factor: float) -> pd.DataFrame:
        """Upsample minority classes so each reaches at least ``factor`` × majority count.

        For each class whose count < ``factor * max_count``, sample with
        replacement until it meets the threshold.  ``factor=1.0`` brings every
        class up to the majority count; ``factor=0.5`` brings each to at least
        half the majority count.  The original rows are preserved; duplicates
        are appended and the result is shuffled to avoid ordering artifacts.
        """
        counts = df["play_concept"].value_counts()
        target = int(counts.max() * factor)
        extra_frames: list[pd.DataFrame] = []
        for label, count in counts.items():
            if count < target:
                n_extra = target - count
                minority_rows = df[df["play_concept"] == label]
                extra_frames.append(
                    minority_rows.sample(n=n_extra, replace=True, random_state=42)
                )
        if not extra_frames:
            return df
        augmented = pd.concat([df, *extra_frames], ignore_index=True)
        return augmented.sample(frac=1.0, random_state=42).reset_index(drop=True)

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        if self.booster is None:
            raise RuntimeError("model is not fit")
        dmat = self._to_dmatrix(df, with_label=False)
        # multi:softprob already returns (n, num_class), ordered as self.labels.
        return self.booster.predict(dmat)

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        proba = self.predict_proba(df)
        return np.array(self.labels)[proba.argmax(axis=1)]


# ------------------------------------------------------------------- pipeline


def _split(
    df: pd.DataFrame, cfg: dict[str, Any]
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    s = cfg["split"]
    train = df[df["season"].isin(s["train_seasons"])].copy()
    val = df[df["season"].isin(s["val_seasons"])].copy()
    test = df[df["season"].isin(s["test_seasons"])].copy()
    return train, val, test


def _print_metrics(name: str, metrics: dict) -> None:
    print(f"\n=== {name} ===")
    print(f"n           = {metrics['n']:>7,}")
    print(f"top-1 acc   = {metrics['top1_accuracy']:.4f}")
    print(f"log loss    = {metrics['log_loss']:.4f}")
    print("per-class recall:")
    for lbl, m in metrics["per_class"].items():
        print(f"  {lbl:12s}  support={m['support']:>6d}  recall={m['recall']:.3f}")


if __name__ == "__main__":
    cfg = load_config()

    labeled = build_labeled_dataset()
    features = build_features(labeled)
    train, val, test = _split(features, cfg)

    print(f"train: {len(train):,} plays {sorted(train.season.unique())}")
    print(f"val:   {len(val):,} plays {sorted(val.season.unique())}")
    print(f"test:  {len(test):,} plays {sorted(test.season.unique())}")

    # Baseline gets the combined train+val so the comparison is on equal
    # training data — Layer 2 only gets less because it needs val for early
    # stopping, and we don't want to penalize the baseline for that.
    baseline_train = pd.concat([train, val], ignore_index=True)
    baseline = BaselineModel().fit(baseline_train)
    baseline_metrics = evaluate(baseline, test)

    model = Layer2Model(config=cfg).fit(
        train, val,
        class_weight=cfg["model"].get("class_weight"),
        oversample=cfg["model"].get("oversample"),
    )
    layer2_metrics = evaluate(model, test)

    _print_metrics("Baseline (down × distance bucket)", baseline_metrics)
    _print_metrics("Layer 2 (situational XGBoost)", layer2_metrics)

    print("\n=== delta (Layer 2 − Baseline) ===")
    print(f"top-1 acc   : {layer2_metrics['top1_accuracy'] - baseline_metrics['top1_accuracy']:+.4f}")
    print(f"log loss    : {layer2_metrics['log_loss'] - baseline_metrics['log_loss']:+.4f}  (negative is better)")
    print("per-class recall delta:")
    for lbl in LABELS:
        b = baseline_metrics["per_class"][lbl]["recall"]
        l = layer2_metrics["per_class"][lbl]["recall"]
        print(f"  {lbl:12s}  {l - b:+.3f}")
    if model.best_iteration is not None:
        print(f"\nearly stopped at iteration {model.best_iteration}")
