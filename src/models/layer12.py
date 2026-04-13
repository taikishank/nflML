"""Layer 1 + Layer 2 integration — does the coordinator fingerprint pay off?

Trains four variants on the FTN-era labeled dataset and prints them side by
side on the 2025 test set:

    baseline           — down × distance-bucket lookup
    layer2_full        — situational XGBoost, trained on 2022+2023 (upper bound)
    layer2_fair        — situational XGBoost, trained on 2023 only (fair window)
    layer12            — layer2_fair plus the 8-dim coordinator fingerprint

The interesting comparisons:
    layer2_fair   vs layer12      — isolates the fingerprint contribution
    layer2_full   vs layer12      — is the fingerprint worth losing a year of data?
    baseline      vs everything   — grounds the whole thing

The fingerprint is built from 2022–2024 data and attached with lag=1, so a
2023 play sees a 2022 fingerprint, a 2024 play sees a 2023 fingerprint, and a
2025 play sees a 2024 fingerprint — no circular leakage.
"""

from __future__ import annotations

import pandas as pd

from ..features.coordinators import (
    CoordinatorFingerprinter,
    attach_fingerprints,
    attach_raw_tendencies,
    build_tendency_vectors,
    load_config as load_layer1_config,
    tendency_feature_columns,
)
from ..features.labels import LABELS, build_labeled_dataset
from ..features.situational import FEATURE_COLUMNS, build_features
from .baseline import BaselineModel, evaluate
from .layer2 import Layer2Model, load_config as load_layer2_config
from .threshold import ThresholdClassifier


def _print_metrics(name: str, metrics: dict) -> None:
    print(f"\n=== {name} ===")
    print(f"n           = {metrics['n']:>7,}")
    print(f"top-1 acc   = {metrics['top1_accuracy']:.4f}")
    print(f"log loss    = {metrics['log_loss']:.4f}")
    print("per-class recall:")
    for lbl, m in metrics["per_class"].items():
        print(f"  {lbl:12s}  support={m['support']:>6d}  recall={m['recall']:.3f}")


def _print_delta(label: str, a: dict, b: dict) -> None:
    print(f"\n=== {label} ===")
    print(f"  top-1 acc   : {b['top1_accuracy'] - a['top1_accuracy']:+.4f}")
    print(f"  log loss    : {b['log_loss'] - a['log_loss']:+.4f}  (negative is better)")
    print("  per-class recall delta:")
    for lbl in LABELS:
        d = b["per_class"][lbl]["recall"] - a["per_class"][lbl]["recall"]
        print(f"    {lbl:12s}  {d:+.3f}")


if __name__ == "__main__":
    labeled = build_labeled_dataset()
    features = build_features(labeled)

    # ---- Layer 1: fit fingerprinter on ALL FTN seasons (2022-2025). This
    # is fine because the attach step uses lag=1, so even though the PCA
    # has seen 2025 tendencies, a 2025 play only receives its 2024 fingerprint
    # — the 2025 fingerprint never influences predictions on 2025 plays.
    l1_cfg = load_layer1_config()["fingerprint"]
    tendencies = build_tendency_vectors(
        labeled, min_plays=l1_cfg["min_plays_per_season"]
    )
    fingerprinter = CoordinatorFingerprinter(
        n_components=l1_cfg["n_components"],
        random_state=l1_cfg["random_state"],
    ).fit(tendencies)
    features_fp = attach_fingerprints(features, fingerprinter, lag=1)

    fp_cols = tuple(fingerprinter.embedding_columns) + ("has_fingerprint",)
    extended_features = FEATURE_COLUMNS + fp_cols

    # Option 4: raw 36-dim tendency vectors (no PCA).
    raw_tend_cols = tuple(tendency_feature_columns(tendencies)) + ("has_tendency",)
    features_raw = attach_raw_tendencies(features, tendencies, lag=1)
    extended_raw_features = FEATURE_COLUMNS + raw_tend_cols

    # ---- Splits.
    l2_cfg = load_layer2_config()
    full_train = features[features["season"].isin([2022, 2023])].copy()
    fair_train = features[features["season"] == 2023].copy()
    val = features[features["season"] == 2024].copy()
    test = features[features["season"] == 2025].copy()

    fair_train_fp = features_fp[features_fp["season"] == 2023].copy()
    val_fp = features_fp[features_fp["season"] == 2024].copy()
    test_fp = features_fp[features_fp["season"] == 2025].copy()

    fair_train_raw = features_raw[features_raw["season"] == 2023].copy()
    val_raw = features_raw[features_raw["season"] == 2024].copy()
    test_raw = features_raw[features_raw["season"] == 2025].copy()

    print(f"full train:  {len(full_train):,} plays (2022+2023)")
    print(f"fair train:  {len(fair_train):,} plays (2023 only)")
    print(f"val:         {len(val):,} plays (2024)")
    print(f"test:        {len(test):,} plays (2025)")
    print(f"\nfingerprint coverage on fair train: "
          f"{fair_train_fp['has_fingerprint'].mean():.1%}")
    print(f"fingerprint coverage on val:        "
          f"{val_fp['has_fingerprint'].mean():.1%}")
    print(f"fingerprint coverage on test:       "
          f"{test_fp['has_fingerprint'].mean():.1%}")

    # ---- Models.

    # Baseline trained on full_train + val for a fair comparison.
    baseline = BaselineModel().fit(pd.concat([full_train, val], ignore_index=True))
    baseline_metrics = evaluate(baseline, test)

    cw = l2_cfg["model"].get("class_weight")
    os = l2_cfg["model"].get("oversample")

    layer2_full = Layer2Model(config=l2_cfg).fit(full_train, val, class_weight=cw, oversample=os)
    layer2_full_metrics = evaluate(layer2_full, test)

    layer2_fair = Layer2Model(config=l2_cfg).fit(fair_train, val, class_weight=cw, oversample=os)
    layer2_fair_metrics = evaluate(layer2_fair, test)

    layer12 = Layer2Model(config=l2_cfg, feature_columns=extended_features).fit(
        fair_train_fp, val_fp, class_weight=cw, oversample=os
    )
    layer12_metrics = evaluate(layer12, test_fp)

    # ---- Balanced-loss pass (Option 3). Retrains the three XGBoost variants
    # with inverse-frequency sample weighting on the training set only. Early
    # stopping still uses unweighted val loss (see Layer2Model.fit docstring).
    layer2_full_bal = Layer2Model(config=l2_cfg).fit(
        full_train, val, class_weight="balanced"
    )
    layer2_full_bal_metrics = evaluate(layer2_full_bal, test)

    layer2_fair_bal = Layer2Model(config=l2_cfg).fit(
        fair_train, val, class_weight="balanced"
    )
    layer2_fair_bal_metrics = evaluate(layer2_fair_bal, test)

    layer12_bal = Layer2Model(
        config=l2_cfg, feature_columns=extended_features
    ).fit(fair_train_fp, val_fp, class_weight="balanced")
    layer12_bal_metrics = evaluate(layer12_bal, test_fp)

    print("\n" + "=" * 72)
    print("STANDARD LOSS")
    print("=" * 72)
    _print_metrics("Baseline (down × bucket)", baseline_metrics)
    _print_metrics("Layer 2 (2022+2023 train)", layer2_full_metrics)
    _print_metrics("Layer 2 fair (2023 train)", layer2_fair_metrics)
    _print_metrics("Layer 1 + 2 (2023 train + fingerprint)", layer12_metrics)

    _print_delta(
        "layer12 − layer2_fair  (fingerprint contribution)",
        layer2_fair_metrics, layer12_metrics,
    )
    _print_delta(
        "layer12 − layer2_full  (fingerprint vs extra data)",
        layer2_full_metrics, layer12_metrics,
    )

    print("\n" + "=" * 72)
    print("BALANCED LOSS (inverse-frequency sample weights, train only)")
    print("=" * 72)
    _print_metrics("Layer 2 bal (2022+2023 train)", layer2_full_bal_metrics)
    _print_metrics("Layer 2 fair bal (2023 train)", layer2_fair_bal_metrics)
    _print_metrics("Layer 1 + 2 bal (2023 train + fingerprint)", layer12_bal_metrics)

    _print_delta(
        "layer2_full_bal − layer2_full  (balanced loss effect, full train)",
        layer2_full_metrics, layer2_full_bal_metrics,
    )
    _print_delta(
        "layer12_bal − layer2_fair_bal  (fingerprint under balanced loss)",
        layer2_fair_bal_metrics, layer12_bal_metrics,
    )

    # ---- Threshold tuning: apply per-class F1 thresholds on val, eval on test.
    # Tuned on the balanced-loss fair model — that's where minority-class
    # probabilities are meaningful enough for the sweep to find real signal.
    print("\n" + "=" * 72)
    print("THRESHOLD TUNING (balanced fair model + per-class F1 thresholds from val)")
    print("=" * 72)

    tuned_fair_bal = ThresholdClassifier(layer2_fair_bal).fit(
        val, min_recall_targets={"screen": 0.25}
    )
    tuned_fair_bal_metrics = evaluate(tuned_fair_bal, test)

    _print_metrics("Layer 2 fair bal (no thresholds)", layer2_fair_bal_metrics)
    _print_metrics("Layer 2 fair bal + thresholds", tuned_fair_bal_metrics)
    print("\nLearned thresholds:")
    print(tuned_fair_bal.threshold_summary().to_string(index=False))
    _print_delta(
        "tuned_fair_bal − layer2_fair_bal  (threshold effect)",
        layer2_fair_bal_metrics, tuned_fair_bal_metrics,
    )
    _print_delta(
        "tuned_fair_bal − layer2_full  (vs standard-loss upper bound)",
        layer2_full_metrics, tuned_fair_bal_metrics,
    )

    # ---- Option 4: raw tendency concat (no PCA). Fair train only.
    print("\n" + "=" * 72)
    print("OPTION 4 — RAW TENDENCY CONCAT (no PCA, 36 dims, fair train only)")
    print("=" * 72)

    layer2_raw = Layer2Model(
        config=l2_cfg, feature_columns=extended_raw_features
    ).fit(fair_train_raw, val_raw, class_weight=cw)
    layer2_raw_metrics = evaluate(layer2_raw, test_raw)

    layer2_raw_bal = Layer2Model(
        config=l2_cfg, feature_columns=extended_raw_features
    ).fit(fair_train_raw, val_raw, class_weight="balanced")
    layer2_raw_bal_metrics = evaluate(layer2_raw_bal, test_raw)

    _print_metrics("Layer 2 raw tend (std loss)", layer2_raw_metrics)
    _print_metrics("Layer 2 raw tend (bal loss)", layer2_raw_bal_metrics)

    _print_delta(
        "raw tend − layer2_fair  (raw tendency vs no coordinator features)",
        layer2_fair_metrics, layer2_raw_metrics,
    )
    _print_delta(
        "raw tend − layer12  (raw tendency vs PCA fingerprint)",
        layer12_metrics, layer2_raw_metrics,
    )
    _print_delta(
        "raw tend bal − layer2_fair_bal  (balanced loss)",
        layer2_fair_bal_metrics, layer2_raw_bal_metrics,
    )
