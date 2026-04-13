"""Train final balanced model, tune thresholds, and save Predictor.

Per §23.5: class_weight=balanced, no oversampling, n_estimators=2000
(early stopping will find the right iteration).  Then ThresholdClassifier
is fit on val, and Predictor.save("models/predictor") is called.

Run from repo root:
    ./bin/python scripts/train_and_save.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# Allow imports from repo root
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.features.labels import build_labeled_dataset
from src.features.situational import build_features
from src.models.layer2 import Layer2Model, load_config
from src.models.threshold import ThresholdClassifier
from src.predict.predictor import Predictor

print("=== Loading data ===")
labeled = build_labeled_dataset()
features = build_features(labeled)

cfg = load_config()
train_seasons = cfg["split"]["train_seasons"]
val_seasons = cfg["split"]["val_seasons"]

train_df = features[features["season"].isin(train_seasons)]
val_df = features[features["season"].isin(val_seasons)]
test_df = features[features["season"].isin(cfg["split"]["test_seasons"])]

print(f"Train rows: {len(train_df)}  Val rows: {len(val_df)}  Test rows: {len(test_df)}")

print("\n=== Training Layer 2 (class_weight=balanced) ===")
model = Layer2Model(config=cfg).fit(train_df, val_df, class_weight="balanced")
print(f"Best iteration: {model.best_iteration}")

print("\n=== Threshold tuning on val set ===")
tuned = ThresholdClassifier(model).fit(val_df)
print(f"Thresholds: {dict(zip(model.labels, tuned.thresholds))}")

print("\n=== Saving Predictor ===")
predictor = Predictor(model=tuned)
save_path = "models/predictor"
predictor.save(save_path)
print(f"Saved to {save_path}/")

print("\n=== Evaluation on 2025 test set ===")
from src.models.baseline import evaluate, evaluate_per_group  # noqa: E402
metrics = evaluate(tuned, test_df)
print(f"Top-1 accuracy: {metrics['top1_accuracy']:.4f}")
print(f"Log loss:       {metrics['log_loss']:.4f}")
for cls, stats in metrics.get("per_class", {}).items():
    print(f"  {cls:<14} recall={stats['recall']:.3f}  support={stats['support']}")

print("\n=== Per-coordinator evaluation (test set, min 50 plays) ===")
per_coord = evaluate_per_group(tuned, test_df, group_col="offensive_coordinator", min_support=50)
print("Best 10 coordinators by log loss:")
print(per_coord.head(10).to_string(index=False))
print("\nWorst 10 coordinators by log loss:")
print(per_coord.tail(10).to_string(index=False))
print("Done.")
