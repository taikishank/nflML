"""Down-and-distance majority-class baseline.

This is the number every future model must beat. Per the brief: *most common
play type for each down-and-distance bucket*. No coordinator info, no
situational context beyond (down, distance bucket) — deliberately weak, so
that any signal Layer 1 (coordinator fingerprinting) or Layer 2 (situational
XGBoost) adds is unambiguously attributable to them rather than to the split.

The model returns calibrated class probabilities (empirical frequencies from
the training set, per bucket) so it can also serve as a log-loss reference.

Split policy: strictly time-based. **Never** shuffle — weeks leak across
boundaries, coordinators get fired mid-season, scheme trends evolve. The
default split is train=2022-2024, test=2025.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score

from ..features.labels import LABELS, build_labeled_dataset


def _np_log_loss(
    y_true: np.ndarray,
    y_proba_lex: np.ndarray,
    lex_labels: list[str],
) -> float:
    """Compute multiclass log loss with numpy — no sklearn, no deprecation warnings.

    ``y_proba_lex`` must already be ordered to match ``lex_labels`` (alphabetic
    order), which is what every caller in this module does.  Groups that are
    missing a class column are handled by the caller pre-aligning to
    ``lex_labels``; this function just does the arithmetic.
    """
    label_to_idx = {lbl: i for i, lbl in enumerate(lex_labels)}
    indices = np.array([label_to_idx[y] for y in y_true], dtype=np.intp)
    # Clip to avoid log(0); 1e-15 is the same floor sklearn uses internally.
    clipped = np.clip(y_proba_lex, 1e-15, 1.0)
    log_probs = np.log(clipped)
    selected = log_probs[np.arange(len(indices)), indices]
    return float(-selected.mean())


def distance_bucket(ydstogo: pd.Series) -> pd.Series:
    """Bucket ``ydstogo`` into short / medium / long / very_long.

    Buckets chosen to match how coaches actually think about the down:
        short:      1-3 yards  (power down, often run)
        medium:     4-6 yards  (balanced)
        long:       7-10 yards (dropback-heavy)
        very_long:  11+ yards  (desperation / obvious pass)
    """
    bins = [-np.inf, 3, 6, 10, np.inf]
    names = ["short", "medium", "long", "very_long"]
    return pd.cut(ydstogo, bins=bins, labels=names).astype(object)


@dataclass
class BaselineModel:
    """Lookup table from (down, distance_bucket) to class-probability vector.

    ``fit`` builds the table from training data; ``predict_proba`` returns
    a probability matrix aligned with :data:`LABELS`. Unseen buckets at
    prediction time fall back to the global class prior.
    """

    labels: tuple[str, ...] = LABELS
    table: dict[tuple[int, str], np.ndarray] = field(default_factory=dict)
    prior: np.ndarray = field(default_factory=lambda: np.zeros(0))

    def fit(self, df: pd.DataFrame) -> "BaselineModel":
        df = df.dropna(subset=["down", "ydstogo", "play_concept"]).copy()
        df["down"] = df["down"].astype(int)
        df["bucket"] = distance_bucket(df["ydstogo"])

        # Global prior as a fallback for (down, bucket) combos unseen in train.
        prior_counts = df["play_concept"].value_counts()
        self.prior = np.array(
            [prior_counts.get(lbl, 0) for lbl in self.labels], dtype=float
        )
        self.prior = self.prior / self.prior.sum()

        for (down, bucket), grp in df.groupby(["down", "bucket"]):
            counts = grp["play_concept"].value_counts()
            vec = np.array([counts.get(lbl, 0) for lbl in self.labels], dtype=float)
            self.table[(int(down), bucket)] = vec / vec.sum()

        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        df = df.copy()
        df["down"] = df["down"].astype(int)
        df["bucket"] = distance_bucket(df["ydstogo"])
        out = np.empty((len(df), len(self.labels)), dtype=float)
        for i, (down, bucket) in enumerate(zip(df["down"], df["bucket"])):
            out[i] = self.table.get((down, bucket), self.prior)
        return out

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        proba = self.predict_proba(df)
        idx = proba.argmax(axis=1)
        return np.array(self.labels)[idx]


def time_split(
    df: pd.DataFrame,
    train_seasons: tuple[int, ...] = (2022, 2023, 2024),
    test_seasons: tuple[int, ...] = (2025,),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    train = df[df["season"].isin(train_seasons)].copy()
    test = df[df["season"].isin(test_seasons)].copy()
    return train, test


def evaluate(model, df: pd.DataFrame) -> dict:
    """Return a dict of aggregate + per-class metrics on ``df``.

    Works for any model exposing ``.labels`` / ``.predict_proba``. The log
    loss computation reorders probability columns to lexicographic order
    before calling ``_np_log_loss`` because column order must match the
    label order — passing probabilities out of order produces garbage
    numbers. Verified empirically; do not "simplify" this.
    """
    df = df.dropna(subset=["down", "ydstogo", "play_concept"]).copy()
    y_true = df["play_concept"].to_numpy()
    y_proba = model.predict_proba(df)
    y_pred = model.predict(df)

    lex_labels = sorted(model.labels)
    reorder = [list(model.labels).index(lbl) for lbl in lex_labels]
    y_proba_lex = y_proba[:, reorder]

    per_class = {}
    for lbl in model.labels:
        mask = y_true == lbl
        per_class[lbl] = {
            "support": int(mask.sum()),
            "recall": float((y_pred[mask] == lbl).mean()) if mask.any() else 0.0,
        }

    return {
        "n": len(df),
        "top1_accuracy": float(accuracy_score(y_true, y_pred)),
        "log_loss": _np_log_loss(y_true, y_proba_lex, lex_labels),
        "per_class": per_class,
    }


def evaluate_per_group(
    model,
    df: pd.DataFrame,
    group_col: str,
    min_support: int = 50,
) -> pd.DataFrame:
    """Return per-group metrics as a DataFrame, one row per group.

    The brief asks for per-coordinator and per-concept breakdowns, not just
    aggregate top-1 and log loss. Aggregate numbers hide the reality that
    some coordinators are idiosyncratic and drag the model down, while
    others are boringly predictable and inflate the aggregate — without the
    breakdown we cannot tell the two apart.

    Groups with fewer than ``min_support`` labeled plays are dropped: log
    loss on a dozen plays is noise, and tiny groups (backup OCs, mid-season
    firings) would dominate the sort if included.

    Shares the reorder-to-lexicographic trick from :func:`evaluate` — column
    order must match label order for ``_np_log_loss``. Do not "simplify" this.

    Returns a DataFrame sorted by ``log_loss`` ascending (best first) with
    columns ``[group_col, n, top1_accuracy, log_loss]``.
    """
    df = df.dropna(subset=["down", "ydstogo", "play_concept", group_col]).copy()
    y_proba = model.predict_proba(df)
    y_pred = np.array(model.labels)[y_proba.argmax(axis=1)]

    lex_labels = sorted(model.labels)
    reorder = [list(model.labels).index(lbl) for lbl in lex_labels]
    y_proba_lex = y_proba[:, reorder]

    df = df.reset_index(drop=True)
    df["_pred"] = y_pred

    rows: list[dict] = []
    for key, idx in df.groupby(group_col).groups.items():
        idx_arr = np.asarray(idx)
        n = len(idx_arr)
        if n < min_support:
            continue
        y_true_g = df.loc[idx_arr, "play_concept"].to_numpy()
        y_pred_g = df.loc[idx_arr, "_pred"].to_numpy()
        rows.append(
            {
                group_col: key,
                "n": int(n),
                "top1_accuracy": float((y_pred_g == y_true_g).mean()),
                # Pass labels= so groups missing a class still align columns.
                "log_loss": _np_log_loss(y_true_g, y_proba_lex[idx_arr], lex_labels),
            }
        )

    if not rows:
        return pd.DataFrame(
            columns=[group_col, "n", "top1_accuracy", "log_loss"]
        )
    return (
        pd.DataFrame(rows)
        .sort_values("log_loss", ascending=True)
        .reset_index(drop=True)
    )


if __name__ == "__main__":
    df = build_labeled_dataset()
    df = df.dropna(subset=["down", "ydstogo"])
    train, test = time_split(df)
    print(f"train: {len(train):,} plays ({sorted(train.season.unique())})")
    print(f"test:  {len(test):,} plays ({sorted(test.season.unique())})")

    model = BaselineModel().fit(train)
    metrics = evaluate(model, test)

    print(f"\ntop-1 accuracy: {metrics['top1_accuracy']:.4f}")
    print(f"log loss:       {metrics['log_loss']:.4f}")
    print("\nper-class recall:")
    for lbl, m in metrics["per_class"].items():
        print(f"  {lbl:12s}  support={m['support']:6d}  recall={m['recall']:.3f}")

    # Per-coordinator breakdown: which OCs does this weak baseline already
    # nail (boringly tendency-based) vs. miss (idiosyncratic)?
    per_oc = evaluate_per_group(model, test, "offensive_coordinator")
    print("\nper-coordinator (best 10 by log loss):")
    print(per_oc.head(10).to_string(index=False))
    print("\nper-coordinator (worst 10 by log loss):")
    print(per_oc.tail(10).to_string(index=False))

    # Inspect the learned table so we can eyeball what the baseline "knows".
    print("\nlearned argmax per (down, bucket):")
    for (down, bucket), vec in sorted(model.table.items()):
        top = model.labels[int(vec.argmax())]
        print(f"  down={down} bucket={bucket:9s} -> {top:12s} (p={vec.max():.2f})")
