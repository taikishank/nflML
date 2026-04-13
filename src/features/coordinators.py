"""Layer 1 — offensive coordinator fingerprinting.

Produces a compact identity vector per ``(offensive_coordinator, season)`` that
summarizes a coordinator's play-calling tendencies for that year. The vector
is the K-dim PCA projection of a ~36-dim raw tendency statistic, built from
FTN-labeled play-by-play.

Tendency vector composition (36 dims total):

    6 dims    overall concept distribution (run, screen, PA, RPO, deep, quick)
    24 dims   concept distribution by down (4 downs × 6 concepts)
    2 dims    formation rates (shotgun, no_huddle)
    4 dims    conditional rates:
                  screen_rate_dropback    screens as % of dropbacks
                  pa_rate_dropback        play-action as % of dropbacks
                  deep_rate_dropback      deep shots as % of dropbacks
                  red_zone_run_rate       run share inside the opp 20

Temporal policy for Layer 2 integration (enforced at lookup time, not here):
    2023 plays → use 2022 fingerprint
    2024 plays → use 2023 fingerprint
    2025 plays → use 2024 fingerprint
    2022 plays → no prior fingerprint exists; drop from training.

Everything in this module is a pure function of the labeled dataset — no
random sampling, no cross-row state leaks. Fit is deterministic.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from sklearn.decomposition import PCA

from .labels import LABELS, build_labeled_dataset

DEFAULT_CONFIG_PATH = Path("configs/layer1.yaml")


def load_config(path: str | Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    with open(path) as f:
        cfg = yaml.safe_load(f)
    assert "fingerprint" in cfg, f"{path} missing fingerprint section"
    return cfg


# --------------------------------------------------------------- tendency build


_KEY_COLUMNS: tuple[str, ...] = ("offensive_coordinator", "season", "n_plays")


def build_tendency_vectors(
    labeled_df: pd.DataFrame,
    min_plays: int = 200,
) -> pd.DataFrame:
    """Compute the raw tendency vector per ``(coordinator, season)``.

    Rows with null ``down`` or null ``offensive_coordinator`` are dropped.
    Coordinator-seasons with fewer than ``min_plays`` offensive snaps are
    excluded — their estimates would be dominated by sampling noise.

    Returns a DataFrame with columns ``offensive_coordinator``, ``season``,
    ``n_plays``, and the 36 tendency features. The output is sorted by
    (coordinator, season) for reproducibility.
    """
    df = labeled_df.dropna(subset=["down", "offensive_coordinator"]).copy()
    df["down"] = df["down"].astype(int)

    rows: list[dict] = []
    for (coord, season), group in df.groupby(["offensive_coordinator", "season"]):
        n = len(group)
        if n < min_plays:
            continue

        row: dict[str, Any] = {
            "offensive_coordinator": coord,
            "season": int(season),
            "n_plays": n,
        }

        # Overall concept distribution — 6 dims.
        for lbl in LABELS:
            row[f"share_{lbl}"] = float((group["play_concept"] == lbl).mean())

        # Concept distribution by down — 24 dims.
        for down in (1, 2, 3, 4):
            sub = group[group["down"] == down]
            n_sub = len(sub)
            for lbl in LABELS:
                col = f"share_d{down}_{lbl}"
                if n_sub == 0:
                    row[col] = 0.0
                else:
                    row[col] = float((sub["play_concept"] == lbl).sum() / n_sub)

        # Formation rates — 2 dims.
        row["shotgun_rate"] = float((group["shotgun"] == 1).mean())
        row["no_huddle_rate"] = float((group["no_huddle"] == 1).mean())

        # Conditional rates not already captured by the marginal/by-down
        # breakdowns above — 4 dims.
        drop = group[group["qb_dropback"] == 1]
        n_drop = len(drop)
        row["screen_rate_dropback"] = (
            float((drop["play_concept"] == "screen").sum() / n_drop) if n_drop else 0.0
        )
        row["pa_rate_dropback"] = (
            float((drop["play_concept"] == "play_action").sum() / n_drop) if n_drop else 0.0
        )
        row["deep_rate_dropback"] = (
            float((drop["play_concept"] == "deep_shot").sum() / n_drop) if n_drop else 0.0
        )
        rz = group[group["yardline_100"] <= 20]
        row["red_zone_run_rate"] = (
            float((rz["play_concept"] == "run").sum() / len(rz)) if len(rz) else 0.0
        )

        rows.append(row)

    out = pd.DataFrame(rows).sort_values(
        ["offensive_coordinator", "season"]
    ).reset_index(drop=True)
    return out


def tendency_feature_columns(tendency_df: pd.DataFrame) -> list[str]:
    """The tendency feature columns (everything except keys/metadata)."""
    return [c for c in tendency_df.columns if c not in _KEY_COLUMNS]


# ------------------------------------------------------------------- embedding


@dataclass
class CoordinatorFingerprinter:
    """Fit a PCA on tendency vectors and produce per-coordinator-season embeddings.

    Use ``fit`` once on the full tendency table, then ``lookup`` to get an
    embedding for any ``(coordinator, season)`` pair. Unknown pairs return
    a zero vector — callers should also track a ``has_fingerprint`` flag.
    """

    n_components: int = 8
    random_state: int = 42
    pca: PCA | None = None
    feature_cols: tuple[str, ...] = ()
    fingerprints: pd.DataFrame = field(default_factory=pd.DataFrame)

    @property
    def embedding_columns(self) -> list[str]:
        return [f"fp_{i}" for i in range(self.n_components)]

    def fit(self, tendency_df: pd.DataFrame) -> "CoordinatorFingerprinter":
        if len(tendency_df) < self.n_components:
            raise ValueError(
                f"cannot fit {self.n_components} components on "
                f"{len(tendency_df)} rows — raise min_plays or lower n_components"
            )
        self.feature_cols = tuple(tendency_feature_columns(tendency_df))
        X = tendency_df[list(self.feature_cols)].to_numpy(dtype=np.float64)

        self.pca = PCA(n_components=self.n_components, random_state=self.random_state)
        Z = self.pca.fit_transform(X)

        fp = pd.DataFrame(Z, columns=self.embedding_columns)
        fp.insert(0, "offensive_coordinator", tendency_df["offensive_coordinator"].to_numpy())
        fp.insert(1, "season", tendency_df["season"].to_numpy())
        self.fingerprints = fp
        return self

    def lookup(self, coordinator: str, season: int) -> np.ndarray:
        """Return the K-dim embedding for ``(coordinator, season)``.

        Missing keys return a zero vector — this is the league-average fallback
        for coordinators with no prior-season fingerprint.
        """
        mask = (
            (self.fingerprints["offensive_coordinator"] == coordinator)
            & (self.fingerprints["season"] == season)
        )
        row = self.fingerprints[mask]
        if len(row) == 0:
            return np.zeros(self.n_components, dtype=np.float64)
        return row.iloc[0][self.embedding_columns].to_numpy(dtype=np.float64)

    @property
    def explained_variance_ratio(self) -> np.ndarray:
        if self.pca is None:
            raise RuntimeError("fingerprinter is not fit")
        return self.pca.explained_variance_ratio_


# ---------------------------------------------------------------- attach


def attach_fingerprints(
    features_df: pd.DataFrame,
    fingerprinter: CoordinatorFingerprinter,
    lag: int = 1,
) -> pd.DataFrame:
    """Join a lagged coordinator fingerprint onto every row of ``features_df``.

    For a play in season S coordinated by X, looks up the embedding of
    ``(X, S - lag)``. Missing pairs (new coordinator, first FTN-era season,
    insufficient prior plays) get a zero vector and ``has_fingerprint = 0``.

    The lag keeps the pipeline leak-free: a Layer 2 model trained on 2023
    plays only sees each coordinator's 2022 tendencies, never 2023's own
    aggregate statistics — so the fingerprint can't shortcut to "this
    coordinator's 2023 run share."

    Parameters
    ----------
    features_df : pd.DataFrame
        Output of ``src.features.situational.build_features`` — must contain
        ``season`` and ``offensive_coordinator`` metadata columns.
    fingerprinter : CoordinatorFingerprinter
        A fit fingerprinter. Its embedding columns get added to the output.
    lag : int, default 1
        Number of seasons to shift backward. 1 = previous season, which is
        the standard choice and the only value this repo is tested on.

    Returns
    -------
    pd.DataFrame
        ``features_df`` with ``fp_0 ... fp_{K-1}`` and ``has_fingerprint``
        appended. Row count is preserved (left join).
    """
    required = {"season", "offensive_coordinator"}
    missing = required - set(features_df.columns)
    if missing:
        raise ValueError(f"features_df is missing required columns: {missing}")

    fp = fingerprinter.fingerprints[
        ["offensive_coordinator", "season", *fingerprinter.embedding_columns]
    ].copy()

    # Shift the fingerprint season forward by ``lag`` so a fingerprint built
    # from season S data gets matched to plays from season S + lag. This is
    # the join-side implementation of the lag policy.
    fp["season"] = fp["season"] + lag
    fp["has_fingerprint"] = np.int8(1)

    merged = features_df.merge(
        fp, on=["offensive_coordinator", "season"], how="left"
    )
    assert len(merged) == len(features_df), "attach_fingerprints dropped rows"

    # Fill the zero-vector fallback for unmatched plays.
    for col in fingerprinter.embedding_columns:
        merged[col] = merged[col].fillna(0.0)
    merged["has_fingerprint"] = merged["has_fingerprint"].fillna(0).astype("int8")

    return merged


# ---------------------------------------------------------------- raw attach


def attach_raw_tendencies(
    features_df: pd.DataFrame,
    tendency_df: pd.DataFrame,
    lag: int = 1,
) -> pd.DataFrame:
    """Join lagged raw 36-dim tendency vectors onto every row of ``features_df``.

    Identical temporal policy to ``attach_fingerprints``: a play in season S
    gets its coordinator's tendency vector from season S - lag. Missing pairs
    get zero-vectors and ``has_tendency = 0``.

    Parameters
    ----------
    features_df : pd.DataFrame
        Output of ``src.features.situational.build_features`` — must contain
        ``season`` and ``offensive_coordinator`` metadata columns.
    tendency_df : pd.DataFrame
        Output of ``build_tendency_vectors`` — contains the 36 raw tendency
        features plus ``offensive_coordinator``, ``season``, ``n_plays``.
    lag : int, default 1
        Seasons to shift backward.

    Returns
    -------
    pd.DataFrame
        ``features_df`` with the 36 tendency columns and ``has_tendency``
        appended. Row count is preserved (left join).
    """
    required = {"season", "offensive_coordinator"}
    missing = required - set(features_df.columns)
    if missing:
        raise ValueError(f"features_df is missing required columns: {missing}")

    feat_cols = tendency_feature_columns(tendency_df)
    tend = tendency_df[["offensive_coordinator", "season", *feat_cols]].copy()
    tend["season"] = tend["season"] + lag
    tend["has_tendency"] = np.int8(1)

    merged = features_df.merge(
        tend, on=["offensive_coordinator", "season"], how="left"
    )
    assert len(merged) == len(features_df), "attach_raw_tendencies dropped rows"

    for col in feat_cols:
        merged[col] = merged[col].fillna(0.0)
    merged["has_tendency"] = merged["has_tendency"].fillna(0).astype("int8")

    return merged


# ---------------------------------------------------------------- main / demo


def _print_top_bottom(fingerprints: pd.DataFrame, k: int = 5) -> None:
    """Eyeball the extremes of PC1 — the test for whether Layer 1 captures signal."""
    fp = fingerprints.sort_values("fp_0")
    print("\nLowest PC1:")
    for _, r in fp.head(k).iterrows():
        print(f"  {r['offensive_coordinator']:25s}  {int(r['season'])}  fp_0={r['fp_0']:+.3f}")
    print("Highest PC1:")
    for _, r in fp.tail(k).iloc[::-1].iterrows():
        print(f"  {r['offensive_coordinator']:25s}  {int(r['season'])}  fp_0={r['fp_0']:+.3f}")


if __name__ == "__main__":
    cfg = load_config()["fingerprint"]

    labeled = build_labeled_dataset()
    tendencies = build_tendency_vectors(labeled, min_plays=cfg["min_plays_per_season"])
    print(f"coordinator-seasons kept: {len(tendencies)}")
    print(f"tendency feature dims:    {len(tendency_feature_columns(tendencies))}")
    print(f"seasons covered:          {sorted(tendencies['season'].unique())}")

    fp = CoordinatorFingerprinter(
        n_components=cfg["n_components"],
        random_state=cfg["random_state"],
    ).fit(tendencies)

    print("\nPCA explained variance ratio:")
    for i, v in enumerate(fp.explained_variance_ratio):
        print(f"  PC{i}: {v:.3f}  (cumulative {fp.explained_variance_ratio[: i + 1].sum():.3f})")

    _print_top_bottom(fp.fingerprints)

    # Demonstrate the lookup interface and the lag policy it supports.
    print("\nexample lookups:")
    for coord, season in [
        ("Kellen Moore", 2023),
        ("Ben Johnson", 2023),
        ("Shane Steichen", 2022),
        ("does not exist", 2024),  # returns zero vector
    ]:
        vec = fp.lookup(coord, season)
        print(f"  {coord:25s} {season}  ->  {np.round(vec, 3)}")
