"""Tests for attaching coordinator fingerprints onto the feature frame.

The lag policy is the whole point of this module — the tests here enforce
that (a) the lookup shifts by the right number of seasons, (b) unmatched
plays get zero + flag (no NaN, no crash), and (c) row count is preserved
through the join so downstream splits stay aligned.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.features.coordinators import (
    CoordinatorFingerprinter,
    attach_fingerprints,
    build_tendency_vectors,
)
from src.features.labels import LABELS
from src.features.situational import FEATURE_COLUMNS
from src.models.layer2 import Layer2Model, load_config as load_layer2_config


def _play(coord: str, season: int, concept: str = "run", **kwargs) -> dict:
    base = {
        "offensive_coordinator": coord,
        "season": season,
        "play_concept": concept,
        "down": 1,
        "ydstogo": 10,
        "yardline_100": 50,
        "shotgun": 0,
        "no_huddle": 0,
        "qb_dropback": 0,
    }
    base.update(kwargs)
    return base


@pytest.fixture(scope="module")
def fitted_fingerprinter() -> CoordinatorFingerprinter:
    # Two 2022 coordinators with clearly distinct tendencies so PCA has
    # something to embed. The goal isn't quality — just a usable lookup.
    rows = []
    for _ in range(200):
        rows.append(_play("RunHeavyGuy", 2022, "run"))
    for _ in range(200):
        rows.append(_play("PassHeavyGuy", 2022, "quick_game", qb_dropback=1))
    for _ in range(200):
        rows.append(_play("BalancedGuy", 2022, "run"))
    for _ in range(200):
        rows.append(_play("BalancedGuy", 2022, "quick_game", qb_dropback=1))
    tendencies = build_tendency_vectors(pd.DataFrame(rows), min_plays=100)
    return CoordinatorFingerprinter(n_components=2).fit(tendencies)


def _features_row(coord: str, season: int) -> dict:
    """A features-frame row with exactly the columns attach_fingerprints needs."""
    row = {col: 0.0 for col in FEATURE_COLUMNS}
    row.update({
        "season": season,
        "game_id": f"{season}_01_A_B",
        "play_id": 1.0,
        "posteam": "KC",
        "play_concept": "run",
        "offensive_coordinator": coord,
    })
    return row


# -------------------------------------------------------------- lag behavior


def test_attach_lag_one_uses_prior_season(fitted_fingerprinter):
    # Play in 2023 by RunHeavyGuy should receive the 2022 RunHeavyGuy embedding.
    df = pd.DataFrame([_features_row("RunHeavyGuy", 2023)])
    out = attach_fingerprints(df, fitted_fingerprinter, lag=1)

    expected = fitted_fingerprinter.lookup("RunHeavyGuy", 2022)
    got = out[fitted_fingerprinter.embedding_columns].iloc[0].to_numpy()
    np.testing.assert_allclose(got, expected)
    assert out["has_fingerprint"].iloc[0] == 1


def test_attach_lag_two_uses_two_seasons_back(fitted_fingerprinter):
    df = pd.DataFrame([_features_row("RunHeavyGuy", 2024)])
    out = attach_fingerprints(df, fitted_fingerprinter, lag=2)
    expected = fitted_fingerprinter.lookup("RunHeavyGuy", 2022)
    got = out[fitted_fingerprinter.embedding_columns].iloc[0].to_numpy()
    np.testing.assert_allclose(got, expected)


def test_attach_first_season_has_no_fingerprint(fitted_fingerprinter):
    # A 2022 play with lag=1 would need a 2021 fingerprint, which doesn't exist.
    df = pd.DataFrame([_features_row("RunHeavyGuy", 2022)])
    out = attach_fingerprints(df, fitted_fingerprinter, lag=1)
    assert out["has_fingerprint"].iloc[0] == 0
    for col in fitted_fingerprinter.embedding_columns:
        assert out[col].iloc[0] == 0.0


# ----------------------------------------------------------- zero-vector fallback


def test_unknown_coordinator_gets_zero_vector(fitted_fingerprinter):
    df = pd.DataFrame([_features_row("NobodySpecial", 2023)])
    out = attach_fingerprints(df, fitted_fingerprinter, lag=1)
    assert out["has_fingerprint"].iloc[0] == 0
    for col in fitted_fingerprinter.embedding_columns:
        assert out[col].iloc[0] == 0.0


def test_no_nulls_after_attach(fitted_fingerprinter):
    # Mix of known/unknown/first-season rows — none of the fingerprint cols
    # should contain NaN after attach.
    df = pd.DataFrame([
        _features_row("RunHeavyGuy", 2023),   # matches
        _features_row("PassHeavyGuy", 2023),  # matches
        _features_row("NobodySpecial", 2023), # unknown
        _features_row("RunHeavyGuy", 2022),   # no prior season
    ])
    out = attach_fingerprints(df, fitted_fingerprinter, lag=1)
    fp_cols = [*fitted_fingerprinter.embedding_columns, "has_fingerprint"]
    assert not out[fp_cols].isna().any().any()


# ------------------------------------------------------------- row preservation


def test_row_count_preserved(fitted_fingerprinter):
    df = pd.DataFrame([
        _features_row("RunHeavyGuy", 2023),
        _features_row("PassHeavyGuy", 2023),
        _features_row("BalancedGuy", 2023),
        _features_row("NobodySpecial", 2023),
    ])
    out = attach_fingerprints(df, fitted_fingerprinter, lag=1)
    assert len(out) == 4


def test_requires_offensive_coordinator_column(fitted_fingerprinter):
    df = pd.DataFrame([{"season": 2023, "junk": 1}])
    with pytest.raises(ValueError, match="offensive_coordinator"):
        attach_fingerprints(df, fitted_fingerprinter, lag=1)


# ------------------------------------------------------- Layer 2 integration


def test_layer2_respects_custom_feature_columns(fitted_fingerprinter):
    """Layer2Model must use the feature_columns param at both fit and predict
    time — not the module-level FEATURE_COLUMNS constant. If anyone reverts
    that, downstream Layer 1+2 integration silently ignores the fingerprint
    columns and we lose the entire point of Layer 1."""
    cfg = load_layer2_config()
    cfg["model"]["n_estimators"] = 20
    cfg["model"]["early_stopping_rounds"] = 5
    cfg["model"]["max_depth"] = 3

    rng = np.random.default_rng(0)
    rows = []
    for _ in range(500):
        label = "run" if rng.random() < 0.5 else "quick_game"
        row = {col: 0.0 for col in FEATURE_COLUMNS}
        row.update({
            "down": 1.0, "ydstogo": 10.0,
            "season": 2023, "game_id": "g", "play_id": float(len(rows)),
            "posteam": "KC", "offensive_coordinator": "Coach",
            "play_concept": label,
            # Custom-only feature that carries the signal:
            "custom_signal": 1.0 if label == "run" else 0.0,
        })
        rows.append(row)
    df = pd.DataFrame(rows)

    custom_cols = FEATURE_COLUMNS + ("custom_signal",)
    model = Layer2Model(config=cfg, feature_columns=custom_cols).fit(df, df)

    assert tuple(model.booster.feature_names) == custom_cols
    # Sanity: the model should have learned the cheat feature perfectly.
    acc = (model.predict(df) == df["play_concept"].to_numpy()).mean()
    assert acc >= 0.95
