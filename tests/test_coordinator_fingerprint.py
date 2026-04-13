"""Tests for Layer 1 coordinator fingerprinting.

Covers both the raw tendency vector construction and the PCA embedding.
Tendency construction is a feature-engineering layer, so per the brief it
gets exhaustive unit tests. PCA is a thin deterministic wrapper and gets
behavioral tests only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.features.coordinators import (
    CoordinatorFingerprinter,
    build_tendency_vectors,
    tendency_feature_columns,
)
from src.features.labels import LABELS


# ----------------------------------------------------------------- fixtures


def _play(coord: str, season: int, concept: str, **kwargs) -> dict:
    """Minimal labeled-PBP row with every column build_tendency_vectors reads."""
    base = {
        "offensive_coordinator": coord,
        "season": season,
        "play_concept": concept,
        "down": 1,
        "ydstogo": 10,
        "yardline_100": 50,
        "shotgun": 0,
        "no_huddle": 0,
        "qb_dropback": 0 if concept == "run" else 1,
    }
    base.update(kwargs)
    return base


def _make_coord(coord: str, season: int, concepts: list[str], **row_kwargs) -> list[dict]:
    """Inflate a concept list into full rows for a single coord-season."""
    return [_play(coord, season, c, **row_kwargs) for c in concepts]


# ------------------------------------------------------- build_tendency_vectors


def test_build_returns_one_row_per_coord_season():
    rows = (
        _make_coord("A", 2023, ["run"] * 200)
        + _make_coord("A", 2024, ["run"] * 200)
        + _make_coord("B", 2023, ["quick_game"] * 200)
    )
    out = build_tendency_vectors(pd.DataFrame(rows), min_plays=100)
    assert len(out) == 3
    assert set(zip(out["offensive_coordinator"], out["season"])) == {
        ("A", 2023), ("A", 2024), ("B", 2023),
    }


def test_min_plays_drops_undersized_coordinators():
    rows = (
        _make_coord("A", 2023, ["run"] * 199)   # below threshold
        + _make_coord("B", 2023, ["run"] * 200) # at threshold
    )
    out = build_tendency_vectors(pd.DataFrame(rows), min_plays=200)
    assert list(out["offensive_coordinator"]) == ["B"]


def test_overall_concept_shares_sum_to_one():
    rows = _make_coord(
        "A", 2023,
        ["run"] * 100 + ["quick_game"] * 60 + ["play_action"] * 40,
    )
    out = build_tendency_vectors(pd.DataFrame(rows), min_plays=10)
    share_cols = [f"share_{lbl}" for lbl in LABELS]
    assert out[share_cols].sum(axis=1).iloc[0] == pytest.approx(1.0)
    assert out["share_run"].iloc[0] == pytest.approx(0.5)
    assert out["share_quick_game"].iloc[0] == pytest.approx(0.3)
    assert out["share_play_action"].iloc[0] == pytest.approx(0.2)


def test_by_down_shares_are_computed_per_down():
    # 1st down: all run; 3rd down: all quick_game.
    rows = (
        _make_coord("A", 2023, ["run"] * 100, down=1)
        + _make_coord("A", 2023, ["quick_game"] * 100, down=3)
    )
    out = build_tendency_vectors(pd.DataFrame(rows), min_plays=10)
    assert out["share_d1_run"].iloc[0] == pytest.approx(1.0)
    assert out["share_d1_quick_game"].iloc[0] == pytest.approx(0.0)
    assert out["share_d3_quick_game"].iloc[0] == pytest.approx(1.0)
    assert out["share_d3_run"].iloc[0] == pytest.approx(0.0)


def test_by_down_unobserved_down_is_zero_not_nan():
    # Only 1st downs — 2nd/3rd/4th down features must not be NaN.
    rows = _make_coord("A", 2023, ["run"] * 100, down=1)
    out = build_tendency_vectors(pd.DataFrame(rows), min_plays=10)
    for down in (2, 3, 4):
        for lbl in LABELS:
            assert out[f"share_d{down}_{lbl}"].iloc[0] == 0.0
    assert not out.isna().any().any()


def test_formation_rates():
    rows = _make_coord("A", 2023, ["quick_game"] * 100, shotgun=1)
    rows += _make_coord("A", 2023, ["run"] * 100, shotgun=0)
    df = pd.DataFrame(rows)
    df.loc[:49, "no_huddle"] = 1  # 25% no-huddle
    out = build_tendency_vectors(df, min_plays=10)
    assert out["shotgun_rate"].iloc[0] == pytest.approx(0.5)
    assert out["no_huddle_rate"].iloc[0] == pytest.approx(0.25)


def test_conditional_rates_use_correct_denominator():
    # 50 screens among 100 dropbacks; no screens outside dropbacks.
    rows = (
        _make_coord("A", 2023, ["screen"] * 50, qb_dropback=1)
        + _make_coord("A", 2023, ["quick_game"] * 50, qb_dropback=1)
        + _make_coord("A", 2023, ["run"] * 100, qb_dropback=0)
    )
    out = build_tendency_vectors(pd.DataFrame(rows), min_plays=10)
    # screen_rate_dropback should be 50/100 = 0.5, NOT 50/200 = 0.25.
    assert out["screen_rate_dropback"].iloc[0] == pytest.approx(0.5)
    # overall screen share is 50/200 = 0.25.
    assert out["share_screen"].iloc[0] == pytest.approx(0.25)


def test_red_zone_run_rate_conditions_on_field_position():
    rows = (
        _make_coord("A", 2023, ["run"] * 20, yardline_100=10)    # red zone, run
        + _make_coord("A", 2023, ["quick_game"] * 10, yardline_100=10)  # red zone, pass
        + _make_coord("A", 2023, ["run"] * 200, yardline_100=75)  # midfield, run
    )
    out = build_tendency_vectors(pd.DataFrame(rows), min_plays=10)
    # Red zone only: 20 runs / 30 total = 0.667. Midfield plays must not dilute.
    assert out["red_zone_run_rate"].iloc[0] == pytest.approx(20 / 30)


def test_null_down_rows_are_dropped():
    rows = _make_coord("A", 2023, ["run"] * 100)
    rows.append(_play("A", 2023, "run", down=np.nan))
    out = build_tendency_vectors(pd.DataFrame(rows), min_plays=10)
    assert out["n_plays"].iloc[0] == 100


def test_tendency_feature_columns_excludes_keys():
    rows = _make_coord("A", 2023, ["run"] * 100)
    out = build_tendency_vectors(pd.DataFrame(rows), min_plays=10)
    cols = tendency_feature_columns(out)
    assert "offensive_coordinator" not in cols
    assert "season" not in cols
    assert "n_plays" not in cols
    # 6 overall + 24 by-down + 2 formation + 4 conditional = 36.
    assert len(cols) == 36


# ----------------------------------------------------- CoordinatorFingerprinter


def _tendency_frame(n_coords: int = 20, seed: int = 0) -> pd.DataFrame:
    """Synthetic tendency table with real signal for PCA to find.

    Half the coordinators are "run-heavy", half are "pass-heavy" — PC1 should
    cleanly separate the two groups.
    """
    rng = np.random.default_rng(seed)
    all_rows: list[dict] = []
    for i in range(n_coords):
        heavy_run = i < n_coords // 2
        if heavy_run:
            concepts = (["run"] * 140 + ["quick_game"] * 40 + ["play_action"] * 20)
        else:
            concepts = (["quick_game"] * 120 + ["play_action"] * 40 + ["run"] * 40)
        rng.shuffle(concepts)
        all_rows.extend(_make_coord(f"coord_{i}", 2023, concepts))
    return build_tendency_vectors(pd.DataFrame(all_rows), min_plays=10)


def test_fit_produces_expected_shape():
    tend = _tendency_frame(n_coords=20)
    fp = CoordinatorFingerprinter(n_components=4).fit(tend)
    assert fp.fingerprints.shape == (20, 4 + 2)  # 4 fp cols + coord + season
    assert fp.embedding_columns == ["fp_0", "fp_1", "fp_2", "fp_3"]


def test_fit_is_deterministic():
    tend = _tendency_frame(n_coords=20)
    a = CoordinatorFingerprinter(n_components=4, random_state=42).fit(tend)
    b = CoordinatorFingerprinter(n_components=4, random_state=42).fit(tend)
    np.testing.assert_allclose(
        a.fingerprints[a.embedding_columns].to_numpy(),
        b.fingerprints[b.embedding_columns].to_numpy(),
    )


def test_lookup_known_coordinator_returns_nonzero():
    tend = _tendency_frame(n_coords=20)
    fp = CoordinatorFingerprinter(n_components=4).fit(tend)
    vec = fp.lookup("coord_0", 2023)
    assert vec.shape == (4,)
    assert not np.allclose(vec, 0.0), "known coordinator should not have zero embedding"


def test_lookup_unknown_returns_zero_vector():
    tend = _tendency_frame(n_coords=20)
    fp = CoordinatorFingerprinter(n_components=4).fit(tend)
    vec = fp.lookup("nonexistent coach", 2023)
    assert vec.shape == (4,)
    assert np.allclose(vec, 0.0)


def test_pca_separates_engineered_groups_on_pc1():
    """If PC1 doesn't distinguish run-heavy from pass-heavy synthetic coaches,
    the fingerprinter isn't learning anything useful."""
    tend = _tendency_frame(n_coords=20, seed=0)
    fp = CoordinatorFingerprinter(n_components=4).fit(tend)

    run_heavy_pc1 = fp.fingerprints.iloc[:10]["fp_0"].to_numpy()
    pass_heavy_pc1 = fp.fingerprints.iloc[10:]["fp_0"].to_numpy()
    # Means should be clearly on opposite sides of zero.
    assert run_heavy_pc1.mean() * pass_heavy_pc1.mean() < 0, (
        "PC1 failed to separate run-heavy vs pass-heavy groups"
    )
    # And PC1 alone should capture substantial variance.
    assert fp.explained_variance_ratio[0] > 0.5


def test_fit_rejects_too_few_rows():
    tend = _tendency_frame(n_coords=3)
    with pytest.raises(ValueError, match="cannot fit"):
        CoordinatorFingerprinter(n_components=8).fit(tend)
