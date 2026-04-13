"""Unit tests for pre-snap situational features.

Per the project brief, ``src/features`` is the tested layer — silent bugs
here corrupt training for every model downstream. Every derived feature has
a dedicated test, and the pipeline has a leak-prevention test that fails
loudly if a post-snap column ever sneaks into ``FEATURE_COLUMNS``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.features.situational import (
    FEATURE_COLUMNS,
    build_features,
    defense_db_count,
    drive_play_score_interaction,
    field_zone,
    is_home,
    is_large_deficit,
    is_large_lead,
    is_red_zone,
    is_two_minute,
    personnel_grouping,
    score_margin_pressure,
    ydstogo_bucket,
)


# ---------------------------------------------------------------------- helpers


def _pbp_row(**kwargs) -> dict:
    """Minimal PBP-shaped row with every column ``build_features`` reads."""
    base = {
        # passthrough numerics
        "down": 1.0,
        "ydstogo": 10.0,
        "yardline_100": 75.0,
        "qtr": 1.0,
        "half_seconds_remaining": 1800.0,
        "game_seconds_remaining": 3600.0,
        "score_differential": 0.0,
        "posteam_timeouts_remaining": 3.0,
        "defteam_timeouts_remaining": 3.0,
        "week": 5,
        "shotgun": 0.0,
        "no_huddle": 0.0,
        "goal_to_go": 0,
        # columns only used to derive features
        "home_team": "KC",
        # columns consumed by add_history_features (post-snap on the current
        # play, but only used for PRIOR-play lookups via shift/cumsum)
        "fixed_drive": 1.0,
        "qb_dropback": 0.0,
        "epa": 0.0,
        # metadata passthrough
        "season": 2023,
        "game_id": "2023_05_KC_DEN",
        "play_id": 123.0,
        "posteam": "KC",
        "play_concept": "run",
        "offensive_coordinator": "Andy Reid",
        "defense_personnel": "4 DL, 2 LB, 5 DB",
    }
    base.update(kwargs)
    return base


# --------------------------------------------------------------- derived: red zone


def test_red_zone_inside_twenty():
    s = pd.Series([1, 10, 20])
    assert is_red_zone(s).tolist() == [1, 1, 1]


def test_red_zone_outside_twenty():
    s = pd.Series([21, 50, 99])
    assert is_red_zone(s).tolist() == [0, 0, 0]


def test_red_zone_boundary():
    # 20 is in, 21 is out — boundaries are the place bugs hide.
    s = pd.Series([20, 21])
    assert is_red_zone(s).tolist() == [1, 0]


# ------------------------------------------------------------ derived: two-minute


def test_two_minute_inside():
    s = pd.Series([0, 60, 119, 120])
    assert is_two_minute(s).tolist() == [1, 1, 1, 1]


def test_two_minute_outside():
    s = pd.Series([121, 300, 1800])
    assert is_two_minute(s).tolist() == [0, 0, 0]


# ----------------------------------------------------------------- derived: home


def test_is_home_matches():
    posteam = pd.Series(["KC", "DEN", "KC"])
    home = pd.Series(["KC", "KC", "DEN"])
    assert is_home(posteam, home).tolist() == [1, 0, 0]


# -------------------------------------------------------------- pipeline: basics


def test_build_features_returns_exact_schema():
    df = pd.DataFrame([_pbp_row()])
    out = build_features(df)
    # Every feature column is present, no extras, no missing.
    assert set(out.columns) == set(FEATURE_COLUMNS) | {
        "season", "game_id", "play_id", "posteam", "play_concept",
        "offensive_coordinator",
    }
    # Canonical order is locked — downstream models rely on this.
    assert list(out.columns)[: len(FEATURE_COLUMNS)] == list(FEATURE_COLUMNS)


def test_build_features_preserves_row_count_when_down_present():
    df = pd.DataFrame([_pbp_row(), _pbp_row(down=3.0, ydstogo=5.0)])
    out = build_features(df)
    assert len(out) == 2


def test_build_features_drops_null_down_rows():
    df = pd.DataFrame([_pbp_row(), _pbp_row(down=np.nan)])
    out = build_features(df)
    assert len(out) == 1
    assert out["down"].iloc[0] == 1.0


def test_build_features_passes_through_numeric_values():
    row = _pbp_row(down=3.0, ydstogo=7.0, shotgun=1.0, no_huddle=1.0, week=12)
    out = build_features(pd.DataFrame([row]))
    assert out["down"].iloc[0] == 3.0
    assert out["ydstogo"].iloc[0] == 7.0
    assert out["shotgun"].iloc[0] == 1.0
    assert out["no_huddle"].iloc[0] == 1.0
    assert out["week"].iloc[0] == 12


def test_build_features_computes_derived_columns_together():
    row = _pbp_row(
        yardline_100=15.0,          # red zone
        half_seconds_remaining=90.0,  # two-minute
        posteam="KC",
        home_team="KC",             # home
    )
    out = build_features(pd.DataFrame([row]))
    assert out["is_red_zone"].iloc[0] == 1
    assert out["is_two_minute"].iloc[0] == 1
    assert out["is_home"].iloc[0] == 1


def test_build_features_preserves_metadata_for_splitting():
    row = _pbp_row(season=2025, game_id="2025_01_KC_BUF", play_id=42.0, posteam="KC")
    out = build_features(pd.DataFrame([row]))
    assert out["season"].iloc[0] == 2025
    assert out["game_id"].iloc[0] == "2025_01_KC_BUF"
    assert out["play_id"].iloc[0] == 42.0
    assert out["posteam"].iloc[0] == "KC"
    assert out["play_concept"].iloc[0] == "run"


# ------------------------------------------------- derived: score_margin_pressure


def test_score_margin_pressure_early_game_near_zero():
    # At kickoff (3600 seconds left) weight is 0 → result is 0 regardless of score.
    differential = pd.Series([-21.0, 0.0, 21.0])
    seconds = pd.Series([3600.0, 3600.0, 3600.0])
    result = score_margin_pressure(differential, seconds)
    assert (result.abs() < 1e-4).all()


def test_score_margin_pressure_late_trailing():
    # With 0 seconds left weight is 1 → result equals differential.
    differential = pd.Series([-14.0])
    seconds = pd.Series([0.0])
    result = score_margin_pressure(differential, seconds)
    assert abs(float(result.iloc[0]) - (-14.0)) < 1e-3


def test_score_margin_pressure_midgame():
    # Halftime: 1800 seconds left → weight = 0.5
    differential = pd.Series([10.0])
    seconds = pd.Series([1800.0])
    result = score_margin_pressure(differential, seconds)
    assert abs(float(result.iloc[0]) - 5.0) < 1e-3


def test_score_margin_pressure_clamps_negative_seconds():
    # game_seconds_remaining can sometimes be 0 or tiny negatives from overtime;
    # clip(lower=0) should prevent a weight > 1.
    differential = pd.Series([-7.0])
    seconds = pd.Series([-100.0])
    result = score_margin_pressure(differential, seconds)
    # weight = 1 - 0/3600 = 1, so result should be -7
    assert abs(float(result.iloc[0]) - (-7.0)) < 1e-3


# ------------------------------------------------------- derived: is_large_deficit


def test_is_large_deficit_flag():
    s = pd.Series([-21.0, -14.0, -13.0, 0.0, 7.0])
    assert is_large_deficit(s).tolist() == [1, 1, 0, 0, 0]


def test_is_large_lead_flag():
    s = pd.Series([21.0, 14.0, 13.0, 0.0, -7.0])
    assert is_large_lead(s).tolist() == [1, 1, 0, 0, 0]


# ------------------------------------------------------ derived: ydstogo_bucket


def test_ydstogo_bucket_short():
    s = pd.Series([1.0, 2.0, 3.0])
    assert ydstogo_bucket(s).tolist() == [0, 0, 0]


def test_ydstogo_bucket_medium():
    s = pd.Series([4.0, 5.0, 6.0, 7.0])
    assert ydstogo_bucket(s).tolist() == [1, 1, 1, 1]


def test_ydstogo_bucket_long():
    s = pd.Series([8.0, 10.0, 20.0])
    assert ydstogo_bucket(s).tolist() == [2, 2, 2]


def test_ydstogo_bucket_boundaries():
    s = pd.Series([3.0, 4.0, 7.0, 8.0])
    assert ydstogo_bucket(s).tolist() == [0, 1, 1, 2]


# -------------------------------------------------------- derived: field_zone


def test_field_zone_own_half():
    s = pd.Series([51.0, 75.0, 99.0])
    assert field_zone(s).tolist() == [0, 0, 0]


def test_field_zone_opponent_territory():
    s = pd.Series([21.0, 35.0, 50.0])
    assert field_zone(s).tolist() == [1, 1, 1]


def test_field_zone_red_zone():
    s = pd.Series([1.0, 10.0, 20.0])
    assert field_zone(s).tolist() == [2, 2, 2]


def test_field_zone_boundaries():
    s = pd.Series([50.0, 51.0, 20.0, 21.0])
    assert field_zone(s).tolist() == [1, 0, 2, 1]


# ---------------------------------------------------- derived: personnel_grouping


def test_personnel_grouping_standard_11():
    s = pd.Series(["1 RB, 1 TE, 3 WR"])
    assert personnel_grouping(s).tolist() == [11]


def test_personnel_grouping_standard_12():
    s = pd.Series(["1 RB, 2 TE, 2 WR"])
    assert personnel_grouping(s).tolist() == [12]


def test_personnel_grouping_standard_21():
    s = pd.Series(["2 RB, 1 TE, 2 WR"])
    assert personnel_grouping(s).tolist() == [21]


def test_personnel_grouping_null_returns_minus_one():
    s = pd.Series([None, float("nan")])
    assert personnel_grouping(s).tolist() == [-1, -1]


def test_personnel_grouping_caps_at_three_per_position():
    # 4 RBs → capped to 3; 4 TEs → capped to 3 → 33
    s = pd.Series(["4 RB, 4 TE, 0 WR"])
    assert personnel_grouping(s).tolist() == [33]


def test_personnel_grouping_case_insensitive():
    s = pd.Series(["1 rb, 1 te, 3 wr"])
    assert personnel_grouping(s).tolist() == [11]


def test_build_features_includes_personnel_grouping_from_column():
    row = _pbp_row(offense_personnel="1 RB, 1 TE, 3 WR")
    out = build_features(pd.DataFrame([row]))
    assert out["personnel_grouping"].iloc[0] == 11


def test_build_features_personnel_grouping_missing_column_gives_minus_one():
    # If offense_personnel is absent (pre-participation-join fixture), should
    # produce -1 without raising KeyError.
    row = _pbp_row()  # no offense_personnel key
    assert "offense_personnel" not in row
    out = build_features(pd.DataFrame([row]))
    assert out["personnel_grouping"].iloc[0] == -1


# ------------------------------------------- derived: defense_db_count


def test_defense_db_count_nickel():
    s = pd.Series(["4 DL, 2 LB, 5 DB"])
    assert defense_db_count(s).tolist() == [5]


def test_defense_db_count_base():
    s = pd.Series(["4 DL, 3 LB, 4 DB"])
    assert defense_db_count(s).tolist() == [4]


def test_defense_db_count_dime():
    s = pd.Series(["3 DL, 1 LB, 6 DB"])
    assert defense_db_count(s).tolist() == [6]


def test_defense_db_count_null_returns_minus_one():
    s = pd.Series([None, float("nan")])
    assert defense_db_count(s).tolist() == [-1, -1]


def test_defense_db_count_caps_at_nine():
    s = pd.Series(["2 DL, 0 LB, 10 DB"])
    assert defense_db_count(s).tolist() == [9]


def test_defense_db_count_case_insensitive():
    s = pd.Series(["4 dl, 2 lb, 5 db"])
    assert defense_db_count(s).tolist() == [5]


def test_build_features_includes_defense_db_count_from_column():
    row = _pbp_row(defense_personnel="4 DL, 2 LB, 5 DB")
    out = build_features(pd.DataFrame([row]))
    assert out["defense_db_count"].iloc[0] == 5


def test_build_features_defense_db_count_missing_column_gives_minus_one():
    row = _pbp_row()
    row.pop("defense_personnel", None)
    assert "defense_personnel" not in row
    out = build_features(pd.DataFrame([row]))
    assert out["defense_db_count"].iloc[0] == -1


# ----------------------------------------- derived: drive_play_score_interaction


def test_drive_play_score_interaction_early_trailing():
    # Early in drive (idx=0), trailing by 7 → 0 * -7 = 0.0
    idx = pd.Series([0, 1, 3])
    diff = pd.Series([-7.0, -7.0, -7.0])
    result = drive_play_score_interaction(idx, diff).tolist()
    assert result == pytest.approx([0.0, -7.0, -21.0])


def test_drive_play_score_interaction_leading():
    # Leading situations produce positive values
    idx = pd.Series([2])
    diff = pd.Series([14.0])
    result = drive_play_score_interaction(idx, diff).tolist()
    assert result == pytest.approx([28.0])


def test_drive_play_score_interaction_tied():
    # Tied game → always 0 regardless of drive position
    idx = pd.Series([0, 5, 10])
    diff = pd.Series([0.0, 0.0, 0.0])
    result = drive_play_score_interaction(idx, diff).tolist()
    assert result == pytest.approx([0.0, 0.0, 0.0])


def test_build_features_includes_drive_play_score_interaction():
    # Verify the column appears in build_features output with the correct value.
    # score_differential=7, drive_play_idx will be 0 for a single-play drive.
    row = _pbp_row(score_differential=7.0)
    out = build_features(pd.DataFrame([row]))
    assert "drive_play_score_interaction" in out.columns
    # drive_play_idx is 0 for the first (and only) play in the drive
    assert out["drive_play_score_interaction"].iloc[0] == pytest.approx(0.0)


# ---------------------------------------------------------------- leak prevention


# These are the columns the brief explicitly flags as post-snap leakage. If
# any of them ever land in FEATURE_COLUMNS, training silently gets perfect
# accuracy and we ship a model that can't work in real inference.
_LEAKY_COLUMNS = frozenset(
    {
        "play_type",
        "pass_length",
        "air_yards",
        "yards_gained",
        "epa",
        "complete_pass",
        "touchdown",
        "pass_touchdown",
        "rush_touchdown",
        "qb_dropback",
        "qb_scramble",
        "rushing_yards",
        "passing_yards",
        "is_play_action",
        "is_screen_pass",
        "is_rpo",
    }
)


def test_feature_columns_contains_no_post_snap_leakage():
    leaks = _LEAKY_COLUMNS & set(FEATURE_COLUMNS)
    assert not leaks, f"post-snap columns found in FEATURE_COLUMNS: {leaks}"


def test_build_features_output_contains_no_post_snap_leakage():
    row = _pbp_row()
    # Add leaky columns to the input to prove they are dropped, not passed through.
    row.update({col: 999 for col in _LEAKY_COLUMNS})
    out = build_features(pd.DataFrame([row]))
    leaks = _LEAKY_COLUMNS & set(out.columns)
    assert not leaks, f"post-snap columns leaked into output: {leaks}"
