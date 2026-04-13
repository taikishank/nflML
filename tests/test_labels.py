"""Unit tests for play-concept label derivation.

Feature engineering is where silent bugs corrupt training, so this is the
highest-priority test module in the repo. Every branch of the priority ladder
in ``add_play_concept`` has at least one positive test.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.features.labels import LABELS, add_play_concept


def _row(**kwargs) -> dict:
    """Build a PBP-ish row with sensible defaults; override via kwargs."""
    base = {
        "play_type": "pass",
        "qb_dropback": 1,
        "qb_scramble": 0,
        "pass_length": "short",
        "air_yards": 5.0,
        "is_play_action": False,
        "is_screen_pass": False,
        "is_rpo": False,
    }
    base.update(kwargs)
    return base


def _label(**kwargs) -> str | None:
    df = pd.DataFrame([_row(**kwargs)])
    out = add_play_concept(df)["play_concept"].iloc[0]
    return None if pd.isna(out) else out


# ---------------------------------------------------------------- positive cases


def test_designed_run_labeled_run():
    assert _label(play_type="run", qb_dropback=0, air_yards=np.nan) == "run"


def test_short_dropback_pass_labeled_quick_game():
    assert _label(air_yards=4.0) == "quick_game"


def test_deep_dropback_pass_labeled_deep_shot():
    assert _label(air_yards=25.0, pass_length="deep") == "deep_shot"


def test_deep_via_pass_length_only():
    # air_yards missing but pass_length marks it deep — still deep_shot.
    assert _label(pass_length="deep", air_yards=np.nan) == "deep_shot"


def test_play_action_labeled_play_action():
    assert _label(is_play_action=True, air_yards=8.0) == "play_action"


def test_screen_labeled_screen():
    assert _label(is_screen_pass=True, air_yards=-1.0) == "screen"


def test_rpo_on_pass_play_labeled_rpo():
    assert _label(is_rpo=True, air_yards=3.0) == "rpo"


def test_rpo_on_run_play_labeled_rpo():
    # When an RPO resolves to a handoff, play_type is "run" but the concept
    # is still RPO — the pre-snap design is what matters.
    assert _label(play_type="run", qb_dropback=0, is_rpo=True, air_yards=np.nan) == "rpo"


# ------------------------------------------------------------------ priority


def test_play_action_beats_deep_shot():
    assert _label(is_play_action=True, air_yards=30.0, pass_length="deep") == "play_action"


def test_screen_beats_play_action():
    assert _label(is_play_action=True, is_screen_pass=True) == "screen"


def test_rpo_beats_everything():
    assert _label(
        is_rpo=True, is_screen_pass=True, is_play_action=True, air_yards=30.0
    ) == "rpo"


# ------------------------------------------------------------------ edge cases


def test_scramble_is_not_run():
    # Scrambles show up as play_type=run, qb_scramble=1 — pre-snap these were
    # dropback passes, so they belong in quick_game, not run.
    assert _label(play_type="run", qb_dropback=1, qb_scramble=1, air_yards=np.nan) == "quick_game"


def test_sack_with_nan_air_yards_is_quick_game():
    assert _label(play_type="pass", qb_dropback=1, air_yards=np.nan) == "quick_game"


def test_non_offensive_play_is_na():
    # Kickoffs/punts/FGs have play_type that's neither run nor pass, and
    # qb_dropback=0. They should fall through to NA and get dropped upstream.
    assert _label(play_type="kickoff", qb_dropback=0, air_yards=np.nan) is None


def test_kneel_is_na():
    assert _label(play_type="qb_kneel", qb_dropback=0, air_yards=np.nan) is None


def test_nan_ftn_flags_treated_as_false():
    # Some plays within FTN seasons may lack charting; NaN flags must not
    # propagate as True or crash the label pipeline.
    assert _label(is_play_action=np.nan, is_screen_pass=np.nan, is_rpo=np.nan) == "quick_game"


# -------------------------------------------------------------- label inventory


def test_all_labels_produced_by_at_least_one_row():
    rows = [
        _row(play_type="run", qb_dropback=0, air_yards=np.nan),                    # run
        _row(is_screen_pass=True),                                                  # screen
        _row(is_play_action=True),                                                  # play_action
        _row(is_rpo=True),                                                          # rpo
        _row(air_yards=30.0, pass_length="deep"),                                   # deep_shot
        _row(air_yards=5.0),                                                        # quick_game
    ]
    df = pd.DataFrame(rows)
    produced = set(add_play_concept(df)["play_concept"])
    assert produced == set(LABELS)


def test_labels_tuple_has_no_duplicates():
    assert len(LABELS) == len(set(LABELS))
