"""Unit tests for prior-play history features.

The critical properties, in order of how bad the bug would be:
  1. No cross-game bleed. Plays from game A must never influence features
     on plays from game B.
  2. No cross-drive bleed. A drive is the unit of scoping; history must
     reset at every new drive.
  3. Halftime behavior is handled for free by ``fixed_drive``, but we test
     it explicitly so a future refactor to a different drive key can't
     silently break it.
  4. First play of a drive has all-zero history (the natural initial state).
  5. The current play's EPA is NEVER included in ``drive_epa_so_far`` —
     that would be a post-snap leak.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.features.history import HISTORY_COLUMNS, add_history_features


def _row(**kwargs) -> dict:
    base = {
        "game_id": "2023_05_KC_DEN",
        "fixed_drive": 1.0,
        "play_id": 100.0,
        "qb_dropback": 0.0,
        "epa": 0.0,
    }
    base.update(kwargs)
    return base


def _frame(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ schema basics


def test_add_history_features_returns_three_columns():
    df = _frame([_row()])
    out = add_history_features(df)
    for col in HISTORY_COLUMNS:
        assert col in out.columns


def test_add_history_features_errors_on_missing_input_columns():
    df = pd.DataFrame([{"game_id": "g", "play_id": 1, "fixed_drive": 1}])
    with pytest.raises(ValueError, match="missing required columns"):
        add_history_features(df)


# ---------------------------------------------------------------- drive_play_idx


def test_drive_play_idx_first_play_is_zero():
    df = _frame([_row(play_id=10.0)])
    out = add_history_features(df)
    assert out["drive_play_idx"].iloc[0] == 0


def test_drive_play_idx_increments_within_drive():
    df = _frame([
        _row(play_id=10.0),
        _row(play_id=20.0),
        _row(play_id=30.0),
    ])
    out = add_history_features(df).reset_index(drop=True)
    assert out["drive_play_idx"].tolist() == [0, 1, 2]


def test_drive_play_idx_resets_on_new_drive():
    df = _frame([
        _row(play_id=10.0, fixed_drive=1.0),
        _row(play_id=20.0, fixed_drive=1.0),
        _row(play_id=30.0, fixed_drive=2.0),
        _row(play_id=40.0, fixed_drive=2.0),
    ])
    out = add_history_features(df).reset_index(drop=True)
    assert out["drive_play_idx"].tolist() == [0, 1, 0, 1]


def test_drive_play_idx_ignores_input_row_order():
    # Plays arrive out of order; the module must sort by play_id before
    # computing indices, otherwise a shuffled parquet read would corrupt
    # the entire feature column.
    df = _frame([
        _row(play_id=30.0),
        _row(play_id=10.0),
        _row(play_id=20.0),
    ])
    out = add_history_features(df)
    # After sorting by play_id within the drive, idx should match play_id rank.
    by_play = out.set_index("play_id")["drive_play_idx"]
    assert by_play.loc[10.0] == 0
    assert by_play.loc[20.0] == 1
    assert by_play.loc[30.0] == 2


# -------------------------------------------------------------- prev_play_was_pass


def test_prev_play_was_pass_is_zero_on_first_play():
    df = _frame([_row(play_id=10.0, qb_dropback=1.0)])
    out = add_history_features(df)
    # Even if THIS play is a dropback, prev_play_was_pass is about the
    # PRIOR play, and there isn't one — so it must be 0.
    assert out["prev_play_was_pass"].iloc[0] == 0


def test_prev_play_was_pass_reflects_prior_play_in_same_drive():
    df = _frame([
        _row(play_id=10.0, qb_dropback=1.0),  # pass
        _row(play_id=20.0, qb_dropback=0.0),  # run, should see prev=1
        _row(play_id=30.0, qb_dropback=0.0),  # run, should see prev=0
    ])
    out = add_history_features(df).reset_index(drop=True)
    assert out["prev_play_was_pass"].tolist() == [0, 1, 0]


def test_prev_play_was_pass_resets_across_drives():
    # Drive 1 ends on a pass; drive 2's first play must still see prev=0.
    df = _frame([
        _row(play_id=10.0, fixed_drive=1.0, qb_dropback=1.0),
        _row(play_id=20.0, fixed_drive=2.0, qb_dropback=0.0),
    ])
    out = add_history_features(df).reset_index(drop=True)
    assert out["prev_play_was_pass"].tolist() == [0, 0]


# ---------------------------------------------------------------- drive_epa_so_far


def test_drive_epa_so_far_is_zero_on_first_play():
    df = _frame([_row(play_id=10.0, epa=0.75)])
    out = add_history_features(df)
    assert out["drive_epa_so_far"].iloc[0] == pytest.approx(0.0)


def test_drive_epa_so_far_excludes_current_play():
    """The most important correctness test in this file.

    If ``drive_epa_so_far`` included the current play's EPA, it would be a
    post-snap leak — the model would learn "big positive EPA on this play =
    it worked" and silently inflate eval metrics. This test guards that.
    """
    df = _frame([
        _row(play_id=10.0, epa=0.5),
        _row(play_id=20.0, epa=0.3),
        _row(play_id=30.0, epa=-0.2),
    ])
    out = add_history_features(df).reset_index(drop=True)
    # Play 1: no prior plays -> 0.
    # Play 2: prior = 0.5.
    # Play 3: prior = 0.5 + 0.3 = 0.8.
    assert out["drive_epa_so_far"].tolist() == pytest.approx([0.0, 0.5, 0.8])


def test_drive_epa_so_far_resets_on_new_drive():
    df = _frame([
        _row(play_id=10.0, fixed_drive=1.0, epa=1.0),
        _row(play_id=20.0, fixed_drive=1.0, epa=1.0),
        _row(play_id=30.0, fixed_drive=2.0, epa=5.0),  # fresh drive, prior=0
        _row(play_id=40.0, fixed_drive=2.0, epa=0.0),  # prior=5.0
    ])
    out = add_history_features(df).reset_index(drop=True)
    assert out["drive_epa_so_far"].tolist() == pytest.approx([0.0, 1.0, 0.0, 5.0])


# ------------------------------------------------------------ no-cross-game bleed


def test_no_cross_game_bleed():
    """If game A and game B happen to share fixed_drive=1, they must not mix.

    This is the failure mode that breaks everything silently: group by drive
    alone, forget to also key on game_id, and suddenly play 1 of game B
    inherits the EPA history of game A's opening drive. The test below
    constructs exactly that collision and asserts it doesn't happen.
    """
    df = _frame([
        _row(game_id="game_A", fixed_drive=1.0, play_id=10.0, qb_dropback=1.0, epa=2.0),
        _row(game_id="game_A", fixed_drive=1.0, play_id=20.0, qb_dropback=1.0, epa=3.0),
        _row(game_id="game_B", fixed_drive=1.0, play_id=5.0, qb_dropback=0.0, epa=0.0),
        _row(game_id="game_B", fixed_drive=1.0, play_id=15.0, qb_dropback=0.0, epa=0.0),
    ])
    out = add_history_features(df)
    b0 = out[(out["game_id"] == "game_B") & (out["play_id"] == 5.0)].iloc[0]
    b1 = out[(out["game_id"] == "game_B") & (out["play_id"] == 15.0)].iloc[0]
    # Game B's first play must have empty history even though game A has rich
    # history on the same (fixed_drive=1) key.
    assert b0["drive_play_idx"] == 0
    assert b0["prev_play_was_pass"] == 0
    assert b0["drive_epa_so_far"] == pytest.approx(0.0)
    # Game B's second play must reflect only game B's first play.
    assert b1["drive_play_idx"] == 1
    assert b1["prev_play_was_pass"] == 0
    assert b1["drive_epa_so_far"] == pytest.approx(0.0)


def test_halftime_reset_via_fixed_drive():
    """Drives don't span halftime; ``fixed_drive`` increments across halves.

    This test documents the reliance: we don't need to key on ``game_half``
    because ``fixed_drive`` already does it for us. If a future refactor
    swaps to a drive key that DOES span halves, this test will catch it.
    """
    df = _frame([
        # Last drive of first half
        _row(play_id=1000.0, fixed_drive=5.0, qb_dropback=1.0, epa=1.5),
        # First drive of second half — different fixed_drive, even though
        # the same team might be on offense again.
        _row(play_id=1010.0, fixed_drive=6.0, qb_dropback=0.0, epa=0.0),
    ])
    out = add_history_features(df).reset_index(drop=True)
    # The second-half opener must NOT see the last-first-half drive's
    # pass or EPA history.
    assert out.iloc[1]["drive_play_idx"] == 0
    assert out.iloc[1]["prev_play_was_pass"] == 0
    assert out.iloc[1]["drive_epa_so_far"] == pytest.approx(0.0)


def test_history_columns_dtypes():
    df = _frame([_row(), _row(play_id=200.0)])
    out = add_history_features(df)
    assert out["drive_play_idx"].dtype == np.int32
    assert out["prev_play_was_pass"].dtype == np.int8
    assert out["drive_epa_so_far"].dtype == np.float32
