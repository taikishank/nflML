"""Prior-play history features.

These are the tactical-context features Layer 1 was supposed to proxy for
and didn't (see HANDOFF §5.1, §11). Unlike coordinator identity, which is a
stylistic axis, prior-play history changes snap-to-snap with the game state
and carries the signal that actually drives screen/PA/RPO calls.

Columns added to the input frame:

  drive_play_idx       int32   — 0-indexed position of this play within the
                                 current offensive drive (0 = first snap).
  prev_play_was_pass   int8    — 1 if the immediately preceding play in this
                                 drive was a dropback, 0 otherwise (and 0 on
                                 the first play of the drive).
  drive_epa_so_far     float32 — cumulative EPA of all PRIOR plays in this
                                 drive (0.0 on the first play). Strictly
                                 excludes the current play's EPA, which
                                 would be a post-snap leak.

Scoping is ``(game_id, fixed_drive)``:
  • ``fixed_drive`` is the nflfastR column that handles halftime resets
    natively — drives do not span halves — so grouping on it gives the
    correct halftime-reset behavior for free.
  • Grouping on ``game_id`` isolates games, preventing cross-game bleed
    (the single most important correctness property of this module).

This module is deliberately a separate file from ``situational.py`` because
its inputs are post-snap columns on *prior* plays (``qb_dropback``, ``epa``),
which is a subtle kind of legitimate use that deserves its own tests. See
``tests/test_history.py`` — the no-cross-game and no-cross-drive bleed tests
are the ones that will catch a silent regression.
"""

from __future__ import annotations

import pandas as pd

HISTORY_COLUMNS: tuple[str, ...] = (
    "drive_play_idx",
    "prev_play_was_pass",
    "drive_epa_so_far",
)

_REQUIRED_INPUT_COLUMNS: frozenset[str] = frozenset(
    {"game_id", "fixed_drive", "play_id", "qb_dropback", "epa"}
)


def add_history_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``df`` with the three history columns appended.

    The frame is sorted by ``(game_id, fixed_drive, play_id)`` on the way in
    so the shift/cumsum operations see plays in chronological order. The
    returned frame preserves that sort — callers that need the original row
    order should reindex afterwards.
    """
    missing = _REQUIRED_INPUT_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(
            f"add_history_features missing required columns: {sorted(missing)}"
        )

    out = df.sort_values(["game_id", "fixed_drive", "play_id"]).copy()
    grp = out.groupby(["game_id", "fixed_drive"], sort=False)

    out["drive_play_idx"] = grp.cumcount().astype("int32")

    # prev_play_was_pass: shift qb_dropback by 1 within the drive. The first
    # play gets NaN from shift, which we map to 0 (no prior pass).
    prev_pass = grp["qb_dropback"].shift(1).fillna(0.0)
    out["prev_play_was_pass"] = (prev_pass > 0.5).astype("int8")

    # drive_epa_so_far: cumulative sum of PRIOR plays' EPA within the drive.
    # shift(1) before cumsum guarantees the current play is excluded — if we
    # did cumsum() - epa instead, a NaN epa on the current play would poison
    # the result.
    out["drive_epa_so_far"] = (
        grp["epa"]
        .transform(lambda s: s.shift(1).fillna(0.0).cumsum())
        .astype("float32")
    )

    return out
