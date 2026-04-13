"""Pre-snap situational features for Layer 2.

Scope (tiers A+B from the design doc):
  A. Pure game state  — down, distance, field position, clock, score, timeouts,
                        week, home/away, goal-to-go/red-zone/two-minute flags.
  B. PBP pre-snap formation — shotgun, no_huddle.

Explicitly excluded:
  • Anything describing the outcome of the current play (play_type, air_yards,
    yards_gained, epa, complete_pass, touchdown, ...). These are the silent
    leak vectors the brief warns about.
  • FTN alignment charting (n_defense_box, is_motion, etc). Predictive but
    never available in real-time inference; using them would make the model
    look better in eval than it can ever be in production.
  • FTN alignment charting is still excluded.

Prior-play history (``drive_play_idx``, ``prev_play_was_pass``,
``drive_epa_so_far``) is derived by ``src.features.history`` and attached
inside ``build_features``. Those three columns are pre-snap-legitimate even
though their *input* columns (``qb_dropback``, ``epa``) are post-snap — the
shift/cumsum logic strictly looks at PRIOR plays. See that module's tests.

This module is the most test-critical layer in the repo. Every derived column
has a dedicated unit test in ``tests/test_situational.py``. Do not add a
feature without adding a test first.
"""

from __future__ import annotations

import re

import pandas as pd

from .history import HISTORY_COLUMNS, add_history_features

# Columns passed through from PBP verbatim. These are guaranteed pre-snap and
# present in the cached labeled dataset (verified non-null for FTN-era PBP,
# except ``down`` which has ~500 nulls that callers must drop upstream).
_PASSTHROUGH_NUMERIC: tuple[str, ...] = (
    "down",
    "ydstogo",
    "yardline_100",
    "qtr",
    "half_seconds_remaining",
    "game_seconds_remaining",
    "score_differential",
    "posteam_timeouts_remaining",
    "defteam_timeouts_remaining",
    "week",
    "shotgun",       # tier B
    "no_huddle",     # tier B
    "goal_to_go",
)

# Columns preserved for splitting/joining/evaluation but not fed to the model.
_META_COLUMNS: tuple[str, ...] = (
    "season",
    "game_id",
    "play_id",
    "posteam",
    "play_concept",
    # Needed by Layer 1 integration so attach_fingerprints can key on it
    # without a second join back to the labeled frame.
    "offensive_coordinator",
)

# Canonical feature order, used by the model to lock column positions.
FEATURE_COLUMNS: tuple[str, ...] = (
    *_PASSTHROUGH_NUMERIC,
    "is_red_zone",
    "is_two_minute",
    "is_home",
    # score × clock interaction features
    "score_margin_pressure",
    "is_large_deficit",
    "is_large_lead",
    # distance / field-position ordinal buckets
    "ydstogo_bucket",
    "field_zone",
    *HISTORY_COLUMNS,
    "personnel_grouping",
    # drive × score interaction — screens cluster on early-drive negative-score
    # situations; this product gives the tree a single split point for that
    # joint condition rather than requiring a cross-product of two splits.
    "drive_play_score_interaction",
    # defensive personnel — DB count identifies base (4), nickel (5), dime (6),
    # quarter (7+).  Pre-snap observable: the quarterback can see it at the line.
    "defense_db_count",
)


# --------------------------------------------------------------------- derived


def is_red_zone(yardline_100: pd.Series) -> pd.Series:
    """1 when the offense is snapping from inside the opponent 20.

    ``yardline_100`` is distance to the opponent's end zone, so red zone is
    the closed interval [1, 20]. Yardline 0 is a touchdown (impossible at
    snap) and values > 20 are outside.
    """
    return ((yardline_100 >= 1) & (yardline_100 <= 20)).astype("int8")


def is_two_minute(half_seconds_remaining: pd.Series) -> pd.Series:
    """1 when inside the two-minute warning of the current half.

    The two-minute drill changes play-calling dramatically (tempo, clock
    management, sideline routes), so this is treated as a first-class feature
    rather than leaving the model to discover it from raw seconds.
    """
    return (half_seconds_remaining <= 120).astype("int8")


def is_home(posteam: pd.Series, home_team: pd.Series) -> pd.Series:
    """1 when the offensive team is the home team on this snap."""
    return (posteam == home_team).astype("int8")


def score_margin_pressure(
    score_differential: pd.Series,
    game_seconds_remaining: pd.Series,
) -> pd.Series:
    """Score differential weighted by how late in the game it is.

    ``score_differential * (1 - game_seconds_remaining / 3600)``

    Near zero early in the game (the weight is ~0) and at full magnitude in
    the fourth quarter.  Negative values mean the offense is trailing late —
    the situation that most reliably forces passing — while positive values
    mean they lead late and can run clock.  Captures the two-minute-drill
    *plus* the general garbage-time / protect-the-lead behaviour that a raw
    score differential and a raw clock feature cannot jointly encode as well.
    """
    weight = 1.0 - game_seconds_remaining.clip(lower=0.0) / 3600.0
    return (score_differential * weight).astype("float32")


def is_large_deficit(score_differential: pd.Series) -> pd.Series:
    """1 when the offense trails by 14 or more points (must-pass territory)."""
    return (score_differential <= -14).astype("int8")


def is_large_lead(score_differential: pd.Series) -> pd.Series:
    """1 when the offense leads by 14 or more points (clock-kill territory)."""
    return (score_differential >= 14).astype("int8")


def ydstogo_bucket(ydstogo: pd.Series) -> pd.Series:
    """Ordinal distance bucket: 0 = short (1–3 yds), 1 = medium (4–7), 2 = long (8+).

    Provides an explicit signal for the short/medium/long boundary that
    XGBoost tends to find on its own from ``ydstogo`` but may need many
    splits to represent cleanly.
    """
    bucket = pd.Series(2, index=ydstogo.index, dtype="int8")
    bucket[ydstogo <= 7] = 1
    bucket[ydstogo <= 3] = 0
    return bucket


def field_zone(yardline_100: pd.Series) -> pd.Series:
    """Ordinal field position zone.

    0 = own half (yardline_100 > 50)
    1 = opponent territory outside red zone (21–50)
    2 = red zone (1–20)

    Complements ``is_red_zone`` with a richer three-way split and provides
    the field-position axis for the down × distance × field-position
    interaction that the brief identifies as a meaningful predictor.
    """
    zone = pd.Series(0, index=yardline_100.index, dtype="int8")
    zone[yardline_100 <= 50] = 1
    zone[yardline_100 <= 20] = 2
    return zone


def drive_play_score_interaction(
    drive_play_idx: pd.Series,
    score_differential: pd.Series,
) -> pd.Series:
    """Product of drive play index and score differential.

    Screens cluster on early-drive (low ``drive_play_idx``), negative-score
    situations (negative ``score_differential``).  The product encodes both
    dimensions jointly:

    * Early drive + trailing  → large negative value (high screen likelihood)
    * Late drive              → any sign, but drive_play_idx dominates magnitude
    * Leading late            → large positive value (clock-kill territory)

    A single split on this product can separate early-drive-trailing from all
    other situations, whereas the tree would otherwise need two independent
    splits on the individual columns plus their interaction.
    """
    return (drive_play_idx * score_differential).astype("float32")


_PERSONNEL_RE = re.compile(r"(\d+)\s*RB.*?(\d+)\s*TE", re.IGNORECASE)
_DEFENSE_DB_RE = re.compile(r"(\d+)\s*DB", re.IGNORECASE)


def personnel_grouping(offense_personnel: pd.Series) -> pd.Series:
    """Encode the personnel grouping string as an int8 (RB_count * 10 + TE_count).

    Standard NFL groupings use a two-digit code where the first digit is the
    number of running backs and the second is the number of tight ends:
    ``11`` = 1 RB + 1 TE (most common), ``12`` = 1 RB + 2 TE, ``21`` = 2 RB
    + 1 TE, etc.  Rare groupings (e.g. 4 RBs) are capped at 3 per position
    so the code stays in the int8 range.

    Rows where ``offense_personnel`` is null (no participation record for that
    play, or pre-FTN era) are encoded as ``-1`` so the model can distinguish
    "not charted" from a genuine 0-RB look.
    """

    def _parse(s: str | None) -> int:
        if s is None or (isinstance(s, float)):  # catches NaN
            return -1
        m = _PERSONNEL_RE.search(s)
        if m is None:
            return -1
        rb = min(int(m.group(1)), 3)
        te = min(int(m.group(2)), 3)
        return rb * 10 + te

    return offense_personnel.map(_parse).astype("int8")


def defense_db_count(defense_personnel: pd.Series) -> pd.Series:
    """Number of defensive backs on the field, -1 if unavailable.

    Encodes defensive formation depth:
    - 4 DB → base defense (4-3 or 3-4)
    - 5 DB → nickel (most common on passing downs)
    - 6 DB → dime
    - 7+ DB → quarter / prevent (capped at 9 to stay in int8 range)

    This is purely pre-snap — the quarterback can count DBs at the line.
    The DB count is a strong pre-snap cue for screens (nickel/dime align
    wide, leaving fewer defenders in the box) and RPOs (base alignment
    keeps linebackers in run responsibility).

    Rows where ``defense_personnel`` is null receive -1 so the model can
    distinguish "not charted" from a genuine reading.
    """

    def _parse(s: str | None) -> int:
        if s is None or isinstance(s, float):
            return -1
        m = _DEFENSE_DB_RE.search(s)
        if m is None:
            return -1
        return min(int(m.group(1)), 9)

    return defense_personnel.map(_parse).astype("int8")


# ------------------------------------------------------------------- pipeline


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Project a labeled PBP frame down to model features + split metadata.

    Parameters
    ----------
    df : pd.DataFrame
        Rows from ``data/cache/labeled_plays.parquet`` (or equivalent). Must
        contain every column in ``_PASSTHROUGH_NUMERIC``, ``_META_COLUMNS``,
        and ``home_team``. Rows with null ``down`` are dropped silently —
        callers that care should filter upstream.

    Returns
    -------
    pd.DataFrame
        Exactly ``FEATURE_COLUMNS + _META_COLUMNS``, no more and no less.
        The explicit column-set assertion below is the trip-wire against
        accidentally adding a post-snap column to the feature pipeline.
    """
    df = df.dropna(subset=["down"]).copy()

    # History features are computed AFTER dropping null-down rows so the
    # drive play index counts only real offensive snaps. The function sorts
    # by (game_id, fixed_drive, play_id) internally.
    df = add_history_features(df)

    out = pd.DataFrame(index=df.index)

    for col in _PASSTHROUGH_NUMERIC:
        out[col] = df[col]

    out["is_red_zone"] = is_red_zone(df["yardline_100"])
    out["is_two_minute"] = is_two_minute(df["half_seconds_remaining"])
    out["is_home"] = is_home(df["posteam"], df["home_team"])

    # score × clock interaction features
    out["score_margin_pressure"] = score_margin_pressure(
        df["score_differential"], df["game_seconds_remaining"]
    )
    out["is_large_deficit"] = is_large_deficit(df["score_differential"])
    out["is_large_lead"] = is_large_lead(df["score_differential"])

    # distance / field-position ordinal buckets
    out["ydstogo_bucket"] = ydstogo_bucket(df["ydstogo"])
    out["field_zone"] = field_zone(df["yardline_100"])

    for col in HISTORY_COLUMNS:
        out[col] = df[col]

    out["drive_play_score_interaction"] = drive_play_score_interaction(
        df["drive_play_idx"], df["score_differential"]
    )

    # personnel_grouping requires offense_personnel from the participation join.
    # If the column is absent (e.g. a test fixture that predates the join), fill
    # with None so personnel_grouping produces all -1s rather than KeyError.
    personnel_col = df["offense_personnel"] if "offense_personnel" in df.columns else pd.Series(
        [None] * len(df), index=df.index, dtype=object
    )
    out["personnel_grouping"] = personnel_grouping(personnel_col)

    # defense_db_count requires defense_personnel from the participation join.
    defense_col = df["defense_personnel"] if "defense_personnel" in df.columns else pd.Series(
        [None] * len(df), index=df.index, dtype=object
    )
    out["defense_db_count"] = defense_db_count(defense_col)

    for col in _META_COLUMNS:
        out[col] = df[col].to_numpy()

    # Lock column order and guarantee no stray columns crept in. If this
    # assertion ever fires, someone added a feature without updating
    # FEATURE_COLUMNS — which is exactly when post-snap leakage happens.
    expected = set(FEATURE_COLUMNS) | set(_META_COLUMNS)
    assert set(out.columns) == expected, (
        f"feature set drift: "
        f"extra={set(out.columns) - expected}, missing={expected - set(out.columns)}"
    )

    return out[[*FEATURE_COLUMNS, *_META_COLUMNS]]
