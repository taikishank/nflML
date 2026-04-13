"""Fetch nflreadpy participation data and join personnel columns onto PBP.

``load_participation`` returns one row per play with personnel groupings from
Next Gen Stats.  We pull two columns:

- ``offense_personnel`` — string encoding of how many RBs, TEs, and WRs
  were on the field (e.g. "1 RB, 1 TE, 3 WR").
- ``defense_personnel`` — string encoding of how many DL, LBs, and DBs
  were on the field (e.g. "4 DL, 2 LB, 5 DB").  The DB count identifies
  base (4), nickel (5), dime (6), and quarter (7+) defenses — a pre-snap
  observable that strongly predicts screen and RPO calls.

Excluded: defenders_in_box, coverage type, pass routes, pressure —
either post-snap or FTN alignment charting unavailable at inference time.

Participation is available from 2016, matching the PBP window.

Cache: ``data/cache/participation.parquet`` — delete to force a refetch.
"""

from __future__ import annotations

from pathlib import Path

import nflreadpy as nfl
import pandas as pd

PARTICIPATION_CACHE = Path("data/cache/participation.parquet")


def fetch_participation(seasons: tuple[int, ...]) -> pd.DataFrame:
    """Download participation via nflreadpy and return as pandas DataFrame.

    Only retains the join keys (``nflverse_game_id``, ``play_id``) and
    ``offense_personnel``.
    """
    frames: list[pd.DataFrame] = []
    for season in seasons:
        df = nfl.load_participation(seasons=season).to_pandas()
        frames.append(
            df[["nflverse_game_id", "play_id", "offense_personnel", "defense_personnel"]].copy()
        )
    combined = pd.concat(frames, ignore_index=True)
    # Deduplicate: NGS occasionally has duplicate rows for the same play.
    combined = combined.drop_duplicates(subset=["nflverse_game_id", "play_id"])
    # Normalise play_id to float64 so it matches the PBP dtype.
    combined["play_id"] = combined["play_id"].astype("float64")
    return combined


def load_participation_cache(seasons: tuple[int, ...]) -> pd.DataFrame:
    """Return cached participation, downloading if the cache is absent."""
    if PARTICIPATION_CACHE.exists():
        return pd.read_parquet(PARTICIPATION_CACHE)

    df = fetch_participation(seasons)
    PARTICIPATION_CACHE.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(PARTICIPATION_CACHE, index=False)
    return df


def attach_personnel(pbp: pd.DataFrame, part: pd.DataFrame) -> pd.DataFrame:
    """Left-join ``offense_personnel`` from participation onto PBP.

    Rows with no matching participation record receive NaN for
    ``offense_personnel``.  That is expected for pre-FTN plays and for
    special-teams / kickoff rows.

    Parameters
    ----------
    pbp : pd.DataFrame
        Play-by-play frame.  Must have ``game_id`` (str) and ``play_id``
        (float64).
    part : pd.DataFrame
        Output of :func:`fetch_participation` or
        :func:`load_participation_cache`.  Must have ``nflverse_game_id``,
        ``play_id``, and ``offense_personnel``.

    Returns
    -------
    pd.DataFrame
        ``pbp`` with an ``offense_personnel`` column appended (or updated if
        it already exists).
    """
    drop = [c for c in ("offense_personnel", "defense_personnel") if c in pbp.columns]
    if drop:
        pbp = pbp.drop(columns=drop)

    merged = pbp.merge(
        part.rename(columns={"nflverse_game_id": "game_id"}),
        on=["game_id", "play_id"],
        how="left",
    )
    return merged
