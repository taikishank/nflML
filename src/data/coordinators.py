"""Load and validate the offensive-coordinator stint table.

The CSV at ``data/play_callers.csv`` is the source of truth for which OC was
calling plays for a given (season, team, week). Every row is a *stint*:
``start_week``/``end_week`` are inclusive regular-season week bounds.

Silent bugs here corrupt every downstream coordinator-conditioned model, so
:func:`load_coordinators` validates aggressively and :func:`validate` is also
exposed for the test suite.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .teams import TEAM_NAME_TO_ABBR

# NFL regular season was 17 weeks through 2020, 18 weeks from 2021 onward.
REG_SEASON_LAST_WEEK: dict[int, int] = {
    **{s: 17 for s in range(2016, 2021)},
    **{s: 18 for s in range(2021, 2026)},
}


def load_coordinators(path: str | Path = "data/play_callers.csv") -> pd.DataFrame:
    """Load the coordinator stint table and attach a ``team_abbr`` column.

    Returns a DataFrame with columns:
        season, team, team_abbr, offensive_coordinator, start_week, end_week
    Raises ValueError if validation fails.
    """
    df = pd.read_csv(path)
    df["team_abbr"] = df["team"].map(TEAM_NAME_TO_ABBR)
    validate(df)
    return df


def validate(df: pd.DataFrame) -> None:
    """Assert that the coordinator table is internally consistent.

    Checks:
      1. All team names map to a known abbreviation.
      2. For every (season, team), stints cover [1, last_reg_week] with no
         gaps and no overlaps.
    """
    unmapped = df.loc[df["team_abbr"].isna(), "team"].unique().tolist()
    if unmapped:
        raise ValueError(f"Unmapped team names: {unmapped}")

    errors: list[str] = []
    for (season, team), grp in df.groupby(["season", "team"]):
        stints = grp.sort_values("start_week")[["start_week", "end_week"]].to_numpy()

        # Basic sanity on each stint.
        for start, end in stints:
            if start > end:
                errors.append(f"{season} {team}: start_week {start} > end_week {end}")

        # Stints must start at week 1 and end at the last regular-season week,
        # with no gaps or overlaps in between.
        last_week = REG_SEASON_LAST_WEEK.get(int(season))
        if last_week is None:
            errors.append(f"{season} {team}: no known regular-season length")
            continue

        if stints[0, 0] != 1:
            errors.append(f"{season} {team}: first stint starts at week {stints[0, 0]}, expected 1")
        if stints[-1, 1] != last_week:
            errors.append(
                f"{season} {team}: last stint ends at week {stints[-1, 1]}, expected {last_week}"
            )
        for i in range(1, len(stints)):
            prev_end = stints[i - 1, 1]
            cur_start = stints[i, 0]
            if cur_start != prev_end + 1:
                errors.append(
                    f"{season} {team}: gap/overlap between week {prev_end} and week {cur_start}"
                )

    if errors:
        raise ValueError("Coordinator table validation failed:\n  " + "\n  ".join(errors))


def attach_coordinator(pbp: pd.DataFrame, coords: pd.DataFrame) -> pd.DataFrame:
    """Left-join a coordinator onto each offensive play.

    Matches on ``(season, posteam == team_abbr, start_week <= week <= end_week)``.
    Raises if any offensive play with a known ``posteam`` fails to match.
    """
    # Reduce to the columns we need from coords, one row per stint.
    c = coords[["season", "team_abbr", "offensive_coordinator", "start_week", "end_week"]]

    # Join on (season, team_abbr) then filter by week range. This is fine at
    # PBP scale (few hundred stints, ~50k plays/season).
    merged = pbp.merge(
        c, how="left", left_on=["season", "posteam"], right_on=["season", "team_abbr"]
    )
    in_range = (merged["week"] >= merged["start_week"]) & (merged["week"] <= merged["end_week"])
    merged = merged[in_range | merged["team_abbr"].isna()].copy()

    # Any offensive play with a posteam should now have a coordinator.
    unmatched = merged[merged["posteam"].notna() & merged["offensive_coordinator"].isna()]
    if len(unmatched):
        sample = unmatched[["season", "week", "posteam"]].drop_duplicates().head(10)
        raise ValueError(
            f"{len(unmatched)} offensive plays have no coordinator. Sample:\n{sample}"
        )

    return merged.drop(columns=["team_abbr", "start_week", "end_week"])
