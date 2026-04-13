"""Validation tests for the offensive-coordinator stint table."""

from __future__ import annotations

import pandas as pd
import pytest

from src.data.coordinators import REG_SEASON_LAST_WEEK, load_coordinators, validate
from src.data.teams import TEAM_NAME_TO_ABBR


@pytest.fixture(scope="module")
def coords() -> pd.DataFrame:
    return load_coordinators()


def test_loads_without_errors(coords: pd.DataFrame) -> None:
    assert len(coords) > 0


def test_all_teams_mapped(coords: pd.DataFrame) -> None:
    assert coords["team_abbr"].notna().all()


def test_every_season_team_has_32_teams(coords: pd.DataFrame) -> None:
    # Each season should have exactly 32 distinct franchises represented.
    per_season = coords.groupby("season")["team_abbr"].nunique()
    assert (per_season == 32).all(), per_season[per_season != 32].to_dict()


def test_stints_cover_full_regular_season(coords: pd.DataFrame) -> None:
    for (season, team), grp in coords.groupby(["season", "team"]):
        stints = grp.sort_values("start_week")[["start_week", "end_week"]].to_numpy()
        assert stints[0, 0] == 1, f"{season} {team} does not start at week 1"
        assert stints[-1, 1] == REG_SEASON_LAST_WEEK[int(season)], (
            f"{season} {team} does not end at last regular-season week"
        )
        for i in range(1, len(stints)):
            assert stints[i, 0] == stints[i - 1, 1] + 1, (
                f"{season} {team}: gap or overlap at week {stints[i, 0]}"
            )


def test_validate_detects_gap() -> None:
    bad = pd.DataFrame(
        [
            {"season": 2023, "team": "Dallas Cowboys", "offensive_coordinator": "A",
             "start_week": 1, "end_week": 5, "team_abbr": "DAL"},
            {"season": 2023, "team": "Dallas Cowboys", "offensive_coordinator": "B",
             "start_week": 7, "end_week": 18, "team_abbr": "DAL"},
        ]
    )
    with pytest.raises(ValueError, match="gap/overlap"):
        validate(bad)


def test_validate_detects_overlap() -> None:
    bad = pd.DataFrame(
        [
            {"season": 2023, "team": "Dallas Cowboys", "offensive_coordinator": "A",
             "start_week": 1, "end_week": 10, "team_abbr": "DAL"},
            {"season": 2023, "team": "Dallas Cowboys", "offensive_coordinator": "B",
             "start_week": 9, "end_week": 18, "team_abbr": "DAL"},
        ]
    )
    with pytest.raises(ValueError, match="gap/overlap"):
        validate(bad)


def test_validate_detects_unmapped_team() -> None:
    bad = pd.DataFrame(
        [
            {"season": 2023, "team": "Oakland Raiders", "offensive_coordinator": "X",
             "start_week": 1, "end_week": 18, "team_abbr": None},
        ]
    )
    with pytest.raises(ValueError, match="Unmapped team names"):
        validate(bad)


def test_team_name_map_covers_all_franchises() -> None:
    # Sanity: the mapping contains exactly the 34 historical names seen 2016-2025.
    assert len(TEAM_NAME_TO_ABBR) == 34
    assert set(TEAM_NAME_TO_ABBR.values()) == {
        "ARI", "ATL", "BAL", "BUF", "CAR", "CHI", "CIN", "CLE", "DAL", "DEN",
        "DET", "GB", "HOU", "IND", "JAX", "KC", "LA", "LAC", "LV", "MIA",
        "MIN", "NE", "NO", "NYG", "NYJ", "PHI", "PIT", "SEA", "SF", "TB",
        "TEN", "WAS",
    }
