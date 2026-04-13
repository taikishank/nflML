"""Derive the six-class play-concept label.

The label is the model target: a categorical play concept that a pre-snap
predictor tries to forecast. Per the project brief, the six concepts are:

    run          — designed handoff (excluding RPOs and QB scrambles)
    screen       — any screen pass (bubble, tunnel, RB screen, ...)
    play_action  — dropback pass with a play-action fake
    rpo          — run-pass option, regardless of which branch was chosen
    deep_shot    — dropback pass with air yards >= 20 (or pass_length == "deep")
    quick_game   — any other dropback pass (slants, hitches, checkdowns, sacks,
                   scrambles — the residual "standard dropback" bucket)

The structural flags (``is_play_action``, ``is_screen_pass``, ``is_rpo``) come
from FTN charting, which only exists from 2022 onward. Pre-2022 plays cannot
be labeled with this taxonomy and are dropped.

Priority (highest wins on overlap):
    rpo > screen > play_action > run > deep_shot > quick_game

Rationale: RPOs and screens are design concepts that dictate the play entirely,
so they override depth-based buckets. Play-action is a concept even when it
also happens to be a deep shot, because the pre-snap tell is the fake itself.
"""

from __future__ import annotations

from pathlib import Path

import nflreadpy as nfl
import pandas as pd

from ..data.fetch import build_dataset

LABELS: tuple[str, ...] = (
    "run",
    "screen",
    "play_action",
    "rpo",
    "deep_shot",
    "quick_game",
)

FTN_SEASONS: tuple[int, ...] = (2022, 2023, 2024, 2025)
CACHE_PATH = Path("data/cache/labeled_plays.parquet")


def load_ftn(seasons: tuple[int, ...] = FTN_SEASONS) -> pd.DataFrame:
    """Load FTN charting for the given seasons as a pandas DataFrame.

    Returns only the columns needed for labeling, keyed by
    ``(nflverse_game_id, nflverse_play_id)``.
    """
    ftn = nfl.load_ftn_charting(seasons=list(seasons)).to_pandas()
    keep = [
        "nflverse_game_id",
        "nflverse_play_id",
        "is_play_action",
        "is_screen_pass",
        "is_rpo",
    ]
    return ftn[keep].rename(
        columns={"nflverse_game_id": "game_id", "nflverse_play_id": "play_id"}
    )


def add_play_concept(df: pd.DataFrame) -> pd.DataFrame:
    """Add a ``play_concept`` column to ``df``.

    Expects PBP columns joined with FTN charting flags: ``play_type``,
    ``qb_dropback``, ``qb_scramble``, ``pass_length``, ``air_yards``,
    ``is_play_action``, ``is_screen_pass``, ``is_rpo``.

    Plays that are not offensive snaps (kickoffs, punts, FGs, XPs, kneels,
    spikes, negated plays) get ``play_concept = pd.NA`` and should be
    filtered out by callers.
    """
    df = df.copy()
    concept = pd.Series(pd.NA, index=df.index, dtype="object")

    is_dropback = df["qb_dropback"] == 1
    is_designed_run = (df["play_type"] == "run") & (df["qb_scramble"] != 1)

    # FTN flags can be NaN for plays FTN didn't chart (rare within the FTN
    # seasons). Treat NaN as False — we'd rather misroute a handful of plays
    # to quick_game than crash on unknowns.
    pa = df["is_play_action"].fillna(False).astype(bool)
    screen = df["is_screen_pass"].fillna(False).astype(bool)
    rpo = df["is_rpo"].fillna(False).astype(bool)

    deep = is_dropback & (
        (df["pass_length"] == "deep") | (df["air_yards"] >= 20)
    )

    # Apply lowest priority first; later .mask() calls overwrite earlier ones
    # wherever their condition is True, giving the priority order documented
    # in the module docstring.
    concept = concept.mask(is_dropback & ~deep, "quick_game")
    concept = concept.mask(deep, "deep_shot")
    concept = concept.mask(is_designed_run, "run")
    concept = concept.mask(pa & is_dropback, "play_action")
    concept = concept.mask(screen, "screen")
    concept = concept.mask(rpo, "rpo")

    df["play_concept"] = concept
    return df


def build_labeled_dataset(use_cache: bool = True) -> pd.DataFrame:
    """Load the cached PBP+coordinators frame, join FTN, and add labels.

    Restricted to FTN-era seasons (2022–2025). Non-offensive plays and plays
    FTN didn't chart are dropped. Result is cached to
    ``data/cache/labeled_plays.parquet``.
    """
    if use_cache and CACHE_PATH.exists():
        return pd.read_parquet(CACHE_PATH)

    pbp = build_dataset()
    pbp = pbp[pbp["season"].isin(FTN_SEASONS)].copy()

    ftn = load_ftn(FTN_SEASONS)
    merged = pbp.merge(ftn, on=["game_id", "play_id"], how="left")

    labeled = add_play_concept(merged)
    labeled = labeled[labeled["play_concept"].notna()].copy()

    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    labeled.to_parquet(CACHE_PATH, index=False)
    return labeled


if __name__ == "__main__":
    df = build_labeled_dataset()
    print(f"labeled plays: {len(df):,}")
    print("\nclass distribution:")
    print(df["play_concept"].value_counts(normalize=True).round(4))
    print("\nby season:")
    print(df.groupby("season")["play_concept"].value_counts(normalize=True).round(3).unstack())
