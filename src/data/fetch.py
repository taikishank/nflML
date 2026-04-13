"""Fetch nflreadpy play-by-play and join coordinators + participation onto it.

PBP is expensive to download, so the joined frame is cached as parquet under
``data/cache/pbp_with_coordinators.parquet``. Delete the cache to refetch.
"""

from __future__ import annotations

from pathlib import Path

import nflreadpy as nfl
import pandas as pd

from .coordinators import attach_coordinator, load_coordinators
from .participation import attach_personnel, load_participation_cache

CACHE_PATH = Path("data/cache/pbp_with_coordinators.parquet")
DEFAULT_SEASONS = tuple(range(2016, 2026))


def fetch_pbp(seasons: tuple[int, ...] = DEFAULT_SEASONS) -> pd.DataFrame:
    """Download play-by-play via nflreadpy and return it as a pandas DataFrame."""
    return nfl.load_pbp(seasons=list(seasons)).to_pandas()


def build_dataset(
    seasons: tuple[int, ...] = DEFAULT_SEASONS,
    use_cache: bool = True,
) -> pd.DataFrame:
    """Return PBP joined with offensive coordinators and personnel, cached on disk."""
    if use_cache and CACHE_PATH.exists():
        return pd.read_parquet(CACHE_PATH)

    pbp = fetch_pbp(seasons)
    coords = load_coordinators()
    merged = attach_coordinator(pbp, coords)

    part = load_participation_cache(seasons)
    merged = attach_personnel(merged, part)

    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    merged.to_parquet(CACHE_PATH, index=False)
    return merged


if __name__ == "__main__":
    df = build_dataset()
    print(f"rows: {len(df):,}")
    print(f"seasons: {sorted(df['season'].unique())}")
    print(f"unique coordinators: {df['offensive_coordinator'].nunique()}")
