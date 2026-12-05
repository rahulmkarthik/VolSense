"""Parquet caching helpers and rolling window utilities for VolSense datasets."""

from __future__ import annotations

import os
from collections.abc import Sequence
from datetime import date
from pathlib import Path

import pandas as pd

from .fetch import _build_cache_key, build_dataset

# Optional explicit override (primarily for tests); when None, reads VOLSENSE_CACHE_DIR.
# NOTE: No import-time mkdir() is performed here.
DATA_CACHE: Path | None = None


def get_cache_dir() -> Path:
    """Return the unified VolSense cache directory from ``VOLSENSE_CACHE_DIR``."""
    if DATA_CACHE is not None:
        return DATA_CACHE
    return Path(os.environ.get("VOLSENSE_CACHE_DIR", ".volsense_cache"))


def save_to_cache(df: pd.DataFrame, name: str) -> Path:
    """Save a DataFrame to the local parquet cache, creating the directory lazily."""
    cache_dir = get_cache_dir()
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"{name}.parquet"
    df.to_parquet(path, index=False)
    return path


def load_from_cache(name: str) -> pd.DataFrame:
    """Load a DataFrame from the local parquet cache if it exists."""
    path = get_cache_dir() / f"{name}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    raise FileNotFoundError(f"No cache found for {name}")


def _cache_end_token(end: str | None) -> str:
    """Stamp open-ended (``end=None``) queries with today's date so caches refresh daily."""
    return end if end is not None else f"open_{date.today().strftime('%Y%m%d')}"


def get_or_fetch_single(
    ticker: str,
    start: str = "2000-01-01",
    end: str | None = None,
    use_cache: bool = True,
) -> pd.DataFrame:
    """Fetch OHLCV and realized volatility for a single ticker with optional caching."""
    cache_name = _build_cache_key("single", [ticker], start, _cache_end_token(end))
    if use_cache:
        try:
            return load_from_cache(cache_name)
        except FileNotFoundError:
            pass

    df = build_dataset(ticker, start=start, end=end)
    if use_cache:
        save_to_cache(df, cache_name)
    return df


def get_or_fetch_multi(
    tickers: str | Sequence[str],
    start: str = "2000-01-01",
    end: str | None = None,
    lookback: int = 21,
    use_cache: bool = True,
) -> pd.DataFrame:
    """Fetch OHLCV and realized volatility for multiple tickers with optional caching."""
    ticker_list = [tickers] if isinstance(tickers, str) else list(tickers)
    cache_name = (
        f"{_build_cache_key('multi', ticker_list, start, _cache_end_token(end))}_w{lookback}"
    )
    if use_cache:
        try:
            return load_from_cache(cache_name)
        except FileNotFoundError:
            pass

    df = build_dataset(tickers=ticker_list, start=start, end=end, window=lookback)
    if use_cache:
        save_to_cache(df, cache_name)
    return df


# ============================================================
# make_rolling_windows: Generate rolling subwindows
# ============================================================


def make_rolling_windows(
    df: pd.DataFrame, window: int = 30, stride: int = 5
) -> list[pd.DataFrame]:
    """Generate overlapping chronological subwindows of a DataFrame."""
    if "date" not in df.columns:
        raise ValueError("DataFrame must include a 'date' column for rolling windows.")

    df = df.sort_values("date").reset_index(drop=True)
    n = len(df)
    windows: list[pd.DataFrame] = []

    for start_idx in range(0, n - window + 1, stride):
        sub = df.iloc[start_idx : start_idx + window].copy()
        windows.append(sub)

    return windows
