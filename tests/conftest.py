"""Shared deterministic, offline fixtures for the VolSense test suite."""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

DEFAULT_SEED = 42
DEFAULT_TICKERS = ("AAPL", "MSFT", "NVDA")
MACRO_COLUMNS = (
    "macro_Oil",
    "macro_BTC",
    "macro_VIX",
    "macro_Rates",
    "macro_Curve",
    "macro_CreditSpread",
    "macro_USD",
)

_SESSION_TEMP_ROOT: Path | None = None


def pytest_configure(config: pytest.Config) -> None:
    """Redirect cache env vars before collection so import-time mkdir stays isolated."""
    global _SESSION_TEMP_ROOT
    _SESSION_TEMP_ROOT = Path(tempfile.mkdtemp(prefix="volsense_pytest_"))
    os.environ["VOLSENSE_CACHE_DIR"] = str(_SESSION_TEMP_ROOT / "cache")
    os.environ["VOLSENSE_DATA"] = str(_SESSION_TEMP_ROOT / "data_cache")
    os.environ["VOLSENSE_CACHE_ROOT"] = str(_SESSION_TEMP_ROOT / "cache_root")
    os.environ.setdefault("MPLBACKEND", "Agg")


def pytest_unconfigure(config: pytest.Config) -> None:
    """Clean up the session-level temporary cache root."""
    global _SESSION_TEMP_ROOT
    if _SESSION_TEMP_ROOT is not None:
        shutil.rmtree(_SESSION_TEMP_ROOT, ignore_errors=True)
        _SESSION_TEMP_ROOT = None


def make_synthetic_ohlcv_dict(
    tickers: tuple[str, ...] = DEFAULT_TICKERS,
    periods: int = 120,
    start: str = "2024-01-02",
    seed: int = DEFAULT_SEED,
) -> dict[str, pd.DataFrame]:
    """Build deterministic multi-ticker OHLCV DataFrames matching fetch_ohlcv() schema."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start=start, periods=periods)
    out: dict[str, pd.DataFrame] = {}

    for idx, ticker in enumerate(tickers):
        # GARCH(1,1)-like variance recursion for realistic volatility clustering.
        omega = 1.5e-5 * (1.0 + 0.3 * idx)
        alpha = 0.08
        beta = 0.88
        sigma2 = np.empty(periods, dtype=np.float64)
        returns = np.empty(periods, dtype=np.float64)
        sigma2[0] = omega / (1.0 - alpha - beta)
        z = rng.standard_normal(periods)

        for t in range(periods):
            if t > 0:
                sigma2[t] = omega + alpha * (returns[t - 1] ** 2) + beta * sigma2[t - 1]
            returns[t] = 0.0003 + np.sqrt(sigma2[t]) * z[t]

        base_price = 100.0 + 45.0 * idx
        close = base_price * np.exp(np.cumsum(returns))
        open_gap = rng.normal(0.0, 0.003, size=periods)
        open_px = close * np.exp(open_gap)
        intraday_spread = np.abs(rng.normal(0.008, 0.004, size=periods))
        high = np.maximum(open_px, close) * (1.0 + intraday_spread)
        low = np.minimum(open_px, close) * (1.0 - intraday_spread)
        volume = rng.integers(5_000_000, 45_000_000, size=periods)

        out[ticker] = pd.DataFrame(
            {
                "date": dates,
                "open": open_px,
                "high": high,
                "low": low,
                "close": close,
                "adj_close": close * 0.995,
                "volume": volume,
            }
        )

    return out


def make_synthetic_macro_df(
    periods: int = 120,
    start: str = "2024-01-02",
    seed: int = DEFAULT_SEED,
) -> pd.DataFrame:
    """Build deterministic macro proxy series matching fetch_macro_series() schema."""
    rng = np.random.default_rng(seed + 1000)
    dates = pd.bdate_range(start=start, periods=periods)

    vix = np.clip(18.0 + np.cumsum(rng.normal(0.0, 0.7, size=periods)), 10.0, 45.0)
    rates_10y = np.clip(4.2 + np.cumsum(rng.normal(0.0, 0.03, size=periods)), 2.5, 6.0)
    rates_2y = np.clip(4.4 + np.cumsum(rng.normal(0.0, 0.03, size=periods)), 2.0, 6.0)

    df = pd.DataFrame(
        {
            "macro_Oil": rng.normal(0.0002, 0.018, size=periods),
            "macro_BTC": rng.normal(0.0005, 0.032, size=periods),
            "macro_VIX": vix,
            "macro_Rates": rates_10y,
            "macro_Curve": rates_10y - rates_2y,
            "macro_CreditSpread": rng.normal(0.0, 0.005, size=periods),
            "macro_USD": rng.normal(0.0, 0.004, size=periods),
        },
        index=dates,
    )
    df.index.name = "date"
    return df


@pytest.fixture(autouse=True)
def isolate_volsense_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Isolate VolSense cache env vars and import-time module globals per test."""
    cache_dir = tmp_path / "cache"
    data_cache = tmp_path / "data_cache"
    cache_root = tmp_path / "cache_root"
    data_cache.mkdir(parents=True, exist_ok=True)

    monkeypatch.setenv("VOLSENSE_CACHE_DIR", str(cache_dir))
    monkeypatch.setenv("VOLSENSE_DATA", str(data_cache))
    monkeypatch.setenv("VOLSENSE_CACHE_ROOT", str(cache_root))

    if "volsense_core.data.fetch" in sys.modules:
        monkeypatch.setattr(sys.modules["volsense_core.data.fetch"], "_DAILY_CACHE_DIR", cache_dir)
    if "volsense_core.data.data_utils" in sys.modules:
        monkeypatch.setattr(sys.modules["volsense_core.data.data_utils"], "DATA_CACHE", data_cache)
    if "volsense_inference.persistence" in sys.modules:
        persistence_mod = sys.modules["volsense_inference.persistence"]
        monkeypatch.setattr(persistence_mod, "ROOT_DIR", cache_root)
        monkeypatch.setattr(persistence_mod, "LOG_DIR", cache_root / "logs")

    return tmp_path


@pytest.fixture(autouse=True)
def block_network_calls(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fail fast if any offline test attempts a live HTTP or yfinance request."""
    if request.node.get_closest_marker("network") is not None:
        return

    import requests
    import yfinance as yf

    def _blocked(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("Network calls are disabled during offline tests")

    monkeypatch.setattr(requests.Session, "request", _blocked)
    monkeypatch.setattr(yf, "download", _blocked)
    monkeypatch.setattr(yf, "Ticker", _blocked)


@pytest.fixture
def rng() -> np.random.Generator:
    """Deterministic NumPy random generator."""
    return np.random.default_rng(DEFAULT_SEED)


@pytest.fixture
def ohlcv_builder():
    """Factory fixture for building deterministic synthetic OHLCV dicts."""
    return make_synthetic_ohlcv_dict


@pytest.fixture
def macro_builder():
    """Factory fixture for building deterministic synthetic macro DataFrames."""
    return make_synthetic_macro_df


@pytest.fixture
def synthetic_ohlcv_dict() -> dict[str, pd.DataFrame]:
    """Multi-ticker OHLCV mapping matching fetch_ohlcv() output."""
    return make_synthetic_ohlcv_dict()


@pytest.fixture
def synthetic_ohlcv_df(synthetic_ohlcv_dict: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Stacked long-form OHLCV DataFrame sorted by ['ticker', 'date']."""
    frames = []
    for ticker, frame in synthetic_ohlcv_dict.items():
        df_t = frame.copy()
        df_t["ticker"] = ticker
        frames.append(df_t)
    return (
        pd.concat(frames, ignore_index=True)
        .sort_values(["ticker", "date"])
        .reset_index(drop=True)
    )


@pytest.fixture
def synthetic_returns_df(synthetic_ohlcv_dict: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Long-form returns and annualized realized volatility dataset."""
    frames = []
    for ticker, frame in synthetic_ohlcv_dict.items():
        df_t = frame[["date", "close", "adj_close"]].copy()
        df_t["ticker"] = ticker
        df_t["return"] = df_t["adj_close"].pct_change()
        df_t["realized_vol"] = df_t["return"].rolling(15).std() * np.sqrt(252)
        df_t["realized_vol_log"] = np.log(df_t["realized_vol"] + 1e-6)
        frames.append(df_t.dropna().reset_index(drop=True))
    return (
        pd.concat(frames, ignore_index=True)
        .sort_values(["ticker", "date"])
        .reset_index(drop=True)
    )


@pytest.fixture
def synthetic_macro_df() -> pd.DataFrame:
    """Synthetic macro proxy DataFrame matching fetch_macro_series() output."""
    return make_synthetic_macro_df()


@pytest.fixture
def synthetic_forecast_df(
    synthetic_returns_df: pd.DataFrame, rng: np.random.Generator
) -> pd.DataFrame:
    """Synthetic realized vs. forecast volatility table for evaluation metrics."""
    df = synthetic_returns_df[["date", "ticker", "realized_vol"]].copy()
    noise = rng.normal(0.0, 0.015, size=len(df))
    df["forecast_vol"] = np.clip(df["realized_vol"] + noise, 1e-4, None)
    return df
