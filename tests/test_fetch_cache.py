"""Tests for collision-free fetch caching, build_dataset keep_price, and data_utils."""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from volsense_core.data import data_utils, fetch


def _to_yfinance_batch_frame(ohlcv_map: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Convert per-ticker synthetic OHLCV dict into yfinance MultiIndex (Ticker, Field) format."""
    frames: dict[tuple[str, str], pd.Series] = {}
    dates = next(iter(ohlcv_map.values()))["date"]
    col_map = {
        "open": "Open",
        "high": "High",
        "low": "Low",
        "close": "Close",
        "adj_close": "Adj Close",
        "volume": "Volume",
    }
    for ticker, df in ohlcv_map.items():
        indexed = df.set_index("date")
        for src, dst in col_map.items():
            frames[(ticker, dst)] = indexed[src]
    out = pd.DataFrame(frames, index=pd.DatetimeIndex(dates, name="Date"))
    out.columns = pd.MultiIndex.from_tuples(out.columns)
    return out


def _deterministic_seed(*parts: object) -> int:
    """Compute a process-independent integer seed from arbitrary hashable parts."""
    digest = hashlib.sha256("|".join(str(p) for p in parts).encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % 10_000


def test_build_cache_key_prevents_count_and_date_collisions() -> None:
    """Cache keys are order/case/date-type invariant and distinct across sets and dates."""
    k_ab = fetch._build_cache_key("ohlcv_batch", ["AAPL", "MSFT"], "2024-01-01", "2024-06-01")
    k_ba = fetch._build_cache_key(
        "ohlcv_batch",
        ["msft", " AAPL ", "AAPL"],
        date(2024, 1, 1),
        pd.Timestamp("2024-06-01"),
    )
    k_cd = fetch._build_cache_key("ohlcv_batch", ["GOOGL", "NVDA"], "2024-01-01", "2024-06-01")
    k_diff_start = fetch._build_cache_key(
        "ohlcv_batch", ["AAPL", "MSFT"], "2023-01-01", "2024-06-01"
    )
    k_diff_end_none = fetch._build_cache_key("ohlcv_batch", ["AAPL", "MSFT"], "2024-01-01", None)
    k_diff_end_empty = fetch._build_cache_key("ohlcv_batch", ["AAPL", "MSFT"], "2024-01-01", "")

    assert k_ab == k_ba
    assert k_ab != k_cd
    assert k_ab != k_diff_start
    assert k_ab != k_diff_end_none
    assert k_diff_end_none != k_diff_end_empty


def test_fetch_ohlcv_daily_cache_no_collisions_with_mocked_yfinance(
    ohlcv_builder,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Same-length ticker batches and distinct date ranges never collide in daily cache."""
    calls: list[tuple[tuple[str, ...], str, str | None]] = []

    def fake_download(tickers, start="2000-01-01", end=None, **_kwargs):
        ticker_tuple = (tickers,) if isinstance(tickers, str) else tuple(tickers)
        calls.append((ticker_tuple, start, end))
        seed = _deterministic_seed(sorted(ticker_tuple), start, end)
        synth = ohlcv_builder(tickers=ticker_tuple, periods=40, start=start, seed=seed)
        return _to_yfinance_batch_frame(synth)

    monkeypatch.setattr(fetch.yf, "download", fake_download)

    res_1 = fetch.fetch_ohlcv(["AAPL", "MSFT"], start="2024-01-02", end="2024-03-01")
    assert set(res_1.keys()) == {"AAPL", "MSFT"}
    assert len(calls) == 1

    # Reordered same tickers + same dates -> cache HIT
    res_2 = fetch.fetch_ohlcv(["MSFT", "AAPL"], start="2024-01-02", end="2024-03-01")
    assert len(calls) == 1
    pd.testing.assert_frame_equal(res_1["AAPL"], res_2["AAPL"])
    pd.testing.assert_frame_equal(res_1["MSFT"], res_2["MSFT"])

    # Different tickers with SAME count (len == 2) -> cache MISS (no collision!)
    res_3 = fetch.fetch_ohlcv(["GOOGL", "NVDA"], start="2024-01-02", end="2024-03-01")
    assert set(res_3.keys()) == {"GOOGL", "NVDA"}
    assert len(calls) == 2

    # Same tickers with DIFFERENT start date -> cache MISS (no collision!)
    res_4 = fetch.fetch_ohlcv(["AAPL", "MSFT"], start="2023-06-01", end="2024-03-01")
    assert len(calls) == 3
    assert res_4["AAPL"]["date"].min() != res_1["AAPL"]["date"].min()


def test_fetch_ohlcv_partial_batch_does_not_poison_cache(
    ohlcv_builder,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If a batch download returns only a subset of requested tickers, do not cache it."""
    calls = 0

    def partial_then_full(tickers, start="2000-01-01", end=None, **_kwargs):
        nonlocal calls
        calls += 1
        returned = ("AAPL",) if calls == 1 else tuple(tickers)
        synth = ohlcv_builder(tickers=returned, periods=30, start=start, seed=42)
        return _to_yfinance_batch_frame(synth)

    monkeypatch.setattr(fetch.yf, "download", partial_then_full)

    first = fetch.fetch_ohlcv(["AAPL", "MSFT"], start="2024-01-02", end="2024-02-20")
    assert set(first.keys()) == {"AAPL"}
    assert calls == 1

    # Second call must re-fetch rather than serving the incomplete 1-ticker batch
    second = fetch.fetch_ohlcv(["AAPL", "MSFT"], start="2024-01-02", end="2024-02-20")
    assert set(second.keys()) == {"AAPL", "MSFT"}
    assert calls == 2

    # Third call hits the now-complete cache
    third = fetch.fetch_ohlcv(["AAPL", "MSFT"], start="2024-01-02", end="2024-02-20")
    assert set(third.keys()) == {"AAPL", "MSFT"}
    assert calls == 2


def test_fetch_earnings_dates_cache_normalization_and_no_collisions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Earnings daily cache normalizes ticker casing and prevents count/date collisions."""
    requested: list[str] = []

    class FakeTicker:
        def __init__(self, symbol: str) -> None:
            requested.append(symbol)
            offset = {"AAPL": 5, "MSFT": 10, "NVDA": 15, "GOOGL": 20}.get(symbol, 1)
            self.earnings_dates = pd.DataFrame(
                {"EPS Estimate": [1.0]},
                index=pd.DatetimeIndex([pd.Timestamp("2024-02-01") + pd.Timedelta(days=offset)]),
            )
            self.earnings_dates.index.name = "Earnings Date"

    monkeypatch.setattr(fetch.yf, "Ticker", FakeTicker)

    # Mixed-case & duplicate tickers are normalized to uppercase before fetch + cache
    df_ab = fetch.fetch_earnings_dates(
        ["aapl", " msft ", "AAPL"], "2024-01-01", "2024-04-01", max_workers=2
    )
    assert set(df_ab["ticker"]) == {"AAPL", "MSFT"}
    assert len(requested) == 2

    # Reordered uppercase pair + same dates -> cache HIT
    df_ba = fetch.fetch_earnings_dates(["MSFT", "AAPL"], "2024-01-01", "2024-04-01", max_workers=2)
    assert len(requested) == 2
    pd.testing.assert_frame_equal(df_ab, df_ba)

    # Different pair of length 2 -> cache MISS (no collision!)
    df_ng = fetch.fetch_earnings_dates(["NVDA", "GOOGL"], "2024-01-01", "2024-04-01", max_workers=2)
    assert set(df_ng["ticker"]) == {"NVDA", "GOOGL"}
    assert len(requested) == 4


def test_cleanup_old_caches_prunes_stale_rolling_digests(tmp_path: Path) -> None:
    """_cleanup_old_caches removes old daily files across differing rolling-window digests."""
    cache_dir = fetch._get_daily_cache_dir()
    cache_dir.mkdir(parents=True, exist_ok=True)
    stale_day = (date.today() - timedelta(days=5)).strftime("%Y%m%d")
    fresh_day = date.today().strftime("%Y%m%d")

    stale_file = cache_dir / f"ohlcv_batch_2_deadbeef00000001_{stale_day}.parquet"
    fresh_file = cache_dir / f"ohlcv_batch_2_cafebabe00000002_{fresh_day}.parquet"
    unrelated_file = cache_dir / f"earnings_2_deadbeef00000003_{stale_day}.parquet"
    for f in (stale_file, fresh_file, unrelated_file):
        f.write_bytes(b"placeholder")

    fetch._cleanup_old_caches("ohlcv_batch", keep_days=3)

    assert not stale_file.exists()
    assert fresh_file.exists()
    assert unrelated_file.exists()


def test_build_dataset_keep_price_and_heterogeneous_weekend_nans(
    synthetic_ohlcv_dict: dict[str, pd.DataFrame],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """build_dataset preserves default schema, supports keep_price, and handles weekend NaNs."""
    monkeypatch.setattr(fetch, "fetch_ohlcv", lambda **_kwargs: synthetic_ohlcv_dict)

    default_df = fetch.build_dataset(["AAPL", "MSFT", "NVDA"], window=15)
    assert list(default_df.columns) == ["date", "return", "realized_vol", "ticker"]
    assert "close" not in default_df.columns

    with_price_df = fetch.build_dataset(["AAPL", "MSFT", "NVDA"], window=15, keep_price=True)
    assert list(with_price_df.columns) == ["date", "return", "realized_vol", "close", "ticker"]
    assert np.isfinite(with_price_df["close"]).all()
    assert (with_price_df["close"] > 0).all()

    aapl_built = with_price_df.loc[with_price_df["ticker"] == "AAPL", ["date", "close"]]
    aapl_raw = synthetic_ohlcv_dict["AAPL"][["date", "close"]]
    merged = aapl_built.merge(aapl_raw, on="date", suffixes=("_built", "_raw"))
    assert len(merged) == len(aapl_built)
    np.testing.assert_allclose(merged["close_built"], merged["close_raw"])

    # Heterogeneous equity + crypto 7-day calendar with weekend NaNs on AAPL must NOT wipe out AAPL
    all_days = pd.date_range("2024-01-01", periods=60, freq="D")
    aapl_7d = pd.DataFrame(
        {
            "date": all_days,
            "close": np.where(all_days.day_of_week < 5, np.linspace(150.0, 175.0, 60), np.nan),
            "adj_close": np.where(all_days.day_of_week < 5, np.linspace(149.0, 174.0, 60), np.nan),
        }
    )
    btc_7d = pd.DataFrame(
        {
            "date": all_days,
            "close": np.linspace(40_000.0, 50_000.0, 60),
            "adj_close": np.linspace(40_000.0, 50_000.0, 60),
        }
    )
    monkeypatch.setattr(
        fetch, "fetch_ohlcv", lambda **_kwargs: {"AAPL": aapl_7d, "BTC-USD": btc_7d}
    )
    mixed = fetch.build_dataset(["AAPL", "BTC-USD"], window=15, keep_price=True)
    assert set(mixed["ticker"].unique()) == {"AAPL", "BTC-USD"}
    assert len(mixed.loc[mixed["ticker"] == "AAPL"]) > 20

    # All-NaN input must raise ValueError instead of silently returning 0 rows
    empty_prices = pd.DataFrame({"date": all_days, "close": np.nan, "adj_close": np.nan})
    monkeypatch.setattr(fetch, "fetch_ohlcv", lambda **_kwargs: {"AAPL": empty_prices})
    with pytest.raises(ValueError, match="No valid data"):
        fetch.build_dataset(["AAPL"], window=15)


def test_data_utils_no_import_time_mkdir_and_uses_volsense_cache_dir(tmp_path: Path) -> None:
    """Importing data_utils must not create cache directories; save_to_cache creates lazily."""
    lazy_dir = tmp_path / "never_created_on_import"
    env = {**os.environ, "VOLSENSE_CACHE_DIR": str(lazy_dir)}
    subprocess.run(
        [sys.executable, "-c", "import volsense_core.data.data_utils"],
        check=True,
        env=env,
        timeout=30,
    )
    assert not lazy_dir.exists()

    sample = pd.DataFrame({"date": pd.bdate_range("2024-01-02", periods=5), "val": range(5)})
    saved_path = data_utils.save_to_cache(sample, "unit_roundtrip")
    assert saved_path.parent == tmp_path / "cache"
    assert saved_path.exists()
    pd.testing.assert_frame_equal(data_utils.load_from_cache("unit_roundtrip"), sample)


def test_get_or_fetch_single_and_multi_forward_args_and_cache(
    synthetic_returns_df: pd.DataFrame,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """get_or_fetch_single/multi forward start, end, lookback and isolate cache keys."""
    recorded: list[dict[str, object]] = []

    def fake_build_dataset(tickers, start="2000-01-01", end=None, window=15, **_kwargs):
        norm = [tickers] if isinstance(tickers, str) else list(tickers)
        recorded.append({"tickers": norm, "start": start, "end": end, "window": window})
        return synthetic_returns_df[["date", "return", "realized_vol", "ticker"]].copy()

    monkeypatch.setattr(data_utils, "build_dataset", fake_build_dataset)

    # Single ticker round-trip + cache hit
    s1 = data_utils.get_or_fetch_single("AAPL", start="2024-01-02", end="2024-05-01")
    s2 = data_utils.get_or_fetch_single("AAPL", start="2024-01-02", end="2024-05-01")
    assert len(recorded) == 1
    pd.testing.assert_frame_equal(s1, s2)

    # Multi ticker forwards start, end, lookback
    df_1 = data_utils.get_or_fetch_multi(
        ["AAPL", "MSFT"], start="2024-02-01", end="2024-05-01", lookback=10, use_cache=True
    )
    assert len(recorded) == 2
    assert recorded[1] == {
        "tickers": ["AAPL", "MSFT"],
        "start": "2024-02-01",
        "end": "2024-05-01",
        "window": 10,
    }

    # Reordered tickers -> cache HIT
    df_2 = data_utils.get_or_fetch_multi(
        ["MSFT", "AAPL"], start="2024-02-01", end="2024-05-01", lookback=10, use_cache=True
    )
    assert len(recorded) == 2
    pd.testing.assert_frame_equal(df_1, df_2)

    # Different lookback -> cache MISS
    data_utils.get_or_fetch_multi(
        ["AAPL", "MSFT"], start="2024-02-01", end="2024-05-01", lookback=21, use_cache=True
    )
    assert len(recorded) == 3
    assert recorded[2]["window"] == 21

    # Bare string passed to get_or_fetch_multi is wrapped as ["AAPL"], not split into characters
    data_utils.get_or_fetch_multi("AAPL", start="2024-02-01", end="2024-05-01", lookback=10)
    assert recorded[3]["tickers"] == ["AAPL"]


def test_make_rolling_windows_and_validation() -> None:
    """make_rolling_windows generates chronological slices and validates 'date' column."""
    df = pd.DataFrame({"date": pd.bdate_range("2024-01-02", periods=20), "x": np.arange(20)})
    windows = data_utils.make_rolling_windows(df.iloc[::-1], window=10, stride=5)
    assert len(windows) == 3
    assert all(len(w) == 10 for w in windows)
    assert windows[0]["date"].is_monotonic_increasing

    with pytest.raises(ValueError, match="date"):
        data_utils.make_rolling_windows(pd.DataFrame({"x": [1, 2, 3]}))


def test_fetch_macro_series_heterogeneous_calendars_preserve_monday_returns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """fetch_macro_series computes per-proxy pct_change before union alignment (no Monday NaNs)."""
    seven_day = pd.date_range("2024-01-02", periods=14, freq="D")
    five_day = pd.bdate_range("2024-01-02", periods=10)

    def fake_download(symbol: str, **_kwargs) -> pd.DataFrame:
        if symbol == "CL=F":
            # Simulate Oil failing so 7-day BTC is first to succeed
            return pd.DataFrame()
        if symbol == "BTC-USD":
            return pd.DataFrame(
                {"Adj Close": np.linspace(40_000.0, 46_000.0, len(seven_day))},
                index=seven_day,
            )
        bases = {
            "HYG": 75.0,
            "IEF": 95.0,
            "DX-Y.NYB": 102.0,
            "^VIX": 16.0,
            "^TNX": 4.2,
            "^IRX": 5.1,
        }
        if symbol in bases:
            base = bases[symbol]
            return pd.DataFrame(
                {"Adj Close": np.linspace(base, base * 1.05, len(five_day))},
                index=five_day,
            )
        return pd.DataFrame()

    monkeypatch.setattr(fetch.yf, "download", fake_download)
    macros = fetch.fetch_macro_series("2024-01-02", "2024-01-16")

    # Mondays (2024-01-08, 2024-01-15) must have valid non-NaN returns for HYG/IEF spread & USD!
    for monday in (pd.Timestamp("2024-01-08"), pd.Timestamp("2024-01-15")):
        assert monday in macros.index
        assert np.isfinite(macros.loc[monday, "macro_CreditSpread"])
        assert np.isfinite(macros.loc[monday, "macro_USD"])
    assert "macro_BTC" in macros.columns
    assert "macro_Curve" in macros.columns


def test_fetch_ohlcv_batch_single_level_falls_back_and_supports_field_ticker_multiindex(
    ohlcv_builder,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Batch mode falls back on non-MultiIndex frames and supports (Field, Ticker) MultiIndex."""
    synth = ohlcv_builder(tickers=("AAPL", "MSFT"), periods=25, start="2024-01-02", seed=7)

    # 1) Non-MultiIndex batch response must fall back to per-ticker download, never clone onto all
    per_ticker_calls: list[str] = []

    rename_cols = {
        "open": "Open",
        "high": "High",
        "low": "Low",
        "close": "Close",
        "adj_close": "Adj Close",
        "volume": "Volume",
    }

    def single_level_batch_then_per_ticker(tickers, **_kwargs):
        if isinstance(tickers, list):
            return synth["AAPL"].set_index("date").rename(columns=rename_cols)
        per_ticker_calls.append(tickers)
        return synth[tickers].set_index("date").rename(columns=rename_cols)

    monkeypatch.setattr(fetch.yf, "download", single_level_batch_then_per_ticker)
    out = fetch.fetch_ohlcv(["AAPL", "MSFT"], start="2024-01-02", end="2024-02-15")
    assert per_ticker_calls == ["AAPL", "MSFT"]
    assert not np.allclose(out["AAPL"]["close"].to_numpy(), out["MSFT"]["close"].to_numpy())

    # 2) (Field, Ticker) MultiIndex orientation (swapped levels) works in batch mode
    batch_tf = _to_yfinance_batch_frame(synth)
    batch_ft = batch_tf.swaplevel(0, 1, axis=1)
    monkeypatch.setattr(fetch.yf, "download", lambda *_a, **_kw: batch_ft)
    out_ft = fetch.fetch_ohlcv(
        ["AAPL", "MSFT"], start="2024-01-02", end="2024-02-15", use_daily_cache=False
    )
    assert set(out_ft.keys()) == {"AAPL", "MSFT"}
    assert len(out_ft["AAPL"]) == 25
    assert len(out_ft["MSFT"]) == 25
