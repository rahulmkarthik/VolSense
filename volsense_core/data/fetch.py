"""Market data, macro proxy, and earnings event ingestion for VolSense."""

from __future__ import annotations

import hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf
from tqdm import tqdm

# ============================================================
# Daily Cache Configuration
# ============================================================

# Optional explicit override (primarily for tests); when None, reads VOLSENSE_CACHE_DIR.
_DAILY_CACHE_DIR: Path | None = None


def _get_daily_cache_dir() -> Path:
    """Resolve the active cache directory without creating it at import time."""
    if _DAILY_CACHE_DIR is not None:
        return _DAILY_CACHE_DIR
    return Path(os.environ.get("VOLSENSE_CACHE_DIR", ".volsense_cache"))


def _normalize_date_bound(value: str | date | datetime | pd.Timestamp | None) -> str | None:
    """Normalize date/timestamp bounds to ISO YYYY-MM-DD strings while preserving None."""
    if value is None:
        return None
    if isinstance(value, (date, datetime, pd.Timestamp)):
        return value.strftime("%Y-%m-%d")
    return str(value)


def _build_cache_key(
    prefix: str,
    tickers: list[str] | tuple[str, ...],
    start: str | date | datetime | pd.Timestamp | None,
    end: str | date | datetime | pd.Timestamp | None,
) -> str:
    """Build a collision-free cache key from sorted tickers and date boundaries."""
    normalized_tickers = sorted({t.upper().strip() for t in tickers})
    payload = json.dumps(
        {
            "tickers": normalized_tickers,
            "start": _normalize_date_bound(start),
            "end": _normalize_date_bound(end),
        },
        separators=(",", ":"),
        sort_keys=True,
    )
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
    return f"{prefix}_{len(normalized_tickers)}_{digest}"


def _get_daily_cache_path(cache_key: str) -> Path:
    """Get the path to today's daily cache parquet file."""
    today_str = date.today().strftime("%Y%m%d")
    return _get_daily_cache_dir() / f"{cache_key}_{today_str}.parquet"


def _load_daily_cache(cache_key: str) -> pd.DataFrame | None:
    """Load today's cached DataFrame if it exists."""
    cache_path = _get_daily_cache_path(cache_key)
    if cache_path.exists():
        try:
            return pd.read_parquet(cache_path)
        except Exception:
            return None
    return None


def _save_daily_cache(df: pd.DataFrame, cache_key: str, prefix: str | None = None) -> None:
    """Save a DataFrame to today's daily cache and prune stale files by prefix."""
    cache_dir = _get_daily_cache_dir()
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = _get_daily_cache_path(cache_key)
    try:
        df.to_parquet(cache_path, index=False)
        cleanup_prefix = prefix or "_".join(cache_key.split("_")[:-2]) or cache_key
        _cleanup_old_caches(cleanup_prefix, keep_days=3)
    except Exception as exc:
        print(f"⚠️ Failed to save cache: {exc}")


def _cleanup_old_caches(prefix: str, keep_days: int = 3) -> None:
    """Remove daily cache files matching ``prefix`` older than ``keep_days``."""
    cache_dir = _get_daily_cache_dir()
    if not cache_dir.exists():
        return
    today = date.today()
    for f in cache_dir.glob(f"{prefix}_*.parquet"):
        try:
            date_str = f.stem.split("_")[-1]
            if len(date_str) != 8 or not date_str.isdigit():
                continue
            file_date = datetime.strptime(date_str, "%Y%m%d").date()
            if (today - file_date).days > keep_days:
                f.unlink()
        except Exception:
            pass


# ============================================================
# Unified Fetch Function (Optimized with Batch Download)
# ============================================================


def fetch_ohlcv(
    tickers: str | list[str],
    start: str = "2000-01-01",
    end: str | None = None,
    show_progress: bool = True,
    cache_dir: str | None = None,
    use_daily_cache: bool = True,
) -> pd.DataFrame | dict[str, pd.DataFrame]:
    """Fetch OHLCV data for one or more tickers from Yahoo Finance.

    Uses batch download for multiple tickers and collision-free daily parquet caching
    keyed by ``(sorted(tickers), start, end)``.
    """
    single_mode = isinstance(tickers, str)
    ticker_list = (
        [tickers.upper().strip()]
        if single_mode
        else list(dict.fromkeys(t.upper().strip() for t in tickers))
    )

    cache_key = _build_cache_key("ohlcv_batch", ticker_list, start, end)

    # --- Daily Cache Check (for batch requests) ---
    if use_daily_cache and len(ticker_list) > 1:
        cached_df = _load_daily_cache(cache_key)
        if cached_df is not None:
            out_dict: dict[str, pd.DataFrame] = {}
            for tkr in ticker_list:
                tkr_df = cached_df[cached_df["ticker"] == tkr].drop(columns=["ticker"])
                if not tkr_df.empty:
                    out_dict[tkr] = tkr_df.reset_index(drop=True)
            print(f"✅ Loaded {len(out_dict)} tickers from daily cache")
            if single_mode:
                return next(iter(out_dict.values())) if out_dict else pd.DataFrame()
            return out_dict

    # --- Batch Download (for multiple tickers) ---
    if len(ticker_list) > 1:
        print(f"🌍 Batch downloading {len(ticker_list)} tickers...")
        try:
            raw_df = yf.download(
                ticker_list,
                start=start,
                end=end,
                auto_adjust=False,
                progress=show_progress,
                threads=True,
                group_by="ticker",
            )

            if raw_df is None or raw_df.empty or not isinstance(raw_df.columns, pd.MultiIndex):
                raise ValueError("Batch download did not return a non-empty MultiIndex DataFrame")

            lvl0 = set(raw_df.columns.get_level_values(0))
            lvl1 = set(raw_df.columns.get_level_values(1))
            tickers_on_level0 = any(t in lvl0 for t in ticker_list)
            tickers_on_level1 = not tickers_on_level0 and any(t in lvl1 for t in ticker_list)
            if not tickers_on_level0 and not tickers_on_level1:
                raise ValueError("Batch download MultiIndex contains none of the requested tickers")

            out_dict = {}
            for tkr in ticker_list:
                try:
                    if tickers_on_level0:
                        if tkr not in lvl0:
                            continue
                        df_tkr = raw_df[tkr].copy()
                    else:
                        if tkr not in lvl1:
                            continue
                        df_tkr = raw_df.xs(tkr, axis=1, level=1).copy()

                    if df_tkr.empty:
                        continue

                    df_tkr = df_tkr.reset_index()
                    df_tkr.columns = [
                        c.lower().replace(" ", "_") if isinstance(c, str) else c
                        for c in df_tkr.columns
                    ]

                    rename_map = {"adj_close": "adj_close", "date": "date"}
                    for old, new in [
                        ("Date", "date"),
                        ("Adj Close", "adj_close"),
                        ("Close", "close"),
                    ]:
                        old_lower = old.lower().replace(" ", "_")
                        if old_lower in df_tkr.columns:
                            rename_map[old_lower] = new
                    df_tkr = df_tkr.rename(columns=rename_map)

                    if "adj_close" not in df_tkr.columns:
                        df_tkr["adj_close"] = df_tkr.get("close", np.nan)

                    df_tkr["date"] = pd.to_datetime(df_tkr["date"], errors="coerce")
                    df_tkr = df_tkr.dropna(subset=["date"])

                    # Drop non-trading calendar rows (e.g., weekend NaNs when mixed with crypto)
                    price_cols = [c for c in ("adj_close", "close") if c in df_tkr.columns]
                    if price_cols:
                        df_tkr = df_tkr.dropna(subset=price_cols, how="all")

                    if df_tkr.empty:
                        continue

                    df_tkr = df_tkr.sort_values("date").reset_index(drop=True)
                    out_dict[tkr] = df_tkr

                except Exception as exc:
                    print(f"⚠️ Failed processing {tkr}: {exc}")
                    continue

            # Persist batch cache only when the full requested batch succeeded
            if use_daily_cache and len(out_dict) == len(ticker_list):
                cache_frames = []
                for tkr, df in out_dict.items():
                    df_copy = df.copy()
                    df_copy["ticker"] = tkr
                    cache_frames.append(df_copy)
                if cache_frames:
                    combined = pd.concat(cache_frames, ignore_index=True)
                    _save_daily_cache(combined, cache_key, prefix="ohlcv_batch")
                    print(f"💾 Saved {len(out_dict)} tickers to daily cache")

            if single_mode:
                return next(iter(out_dict.values())) if out_dict else pd.DataFrame()
            return out_dict

        except Exception as exc:
            print(f"⚠️ Batch download failed, falling back to per-ticker: {exc}")

    # --- Per-Ticker Download (single ticker or fallback) ---
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)

    out_dict = {}
    iterator = (
        tqdm(ticker_list, desc="🌍 Fetching market data", unit="ticker")
        if show_progress and len(ticker_list) > 1
        else ticker_list
    )

    for tkr in iterator:
        try:
            cache_path = os.path.join(cache_dir, f"{tkr}.csv") if cache_dir else None
            if cache_path and os.path.exists(cache_path):
                df = pd.read_csv(cache_path, parse_dates=["date"])
                out_dict[tkr] = df
                continue

            df = yf.download(
                tkr,
                start=start,
                end=end,
                auto_adjust=False,
                progress=False,
                threads=False,
            )
            if df.empty:
                print(f"⚠️ {tkr}: no data returned.")
                continue

            if isinstance(df.columns, pd.MultiIndex):
                df.columns = [c[0] for c in df.columns]
            df = df.reset_index().rename(
                columns={"Date": "date", "Adj Close": "adj_close", "Close": "close"}
            )
            for col in ["open", "high", "low", "close", "adj_close", "volume"]:
                if col not in df.columns and col.capitalize() in df.columns:
                    df = df.rename(columns={col.capitalize(): col})

            if "adj_close" not in df.columns:
                df["adj_close"] = df.get("close", np.nan)

            df["date"] = pd.to_datetime(df["date"], errors="coerce")
            df = df.dropna(subset=["date"])
            price_cols = [c for c in ("adj_close", "close") if c in df.columns]
            if price_cols:
                df = df.dropna(subset=price_cols, how="all")
            if df.empty:
                continue
            df = df.sort_values("date").reset_index(drop=True)

            if cache_path:
                df.to_csv(cache_path, index=False)

            out_dict[tkr] = df

        except Exception as exc:
            print(f"⚠️ Failed {tkr}: {exc}")
            continue

    if single_mode:
        return next(iter(out_dict.values())) if out_dict else pd.DataFrame()
    return out_dict


# ============================================================
# Fetch Macro Data
# ============================================================


def fetch_macro_series(
    start_date: str = "2000-01-01", end_date: str | None = None
) -> pd.DataFrame:
    """Fetch global macro proxies including Oil, BTC, VIX, Rates, Curve, Credit, and USD."""
    proxies = {
        "Oil": "CL=F",
        "BTC": "BTC-USD",
        "VIX": "^VIX",
        "Rates10Y": "^TNX",
        "Rates2Y": "^IRX",
        "CreditHY": "HYG",
        "CreditGov": "IEF",
        "USD": "DX-Y.NYB",
    }

    raw_series: dict[str, pd.Series] = {}
    print(f"🌍 Fetching Macro Proxies: {list(proxies.keys())}...")

    for name, ticker in proxies.items():
        try:
            df = yf.download(
                ticker,
                start=start_date,
                end=end_date,
                progress=False,
                auto_adjust=False,
            )
            if not df.empty:
                if isinstance(df.columns, pd.MultiIndex):
                    df = df.copy()
                    df.columns = [c[0] for c in df.columns]
                col = "Adj Close" if "Adj Close" in df.columns else "Close"
                series = df[col]
                if isinstance(series, pd.DataFrame):
                    series = series.iloc[:, 0]
                series = series.copy()
                series.index = pd.to_datetime(series.index).tz_localize(None)
                series = series[~series.index.duplicated(keep="last")].sort_index().dropna()
                if not series.empty:
                    raw_series[name] = series
        except Exception as exc:
            print(f"⚠️ Failed to fetch {name} ({ticker}): {exc}")

    if not raw_series:
        return pd.DataFrame()

    # Compute returns on each proxy's native trading calendar BEFORE aligning onto a union index
    # so weekend/holiday NaNs from heterogeneous calendars (e.g., 7-day BTC) never turn Monday or
    # post-holiday returns into NaN under pandas 3.x (where pct_change no longer pads).
    feature_series: dict[str, pd.Series] = {}
    if "Oil" in raw_series:
        feature_series["macro_Oil"] = raw_series["Oil"].pct_change()
    if "BTC" in raw_series:
        feature_series["macro_BTC"] = raw_series["BTC"].pct_change()
    if "VIX" in raw_series:
        feature_series["macro_VIX"] = raw_series["VIX"]
    if "Rates10Y" in raw_series:
        feature_series["macro_Rates"] = raw_series["Rates10Y"]
    if "Rates10Y" in raw_series and "Rates2Y" in raw_series:
        feature_series["macro_Curve"] = raw_series["Rates10Y"] - raw_series["Rates2Y"]
    if "CreditHY" in raw_series and "CreditGov" in raw_series:
        hy_ret = raw_series["CreditHY"].pct_change()
        gov_ret = raw_series["CreditGov"].pct_change()
        feature_series["macro_CreditSpread"] = hy_ret - gov_ret
    if "USD" in raw_series:
        feature_series["macro_USD"] = raw_series["USD"].pct_change()

    if not feature_series:
        return pd.DataFrame()

    return pd.concat(feature_series, axis=1).sort_index()


# ============================================================
# Unified Dataset Builder
# ============================================================


def build_dataset(
    tickers: str | list[str],
    start: str = "2000-01-01",
    end: str | None = None,
    window: int = 15,
    cache_dir: str | None = None,
    show_progress: bool = True,
    keep_price: bool = False,
) -> pd.DataFrame:
    """Fetch raw OHLCV data and build a standardized volatility dataset.

    Computes daily returns from ``adj_close`` (fallback ``close``) and annualized realized
    volatility over ``window`` trading days.

    :param keep_price: When ``True``, retains the ``close`` column alongside
        ``['date', 'return', 'realized_vol', 'ticker']`` so downstream momentum
        calculations work without altering default training schemas (``False``).
    :raises ValueError: If no valid data is returned for any ticker.
    :return: Tidy DataFrame sorted by ``['ticker', 'date']``.
    """
    data = fetch_ohlcv(
        tickers=tickers,
        start=start,
        end=end,
        cache_dir=cache_dir,
        show_progress=show_progress,
    )

    data_dict: dict[str, pd.DataFrame]
    if isinstance(data, pd.DataFrame):
        if data.empty:
            raise ValueError("No valid data returned for any ticker.")
        assert isinstance(tickers, str)
        data_dict = {tickers.upper().strip(): data}
    else:
        data_dict = data

    frames = []
    for tkr, raw_df in data_dict.items():
        if raw_df is None or raw_df.empty:
            continue
        df = raw_df.copy()
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.droplevel(1)
        df.columns = [c.lower() if isinstance(c, str) else c for c in df.columns]

        if "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"], errors="coerce")
            df = df.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)

        if "adj_close" in df.columns and df["adj_close"].notna().any():
            price_col = "adj_close"
        elif "close" in df.columns and df["close"].notna().any():
            price_col = "close"
        else:
            continue

        # Remove non-trading NaN price rows (e.g., weekend rows in mixed equity/crypto batches)
        df = df.dropna(subset=[price_col]).reset_index(drop=True)
        if df.empty:
            continue

        df["return"] = df[price_col].pct_change()
        df["realized_vol"] = df["return"].rolling(window).std() * np.sqrt(252)

        cols = ["date", "return", "realized_vol"]
        if keep_price:
            if "close" not in df.columns:
                df["close"] = df[price_col]
            else:
                df["close"] = df["close"].fillna(df[price_col])
            cols.append("close")

        temp = df[cols].dropna().copy()
        if temp.empty:
            continue
        temp["ticker"] = tkr
        frames.append(temp)

    if not frames:
        raise ValueError("No valid data returned for any ticker.")

    return (
        pd.concat(frames, ignore_index=True)
        .sort_values(["ticker", "date"])
        .reset_index(drop=True)
    )


# ============================================================
# Earnings Events Fetcher (Concurrent + Collision-Free Cache)
# ============================================================


def _fetch_single_earnings(
    ticker: str, ts_start: pd.Timestamp, ts_end: pd.Timestamp
) -> pd.DataFrame | None:
    """Fetch earnings dates for a single ticker (for concurrent execution)."""
    for attempt in range(2):
        try:
            ticker_obj = yf.Ticker(ticker)
            ed = ticker_obj.earnings_dates

            if ed is None or ed.empty:
                return None

            ed = ed.reset_index()
            if "Earnings Date" in ed.columns:
                ed = ed.rename(columns={"Earnings Date": "Date"})
            elif "Event Date" in ed.columns:
                ed = ed.rename(columns={"Event Date": "Date"})

            ed["Date"] = pd.to_datetime(ed["Date"]).dt.tz_localize(None).dt.normalize()
            ed["Ticker"] = ticker

            mask = (ed["Date"] >= ts_start) & (ed["Date"] <= ts_end)
            result = ed.loc[mask, ["Date", "Ticker"]]
            return result if not result.empty else None

        except Exception:
            if attempt == 0:
                time.sleep(0.5)
                continue
            return None
    return None


def fetch_earnings_dates(
    tickers: list[str],
    start_date: str,
    end_date: str,
    use_daily_cache: bool = True,
    max_workers: int = 5,
) -> pd.DataFrame:
    """Fetch earnings dates for multiple tickers concurrently with daily caching."""
    ticker_list = list(dict.fromkeys(t.upper().strip() for t in tickers))
    cache_key = _build_cache_key("earnings", ticker_list, start_date, end_date)

    if use_daily_cache:
        cached_df = _load_daily_cache(cache_key)
        if cached_df is not None:
            print("✅ Loaded earnings from daily cache")
            return cached_df

    ts_start = pd.to_datetime(start_date).tz_localize(None)
    ts_end = pd.to_datetime(end_date).tz_localize(None)

    events = []
    failed_count = 0

    print(f"📅 Fetching earnings for {len(ticker_list)} tickers (concurrent)...")

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(_fetch_single_earnings, t, ts_start, ts_end): t
            for t in ticker_list
        }

        completed = 0
        total = len(futures)

        for future in as_completed(futures):
            completed += 1
            if completed % 50 == 0 or completed == total:
                print(f"   Progress: {completed}/{total} tickers")

            result = future.result()
            if result is not None:
                events.append(result)
            else:
                failed_count += 1

    if failed_count > 0:
        print(f"⚠️ {failed_count} tickers had no earnings data")

    if not events:
        return pd.DataFrame(columns=["date", "ticker"])

    df = pd.concat(events, ignore_index=True)
    df = df.rename(columns={"Date": "date", "Ticker": "ticker"})
    df = df.sort_values(["ticker", "date"]).reset_index(drop=True)

    if use_daily_cache:
        _save_daily_cache(df, cache_key, prefix="earnings")
        print("💾 Saved earnings to daily cache")

    return df
