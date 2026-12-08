"""Feature engineering pipeline for VolSense volatility forecasting."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd

from volsense_core.data.fetch import fetch_earnings_dates, fetch_macro_series
from volsense_core.data.universe import (
    EARNINGS_ELIGIBLE_TICKERS,
    get_ticker_type_map,
    is_earnings_eligible,
)

EPS = 1e-6

# Canonical 22 engineered extra features and 23 total ordered input features for VolNetX
VOLNETX_22_EXTRA_FEATURES: tuple[str, ...] = (
    "vol_10d",
    "vol_20d",
    "vol_60d",
    "vol_3d",
    "vol_vol",
    "vol_ratio",
    "vol_chg",
    "abs_return",
    "market_stress",
    "vol_stress",
    "rsi_14",
    "macro_VIX",
    "macro_CreditSpread",
    "macro_Curve",
    "macro_USD",
    "event_earnings_heat",
    "macro_Oil",
    "macro_Rates",
    "macro_BTC",
    "return_sharpe_20d",
    "skew_5d",
    "skew_scaled_return",
)

VOLNETX_23_FEATURES: tuple[str, ...] = ("return", *VOLNETX_22_EXTRA_FEATURES)

CORE_COLUMNS: tuple[str, ...] = (
    "date",
    "ticker",
    "return",
    "realized_vol",
    "realized_vol_log",
)

DEFAULT_FEATURES: tuple[str, ...] = (
    # Vol Dynamics
    "vol_3d",
    "vol_10d",
    "vol_20d",
    "vol_60d",
    "vol_ratio",
    "vol_chg",
    "vol_vol",
    "ewma_vol_10d",
    # Distribution
    "vol_skew_20d",
    "vol_kurt_20d",
    "vol_entropy",
    "skew_5d",
    "skew_scaled_return",
    # Price / Tech
    "return_sharpe_20d",
    "abs_return",
    "ret_sq",
    "rsi_14",
    "macd_diff",
    # Stress / Calendar
    "market_stress",
    "market_stress_1d_lag",
    "vol_stress",
    "day_of_week",
    "month_sin",
    "month_cos",
    # Macro (Legacy + Tier 2)
    "macro_Oil",
    "macro_BTC",
    "macro_VIX",
    "macro_Rates",
    "macro_CreditSpread",
    "macro_Curve",
    "macro_USD",
)

_PROTECTED_TARGET_COLS: frozenset[str] = frozenset({"realized_vol", "realized_vol_log"})


def _flatten_cols(df: pd.DataFrame) -> pd.DataFrame:
    """Flatten MultiIndex columns (common from yfinance) into a single level."""
    if isinstance(df.columns, pd.MultiIndex):
        df = df.copy()
        df.columns = [c[0] if isinstance(c, tuple) else c for c in df.columns]
        df.columns.name = None
    return df


def _ensure_sorted_by_ticker_date(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy sorted chronologically per ticker when date/ticker exist."""
    if "ticker" in df.columns and "date" in df.columns:
        return df.sort_values(["ticker", "date"]).reset_index(drop=True)
    if "date" in df.columns:
        return df.sort_values("date").reset_index(drop=True)
    return df.copy()


def _to_naive_ns(series: pd.Series) -> pd.Series:
    """Coerce a date-like Series to timezone-naive datetime64[ns]."""
    try:
        dt = pd.to_datetime(series, errors="coerce")
    except ValueError:
        # Mixed UTC-offset strings (e.g., across DST transitions) require utc=True in pandas 3.x.
        dt = pd.to_datetime(series, errors="coerce", utc=True)
    if isinstance(dt.dtype, pd.DatetimeTZDtype):
        dt = dt.dt.tz_localize(None)
    return dt.dt.as_unit("ns")


def _vol_entropy(values: np.ndarray) -> float:
    """Compute histogram entropy of a rolling realized-volatility window."""
    hist = np.histogram(values, bins=10, density=True)[0]
    return float(-np.sum(hist * np.log(hist + 1e-6)))


def _rsi_14(series: pd.Series) -> pd.Series:
    """Compute 14-day RSI on a single ticker's return series."""
    delta = series.diff()
    gain = delta.where(delta > 0, 0.0).rolling(14).mean()
    loss = -delta.where(delta < 0, 0.0).rolling(14).mean()
    rs = gain / (loss + 1e-6)
    return 100.0 - (100.0 / (1.0 + rs))


def _macd_diff(series: pd.Series) -> pd.Series:
    """Compute MACD histogram (MACD - signal) on a single ticker's return series."""
    ema_fast = series.ewm(span=12, adjust=False).mean()
    ema_slow = series.ewm(span=26, adjust=False).mean()
    macd = ema_fast - ema_slow
    signal = macd.ewm(span=9, adjust=False).mean()
    return macd - signal


def compute_base_features(
    df: pd.DataFrame, eps: float = EPS, vol_lookback: int = 10
) -> pd.DataFrame:
    """Compute and ensure core features exist on the input DataFrame.

    Ensures and/or computes:
      - ``date`` (datetime) and ``ticker`` (defaults to ``'UNK'`` if missing)
      - ``return``: pct-change of Adj Close / adj_close (or Close / close)
      - ``realized_vol``: per-ticker rolling std of return annualized by sqrt(252)
      - ``realized_vol_log``: ``log(realized_vol + eps)``
    """
    df = _flatten_cols(df.copy())

    # date column
    if "date" not in df.columns:
        if isinstance(df.index, pd.DatetimeIndex):
            index_col = df.index.name or "index"
            df = df.reset_index().rename(columns={index_col: "date"})
        else:
            raise ValueError(
                "Input DataFrame must contain a 'date' column or a DatetimeIndex."
            )
    df["date"] = pd.to_datetime(df["date"], errors="coerce")

    # ticker column
    if "ticker" not in df.columns:
        df["ticker"] = "UNK"

    df = df.sort_values(["ticker", "date"]).reset_index(drop=True)

    # returns
    if "return" not in df.columns:
        price_col = None
        for candidate in ("Adj Close", "adj_close", "Close", "close"):
            if candidate in df.columns:
                price_col = candidate
                break

        if price_col is None:
            raise KeyError(
                "Cannot compute 'return': expected 'Adj Close' or 'Close' "
                "when 'return' is not present."
            )

        df["return"] = df.groupby("ticker", sort=False)[price_col].pct_change()

    # realized volatility
    if "realized_vol" not in df.columns:
        df["realized_vol"] = (
            df.groupby("ticker", sort=False)["return"].transform(
                lambda s: s.rolling(vol_lookback, min_periods=3).std()
            )
            * np.sqrt(252)
        )

    # log target
    df["realized_vol_log"] = np.log(df["realized_vol"].astype(float) + eps)

    return df.sort_values(["ticker", "date"]).reset_index(drop=True)


def add_rolling_features(df: pd.DataFrame, eps: float = EPS) -> pd.DataFrame:
    """Add strictly per-ticker rolling volatility features and return Sharpe ratio.

    Computes per-ticker:
      - ``vol_3d``, ``vol_10d``, ``vol_20d``, ``vol_60d``
      - ``vol_ratio``, ``vol_chg``, ``vol_vol``, ``ewma_vol_10d``
      - ``return_sharpe_20d``
    """
    df = _ensure_sorted_by_ticker_date(df)
    if "ticker" not in df.columns:
        df["ticker"] = "UNK"
    g = df.groupby("ticker", sort=False)

    df["vol_3d"] = g["realized_vol"].transform(lambda s: s.rolling(3, min_periods=1).mean())
    df["vol_10d"] = g["realized_vol"].transform(lambda s: s.rolling(10, min_periods=1).mean())
    df["vol_20d"] = g["realized_vol"].transform(lambda s: s.rolling(20).mean())
    df["vol_60d"] = g["realized_vol"].transform(lambda s: s.rolling(60).mean())
    df["vol_ratio"] = df["vol_3d"] / (df["vol_10d"] + eps)
    df["vol_chg"] = df["vol_3d"] - df["vol_10d"]
    df["vol_vol"] = g["realized_vol"].transform(lambda s: s.rolling(10, min_periods=2).std())
    df["ewma_vol_10d"] = g["realized_vol"].transform(
        lambda s: s.ewm(span=10, adjust=False).mean()
    )

    ret_mean_20d = g["return"].transform(lambda s: s.rolling(20).mean())
    ret_std_20d = g["return"].transform(lambda s: s.rolling(20).std())
    df["return_sharpe_20d"] = ret_mean_20d / ret_std_20d
    return df


def add_market_features(
    df: pd.DataFrame,
    eps: float = EPS,
    include: Iterable[str] | None = None,
) -> pd.DataFrame:
    """Add cross-sectional market stress and strictly per-ticker distribution/tech features.

    When ``include`` is provided, skips expensive optional features (such as ``vol_entropy``,
    ``vol_skew_20d``, ``vol_kurt_20d``, ``macd_diff``) that are not requested.
    """
    df = _ensure_sorted_by_ticker_date(df)
    if "ticker" not in df.columns:
        df["ticker"] = "UNK"

    include_set = set(include) if include is not None else None

    # Cross-sectional market dispersion (intentionally aggregated across tickers by date)
    df["market_stress"] = df.groupby("date")["return"].transform("std")

    g = df.groupby("ticker", sort=False)
    if include_set is None or "market_stress_1d_lag" in include_set:
        df["market_stress_1d_lag"] = g["market_stress"].shift(1)

    def _skew5(x: np.ndarray) -> float:
        if len(x) < 3:
            return np.nan
        m, sd = np.mean(x), np.std(x)
        sd = sd if sd > 0 else eps
        return float(np.mean(((x - m) / sd) ** 3))

    # Per-ticker distribution & higher-order volatility features
    if (
        include_set is None
        or "skew_5d" in include_set
        or "skew_scaled_return" in include_set
    ):
        df["skew_5d"] = g["return"].transform(
            lambda s: s.rolling(5, min_periods=3).apply(_skew5, raw=True)
        )
    if include_set is None or "vol_skew_20d" in include_set:
        df["vol_skew_20d"] = g["realized_vol"].transform(lambda s: s.rolling(20).skew())
    if include_set is None or "vol_kurt_20d" in include_set:
        df["vol_kurt_20d"] = g["realized_vol"].transform(lambda s: s.rolling(20).kurt())
    if include_set is None or "vol_entropy" in include_set:
        df["vol_entropy"] = g["realized_vol"].transform(
            lambda s: s.rolling(20).apply(_vol_entropy, raw=True)
        )

    # Row-wise absolute return moments
    df["abs_return"] = df["return"].abs()
    if include_set is None or "ret_sq" in include_set:
        df["ret_sq"] = df["return"] ** 2

    # Per-ticker technical indicators
    if include_set is None or "rsi_14" in include_set:
        df["rsi_14"] = g["return"].transform(_rsi_14)
    if include_set is None or "macd_diff" in include_set:
        df["macd_diff"] = g["return"].transform(_macd_diff)

    # Interactive features
    if include_set is None or "vol_stress" in include_set:
        df["vol_stress"] = df["vol_ratio"] * df["market_stress"]
    if include_set is None or "skew_scaled_return" in include_set:
        df["skew_scaled_return"] = df["abs_return"] * df["skew_5d"]

    # Clean up extreme values on numeric feature columns (preserve core target NaNs)
    num_cols = [
        col
        for col in df.select_dtypes(include=[np.number]).columns
        if col not in _PROTECTED_TARGET_COLS
    ]
    df[num_cols] = df[num_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)

    return df


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add calendar encodings (``day_of_week``, ``month_sin``, ``month_cos``)."""
    df = df.copy()
    df["day_of_week"] = df["date"].dt.day_of_week / 6.0
    df["month_sin"] = np.sin(2 * np.pi * df["date"].dt.month / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["date"].dt.month / 12)
    return df


# ============================================================
# Macro Data
# ============================================================


def attach_macro_features(df: pd.DataFrame) -> pd.DataFrame:
    """Merge macro features onto the ticker dataset and forward-fill strictly per ticker."""
    df = _ensure_sorted_by_ticker_date(df)
    if df.empty or "date" not in df.columns:
        return df

    df["date"] = _to_naive_ns(df["date"])
    min_dt = df["date"].min()
    max_dt = df["date"].max()
    if pd.isna(min_dt) or pd.isna(max_dt):
        return df

    # 1. Fetch macro proxies for the dataset span
    start = min_dt.strftime("%Y-%m-%d")
    end = max_dt.strftime("%Y-%m-%d")
    macros = fetch_macro_series(start, end)
    if macros is None or macros.empty:
        return df

    # 2. Align macro index to unique, non-null tz-naive nanosecond timestamps
    macros = macros.copy()
    macros.index = pd.DatetimeIndex(_to_naive_ns(pd.Series(macros.index)))
    macros = macros.loc[macros.index.notna()]
    macros = macros[~macros.index.duplicated(keep="last")]
    if macros.empty:
        return df

    overlapping = [c for c in macros.columns if c in df.columns]
    if overlapping:
        df = df.drop(columns=overlapping)

    # 3. Left join on aligned tz-naive nanosecond timestamps
    merged = df.merge(macros, left_on="date", right_index=True, how="left")

    # 4. Forward-fill gaps strictly within each ticker in chronological order
    macro_cols = [c for c in merged.columns if c.startswith("macro_")]
    if macro_cols:
        if "ticker" in merged.columns:
            merged = merged.sort_values(["ticker", "date"]).reset_index(drop=True)
            merged[macro_cols] = (
                merged.groupby("ticker", sort=False)[macro_cols].ffill().fillna(0.0)
            )
        else:
            merged = merged.sort_values("date").reset_index(drop=True)
            merged[macro_cols] = merged[macro_cols].ffill().fillna(0.0)

    return merged


def add_earnings_heat(df: pd.DataFrame, earnings_df: pd.DataFrame | None) -> pd.DataFrame:
    """Add ``event_earnings_heat`` inversely proportional to days until next earnings."""
    df = df.copy()
    df["date"] = _to_naive_ns(df["date"])
    if "ticker" not in df.columns:
        df["ticker"] = "UNK"

    if earnings_df is None or earnings_df.empty or df.empty:
        df["event_earnings_heat"] = 0.0
        return df

    # 1. Normalize earnings columns and align join key dtypes (datetime64[ns] & string)
    earnings_clean = earnings_df.rename(columns={"Date": "date", "Ticker": "ticker"})
    if not {"ticker", "date"}.issubset(earnings_clean.columns):
        df["event_earnings_heat"] = 0.0
        return df
    earnings_clean = earnings_clean[["ticker", "date"]].copy()
    earnings_clean["date"] = _to_naive_ns(earnings_clean["date"])
    earnings_clean = earnings_clean.dropna(subset=["date", "ticker"])
    if earnings_clean.empty:
        df["event_earnings_heat"] = 0.0
        return df

    earnings_clean["ticker"] = earnings_clean["ticker"].astype("string")
    earnings_clean = earnings_clean.sort_values("date").drop_duplicates()
    next_col = "_volsense_next_earnings_date"
    days_col = "_volsense_days_until"
    earnings_clean[next_col] = earnings_clean["date"]

    # 2. Separate NaT rows (merge_asof requires non-null join keys)
    valid_mask = df["date"].notna()
    valid_df = df.loc[valid_mask].copy()
    invalid_df = df.loc[~valid_mask].copy()
    if not invalid_df.empty:
        invalid_df["event_earnings_heat"] = 0.0

    if valid_df.empty:
        return invalid_df.sort_values(["ticker", "date"]).reset_index(drop=True)

    valid_df["ticker"] = valid_df["ticker"].astype("string")
    valid_df = valid_df.sort_values("date")

    # 3. Forward as-of join per ticker
    merged = pd.merge_asof(
        valid_df,
        earnings_clean[["ticker", next_col, "date"]],
        by="ticker",
        on="date",
        direction="forward",
        allow_exact_matches=True,
    )

    # 4. Calculate inverse-day heat (capped at 60-day lookahead window)
    merged[days_col] = (merged[next_col] - merged["date"]).dt.days
    merged[days_col] = merged[days_col].fillna(999)
    merged["event_earnings_heat"] = 1.0 / (merged[days_col] + 1.0)
    merged.loc[merged[days_col] > 60, "event_earnings_heat"] = 0.0
    # Shared eligibility guard: zero out non-equity tickers (ETFs, commodities, crypto, bonds, FX)
    eligible_mask = merged["ticker"].astype(str).str.upper().str.strip().isin(
        EARNINGS_ELIGIBLE_TICKERS
    )
    merged.loc[~eligible_mask, "event_earnings_heat"] = 0.0
    merged = merged.drop(columns=[next_col, days_col])

    if not invalid_df.empty:
        invalid_df["ticker"] = invalid_df["ticker"].astype("string")
        merged = pd.concat([merged, invalid_df], ignore_index=True)

    return merged.sort_values(["ticker", "date"]).reset_index(drop=True)


def add_ticker_type_column(df: pd.DataFrame, version: str = "v507") -> pd.DataFrame:
    """Add a ``ticker_type`` column identifying asset class (Equity, ETF, Crypto, etc.)."""
    df = df.copy()
    type_map = get_ticker_type_map(version)
    df["ticker_type"] = df["ticker"].map(type_map).fillna("Unknown")
    return df


def build_features(
    df: pd.DataFrame,
    include: Iterable[str] | None = None,
    exclude: Iterable[str] | None = None,
    include_earnings: bool = False,
    include_macro: bool = True,
) -> pd.DataFrame:
    """Build the full VolSense feature matrix with deterministic column ordering.

    Pipeline:
      1. ``compute_base_features``
      2. ``add_rolling_features``
      3. ``add_market_features``
      4. ``add_calendar_features``
      5. ``add_ticker_type_column``
      6. (optional) ``add_earnings_heat``
      7. (optional) ``attach_macro_features`` (skipped when no ``macro_*`` feature is requested)
      8. Filter to canonical core columns + requested engineered features in deterministic order
    """
    requested = list(include) if include is not None else list(DEFAULT_FEATURES)
    exclude_set = set(exclude or ())

    df = compute_base_features(df)
    df = add_rolling_features(df)
    df = add_market_features(df, include=requested if include is not None else None)
    df = add_calendar_features(df)
    df = add_ticker_type_column(df, version="v507")

    if include_earnings:
        if "ticker" not in df.columns or "date" not in df.columns:
            raise ValueError("Input dataframe must contain 'ticker' and 'date' columns")

        if df.empty or df["date"].isna().all():
            df["event_earnings_heat"] = 0.0
        else:
            eligible_tickers = [
                t for t in df["ticker"].unique().tolist() if is_earnings_eligible(str(t))
            ]
            if eligible_tickers:
                start_date = str(df["date"].min().date())
                end_date = str((df["date"].max() + pd.Timedelta(days=90)).date())
                earnings_df = fetch_earnings_dates(eligible_tickers, start_date, end_date)
                df = add_earnings_heat(df, earnings_df)
            else:
                df["event_earnings_heat"] = 0.0

        requested.extend(["event_earnings_heat", "ticker_type"])

    ordered_features = [col for col in requested if col not in exclude_set]
    needs_macro = include_macro and any(col.startswith("macro_") for col in ordered_features)
    if needs_macro:
        df = attach_macro_features(df)

    # Deterministic column ordering: CORE_COLUMNS followed by requested features
    cols = [col for col in dict.fromkeys((*CORE_COLUMNS, *ordered_features)) if col in df.columns]
    df = df.loc[:, ~df.columns.duplicated()]

    return df[cols].sort_values(["ticker", "date"]).reset_index(drop=True)
