"""Pydantic v2 contracts defining typed boundaries between VolSense inference, CLI, and UI."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, field_validator


def _coerce_opt_finite(value: object) -> float | None:
    """Coerce non-finite optional float inputs (NaN/inf) to None for strict RFC 8259 JSON."""
    if value is None:
        return None
    if isinstance(value, (int, float, np.floating, np.integer)):
        num = float(value)
        return num if math.isfinite(num) else None
    return value  # type: ignore[return-value]


class ForecastConfig(BaseModel):
    """Runtime configuration for VolSense inference."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    model_version: str = "volnetx"
    checkpoints_dir: str | None = None
    device: str = "auto"
    lookback_days: int = Field(default=200, ge=30)
    include_macro: bool = True
    include_earnings: bool = True


class RealizedVolPoint(BaseModel):
    """Compact historical realized-volatility datapoint for cached charts."""

    model_config = ConfigDict(allow_inf_nan=False)

    date: str
    realized_vol: float


class TickerForecast(BaseModel):
    """Per-ticker snapshot forecast with multi-horizon predictions, momentum, and history."""

    model_config = ConfigDict(allow_inf_nan=False)

    ticker: str
    asof_date: str | None = None
    realized_vol: float | None = None
    pred_vol_1: float | None = None
    pred_vol_5: float | None = None
    pred_vol_10: float | None = None
    predictions: dict[int, float] = Field(default_factory=dict)
    vol_diff: float | None = None
    vol_direction: float | None = None
    momentum_5d: float = 0.0
    momentum_10d: float = 0.0
    momentum_20d: float = 0.0
    recent_history: list[RealizedVolPoint] = Field(default_factory=list)

    @field_validator(
        "realized_vol",
        "pred_vol_1",
        "pred_vol_5",
        "pred_vol_10",
        "vol_diff",
        "vol_direction",
        mode="before",
    )
    @classmethod
    def _clean_optional_floats(cls, v: object) -> float | None:
        return _coerce_opt_finite(v)

    @field_validator("momentum_5d", "momentum_10d", "momentum_20d", mode="before")
    @classmethod
    def _clean_momentum(cls, v: object) -> float:
        coerced = _coerce_opt_finite(v)
        return 0.0 if coerced is None else coerced


class SignalRecord(BaseModel):
    """Cross-sectional signal and regime classification record for a (ticker, horizon) pair."""

    model_config = ConfigDict(allow_inf_nan=False)

    ticker: str
    date: str
    horizon: int
    forecast_vol: float
    today_vol: float | None = None
    vol_zscore: float | None = None
    vol_spread: float | None = None
    term_spread_10v5: float | None = None
    xsec_rank: float | None = None
    signal_strength: float | None = None
    regime_flag: str | None = None
    sector: str = "Unknown"
    sector_mean: float | None = None
    sector_std: float | None = None
    sector_median: float | None = None
    sector_z: float | None = None
    rank_sector: float | None = None
    rank_universe: float | None = None
    momentum_5d: float = 0.0
    momentum_10d: float = 0.0
    momentum_20d: float = 0.0
    position: str = "NEUTRAL"
    action: str = "Wait"

    @field_validator(
        "today_vol",
        "vol_zscore",
        "vol_spread",
        "term_spread_10v5",
        "xsec_rank",
        "signal_strength",
        "sector_mean",
        "sector_std",
        "sector_median",
        "sector_z",
        "rank_sector",
        "rank_universe",
        mode="before",
    )
    @classmethod
    def _clean_optional_signal_floats(cls, v: object) -> float | None:
        return _coerce_opt_finite(v)

    @field_validator("momentum_5d", "momentum_10d", "momentum_20d", mode="before")
    @classmethod
    def _clean_signal_momentum(cls, v: object) -> float:
        coerced = _coerce_opt_finite(v)
        return 0.0 if coerced is None else coerced


class UniverseSnapshot(BaseModel):
    """Complete daily snapshot of forecasts, cross-sectional signals, and compact history."""

    model_config = ConfigDict(allow_inf_nan=False)

    asof_date: str
    model_version: str
    horizons: list[int] = Field(default_factory=lambda: [1, 5, 10])
    forecasts: list[TickerForecast] = Field(default_factory=list)
    signals: list[SignalRecord] = Field(default_factory=list)

    def to_predictions_df(self) -> pd.DataFrame:
        """Convert snapshot forecasts into the wide prediction DataFrame schema."""
        if not self.forecasts:
            return pd.DataFrame(
                columns=[
                    "ticker",
                    "realized_vol",
                    *[f"pred_vol_{h}" for h in self.horizons],
                    "vol_diff",
                    "vol_direction",
                    "momentum_5d",
                    "momentum_10d",
                    "momentum_20d",
                ]
            )

        rows = []
        for fc in self.forecasts:
            row: dict[str, object] = {
                "ticker": fc.ticker,
                "realized_vol": fc.realized_vol,
            }
            for h in self.horizons:
                val = fc.predictions.get(h)
                if val is None:
                    val = getattr(fc, f"pred_vol_{h}", None)
                row[f"pred_vol_{h}"] = val
            row["vol_diff"] = fc.vol_diff
            row["vol_direction"] = fc.vol_direction
            row["momentum_5d"] = fc.momentum_5d
            row["momentum_10d"] = fc.momentum_10d
            row["momentum_20d"] = fc.momentum_20d
            rows.append(row)
        df = pd.DataFrame(rows)
        numeric_cols = [c for c in df.columns if c != "ticker"]
        for col in numeric_cols:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        return df

    def to_signals_df(self) -> pd.DataFrame:
        """Convert snapshot signals into the canonical long SignalEngine DataFrame."""
        if not self.signals:
            return pd.DataFrame(columns=list(SignalRecord.model_fields.keys()))
        df = pd.DataFrame([s.model_dump() for s in self.signals])
        df["date"] = pd.to_datetime(df["date"])
        numeric_signal_cols = (
            "forecast_vol",
            "today_vol",
            "vol_zscore",
            "vol_spread",
            "term_spread_10v5",
            "xsec_rank",
            "signal_strength",
            "sector_mean",
            "sector_std",
            "sector_median",
            "sector_z",
            "rank_sector",
            "rank_universe",
            "momentum_5d",
            "momentum_10d",
            "momentum_20d",
        )
        for col in numeric_signal_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        return df

    def get_ticker_forecast(self, ticker: str) -> TickerForecast | None:
        """Return the :class:`TickerForecast` for ``ticker`` (case-insensitive) if present."""
        target = ticker.upper().strip()
        for fc in self.forecasts:
            if fc.ticker.upper() == target:
                return fc
        return None

    def get_ticker_history(self, ticker: str) -> pd.DataFrame:
        """Return the compact realized-volatility history DataFrame for ``ticker``."""
        fc = self.get_ticker_forecast(ticker)
        if fc is None or not fc.recent_history:
            return pd.DataFrame(columns=["date", "realized_vol"])
        df = pd.DataFrame([pt.model_dump() for pt in fc.recent_history])
        df["date"] = pd.to_datetime(df["date"])
        return df.sort_values("date").reset_index(drop=True)


__all__ = [
    "ForecastConfig",
    "RealizedVolPoint",
    "SignalRecord",
    "TickerForecast",
    "UniverseSnapshot",
]
