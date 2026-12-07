"""Headless forecasting runtime for pretrained VolSense models."""

from __future__ import annotations

import logging
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from volsense_core.data.feature_engineering import build_features
from volsense_core.data.fetch import build_dataset
from volsense_inference.analytics import Analytics
from volsense_inference.model_loader import load_model
from volsense_inference.predictor import attach_realized, predict_batch

logger = logging.getLogger(__name__)


def _latest_momentum(series: pd.Series, lag: int) -> float:
    """Compute trailing ``lag``-day simple return on a sorted close price series."""
    clean = series.dropna()
    if len(clean) <= lag:
        return 0.0
    prev = float(clean.iloc[-(lag + 1)])
    curr = float(clean.iloc[-1])
    if not np.isfinite(prev) or not np.isfinite(curr) or prev == 0.0:
        return 0.0
    return (curr / prev) - 1.0


class Forecast:
    """High-level runtime interface for snapshot volatility forecasting."""

    def __init__(
        self,
        model_version: str = "volnetx",
        checkpoints_dir: str | Path | None = None,
        start: str = "2005-01-01",
        device: str = "cpu",
        lookback_days: int = 240,
        include_macro: bool | None = None,
        include_earnings: bool | None = None,
    ) -> None:
        logger.info("Initializing VolSense Forecast (model=%s, device=%s)", model_version, device)
        self.model_version = model_version
        self.checkpoints_dir = checkpoints_dir
        self.start = start
        self.device = device
        self.lookback_days = int(lookback_days)

        self.model, self.meta, self.scalers, self.ticker_to_id, self.features = load_model(
            model_version=model_version,
            checkpoints_dir=checkpoints_dir,
            device=device,
        )

        self.window = int(self.meta.get("window", 40))
        self.vol_window = int(
            self.meta.get("vol_window")
            or self.meta.get("rv_window")
            or self.meta.get("realized_window")
            or 15
        )
        raw_horizons = self.meta.get("horizons", [1])
        self.horizons = (
            [raw_horizons] if isinstance(raw_horizons, int) else [int(h) for h in raw_horizons]
        )

        # Auto-infer macro/earnings flags from model features unless explicitly specified
        self.include_macro = (
            any(f.startswith("macro_") for f in self.features)
            if include_macro is None
            else bool(include_macro)
        )
        self.include_earnings = (
            ("event_earnings_heat" in self.features)
            if include_earnings is None
            else bool(include_earnings)
        )

        self.predictions: pd.DataFrame | None = None
        self.df_recent: pd.DataFrame | None = None
        self.signals: Analytics | None = None

    # ------------------------------------------------------------------
    # Data & Forecasting
    # ------------------------------------------------------------------
    def _prepare_data(
        self, tickers: list[str], *, show_progress: bool = False
    ) -> pd.DataFrame:
        """Fetch recent OHLCV (with ``close`` retained) and engineer model features."""
        end_date = date.today()
        start_date = (end_date - timedelta(days=self.lookback_days)).strftime("%Y-%m-%d")

        # Request keep_price=True so downstream momentum_5d/10d/20d populate accurately
        df_raw = build_dataset(
            tickers=tickers,
            start=start_date,
            end=end_date.strftime("%Y-%m-%d"),
            window=self.vol_window,
            cache_dir=None,
            show_progress=show_progress,
            keep_price=True,
        )

        extra_include = [f for f in self.features if f != "return"] if self.features else None
        df_recent = build_features(
            df_raw,
            include=extra_include,
            include_macro=self.include_macro,
            include_earnings=self.include_earnings,
        )
        df_recent = df_recent.copy()
        df_recent["ticker"] = df_recent["ticker"].astype(str).str.upper().str.strip()

        # Re-attach close price with aligned datetime64[ns] & normalized uppercase ticker keys
        if "close" in df_raw.columns and "close" not in df_recent.columns:
            price_lookup = df_raw[["date", "ticker", "close"]].copy()
            price_lookup["date"] = (
                pd.to_datetime(price_lookup["date"]).dt.tz_localize(None).dt.as_unit("ns")
            )
            price_lookup["ticker"] = (
                price_lookup["ticker"].astype(str).str.upper().str.strip().astype("string")
            )
            df_recent["date"] = (
                pd.to_datetime(df_recent["date"]).dt.tz_localize(None).dt.as_unit("ns")
            )
            df_recent["ticker"] = df_recent["ticker"].astype("string")
            df_recent = df_recent.merge(price_lookup, on=["date", "ticker"], how="left")
            df_recent["ticker"] = df_recent["ticker"].astype(str)

        self.df_recent = df_recent
        return df_recent

    def run(
        self, tickers: str | list[str], *, show_progress: bool = False
    ) -> pd.DataFrame:
        """Generate multi-horizon snapshot forecasts with realized vol and momentum."""
        ticker_list = [tickers] if isinstance(tickers, str) else list(tickers)
        ticker_list = list(dict.fromkeys(t.upper().strip() for t in ticker_list))

        df_recent = self._prepare_data(ticker_list, show_progress=show_progress)
        preds = predict_batch(
            self.model,
            self.meta,
            df_recent,
            ticker_list,
            scalers=self.scalers,
            ticker_to_id=self.ticker_to_id,
            features=self.features,
            show_progress=show_progress,
        )
        preds = attach_realized(preds, df_recent)

        if preds.empty:
            self.predictions = preds
            self.signals = None
            return preds

        # Multi-horizon price momentum from retained close series
        if "close" in df_recent.columns:
            mom_rows = []
            for tkr, grp in df_recent.sort_values("date").groupby("ticker"):
                close_s = grp["close"]
                mom_rows.append(
                    {
                        "ticker": str(tkr),
                        "momentum_5d": _latest_momentum(close_s, 5),
                        "momentum_10d": _latest_momentum(close_s, 10),
                        "momentum_20d": _latest_momentum(close_s, 20),
                    }
                )
            mom_df = pd.DataFrame(mom_rows)
            preds = preds.merge(mom_df, on="ticker", how="left")
            for col in ("momentum_5d", "momentum_10d", "momentum_20d"):
                preds[col] = preds[col].fillna(0.0)
        else:
            preds["momentum_5d"] = 0.0
            preds["momentum_10d"] = 0.0
            preds["momentum_20d"] = 0.0

        self.predictions = preds
        self.signals = Analytics(preds)
        self.signals.compute()
        return preds

    # ------------------------------------------------------------------
    # Optional Lazy Visualization (headless-safe, no core matplotlib import)
    # ------------------------------------------------------------------
    def plot(
        self,
        ticker: str,
        show_vix: bool = False,
        vix_df: pd.DataFrame | None = None,
        show: bool = False,
    ):
        """Plot realized volatility history with horizon forecast levels (lazy matplotlib)."""
        if self.predictions is None or self.df_recent is None:
            raise RuntimeError("No forecasts computed yet. Run .run(ticker) first.")

        norm_ticker = ticker.upper().strip()
        preds = self.predictions[self.predictions["ticker"].str.upper() == norm_ticker]
        if preds.empty:
            raise ValueError(f"No forecast results for {ticker}")

        import matplotlib.pyplot as plt

        df_t = (
            self.df_recent[self.df_recent["ticker"].str.upper() == norm_ticker]
            .sort_values("date")
            .tail(180)
        )
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(df_t["date"], df_t["realized_vol"], label="Realized Volatility", linewidth=2)

        for h in sorted(set(self.horizons)):
            col = f"pred_vol_{h}"
            if col in preds.columns:
                y = float(preds[col].iloc[0])
                ax.axhline(y, linestyle="--", alpha=0.9, linewidth=2, label=f"Pred {h}d")

        if show_vix and vix_df is not None and not vix_df.empty:
            vix_copy = vix_df.copy()
            vix_copy["date"] = pd.to_datetime(vix_copy["date"], errors="coerce")
            ax.plot(vix_copy["date"], vix_copy["close"], alpha=0.6, label="VIX Index")

        ax.set_title(f"{ticker} — Volatility Term Structure")
        ax.set_xlabel("Date")
        ax.set_ylabel("Volatility")
        ax.legend()
        fig.tight_layout()

        if show:
            plt.show()
            plt.close(fig)
            return None
        return fig
