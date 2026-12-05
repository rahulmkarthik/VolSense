"""Lightweight trader-facing snapshot analytics for VolSense forecasts."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd


class Analytics:
    """Trader-facing analytics for single-snapshot VolSense forecasts."""

    def __init__(
        self,
        preds: pd.DataFrame,
        vol_regime_quantiles: Sequence[float] = (0.2, 0.8),
    ) -> None:
        if preds is None or preds.empty:
            raise ValueError("Empty forecast DataFrame passed to Analytics.")

        self.raw = preds.copy().reset_index(drop=True)
        self.vol_regime_quantiles = tuple(vol_regime_quantiles)
        self.processed: pd.DataFrame | None = None

    def compute(self) -> pd.DataFrame:
        """Compute cross-sectional ratios, z-scores, signal strengths, and vol regimes."""
        df = self.raw.copy()
        if "realized_vol" not in df.columns:
            df["realized_vol"] = np.nan
        horizons = [c for c in df.columns if c.startswith("pred_vol_")]

        mean = float(df["realized_vol"].mean()) if df["realized_vol"].notna().any() else np.nan
        raw_std = df["realized_vol"].std()
        has_valid_std = pd.notna(raw_std) and float(raw_std) > 0.0

        for h in horizons:
            df[f"{h}_f_r_ratio"] = df[h] / (df["realized_vol"] + 1e-8)
            if has_valid_std and pd.notna(mean):
                df[f"{h}_zscore"] = (df[h] - mean) / float(raw_std)
            else:
                df[f"{h}_zscore"] = 0.0
            df[f"{h}_signal_strength"] = df[f"{h}_zscore"].clip(-3, 3)

        low_q, high_q = self.vol_regime_quantiles
        low_thr = df["realized_vol"].quantile(low_q)
        high_thr = df["realized_vol"].quantile(high_q)

        def _regime(v: float) -> str:
            if pd.isna(v):
                return "Normal"
            if v < low_thr:
                return "Low Vol"
            if v > high_thr:
                return "High Vol"
            return "Normal"

        df["vol_regime"] = df["realized_vol"].apply(_regime)
        self.processed = df
        return df

    def summary(self, horizon: str = "pred_vol_5") -> pd.DataFrame:
        """Summarize realized vs forecast metrics for each ticker sorted by z-score."""
        if self.processed is None:
            self.compute()
        assert self.processed is not None
        df = self.processed
        if horizon not in df.columns:
            pred_cols = [c for c in df.columns if c.startswith("pred_vol_")]
            if not pred_cols:
                raise ValueError(
                    "No forecast horizon columns ('pred_vol_*') available to summarize."
                )
            horizon = pred_cols[0]

        cols = [
            "ticker",
            "realized_vol",
            horizon,
            f"{horizon}_f_r_ratio",
            f"{horizon}_zscore",
            "vol_regime",
        ]
        df_summary = df[cols].copy()
        df_summary = df_summary.rename(
            columns={
                horizon: "forecast_vol",
                f"{horizon}_f_r_ratio": "f/r_ratio",
                f"{horizon}_zscore": "zscore",
            }
        )
        return df_summary.sort_values("zscore", ascending=False).reset_index(drop=True)

    def describe(self, ticker: str, horizon: str = "pred_vol_5") -> str:
        """Produce a human-readable interpretation for a single ticker."""
        if self.processed is None:
            self.compute()
        assert self.processed is not None
        df = self.processed
        norm_ticker = ticker.upper().strip()
        ticker_mask = df["ticker"].astype(str).str.strip().str.upper() == norm_ticker
        if not ticker_mask.any():
            return f"{ticker}: no data available."

        row = df.loc[ticker_mask].iloc[-1]
        regime = row["vol_regime"]
        pred_cols = [c for c in df.columns if c.startswith("pred_vol_")]
        if not pred_cols:
            return f"{ticker}: no forecast horizons available."
        if horizon not in row.index:
            requested_h = horizon.replace("pred_vol_", "")
            return f"{ticker}: no {requested_h}-day forecast available."

        ratio = row.get(f"{horizon}_f_r_ratio", np.nan)
        z = row.get(f"{horizon}_zscore", np.nan)

        if pd.isna(ratio) or pd.isna(z) or not np.isfinite(ratio) or not np.isfinite(z):
            return f"{ticker}: insufficient data for signal generation."

        direction = "↑ rising" if ratio > 1 else "↓ easing"
        horizon_label = horizon.replace("pred_vol_", "")
        return (
            f"{ticker}: {horizon_label}-day vol {direction} "
            f"({z:+.2f}σ vs peers), regime: {regime}."
        )

    def plot(self, horizon: str = "pred_vol_5", show: bool = False):
        """Scatter plot of forecast vs realized volatility at a selected horizon."""
        import matplotlib.pyplot as plt

        if self.processed is None:
            self.compute()
        assert self.processed is not None
        df = self.processed.copy()

        if horizon not in df.columns:
            pred_cols = [c for c in df.columns if c.startswith("pred_vol_")]
            if not pred_cols:
                raise ValueError(
                    "No forecast horizon columns ('pred_vol_*') available to plot."
                )
            horizon = pred_cols[0]

        tickers = sorted(df["ticker"].unique())
        cmap = plt.colormaps.get_cmap("tab10")
        colors = {t: cmap(i % 10) for i, t in enumerate(tickers)}

        fig, ax = plt.subplots(figsize=(8, 5))
        for t in tickers:
            row = df[df["ticker"] == t].iloc[-1]
            ax.scatter(
                row["realized_vol"],
                row[horizon],
                s=100,
                color=colors[t],
                edgecolor="k",
                alpha=0.85,
                label=t,
            )

        min_vol = df[["realized_vol", horizon]].min().min()
        max_vol = df[["realized_vol", horizon]].max().max()
        ax.plot([min_vol, max_vol], [min_vol, max_vol], "k--", lw=1)

        ax.set_xlabel("Realized Volatility", fontsize=11)
        ax.set_ylabel("Forecasted Volatility", fontsize=11)
        ax.set_title(f"Forecast Snapshot — {horizon.replace('pred_vol_', '')}-Day Horizon")
        ax.legend(title="Ticker", bbox_to_anchor=(1.05, 1), loc="upper left", frameon=True)
        ax.grid(alpha=0.3)
        fig.tight_layout()

        if show:
            plt.show()
            plt.close(fig)
            return None
        return fig
