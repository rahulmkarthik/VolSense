"""VolSense Signal Engine — cross-sectional volatility signals and regime classification."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from volsense_inference.sector_mapping import get_color, get_sector_map


def _clean_float(value: object, default: float = 0.0) -> float:
    """Coerce a scalar to a finite float, falling back to ``default`` on NaN/None."""
    if value is None:
        return default
    try:
        num = float(value)
    except (TypeError, ValueError):
        return default
    return num if math.isfinite(num) else default


def _coerce_to_long(df_in: pd.DataFrame) -> pd.DataFrame:
    """Coerce wide or long forecast snapshots to the canonical long schema."""
    df = df_in.copy()
    df.columns = [c.lower() for c in df.columns]

    mom_cols = ["momentum_5d", "momentum_10d", "momentum_20d"]
    for col in mom_cols:
        if col not in df.columns:
            df[col] = 0.0
        else:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    base_cols = ["date", "ticker", "horizon", "forecast_vol", "today_vol"]

    # Case 1: Already in long format
    if {"ticker", "horizon", "forecast_vol"}.issubset(df.columns):
        if "today_vol" not in df.columns and "realized_vol" in df.columns:
            df["today_vol"] = df["realized_vol"]
        elif "today_vol" not in df.columns:
            df["today_vol"] = np.nan

        if "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"])
        else:
            df["date"] = pd.Timestamp.today().normalize()
        return df[base_cols + mom_cols]

    # Case 2: Wide format from ForecastEngine
    pred_cols = [c for c in df.columns if c.startswith("pred_vol_")]
    if "ticker" in df.columns and pred_cols:
        if "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"])
        else:
            df["date"] = pd.Timestamp.today().normalize()

        id_vars = ["ticker", "date", *mom_cols]
        if "realized_vol" in df.columns:
            id_vars.append("realized_vol")

        long_df = df.melt(
            id_vars=id_vars,
            value_vars=pred_cols,
            var_name="horizon_col",
            value_name="forecast_vol",
        )
        long_df["horizon"] = long_df["horizon_col"].str.extract(r"(\d+)").astype(int)
        long_df["today_vol"] = (
            long_df["realized_vol"] if "realized_vol" in long_df.columns else np.nan
        )
        return long_df[base_cols + mom_cols]

    raise ValueError("Input DataFrame format not recognized for SignalEngine.")


def classify_position(row: pd.Series | dict[str, object]) -> str:
    """Classify snapshot metrics into one of 8 discrete volatility positioning regimes."""
    z = _clean_float(row.get("vol_zscore", 0.0), 0.0)
    term_spread = _clean_float(row.get("term_spread_10v5", 0.0), 0.0)
    m5 = _clean_float(row.get("momentum_5d", 0.0), 0.0)
    m20 = _clean_float(row.get("momentum_20d", 0.0), 0.0)

    # 1. CRISIS (Crash): High Vol + Backwardation + 1-Month Downtrend
    if z > 1.5 and term_spread < -0.02 and m20 < -0.05:
        return "DEFENSIVE"

    # 2. VOL BREAKOUT: Vol spiking + Contango + Short-term spike + Long-term uptrend
    if z > 1.0 and term_spread > 0.0 and m5 > 0.03 and m20 > 0.0:
        return "LONG_VOL_TREND"

    # 3. MEAN REVERSION: Vol extreme high, price stabilizing (short-term flat)
    if z > 2.0 and abs(m5) < 0.02:
        return "SHORT_VOL"

    # 4. BUY THE DIP: Elevated vol with short-term pullback inside 20d uptrend
    if 0.5 < z < 1.5 and m5 < -0.02 and m20 > 0.02:
        return "BUY_DIP"

    # 5. QUIET BULL: Low vol + Positive 1-month trend
    if z < -0.5 and m20 > 0.01:
        return "LONG_EQUITY"

    # 6. BEAR RALLY (Trap): Short-term bounce inside 1-month downtrend
    if m5 > 0.02 and m20 < -0.05:
        return "FADE_RALLY"

    # 7. COMPLACENCY: Extreme low volatility
    if z < -1.5:
        return "LONG_TAIL_HEDGE"

    return "NEUTRAL"


def get_action_recommendation(signal: str) -> str:
    """Translate a regime label into an executable trading structure recommendation."""
    mapping = {
        "DEFENSIVE": "Cash / Buy Puts",
        "LONG_VOL_TREND": "Long Straddle / Gamma",
        "SHORT_VOL": "Sell Iron Condor",
        "BUY_DIP": "Buy Calls / Bull Spread",
        "LONG_EQUITY": "Long Stock",
        "FADE_RALLY": "Short Stock / Bear Spread",
        "LONG_TAIL_HEDGE": "Buy Cheap Protection",
        "NEUTRAL": "Wait",
    }
    return mapping.get(signal, "Wait")


class SignalEngine:
    """Snapshot signal processor for cross-sectional and sector intelligence."""

    def __init__(
        self, data: pd.DataFrame | None = None, model_version: str = "volnetx"
    ) -> None:
        self.df: pd.DataFrame | None = None
        self.signals: pd.DataFrame | None = None
        self.model_version = model_version
        try:
            self.sector_map = get_sector_map(model_version)
        except ValueError:
            # Fallback to full 507-ticker universe for custom checkpoint tags
            self.sector_map = get_sector_map("v507")

        if data is not None:
            self.set_data(data)

    def set_data(self, data: pd.DataFrame) -> None:
        """Standardize and register a forecast snapshot."""
        df_long = _coerce_to_long(data)
        df_long["ticker"] = df_long["ticker"].astype(str)
        df_long["date"] = pd.to_datetime(df_long["date"])
        self.df = df_long

    def ticker_summary(
        self,
        ticker: str,
        horizons: list[int] | None = None,
        date: pd.Timestamp | None = None,
        decimals: int = 4,
    ) -> str:
        """Create a human-readable summary for a ticker across horizons."""
        if self.signals is None:
            raise RuntimeError("Run .compute_signals() first.")

        df = self.signals.copy()
        if date is None:
            date = df["date"].max()
        dsub = df[(df["date"] == pd.to_datetime(date)) & (df["ticker"] == str(ticker))].copy()

        if dsub.empty:
            return f"{ticker} — no data for {pd.to_datetime(date).date()}"

        if horizons is None:
            horizons = sorted(dsub["horizon"].dropna().unique().tolist())

        lines = [f"{ticker} — {pd.to_datetime(date).date()}"]
        sector = dsub["sector"].iloc[0] if "sector" in dsub.columns else "Unknown"

        for h in horizons:
            row = dsub[dsub["horizon"] == h]
            if row.empty:
                lines.append(f"  {h}d: no data")
                continue
            r = row.iloc[0]

            fvol = _clean_float(r.get("forecast_vol", np.nan), np.nan)
            tvol = _clean_float(r.get("today_vol", np.nan), np.nan)
            raw_spread = _clean_float(r.get("vol_spread", np.nan), np.nan)
            spread = raw_spread * 100.0 if math.isfinite(raw_spread) else np.nan
            z = _clean_float(r.get("vol_zscore", np.nan), np.nan)
            pos = str(r.get("position", "")) if pd.notna(r.get("position", np.nan)) else ""
            reg = str(r.get("regime_flag", "")) if pd.notna(r.get("regime_flag", np.nan)) else ""
            sect_z = _clean_float(r.get("sector_z", np.nan), np.nan)
            rank_u = _clean_float(r.get("rank_universe", np.nan), np.nan)

            fvol_str = f"{fvol:.{decimals}f}" if math.isfinite(fvol) else "NaN"
            tvol_str = f"{tvol:.{decimals}f}" if math.isfinite(tvol) else "N/A"
            spr_str = f"{spread:+.1f}%" if math.isfinite(spread) else "NaN"
            z_str = f"{z:+.2f}" if math.isfinite(z) else "NaN"
            sectz_str = f"{sect_z:+.2f}" if math.isfinite(sect_z) else "NaN"
            ranku_str = f"{rank_u:.0%}" if math.isfinite(rank_u) else "NaN"

            lines.append(
                f"  {h}d: fc={fvol_str}, today={tvol_str} ({spr_str}), z={z_str}, "
                f"pos={pos or '-'}, regime={reg or '-'}, sector={sector} "
                f"(z={sectz_str}, uni-rank={ranku_str})"
            )

        return "\n".join(lines)

    def compute_signals(self, enrich_with_sectors: bool = True) -> pd.DataFrame:
        """Compute cross-sectional z-scores, spreads, sector rollups, and trading positions."""
        if self.df is None:
            raise RuntimeError("No data loaded into SignalEngine.")

        df = self.df.copy().sort_values(["ticker", "horizon"]).reset_index(drop=True)

        # 1. Cross-sectional z-score within each horizon (0.0 when single-ticker / zero std)
        def _zscore(series: pd.Series) -> pd.Series:
            std = series.std()
            if pd.isna(std) or std == 0.0:
                return pd.Series(0.0, index=series.index)
            return (series - series.mean()) / (std + 1e-8)

        df["vol_zscore"] = df.groupby("horizon")["forecast_vol"].transform(_zscore)

        # 2. Spread vs today's realized vol
        if "today_vol" in df.columns and df["today_vol"].notna().any():
            df["vol_spread"] = (df["forecast_vol"] / (df["today_vol"] + 1e-8)) - 1.0
        else:
            df["vol_spread"] = np.nan

        # 2b. Inter-horizon term-structure spread (10d vs 5d) per (date, ticker)
        term_spreads = []
        for (dt_val, ticker), dsub in df.groupby(["date", "ticker"]):
            if {5, 10}.issubset(set(dsub["horizon"].unique())):
                vol_5 = float(dsub.loc[dsub["horizon"] == 5, "forecast_vol"].iloc[0])
                vol_10 = float(dsub.loc[dsub["horizon"] == 10, "forecast_vol"].iloc[0])
                spread_10v5 = (vol_10 / (vol_5 + 1e-8)) - 1.0
                term_spreads.append((dt_val, ticker, spread_10v5))
            else:
                term_spreads.append((dt_val, ticker, np.nan))

        if term_spreads:
            term_df = pd.DataFrame(term_spreads, columns=["date", "ticker", "term_spread_10v5"])
            df = df.merge(term_df, on=["date", "ticker"], how="left")
        else:
            df["term_spread_10v5"] = np.nan

        # 3. Cross-sectional ranks
        df["xsec_rank"] = df.groupby("horizon")["vol_zscore"].rank(pct=True)
        df["signal_strength"] = (df["xsec_rank"] - 0.5) * 2.0

        # 4. Regime flags based on z-score thresholds
        df["regime_flag"] = pd.cut(
            df["vol_zscore"],
            bins=[-np.inf, -1.0, 1.0, np.inf],
            labels=["calm", "normal", "spike"],
        ).astype(str)

        # 5. Sector enrichments
        if enrich_with_sectors:
            df = self._attach_sector(df)
            df = self._sector_rollups(df)

        # 6. Single-pass position classification & action recommendation
        df["position"] = df.apply(classify_position, axis=1)
        df["action"] = df["position"].map(get_action_recommendation)

        self.signals = df
        return df

    def _attach_sector(self, df: pd.DataFrame) -> pd.DataFrame:
        df["sector"] = df["ticker"].map(self.sector_map).fillna("Unknown")
        return df

    def _sector_rollups(self, df: pd.DataFrame) -> pd.DataFrame:
        grp = df.groupby(["horizon", "sector"])["forecast_vol"]
        agg = (
            grp.agg(["mean", "std", "median"])
            .reset_index()
            .rename(
                columns={
                    "mean": "sector_mean",
                    "std": "sector_std",
                    "median": "sector_median",
                }
            )
        )
        df = df.merge(agg, on=["horizon", "sector"], how="left")

        sector_summary = df.groupby(["horizon", "sector"])["sector_mean"].mean().reset_index()
        sector_summary["sector_z"] = sector_summary.groupby("horizon")["sector_mean"].transform(
            lambda s: (s - s.mean()) / (s.std(ddof=0) + 1e-9)
        )
        df = df.merge(
            sector_summary[["horizon", "sector", "sector_z"]],
            on=["horizon", "sector"],
            how="left",
        )

        df["rank_sector"] = df.groupby(["horizon", "sector"])["forecast_vol"].rank(pct=True)
        df["rank_universe"] = df.groupby(["horizon"])["forecast_vol"].rank(pct=True)
        return df

    # ============================================================
    # Headless-Safe Summaries & Optional Plotting (show=False)
    # ============================================================
    def sector_summary(
        self, date: pd.Timestamp | None = None, *, show: bool = False
    ) -> pd.DataFrame:
        """Produce a tabular summary of sector conditions for a snapshot date."""
        if self.signals is None:
            raise RuntimeError("Run .compute_signals() first.")
        df = self.signals.copy()
        if date is None:
            date = df["date"].max()
        dsub = df[df["date"] == pd.to_datetime(date)]
        summary = (
            dsub.groupby("sector")
            .agg(
                sector_mean=("sector_mean", "mean"),
                sector_std=("sector_std", "mean"),
                sector_z=("sector_z", "mean"),
            )
            .reset_index()
        )
        summary["sector_color"] = summary["sector"].map(get_color)
        summary = summary.sort_values("sector_z", ascending=False).reset_index(drop=True)
        if show:
            print(f"📊 Sector Summary for {pd.to_datetime(date).date()}")
            print(summary.to_string(index=False))
        return summary

    def plot_sector_heatmap(self, date: pd.Timestamp | None = None, *, show: bool = False):
        """Plot a heatmap of sector z-scores by horizon (headless-safe)."""
        if self.signals is None:
            raise RuntimeError("Run .compute_signals() first.")
        import matplotlib.pyplot as plt
        import seaborn as sns

        df = self.signals.copy()
        if date is None:
            date = df["date"].max()
        dsub = df[df["date"] == pd.to_datetime(date)]
        pivot = (
            dsub.pivot_table(index="sector", columns="horizon", values="sector_z", aggfunc="mean")
            .fillna(0)
            .sort_index()
        )
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.heatmap(
            pivot,
            cmap="coolwarm",
            center=0,
            annot=True,
            fmt=".2f",
            cbar_kws={"label": "Sector Z-score"},
            ax=ax,
        )
        ax.set_title(f"Sector Volatility Heatmap ({pd.to_datetime(date).date()})")
        fig.tight_layout()
        if show:
            plt.show()
            plt.close(fig)
            return None
        return fig

    def plot_top_sectors(
        self,
        horizon: int = 5,
        date: pd.Timestamp | None = None,
        top_n: int = 8,
        *,
        show: bool = False,
    ):
        """Plot top-N sectors ranked by mean sector z-score (headless-safe)."""
        if self.signals is None:
            raise RuntimeError("Run .compute_signals() first.")
        import matplotlib.pyplot as plt

        df = self.signals.copy()
        if date is None:
            date = df["date"].max()
        dsub = df[(df["date"] == pd.to_datetime(date)) & (df["horizon"] == int(horizon))]
        sector_stats = dsub.groupby("sector")["sector_z"].mean().sort_values(ascending=False)
        top = sector_stats.head(top_n)
        colors = [get_color(s) for s in top.index]
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.barh(top.index, top.to_numpy(), color=colors)
        ax.invert_yaxis()
        ax.set_title(f"Top {top_n} Sectors by Mean Z-score ({horizon}d)")
        ax.set_xlabel("Mean Sector Z-score")
        fig.tight_layout()
        if show:
            plt.show()
            plt.close(fig)
            return None
        return fig

    def plot_ticker_heatmap(
        self, horizon: int = 5, sector: str | None = None, *, show: bool = False
    ):
        """Plot a heatmap of ticker z-scores for a given horizon (headless-safe)."""
        if self.signals is None:
            raise RuntimeError("Run .compute_signals() first.")
        import matplotlib.pyplot as plt
        import seaborn as sns

        df = self.signals[self.signals["horizon"] == horizon].copy()
        if sector:
            df = df[df["sector"] == sector]
        pivot = df.pivot_table(
            index="ticker", values="vol_zscore", aggfunc="mean"
        ).sort_values("vol_zscore")
        fig, ax = plt.subplots(figsize=(8, max(6, len(pivot) * 0.25)))
        sns.heatmap(
            pivot,
            cmap="coolwarm",
            center=0,
            annot=True,
            fmt=".2f",
            cbar_kws={"label": "Volatility Z-score"},
            ax=ax,
        )
        title = f"{'Sector: ' + sector if sector else 'All Sectors'} — Ticker Z-scores ({horizon}d)"
        ax.set_title(title)
        ax.set_xlabel("")
        ax.set_ylabel("Ticker")
        fig.tight_layout()
        if show:
            plt.show()
            plt.close(fig)
            return None
        return fig

    def plot_position_counts(self, horizon: int = 5, *, show: bool = False):
        """Plot counts of position signals across tickers for a horizon (headless-safe)."""
        if self.signals is None:
            raise RuntimeError("Run .compute_signals() first.")
        import matplotlib.pyplot as plt
        import seaborn as sns

        df = self.signals[self.signals["horizon"] == horizon]
        counts = df["position"].value_counts()
        color_map = {
            "LONG_EQUITY": "#00FF00",
            "BUY_DIP": "#90EE90",
            "LONG_VOL_TREND": "#FFA500",
            "SHORT_VOL": "#FF69B4",
            "DEFENSIVE": "#FF0000",
            "FADE_RALLY": "#8B0000",
            "LONG_TAIL_HEDGE": "#FFFF00",
            "NEUTRAL": "#808080",
        }
        palette = [color_map.get(label, "#1f77b4") for label in counts.index]
        fig, ax = plt.subplots(figsize=(10, 5))
        sns.barplot(
            x=counts.index,
            y=counts.to_numpy(),
            hue=counts.index,
            palette=palette,
            legend=False,
            ax=ax,
        )
        ax.set_title(f"Signal Regime Distribution ({horizon}d)")
        ax.set_ylabel("Number of Tickers")
        ax.set_xlabel("Regime Classification")
        ax.tick_params(axis="x", rotation=45)
        fig.tight_layout()
        if show:
            plt.show()
            plt.close(fig)
            return None
        return fig
