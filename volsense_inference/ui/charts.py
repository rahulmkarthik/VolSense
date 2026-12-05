"""Dark-mode Plotly chart builders for the VolSense Streamlit dashboard.

All functions in this module are pure presentation builders that accept typed
schemas / DataFrames and return :class:`plotly.graph_objects.Figure` instances
without calling Streamlit APIs or mutating caller DataFrames.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from volsense_inference.schemas import TickerForecast

_TRANSPARENT = "rgba(0,0,0,0)"
_GRID_COLOR = "rgba(255,255,255,0.12)"


def _normalize_sector_series(series: pd.Series) -> pd.Series:
    """Coerce missing or whitespace-only sector labels to ``'Unknown'``."""
    cleaned = series.fillna("Unknown").astype(str).str.strip()
    return cleaned.where(cleaned != "", "Unknown")


def _extract_horizon_points(
    forecast: TickerForecast, horizons: list[int] | None = None
) -> list[tuple[int, float]]:
    """Return sorted ``(horizon_days, pred_vol)`` pairs with finite values."""
    raw_horizons = horizons if horizons is not None else list(forecast.predictions.keys())
    target_horizons = sorted({int(h) for h in raw_horizons})
    points: list[tuple[int, float]] = []
    for h in target_horizons:
        val = forecast.predictions.get(h)
        if val is None:
            val = getattr(forecast, f"pred_vol_{h}", None)
        if val is not None and math.isfinite(float(val)):
            points.append((h, float(val)))
    return points


def build_ticker_term_structure_chart(
    ticker: str,
    history_df: pd.DataFrame,
    forecast: TickerForecast,
    horizons: list[int] | None = None,
) -> go.Figure:
    """Build a dark-mode realized-volatility + multi-horizon term-structure chart.

    Works identically from cached :class:`UniverseSnapshot` histories and live
    hydration runs, and degrades gracefully when historical points are absent or
    malformed.
    """
    symbol = ticker.upper().strip()
    fig = go.Figure()

    if (
        history_df is not None
        and not history_df.empty
        and {"date", "realized_vol"}.issubset(history_df.columns)
    ):
        hist = history_df[["date", "realized_vol"]].copy()
        hist["date"] = pd.to_datetime(hist["date"], errors="coerce")
        hist["realized_vol"] = pd.to_numeric(hist["realized_vol"], errors="coerce")
        hist = hist[hist["date"].notna() & np.isfinite(hist["realized_vol"])]
        hist = hist.sort_values("date").drop_duplicates(subset=["date"], keep="last")
    else:
        hist = pd.DataFrame(columns=["date", "realized_vol"])

    last_date: pd.Timestamp
    last_rv: float | None = None

    if not hist.empty:
        fig.add_trace(
            go.Scatter(
                x=hist["date"],
                y=hist["realized_vol"],
                mode="lines",
                name="Realized Vol",
                line=dict(color="#00D4FF", width=2.2),
                hovertemplate="%{x|%Y-%m-%d}<br>Realized Vol: %{y:.2%}<extra></extra>",
            )
        )
        last_date = pd.Timestamp(hist["date"].iloc[-1])
        last_rv = float(hist["realized_vol"].iloc[-1])
    else:
        parsed_asof = (
            pd.to_datetime(forecast.asof_date, errors="coerce")
            if forecast.asof_date
            else pd.NaT
        )
        last_date = (
            pd.Timestamp(parsed_asof)
            if pd.notna(parsed_asof)
            else pd.Timestamp.today().normalize()
        )
        if forecast.realized_vol is not None and math.isfinite(forecast.realized_vol):
            last_rv = float(forecast.realized_vol)
            fig.add_trace(
                go.Scatter(
                    x=[last_date],
                    y=[last_rv],
                    mode="markers",
                    name="Latest Realized Vol",
                    marker=dict(color="#00D4FF", size=9),
                    hovertemplate="%{x|%Y-%m-%d}<br>Realized Vol: %{y:.2%}<extra></extra>",
                )
            )

    horizon_pts = _extract_horizon_points(forecast, horizons=horizons)
    if horizon_pts:
        fc_dates: list[pd.Timestamp] = []
        fc_vals: list[float] = []
        fc_labels: list[str] = []

        if last_rv is not None:
            fc_dates.append(last_date)
            fc_vals.append(last_rv)
            fc_labels.append("Current")

        for h, val in horizon_pts:
            fc_dates.append(last_date + pd.offsets.BDay(h))
            fc_vals.append(val)
            fc_labels.append(f"+{h}d Forecast")

        fig.add_trace(
            go.Scatter(
                x=fc_dates,
                y=fc_vals,
                mode="lines+markers",
                name="Forecast Term Structure",
                line=dict(color="#FFB703", width=2.5, dash="dot"),
                marker=dict(color="#FFB703", size=9, symbol="diamond"),
                text=fc_labels,
                hovertemplate="%{text} (%{x|%Y-%m-%d})<br>Vol: %{y:.2%}<extra></extra>",
            )
        )

    fig.update_layout(
        title=dict(
            text=f"{symbol} — Realized Volatility & Multi-Horizon Forecast",
            font=dict(size=15, color="white"),
        ),
        height=390,
        margin=dict(t=48, l=12, r=16, b=16),
        paper_bgcolor=_TRANSPARENT,
        plot_bgcolor=_TRANSPARENT,
        font=dict(color="white"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
        xaxis=dict(title="Date", gridcolor=_GRID_COLOR, color="white"),
        yaxis=dict(
            title="Annualized Volatility",
            tickformat=".0%",
            gridcolor=_GRID_COLOR,
            color="white",
        ),
        hovermode="x unified",
    )
    return fig


def build_sector_treemap(signals_h_df: pd.DataFrame) -> go.Figure | None:
    """Build a dark-mode Plotly treemap of cross-sectional volatility z-scores by sector."""
    if signals_h_df is None or signals_h_df.empty:
        return None
    if not {"sector", "ticker", "vol_zscore"}.issubset(signals_h_df.columns):
        return None

    df_tree = signals_h_df.copy()
    if "date" in df_tree.columns:
        df_tree["date"] = pd.to_datetime(df_tree["date"], errors="coerce")
        df_tree = df_tree.sort_values("date", na_position="first")

    df_tree["sector"] = _normalize_sector_series(df_tree["sector"])
    df_tree["ticker"] = df_tree["ticker"].fillna("").astype(str).str.strip().str.upper()
    df_tree = df_tree[df_tree["ticker"] != ""]
    df_tree = df_tree.drop_duplicates(subset=["sector", "ticker"], keep="last")

    z_num = pd.to_numeric(df_tree["vol_zscore"], errors="coerce")
    df_tree["vol_zscore"] = z_num.where(np.isfinite(z_num), 0.0)
    if df_tree.empty:
        return None

    df_tree["abs_z"] = df_tree["vol_zscore"].abs().clip(lower=0.1)
    for col, fallback in (("position", "NEUTRAL"), ("regime_flag", "unknown")):
        if col not in df_tree.columns:
            df_tree[col] = fallback
        else:
            df_tree[col] = df_tree[col].fillna(fallback).astype(str)

    if "vol_spread" in df_tree.columns:
        vs_num = pd.to_numeric(df_tree["vol_spread"], errors="coerce")
        df_tree["vol_spread"] = vs_num.where(np.isfinite(vs_num), 0.0)
    else:
        df_tree["vol_spread"] = 0.0
    df_tree["vol_spread_str"] = df_tree["vol_spread"].map("{:+.2%}".format)

    fig = px.treemap(
        df_tree,
        path=["sector", "ticker"],
        values="abs_z",
        color="vol_zscore",
        color_continuous_scale="RdYlGn",
        color_continuous_midpoint=0,
        hover_data=["position", "regime_flag", "vol_spread_str"],
        height=500,
    )
    fig.update_layout(
        margin=dict(t=10, l=0, r=0, b=0),
        paper_bgcolor=_TRANSPARENT,
        font=dict(size=10, color="white"),
    )
    fig.update_traces(
        hovertemplate=(
            "<b>%{label}</b><br>"
            "Z-Score: %{color:.2f}<br>"
            "Signal: %{customdata[0]}<br>"
            "Regime: %{customdata[1]}<br>"
            "Vol Spread: %{customdata[2]}<extra></extra>"
        ),
        textposition="middle center",
    )
    return fig


def build_sector_strength_bar(signals_h_df: pd.DataFrame) -> go.Figure | None:
    """Build a dark-mode Plotly bar chart of average volatility z-score per sector."""
    if signals_h_df is None or signals_h_df.empty:
        return None
    if not {"sector", "vol_zscore"}.issubset(signals_h_df.columns):
        return None

    keep_cols = ["sector", "vol_zscore"]
    if "ticker" in signals_h_df.columns:
        keep_cols.append("ticker")
    if "date" in signals_h_df.columns:
        keep_cols.append("date")

    tmp = signals_h_df[keep_cols].copy()
    if "date" in tmp.columns:
        tmp["date"] = pd.to_datetime(tmp["date"], errors="coerce")
        tmp = tmp.sort_values("date", na_position="first")

    tmp["sector"] = _normalize_sector_series(tmp["sector"])
    if "ticker" in tmp.columns:
        tmp["ticker"] = tmp["ticker"].fillna("").astype(str).str.strip().str.upper()
        tmp = tmp[tmp["ticker"] != ""]
        tmp = tmp.drop_duplicates(subset=["sector", "ticker"], keep="last")

    z_num = pd.to_numeric(tmp["vol_zscore"], errors="coerce")
    tmp["vol_zscore"] = z_num.where(np.isfinite(z_num))
    tmp = tmp.dropna(subset=["vol_zscore"])
    if tmp.empty:
        return None

    sector_strength = (
        tmp.groupby("sector", as_index=False)["vol_zscore"]
        .mean()
        .sort_values("vol_zscore", ascending=False)
    )
    colors = ["#00E676" if x > 0 else "#FF5252" for x in sector_strength["vol_zscore"]]

    fig = go.Figure(
        data=[
            go.Bar(
                x=sector_strength["sector"],
                y=sector_strength["vol_zscore"],
                marker_color=colors,
                text=sector_strength["vol_zscore"].round(2),
                textposition="outside",
            )
        ]
    )
    fig.update_layout(
        height=400,
        margin=dict(t=20, l=0, r=0, b=0),
        paper_bgcolor=_TRANSPARENT,
        plot_bgcolor=_TRANSPARENT,
        xaxis_title="Sector",
        yaxis_title="Avg Z-Score",
        showlegend=False,
        xaxis=dict(tickangle=-45, color="white", gridcolor=_GRID_COLOR),
        yaxis=dict(color="white", gridcolor=_GRID_COLOR),
        font=dict(color="white"),
    )
    return fig


__all__ = [
    "build_sector_strength_bar",
    "build_sector_treemap",
    "build_ticker_term_structure_chart",
]
