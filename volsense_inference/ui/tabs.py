"""Modular Streamlit tab renderers for the VolSense dashboard."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import streamlit as st

from volsense_inference.schemas import UniverseSnapshot
from volsense_inference.service import VolSenseService
from volsense_inference.ui.charts import (
    build_sector_strength_bar,
    build_sector_treemap,
    build_ticker_term_structure_chart,
)

POSITION_OPTIONS = [
    "All",
    "BUY_DIP",
    "LONG_EQUITY",
    "LONG_VOL_TREND",
    "FADE_RALLY",
    "SHORT_VOL",
    "DEFENSIVE",
    "LONG_TAIL_HEDGE",
    "NEUTRAL",
]

REGIME_OPTIONS = ["All", "calm", "normal", "spike"]


def pretty_number(x: object, nd: int = 3) -> str:
    """Format finite numeric values cleanly, returning an em-dash for missing values."""
    if x is None or pd.isna(x):
        return "—"
    try:
        num = float(x)
    except (TypeError, ValueError):
        return str(x)
    if not np.isfinite(num):
        return "—"
    return f"{num:.{nd}f}"


def _fmt_or_dash(fmt: str):
    """Return a DataFrame Styler formatter that tolerates NaN/None/inf safely."""

    def _apply(val: object) -> str:
        if val is None or pd.isna(val):
            return "—"
        try:
            num = float(val)
        except (TypeError, ValueError):
            return str(val)
        if not np.isfinite(num):
            return "—"
        return fmt.format(num)

    return _apply


def _finite_mean(df: pd.DataFrame, col: str) -> float | None:
    """Return the mean of finite numeric values in ``df[col]``, or ``None`` if unavailable."""
    if col not in df.columns or df.empty:
        return None
    series = pd.to_numeric(df[col], errors="coerce")
    finite = series[np.isfinite(series)]
    if finite.empty:
        return None
    return float(finite.mean())


def _extract_finite_horizons(series: pd.Series) -> list[int]:
    """Extract sorted unique finite integer horizons from a Series safely."""
    numeric = pd.to_numeric(series, errors="coerce")
    finite = numeric[np.isfinite(numeric)]
    return sorted({int(h) for h in finite})


def _normalize_sector_labels(series: pd.Series) -> pd.Series:
    """Map missing or whitespace-only sector values to ``'Unknown'``."""
    cleaned = series.fillna("Unknown").astype(str).str.strip()
    return cleaned.where(cleaned != "", "Unknown")


def _filter_latest_date(df: pd.DataFrame) -> pd.DataFrame:
    """Filter a DataFrame to its latest valid ``date`` row(s) when ``date`` is present."""
    if "date" not in df.columns or df.empty:
        return df.copy()
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"], errors="coerce")
    latest_date = out["date"].max()
    if pd.notna(latest_date):
        out = out[out["date"] == latest_date]
    return out


def safe_style_format(df: pd.DataFrame, formatter):
    """Apply ``formatter`` to numeric columns of ``df`` with a unique index."""
    clean_df = df.reset_index(drop=True)
    num_cols = clean_df.select_dtypes(include=[np.number]).columns
    format_dict = {col: formatter for col in num_cols}
    return clean_df.style.format(format_dict)


def detect_horizons(df: pd.DataFrame) -> list[int]:
    """Detect integer horizon values from columns like ``pred_vol_5``."""
    horizons: list[int] = []
    for col in df.columns:
        if col.startswith("pred_vol_"):
            suffix = col.split("_")[-1].replace("d", "")
            try:
                horizons.append(int(suffix))
            except ValueError:
                continue
    return sorted(set(horizons))


def _sorted_pred_vol_cols(df: pd.DataFrame) -> list[str]:
    """Return ``pred_vol_*`` columns sorted numerically by horizon."""

    def _sort_key(col: str) -> tuple[int, str]:
        suffix = col.split("_")[-1].replace("d", "")
        try:
            return (int(suffix), col)
        except ValueError:
            return (10**9, col)

    return sorted([c for c in df.columns if c.startswith("pred_vol_")], key=_sort_key)


def export_csv_button(
    df: pd.DataFrame,
    filename: str,
    label: str = "📥 Export CSV",
    key: str | None = None,
) -> None:
    """Render a full-width Streamlit download button exporting ``df`` as UTF-8 CSV."""
    csv_bytes = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label=label,
        data=csv_bytes,
        file_name=filename,
        mime="text/csv",
        width="stretch",
        key=key,
    )


def render_overview_tab(snapshot: UniverseSnapshot, preds_df: pd.DataFrame) -> None:
    """Render Tab 1: Overview snapshot metrics, forecast table, and CSV export."""
    st.subheader("Snapshot (Realized vs Forecast)")
    if preds_df.empty:
        st.info("No forecast predictions available in the current snapshot.")
        return

    ticker_count = (
        int(preds_df["ticker"].nunique()) if "ticker" in preds_df.columns else len(preds_df)
    )
    avg_rv = _finite_mean(preds_df, "realized_vol")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Tickers", f"{ticker_count}")
    m2.metric("Model", snapshot.model_version)
    m3.metric("As-Of Date", snapshot.asof_date)
    m4.metric("Avg Realized Vol", f"{avg_rv:.2%}" if avg_rv is not None else "—")

    ordered_cols = (
        [c for c in ["ticker", "realized_vol"] if c in preds_df.columns]
        + _sorted_pred_vol_cols(preds_df)
        + [c for c in ["vol_diff", "vol_direction"] if c in preds_df.columns]
    )
    display_df = preds_df[ordered_cols] if ordered_cols else preds_df
    st.dataframe(
        safe_style_format(display_df, pretty_number),
        width="stretch",
        height=380,
    )
    export_csv_button(
        display_df,
        f"volsense_forecast_{snapshot.asof_date or date.today().isoformat()}.csv",
        "📥 Export Predictions",
        key="export_overview_csv",
    )


def render_ticker_analytics_tab(
    snapshot: UniverseSnapshot,
    preds_df: pd.DataFrame,
    sig_df: pd.DataFrame,
    service: VolSenseService,
) -> None:
    """Render Tab 2: Per-ticker chart, Analytics summary, and signal metrics."""
    st.subheader("Per-Ticker Forecast vs Realized")
    if preds_df.empty or "ticker" not in preds_df.columns:
        st.info("No tickers available in the current snapshot.")
        return

    available_tickers = preds_df["ticker"].astype(str).str.strip().str.upper().tolist()
    default_ticker = "NVDA" if "NVDA" in available_tickers else available_tickers[0]

    detected_h = detect_horizons(preds_df)
    if snapshot.horizons and detected_h:
        horizons = sorted(set(detected_h).intersection(snapshot.horizons)) or detected_h
    else:
        horizons = detected_h

    col1, col2 = st.columns([2, 1])
    with col1:
        ticker_input = (
            st.text_input(
                "Enter Ticker Symbol",
                value=default_ticker,
                key="ticker_ta",
                help="Enter any ticker present in the active universe snapshot",
            )
            .upper()
            .strip()
        )
    with col2:
        if horizons:
            default_h_idx = horizons.index(5) if 5 in horizons else 0
            chosen_horizon: int | None = st.selectbox(
                "Horizon",
                horizons,
                index=default_h_idx,
                key="horizon_ta",
            )
        else:
            chosen_horizon = None
            st.caption("No forecast horizons available.")

    forecast = snapshot.get_ticker_forecast(ticker_input)
    if forecast is None:
        st.warning(
            f"⚠️ '{ticker_input}' not found in active universe. "
            f"Available: {len(set(available_tickers))} tickers."
        )
        st.info("💡 Click **Refresh Market** to hydrate latest data, or check ticker spelling.")
        return

    history_df = snapshot.get_ticker_history(ticker_input)
    fig = build_ticker_term_structure_chart(
        ticker=ticker_input,
        history_df=history_df,
        forecast=forecast,
        horizons=horizons,
    )
    st.plotly_chart(fig, width="stretch")

    if chosen_horizon is not None:
        st.info(
            service.describe_ticker(
                snapshot, ticker_input, horizon=int(chosen_horizon), preds_df=preds_df
            )
        )
    else:
        st.info(f"{ticker_input}: no forecast horizons available.")

    st.markdown("#### 📊 Signal Metrics")
    if not sig_df.empty and "ticker" in sig_df.columns:
        ticker_signals = sig_df[
            sig_df["ticker"].astype(str).str.strip().str.upper() == ticker_input
        ]
    else:
        ticker_signals = pd.DataFrame()

    if not ticker_signals.empty:
        st.dataframe(ticker_signals, hide_index=True, width="stretch")
    else:
        st.caption("No signal data available for this ticker.")


def render_sector_view_tab(snapshot: UniverseSnapshot, sig_df: pd.DataFrame) -> None:
    """Render Tab 3: Sector treemap heatmap, sector strength bar chart, and deep-dive view."""
    st.subheader("Sector Heatmap & Leaders")
    if sig_df.empty or "horizon" not in sig_df.columns:
        st.info("No signal data available for sector analysis.")
        return

    dsub = _filter_latest_date(sig_df)
    avail_horizons = _extract_finite_horizons(dsub["horizon"])
    if not avail_horizons:
        avail_horizons = sorted({int(h) for h in snapshot.horizons})
    if not avail_horizons:
        st.info("No valid forecast horizons available for sector analysis.")
        return

    horizon_labels = [f"{h}-Day" for h in avail_horizons]
    default_idx = avail_horizons.index(5) if 5 in avail_horizons else 0

    st.markdown("##### 📅 Forecast Horizon")
    horizon_option = st.radio(
        "Select forecast horizon for heatmap",
        horizon_labels,
        index=default_idx,
        horizontal=True,
        key="sector_horizon_radio",
    )
    h_sel = avail_horizons[horizon_labels.index(horizon_option)]

    h_num = pd.to_numeric(dsub["horizon"], errors="coerce")
    dsub_h = dsub[np.isfinite(h_num) & (h_num == h_sel)].copy()
    if "sector" in dsub_h.columns:
        dsub_h["sector"] = _normalize_sector_labels(dsub_h["sector"])

    st.markdown(f"### 🗺️ Volatility Universe Heatmap ({horizon_option} Forecast)")
    fig_tree = build_sector_treemap(dsub_h)
    if fig_tree is not None:
        st.plotly_chart(fig_tree, width="stretch")
    else:
        st.info("No tickers match the current horizon filter.")

    st.divider()
    st.markdown("### 📈 Sector Signal Strength")
    fig_bar = build_sector_strength_bar(dsub_h)
    if fig_bar is not None:
        st.plotly_chart(fig_bar, width="stretch")
    else:
        st.info("No sector signal strength data available.")

    st.divider()
    st.markdown("### 📊 Sector Deep Dive")
    available_sectors = (
        sorted(dsub_h["sector"].unique().tolist()) if "sector" in dsub_h.columns else []
    )
    if not available_sectors:
        st.info("No sector breakdown available.")
        return

    selected_sector = st.selectbox(
        "Select Sector",
        options=available_sectors,
        index=0,
        key="sector_deep_dive_select",
    )
    sector_df = dsub_h[dsub_h["sector"] == selected_sector].copy()
    avg_z = _finite_mean(sector_df, "vol_zscore")
    avg_spread = _finite_mean(sector_df, "vol_spread")

    col1, col2, col3 = st.columns(3)
    col1.metric("Tickers", len(sector_df))
    col2.metric("Avg Z-Score", f"{avg_z:.2f}" if avg_z is not None else "—")
    col3.metric("Avg Vol Spread", f"{avg_spread:.2%}" if avg_spread is not None else "—")

    display_cols = [
        c
        for c in ["ticker", "position", "vol_zscore", "vol_spread", "regime_flag"]
        if c in sector_df.columns
    ]
    if "vol_zscore" in display_cols:
        sector_df = sector_df.sort_values("vol_zscore", ascending=False, na_position="last")
    if display_cols:
        st.dataframe(sector_df[display_cols], hide_index=True, width="stretch")


def render_signal_table_tab(
    sig_df: pd.DataFrame,
    *,
    asof_date: str | None = None,
) -> None:
    """Render Tab 4: Interactive cross-sectional signal filter table and CSV export."""
    st.subheader("Cross-Sectional Signal Table")
    if sig_df.empty:
        st.info("No signal records available in the current snapshot.")
        return

    latest_sig = _filter_latest_date(sig_df)
    if "sector" in latest_sig.columns:
        latest_sig["sector"] = _normalize_sector_labels(latest_sig["sector"])

    sectors = ["All"] + (
        sorted(latest_sig["sector"].unique().tolist()) if "sector" in latest_sig.columns else []
    )
    avail_horizons = (
        _extract_finite_horizons(latest_sig["horizon"])
        if "horizon" in latest_sig.columns
        else []
    )
    horizon_options: list[object] = ["All", *avail_horizons]
    default_h_idx = horizon_options.index(5) if 5 in horizon_options else 0

    sort_candidates = [
        "vol_zscore",
        "vol_spread",
        "term_spread_10v5",
        "rank_universe",
        "rank_sector",
        "ticker",
    ]
    sort_options = [c for c in sort_candidates if c in latest_sig.columns] or [
        latest_sig.columns[0]
    ]

    c1, c2, c3, c4, c5 = st.columns([1, 1, 1, 1, 1.2])
    with c1:
        sector_filter = st.selectbox("Sector", sectors, index=0, key="sig_sector")
    with c2:
        horizon_filter = st.selectbox(
            "Horizon",
            horizon_options,
            index=default_h_idx,
            key="sig_horizon",
        )
    with c3:
        regime_filter = st.selectbox("Regime", REGIME_OPTIONS, index=0, key="sig_regime")
    with c4:
        position_filter = st.selectbox("Signal", POSITION_OPTIONS, index=0, key="sig_position")
    with c5:
        sort_by = st.selectbox("Sort by", sort_options, index=0, key="sig_sort")

    table = latest_sig.copy()
    if sector_filter != "All" and "sector" in table.columns:
        table = table[table["sector"] == str(sector_filter)]
    if horizon_filter != "All" and "horizon" in table.columns:
        h_num = pd.to_numeric(table["horizon"], errors="coerce")
        table = table[np.isfinite(h_num) & (h_num == int(horizon_filter))]
    if regime_filter != "All" and "regime_flag" in table.columns:
        table = table[table["regime_flag"].astype(str) == str(regime_filter)]
    if position_filter != "All" and "position" in table.columns:
        table = table[table["position"].astype(str) == str(position_filter)]

    cols = [
        c
        for c in [
            "ticker",
            "sector",
            "horizon",
            "forecast_vol",
            "today_vol",
            "vol_spread",
            "term_spread_10v5",
            "vol_zscore",
            "rank_universe",
            "rank_sector",
            "position",
            "action",
            "regime_flag",
        ]
        if c in table.columns
    ]
    if sort_by in cols:
        table = table[cols].sort_values(
            sort_by, ascending=(sort_by == "ticker"), na_position="last"
        )
    else:
        table = table[cols]

    table = table.reset_index(drop=True)

    if table.empty:
        st.warning("⚠️ No signals available for the selected filters.")
        return

    if "position" in table.columns:
        st.caption(f"📊 Positions: {table['position'].value_counts().to_dict()}")

    formatters = {
        "forecast_vol": _fmt_or_dash("{:.4f}"),
        "today_vol": _fmt_or_dash("{:.4f}"),
        "vol_spread": _fmt_or_dash("{:+.2%}"),
        "term_spread_10v5": _fmt_or_dash("{:+.2%}"),
        "vol_zscore": _fmt_or_dash("{:+.2f}"),
        "rank_universe": _fmt_or_dash("{:.2f}"),
        "rank_sector": _fmt_or_dash("{:.2f}"),
    }
    active_formatters = {k: v for k, v in formatters.items() if k in table.columns}
    st.dataframe(
        table.style.format(active_formatters),
        width="stretch",
        height=520,
    )
    export_stamp = asof_date or date.today().isoformat()
    export_csv_button(
        table,
        f"volsense_signals_{export_stamp}.csv",
        "📥 Export Filtered Signals",
        key="export_signals_csv",
    )


__all__ = [
    "POSITION_OPTIONS",
    "REGIME_OPTIONS",
    "detect_horizons",
    "export_csv_button",
    "pretty_number",
    "render_overview_tab",
    "render_sector_view_tab",
    "render_signal_table_tab",
    "render_ticker_analytics_tab",
    "safe_style_format",
]
