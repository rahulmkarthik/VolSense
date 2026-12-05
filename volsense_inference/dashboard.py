"""Thin, import-safe Streamlit dashboard shell for VolSense.

All model discovery, data hydration, atomic caching, and signal computation are
delegated to :class:`volsense_inference.service.VolSenseService`. Chart builders
and tab renderers live in :mod:`volsense_inference.ui`.

Typical usage::

    streamlit run volsense_inference/dashboard.py
"""

from __future__ import annotations

import os
import sys
from datetime import date
from pathlib import Path

# Script-only repo-root bootstrap so `streamlit run volsense_inference/dashboard.py`
# works in non-editable deployments (e.g., Streamlit Community Cloud) while keeping
# `import volsense_inference.dashboard` completely side-effect free.
if __package__ in (None, ""):
    _repo_root = str(Path(__file__).resolve().parent.parent)
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)

import pandas as pd
import streamlit as st

from volsense_inference.schemas import UniverseSnapshot
from volsense_inference.service import VolSenseService
from volsense_inference.ui.tabs import (
    detect_horizons,
    export_csv_button,
    pretty_number,
    render_overview_tab,
    render_sector_view_tab,
    render_signal_table_tab,
    render_ticker_analytics_tab,
    safe_style_format,
)

TAB_NAMES = [
    "Overview",
    "Ticker Analytics",
    "Sector View",
    "Signal Table",
]

# Snapshot-scoped widget keys cleared whenever the active model or directory changes.
_SNAPSHOT_WIDGET_KEYS = (
    "ticker_ta",
    "horizon_ta",
    "sector_horizon_radio",
    "sector_deep_dive_select",
    "sig_sector",
    "sig_horizon",
    "sig_regime",
    "sig_position",
    "sig_sort",
)

# Backward-compatible helper aliases for external callers
_detect_horizons = detect_horizons
_pretty_number = pretty_number
_safe_style_format = safe_style_format


def _parse_tickers(s: str) -> list[str]:
    """Parse a comma-separated ticker string into a sorted list of unique tickers."""
    return sorted({t.strip().upper() for t in s.split(",") if t.strip()})


def _default_checkpoints_dir() -> str:
    """Resolve the default checkpoints directory from environment or ``models``."""
    return os.environ.get("VOLSENSE_MODELS_DIR", "models")


def _build_service(checkpoints_dir: str) -> VolSenseService:
    """Instantiate a :class:`VolSenseService` for the given checkpoints directory."""
    cleaned = checkpoints_dir.strip()
    ckpt_arg: str | Path | None = cleaned if cleaned else None
    return VolSenseService(checkpoints_dir=ckpt_arg)


def _init_session_state() -> None:
    """Ensure required Streamlit session keys exist before rendering."""
    if "snapshot" not in st.session_state:
        st.session_state.snapshot = None
    if "loaded_model_key" not in st.session_state:
        st.session_state.loaded_model_key = None
    if "cached_frames" not in st.session_state:
        st.session_state.cached_frames = None
    if "cached_frames_snapshot_id" not in st.session_state:
        st.session_state.cached_frames_snapshot_id = None


def _reset_snapshot_widgets() -> None:
    """Clear snapshot-scoped widget selections so model switches start cleanly."""
    for key in _SNAPSHOT_WIDGET_KEYS:
        st.session_state.pop(key, None)


def _set_active_snapshot(
    snapshot: UniverseSnapshot | None,
    model_key: tuple[str, str, str] | None,
) -> None:
    """Store ``snapshot`` and invalidate cached DataFrames."""
    st.session_state.snapshot = snapshot
    st.session_state.loaded_model_key = model_key
    st.session_state.cached_frames = None
    st.session_state.cached_frames_snapshot_id = None


def _get_snapshot_frames(snapshot: UniverseSnapshot) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return cached ``(preds_df, sig_df)`` for the active snapshot instance."""
    snap_id = id(snapshot)
    if (
        st.session_state.cached_frames is not None
        and st.session_state.cached_frames_snapshot_id == snap_id
    ):
        return st.session_state.cached_frames

    frames = (snapshot.to_predictions_df(), snapshot.to_signals_df())
    st.session_state.cached_frames = frames
    st.session_state.cached_frames_snapshot_id = snap_id
    return frames


def _render_sidebar() -> tuple[VolSenseService, str | None, str, bool]:
    """Render sidebar controls and return service, model, checkpoints dir, and refresh click."""
    with st.sidebar:
        st.header("📊 VolSense Dashboard")
        st.caption("Trader-facing Volatility Analytics & Signals")

        checkpoints_dir = st.text_input(
            "Checkpoints directory",
            value=_default_checkpoints_dir(),
            key="checkpoints_dir_input",
        )
        service = _build_service(checkpoints_dir)
        available_models = service.list_models()

        model_version: str | None = None
        if available_models:
            default_idx = (
                available_models.index("volnetx") if "volnetx" in available_models else 0
            )
            model_version = st.selectbox(
                "Model version",
                options=available_models,
                index=default_idx,
                key="model_version_select",
            )
        else:
            st.warning(f"No model checkpoints found in '{checkpoints_dir}'.")

        st.divider()
        st.subheader("🌊 Market Hydration")

        if model_version:
            universe_size = len(service.get_universe_tickers(model_version))
            st.caption(f"Universe: {universe_size} tickers")

            cached_count, cache_day = service.get_cache_status(model_version)
            st.caption(f"📦 {cached_count} tickers cached ({cache_day})")
        else:
            st.caption("Select a valid checkpoints directory to enable hydration.")

        refresh_clicked = st.button(
            "Refresh Market",
            type="primary",
            width="stretch",
            disabled=model_version is None,
            key="refresh_market_btn",
        )

        st.divider()
        st.caption(
            "💡 Refresh Market runs full-universe inference and writes a single "
            "atomic daily snapshot (predictions, signals, and recent history)."
        )

    return service, model_version, checkpoints_dir, refresh_clicked


def _load_or_hydrate_snapshot(
    service: VolSenseService,
    model_version: str | None,
    checkpoints_dir: str,
    refresh_clicked: bool,
) -> UniverseSnapshot | None:
    """Resolve the active :class:`UniverseSnapshot` from cache, session state, or live refresh."""
    if model_version is None:
        if st.session_state.loaded_model_key is not None:
            _reset_snapshot_widgets()
        _set_active_snapshot(None, None)
        return None

    model_key = (model_version, checkpoints_dir.strip(), date.today().isoformat())
    switched_model = (
        st.session_state.loaded_model_key is not None
        and st.session_state.loaded_model_key != model_key
    )

    if refresh_clicked:
        universe_count = len(service.get_universe_tickers(model_version))
        snapshot: UniverseSnapshot | None = None
        try:
            with st.spinner(
                f"🌊 Hydrating universe ({universe_count} tickers) with '{model_version}'..."
            ):
                snapshot = service.hydrate_universe(
                    model_version=model_version,
                    force_refresh=True,
                    persist=True,
                )
        except Exception as exc:
            st.error(f"❌ Hydration failed: {exc}")
            st.stop()

        if snapshot is None or not snapshot.forecasts:
            st.warning(
                f"⚠️ Refresh completed for '{model_version}' with 0 forecasts. "
                "Please check data availability or checkpoint configuration."
            )
            st.stop()

        if switched_model:
            _reset_snapshot_widgets()
        _set_active_snapshot(snapshot, model_key)
        st.rerun()

    # Load from disk cache on initial startup, day rollover, or model/directory switch
    if st.session_state.snapshot is None or st.session_state.loaded_model_key != model_key:
        if switched_model:
            _reset_snapshot_widgets()
        cached = service.load_cached_snapshot(model_version)
        valid_cached = cached if (cached is not None and cached.forecasts) else None
        _set_active_snapshot(valid_cached, model_key)

    return st.session_state.snapshot


def main() -> None:
    """Entrypoint for the VolSense Streamlit application."""
    st.set_page_config(
        page_title="VolSense — Volatility Insights",
        page_icon="📈",
        layout="wide",
    )
    _init_session_state()

    service, model_version, checkpoints_dir, refresh_clicked = _render_sidebar()

    st.title("📈 VolSense — Sector & Ticker Volatility Insights")
    st.markdown(
        "Cross-sectional volatility analytics and sector-aware signals. "
        "Click **Refresh Market** in the sidebar to hydrate with the latest inference."
    )

    snapshot = _load_or_hydrate_snapshot(
        service=service,
        model_version=model_version,
        checkpoints_dir=checkpoints_dir,
        refresh_clicked=refresh_clicked,
    )

    if model_version is None:
        st.info(
            "Select a valid checkpoints directory in the sidebar to discover models "
            "and load volatility analytics."
        )
        return

    if snapshot is None:
        st.info(
            "No cached snapshot found for the selected model today. "
            "Click **Refresh Market** in the sidebar to run forecasts and populate analytics."
        )
        return

    preds_df, sig_df = _get_snapshot_frames(snapshot)
    st.success(
        f"✅ Forecasts & signals ready for **{snapshot.model_version}** "
        f"({len(snapshot.forecasts)} tickers, as of {snapshot.asof_date})."
    )

    tab_overview, tab_tickers, tab_sector, tab_signals = st.tabs(TAB_NAMES)
    with tab_overview:
        render_overview_tab(snapshot, preds_df)
    with tab_tickers:
        render_ticker_analytics_tab(snapshot, preds_df, sig_df, service)
    with tab_sector:
        render_sector_view_tab(snapshot, sig_df)
    with tab_signals:
        render_signal_table_tab(sig_df, asof_date=snapshot.asof_date)


if __name__ == "__main__":
    main()


__all__ = [
    "TAB_NAMES",
    "_detect_horizons",
    "_parse_tickers",
    "_pretty_number",
    "_safe_style_format",
    "export_csv_button",
    "main",
]
