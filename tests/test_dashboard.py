"""Headless Streamlit AppTest, chart builder, and edge-case tests for Milestone 5."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest
from streamlit.testing.v1 import AppTest

from volsense_core.data.universe import get_sector_map
from volsense_inference.analytics import Analytics
from volsense_inference.persistence import get_daily_cache
from volsense_inference.schemas import (
    RealizedVolPoint,
    SignalRecord,
    TickerForecast,
    UniverseSnapshot,
)
from volsense_inference.service import VolSenseService
from volsense_inference.ui.charts import (
    build_sector_strength_bar,
    build_sector_treemap,
    build_ticker_term_structure_chart,
)
from volsense_inference.ui.tabs import (
    _extract_finite_horizons,
    _finite_mean,
    pretty_number,
    safe_style_format,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DASHBOARD_PATH = str(REPO_ROOT / "volsense_inference" / "dashboard.py")


def _make_sample_snapshot(
    model_version: str = "volnetx",
    specs: list[tuple] | None = None,
    horizons: list[int] | None = None,
) -> UniverseSnapshot:
    """Build a deterministic multi-sector UniverseSnapshot with history & signals."""
    dates = pd.bdate_range("2025-02-03", periods=20)
    asof = dates[-1].strftime("%Y-%m-%d")
    active_horizons = [1, 5, 10] if horizons is None else list(horizons)

    if specs is None:
        specs = [
            (
                "NVDA", "Technology", 0.42, {1: 0.46, 5: 0.50, 10: 0.54}, 1.45,
                "spike", "LONG_VOL_TREND", "Long Vol / Trend",
            ),
            (
                "AAPL", "Technology", 0.24, {1: 0.23, 5: 0.22, 10: 0.21}, -0.65,
                "calm", "SHORT_VOL", "Sell Vol / Harvest",
            ),
            (
                "JPM", "Financials", 0.28, {1: 0.30, 5: 0.31, 10: 0.29}, 0.35,
                "normal", "BUY_DIP", "Buy Dip / Long Equity",
            ),
            (
                "XOM", "Energy", 0.31, {1: 0.33, 5: 0.34, 10: 0.36}, -0.95,
                "normal", "DEFENSIVE", "Reduce Exposure",
            ),
        ]

    forecasts: list[TickerForecast] = []
    signals: list[SignalRecord] = []

    for idx, (tkr, sector, rv, pred_map, zscore, regime, pos, action) in enumerate(specs):
        history = [
            RealizedVolPoint(
                date=d.strftime("%Y-%m-%d"),
                realized_vol=round(rv * (0.9 + 0.01 * ((i + idx) % 11)), 4),
            )
            for i, d in enumerate(dates)
        ]
        filtered_preds = {h: pred_map[h] for h in active_horizons if h in pred_map}
        p5 = filtered_preds.get(5)
        p10 = filtered_preds.get(10)
        ref_pred = p5 if p5 is not None else next(iter(filtered_preds.values()), None)
        forecasts.append(
            TickerForecast(
                ticker=tkr,
                asof_date=asof,
                realized_vol=rv,
                pred_vol_1=filtered_preds.get(1),
                pred_vol_5=p5,
                pred_vol_10=p10,
                predictions=filtered_preds,
                vol_diff=round(ref_pred - rv, 4) if ref_pred is not None else None,
                vol_direction=(1.0 if ref_pred >= rv else -1.0) if ref_pred is not None else None,
                momentum_5d=0.02 * (1 if idx % 2 == 0 else -1),
                momentum_10d=0.03 * (1 if idx % 2 == 0 else -1),
                momentum_20d=0.04 * (1 if idx % 2 == 0 else -1),
                recent_history=history,
            )
        )
        for h, fvol in filtered_preds.items():
            spread = (fvol - rv) / rv
            term_spread = (
                round((p10 - p5) / p5, 4) if (p5 is not None and p10 is not None) else None
            )
            signals.append(
                SignalRecord(
                    ticker=tkr,
                    date=asof,
                    horizon=h,
                    forecast_vol=fvol,
                    today_vol=rv,
                    vol_zscore=zscore,
                    vol_spread=round(spread, 4),
                    term_spread_10v5=term_spread,
                    xsec_rank=round((idx + 1) / len(specs), 2),
                    signal_strength=round(abs(zscore), 2),
                    regime_flag=regime,
                    sector=sector,
                    sector_mean=zscore,
                    sector_std=0.25,
                    sector_median=zscore,
                    sector_z=0.1,
                    rank_sector=0.5,
                    rank_universe=round((idx + 1) / len(specs), 2),
                    momentum_5d=0.02,
                    momentum_10d=0.03,
                    momentum_20d=0.04,
                    position=pos,
                    action=action,
                )
            )

    return UniverseSnapshot(
        asof_date=asof,
        model_version=model_version,
        horizons=active_horizons,
        forecasts=forecasts,
        signals=signals,
    )


def test_dashboard_import_safe() -> None:
    """Importing volsense_inference.dashboard executes no Streamlit UI side effects."""
    import volsense_inference.dashboard as dash

    assert callable(dash.main)
    assert dash._parse_tickers(" aapl, msft , AAPL ") == ["AAPL", "MSFT"]


def test_dashboard_script_bootstrap_without_editable_install() -> None:
    """Running dashboard.py as a script resolves repo root even when only script dir is on path."""
    code = (
        "import pathlib, runpy, sys\n"
        f"dash_path = pathlib.Path({DASHBOARD_PATH!r})\n"
        "repo_root = str(dash_path.parent.parent)\n"
        "sys.path = [p for p in sys.path if p != repo_root and not p.endswith('VolSense')]\n"
        "sys.path.insert(0, str(dash_path.parent))\n"
        "ns = runpy.run_path(str(dash_path), run_name='not_main')\n"
        "assert callable(ns['main'])\n"
        "assert repo_root in sys.path\n"
    )
    res = subprocess.run(
        [sys.executable, "-S", "-c", "import site; site.main()\n" + code],
        capture_output=True,
        text=True,
        check=False,
        timeout=20,
    )
    assert res.returncode == 0, res.stderr


def test_chart_builders_and_tab_helpers_adversarial_edge_cases() -> None:
    """Chart builders and tab helpers survive missing columns, ±inf, blanks, and duplicates."""
    snap = _make_sample_snapshot()
    fc = snap.get_ticker_forecast("NVDA")
    assert fc is not None
    hist = snap.get_ticker_history("NVDA")
    hist_before = hist.copy()

    fig = build_ticker_term_structure_chart("NVDA", hist, fc, horizons=[1, 5, 10])
    assert isinstance(fig, go.Figure)
    assert len(fig.data) == 2
    assert fig.data[0].name == "Realized Vol"
    assert fig.data[1].name == "Forecast Term Structure"
    assert len(fig.data[1].x) == 4  # current + 3 horizons
    pd.testing.assert_frame_equal(hist, hist_before)

    # Empty history & malformed history missing required columns (H6)
    fig_empty = build_ticker_term_structure_chart("NVDA", pd.DataFrame(), fc, horizons=[1, 5, 10])
    assert isinstance(fig_empty, go.Figure)
    fig_malformed = build_ticker_term_structure_chart(
        "NVDA", pd.DataFrame({"wrong_col": [1, 2, 3]}), fc, horizons=[1, 5, 10]
    )
    assert isinstance(fig_malformed, go.Figure)

    # Duplicate dates & ±inf in history_df
    dirty_hist = pd.DataFrame(
        {
            "date": ["2025-02-03", "2025-02-03", "2025-02-04"],
            "realized_vol": [0.25, 0.30, np.inf],
        }
    )
    fig_dirty_hist = build_ticker_term_structure_chart("NVDA", dirty_hist, fc, horizons=[1, 5, 10])
    assert len(fig_dirty_hist.data[0].x) == 1
    assert fig_dirty_hist.data[0].y[0] == pytest.approx(0.30)

    # Treemap & Bar with ±inf, blank sectors, and duplicate (sector, ticker) rows (M3)
    dirty_sig = pd.DataFrame(
        {
            "date": ["2025-02-03", "2025-02-04", "2025-02-04"],
            "ticker": ["NVDA", "NVDA", "AAPL"],
            "sector": ["", "   ", "Technology"],
            "vol_zscore": [0.5, np.inf, -0.8],
            "vol_spread": [0.1, np.nan, -0.05],
            "position": ["NEUTRAL", "SHORT_VOL", "BUY_DIP"],
            "regime_flag": ["normal", "spike", "calm"],
        }
    )
    fig_tree = build_sector_treemap(dirty_sig)
    assert isinstance(fig_tree, go.Figure)
    assert all(np.isfinite(fig_tree.data[0].values))
    assert "Unknown" in set(fig_tree.data[0].labels)
    assert "" not in set(fig_tree.data[0].labels)

    fig_bar = build_sector_strength_bar(dirty_sig)
    assert isinstance(fig_bar, go.Figure)
    assert list(fig_bar.data[0].x) == ["Technology"]
    assert all(np.isfinite(fig_bar.data[0].y))

    # Valid dated row must beat NaT row in dedup (na_position="first")
    nat_sig = pd.DataFrame(
        {
            "date": ["2025-02-04", "not-a-date"],
            "ticker": ["NVDA", "NVDA"],
            "sector": ["Technology", "Technology"],
            "vol_zscore": [1.5, -2.0],
            "vol_spread": [0.12, -0.50],
            "position": ["LONG_VOL_TREND", "SHORT_VOL"],
            "regime_flag": ["spike", "calm"],
        }
    )
    fig_nat_bar = build_sector_strength_bar(nat_sig)
    assert fig_nat_bar is not None
    assert fig_nat_bar.data[0].y[0] == pytest.approx(1.5)
    fig_nat_tree = build_sector_treemap(nat_sig)
    assert fig_nat_tree is not None
    assert "%{customdata[2]}" in fig_nat_tree.data[0].hovertemplate
    assert "+12.00%" in set(fig_nat_tree.data[0].customdata[:, 2])

    assert build_sector_treemap(pd.DataFrame()) is None
    assert build_sector_strength_bar(pd.DataFrame()) is None

    # Helper guards (H5, M4)
    assert _finite_mean(pd.DataFrame({"a": [1.0]}), "missing_col") is None
    inf_df = pd.DataFrame({"realized_vol": [np.inf, -np.inf, np.nan]})
    assert _finite_mean(inf_df, "realized_vol") is None
    assert _extract_finite_horizons(pd.Series([1, np.inf, np.nan, 5])) == [1, 5]

    dup_idx_df = pd.DataFrame({"ticker": ["A", "B"], "realized_vol": [0.2, np.inf]}, index=[0, 0])
    styler = safe_style_format(dup_idx_df, pretty_number)
    assert styler is not None

    # Analytics.describe guards missing pred_vol_* & unknown horizon (H4)
    no_pred_df = pd.DataFrame({"ticker": ["NVDA"], "realized_vol": [0.3]})
    analytics_no_pred = Analytics(no_pred_df)
    assert "no forecast horizons" in analytics_no_pred.describe("NVDA", horizon="pred_vol_5")

    only_5_df = pd.DataFrame({"ticker": ["NVDA"], "realized_vol": [0.3], "pred_vol_5": [0.35]})
    analytics_5 = Analytics(only_5_df)
    assert "no 20-day forecast" in analytics_5.describe("NVDA", horizon="pred_vol_20")


def test_apptest_cached_snapshot_renders_all_tabs_and_cached_chart() -> None:
    """AppTest loads cached UniverseSnapshot offline and renders all 4 tabs + cached analytics."""
    snap = _make_sample_snapshot("volnetx")
    get_daily_cache(model_version="volnetx").store_snapshot(snap)

    at = AppTest.from_file(DASHBOARD_PATH, default_timeout=20).run()

    assert not at.exception, f"Unexpected Streamlit exception: {at.exception}"

    model_select = at.sidebar.selectbox(key="model_version_select")
    assert "volnetx" in model_select.options
    assert model_select.value == "volnetx"

    assert any("volnetx" in msg.value and "4 tickers" in msg.value for msg in at.success)
    tab_labels = [t.label for t in at.tabs]
    for expected in ("Overview", "Ticker Analytics", "Sector View", "Signal Table"):
        assert expected in tab_labels

    info_texts = [info.value for info in at.info]
    assert any("NVDA" in txt for txt in info_texts), f"Expected NVDA description in {info_texts}"
    assert not any("Plot unavailable" in txt for txt in info_texts)
    assert len(at.dataframe) >= 4


def test_apptest_ticker_search_horizon_toggle_and_missing_ticker() -> None:
    """Ticker Analytics supports ticker search, horizon switching, and unknown ticker warning."""
    snap = _make_sample_snapshot("volnetx")
    get_daily_cache(model_version="volnetx").store_snapshot(snap)

    at = AppTest.from_file(DASHBOARD_PATH, default_timeout=20).run()
    assert not at.exception

    at.text_input(key="ticker_ta").set_value("aapl")
    at.selectbox(key="horizon_ta").select(10)
    at.run()
    assert not at.exception
    assert any("AAPL: 10-day" in info.value for info in at.info)

    at.text_input(key="ticker_ta").set_value("ZZZZ").run()
    assert not at.exception
    assert any("ZZZZ" in warn.value and "not found" in warn.value for warn in at.warning)


def test_apptest_sector_deep_dive_includes_all_16_v507_sectors() -> None:
    """Sector Deep Dive exposes all 16 V507 sectors (including Technology) without truncation."""
    sector_map = get_sector_map("volnetx")
    first_per_sector: dict[str, str] = {}
    for tkr, sec in sorted(sector_map.items()):
        first_per_sector.setdefault(sec, tkr)

    assert len(first_per_sector) >= 16
    assert "Technology" in first_per_sector

    specs = [
        (
            tkr, sec, 0.25 + 0.01 * i, {1: 0.26, 5: 0.27, 10: 0.28},
            round(-1.5 + 0.2 * i, 2), "normal", "NEUTRAL", "Wait",
        )
        for i, (sec, tkr) in enumerate(sorted(first_per_sector.items()))
    ]
    snap = _make_sample_snapshot("volnetx", specs=specs)
    get_daily_cache(model_version="volnetx").store_snapshot(snap)

    at = AppTest.from_file(DASHBOARD_PATH, default_timeout=20).run()
    assert not at.exception

    sector_select = at.selectbox(key="sector_deep_dive_select")
    assert len(sector_select.options) == len(first_per_sector)
    assert "Technology" in sector_select.options

    # Select Technology and switch sector horizon radio to 10-Day
    sector_select.select("Technology")
    at.radio(key="sector_horizon_radio").set_value("10-Day")
    at.run()
    assert not at.exception


def test_apptest_signal_table_filters_and_empty_state() -> None:
    """Signal Table filters (sector, horizon, regime, position, sort) work and warn on empty."""
    snap = _make_sample_snapshot("volnetx")
    get_daily_cache(model_version="volnetx").store_snapshot(snap)

    at = AppTest.from_file(DASHBOARD_PATH, default_timeout=20).run()
    assert not at.exception

    at.selectbox(key="sig_sector").select("Energy")
    at.selectbox(key="sig_horizon").select(10)
    at.selectbox(key="sig_regime").select("normal")
    at.selectbox(key="sig_position").select("DEFENSIVE")
    at.selectbox(key="sig_sort").select("ticker")
    at.run()
    assert not at.exception
    assert not any("No signals available" in w.value for w in at.warning)
    assert any("DEFENSIVE" in c.value for c in at.caption)

    at.selectbox(key="sig_position").select("BUY_DIP").run()
    assert not at.exception
    assert any("No signals available" in w.value for w in at.warning)


def test_apptest_model_switch_resets_stale_widget_state() -> None:
    """Switching model_version clears stale ticker/signal widget state from previous model (M1)."""
    snap_volnetx = _make_sample_snapshot("volnetx")
    snap_v109 = _make_sample_snapshot(
        "v109",
        specs=[
            (
                "JPM", "Financials", 0.28, {20: 0.32}, 0.0,
                "normal", "NEUTRAL", "Wait",
            )
        ],
        horizons=[20],
    )
    get_daily_cache(model_version="volnetx").store_snapshot(snap_volnetx)
    get_daily_cache(model_version="v109").store_snapshot(snap_v109)

    at = AppTest.from_file(DASHBOARD_PATH, default_timeout=20).run()
    assert not at.exception

    # Choose XOM and DEFENSIVE under volnetx
    at.text_input(key="ticker_ta").set_value("XOM")
    at.selectbox(key="sig_position").select("DEFENSIVE")
    at.run()
    assert not at.exception

    # Switch to v109 (only has JPM, horizon 20, NEUTRAL)
    at.sidebar.selectbox(key="model_version_select").select("v109").run()
    assert not at.exception
    assert at.text_input(key="ticker_ta").value == "JPM"
    assert at.selectbox(key="sig_position").value == "All"
    assert not any("not found" in w.value for w in at.warning)
    assert not any("No signals available" in w.value for w in at.warning)


def test_apptest_single_ticker_and_empty_horizons_snapshot() -> None:
    """Single-ticker snapshot with empty horizons degrades cleanly without crashing (H4)."""
    snap = _make_sample_snapshot(
        "volnetx",
        specs=[("NVDA", "Technology", 0.42, {}, 0.0, "normal", "NEUTRAL", "Wait")],
        horizons=[],
    )
    get_daily_cache(model_version="volnetx").store_snapshot(snap)

    at = AppTest.from_file(DASHBOARD_PATH, default_timeout=20).run()
    assert not at.exception
    assert any("no forecast horizons available" in i.value for i in at.info)


def test_apptest_empty_cache_refresh_success_empty_and_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Refresh Market handles live hydration, 0-forecast warnings (M2), and exceptions cleanly."""
    snap = _make_sample_snapshot("volnetx")
    calls: list[dict[str, object]] = []
    mode = {"behavior": "empty"}

    def _fake_hydrate(
        self: VolSenseService,
        model_version: str = "volnetx",
        tickers: list[str] | None = None,
        *,
        force_refresh: bool = False,
        persist: bool = True,
        history_days: int = 180,
        show_progress: bool = False,
    ) -> UniverseSnapshot:
        calls.append(
            {
                "model_version": model_version,
                "force_refresh": force_refresh,
                "persist": persist,
            }
        )
        if mode["behavior"] == "error":
            raise RuntimeError("simulated upstream outage")
        if mode["behavior"] == "empty":
            return UniverseSnapshot(
                asof_date="2025-02-28",
                model_version=model_version,
                horizons=[1, 5, 10],
                forecasts=[],
                signals=[],
            )
        if persist:
            cache = get_daily_cache(model_version=model_version, cache_dir=self.cache_dir)
            cache.store_snapshot(snap)
        return snap

    monkeypatch.setattr(VolSenseService, "hydrate_universe", _fake_hydrate)

    at = AppTest.from_file(DASHBOARD_PATH, default_timeout=20).run()
    assert not at.exception
    assert any("No cached snapshot found" in i.value for i in at.info)

    # 1. Empty hydration -> warning, NO false-positive success banner
    at.sidebar.button(key="refresh_market_btn").click().run()
    assert not at.exception
    assert any("0 forecasts" in w.value for w in at.warning)
    assert not at.success

    # 2. Error hydration -> error box, no uncaught exception
    mode["behavior"] = "error"
    at.sidebar.button(key="refresh_market_btn").click().run()
    assert not at.exception
    assert any("simulated upstream outage" in e.value for e in at.error)

    # 3. Successful hydration -> success banner & full tabs
    mode["behavior"] = "success"
    at.sidebar.button(key="refresh_market_btn").click().run()
    assert not at.exception
    assert len(calls) == 3
    assert calls[-1] == {"model_version": "volnetx", "force_refresh": True, "persist": True}
    assert any("volnetx" in msg.value and "4 tickers" in msg.value for msg in at.success)


def test_apptest_invalid_checkpoints_dir_degrades_gracefully(tmp_path: Path) -> None:
    """Pointing the sidebar at an empty/nonexistent checkpoints directory degrades cleanly."""
    missing_dir = tmp_path / "no_models_here"

    at = AppTest.from_file(DASHBOARD_PATH, default_timeout=20).run()
    assert not at.exception

    at.sidebar.text_input(key="checkpoints_dir_input").set_value(str(missing_dir)).run()
    assert not at.exception
    assert any("No model checkpoints found" in w.value for w in at.sidebar.warning)
    assert at.sidebar.button(key="refresh_market_btn").disabled is True
