"""Milestone 4 tests: schemas, model_loader, predictor, signals, persistence, service, and CLI."""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import torch

from volsense_core.data.feature_engineering import build_features
from volsense_core.forecaster_core import VolSenseForecaster
from volsense_inference import forecast_engine as fe_mod
from volsense_inference import model_loader, predictor
from volsense_inference import persistence as pers_mod
from volsense_inference.cli import forecast as forecast_cli
from volsense_inference.schemas import (
    ForecastConfig,
    RealizedVolPoint,
    SignalRecord,
    TickerForecast,
    UniverseSnapshot,
)
from volsense_inference.service import VolSenseService
from volsense_inference.signal_engine import (
    SignalEngine,
    classify_position,
    get_action_recommendation,
)


def _train_mini_volnetx_ckpt(
    ohlcv_builder, tmp_path: Path, version: str = "mini"
) -> tuple[str, pd.DataFrame]:
    """Train and save a tiny offline 3-ticker VolNetX checkpoint for inference tests."""
    raw_dict = ohlcv_builder(
        tickers=("AAPL", "MSFT", "NVDA"), periods=120, start="2024-01-02", seed=42
    )
    frames = []
    for ticker, frame in raw_dict.items():
        sub = frame[["date", "close", "adj_close"]].copy()
        sub["ticker"] = ticker
        sub["return"] = sub["adj_close"].pct_change()
        sub["realized_vol"] = sub["return"].rolling(10).std() * np.sqrt(252)
        sub["realized_vol_log"] = np.log(sub["realized_vol"] + 1e-6)
        frames.append(sub.dropna().reset_index(drop=True))
    base = (
        pd.concat(frames, ignore_index=True)
        .sort_values(["ticker", "date"])
        .reset_index(drop=True)
    )
    feat_df = build_features(
        base, include=["vol_3d", "vol_10d", "vol_ratio"], include_macro=False
    )
    dates = sorted(feat_df["date"].unique())
    val_start = pd.Timestamp(dates[int(len(dates) * 0.65)]).strftime("%Y-%m-%d")

    vf = VolSenseForecaster(
        method="volnetx",
        device="cpu",
        window=12,
        horizons=[1, 5, 10],
        val_start=val_start,
        extra_features=["vol_3d", "vol_10d", "vol_ratio"],
        epochs=1,
        batch_size=32,
        hidden_dim=16,
        emb_dim=4,
        num_layers=1,
        seed=42,
    )
    vf.fit(feat_df)
    vf.save(save_dir=str(tmp_path), version=version, device="cpu")
    return f"volnetx_{version}", base


# ------------------------------------------------------------------
# 1. All 8 Trading Regimes Reachable & Accurate
# ------------------------------------------------------------------
@pytest.mark.parametrize(
    ("row", "expected_position"),
    [
        (
            {
                "vol_zscore": 1.8,
                "term_spread_10v5": -0.05,
                "momentum_5d": -0.04,
                "momentum_20d": -0.08,
            },
            "DEFENSIVE",
        ),
        (
            {
                "vol_zscore": 1.3,
                "term_spread_10v5": 0.04,
                "momentum_5d": 0.05,
                "momentum_20d": 0.04,
            },
            "LONG_VOL_TREND",
        ),
        (
            {
                "vol_zscore": 2.3,
                "term_spread_10v5": 0.01,
                "momentum_5d": 0.005,
                "momentum_20d": 0.01,
            },
            "SHORT_VOL",
        ),
        (
            {
                "vol_zscore": 0.9,
                "term_spread_10v5": 0.0,
                "momentum_5d": -0.03,
                "momentum_20d": 0.05,
            },
            "BUY_DIP",
        ),
        (
            {
                "vol_zscore": -0.8,
                "term_spread_10v5": 0.0,
                "momentum_5d": 0.01,
                "momentum_20d": 0.03,
            },
            "LONG_EQUITY",
        ),
        (
            {
                "vol_zscore": 0.2,
                "term_spread_10v5": 0.0,
                "momentum_5d": 0.04,
                "momentum_20d": -0.08,
            },
            "FADE_RALLY",
        ),
        (
            {"vol_zscore": -1.8, "term_spread_10v5": 0.0, "momentum_5d": 0.0, "momentum_20d": 0.0},
            "LONG_TAIL_HEDGE",
        ),
        (
            {"vol_zscore": 0.0, "term_spread_10v5": 0.0, "momentum_5d": 0.0, "momentum_20d": 0.0},
            "NEUTRAL",
        ),
    ],
)
def test_classify_position_all_eight_regimes_reachable(
    row: dict[str, float], expected_position: str
) -> None:
    """Every one of the 8 positioning regimes is reachable and maps to a non-empty action."""
    pos = classify_position(row)
    assert pos == expected_position
    action = get_action_recommendation(pos)
    assert isinstance(action, str) and len(action) > 0


def test_classify_position_handles_nan_and_signal_engine_headless(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """classify_position handles NaN safely and SignalEngine runs headlessly with volnetx."""
    assert classify_position({"vol_zscore": np.nan, "momentum_20d": None}) == "NEUTRAL"

    def _forbid_show(*_args, **_kwargs) -> None:
        raise AssertionError("plt.show() must not be called when show=False")

    monkeypatch.setattr(plt, "show", _forbid_show)

    wide = pd.DataFrame(
        {
            "ticker": ["AAPL", "MSFT", "NVDA", "JPM", "XOM"],
            "realized_vol": [0.20, 0.18, 0.45, 0.22, 0.25],
            "pred_vol_1": [0.16, 0.17, 0.55, 0.23, 0.26],
            "pred_vol_5": [0.17, 0.18, 0.52, 0.24, 0.25],
            "pred_vol_10": [0.18, 0.19, 0.48, 0.25, 0.26],
            "momentum_5d": [0.01, 0.005, -0.06, 0.04, -0.03],
            "momentum_10d": [0.02, 0.01, -0.08, -0.02, 0.02],
            "momentum_20d": [0.04, 0.03, -0.12, -0.07, 0.05],
        }
    )
    engine = SignalEngine(wide, model_version="volnetx")
    sig_df = engine.compute_signals(enrich_with_sectors=True)
    assert not sig_df.empty
    assert "Technology" in set(sig_df["sector"])
    # Momentum-gated regimes now fire cleanly (previously impossible when momentum was 0.0)
    assert "FADE_RALLY" in set(sig_df["position"]) or "DEFENSIVE" in set(sig_df["position"])

    sec_summary = engine.sector_summary(show=False)
    assert not sec_summary.empty
    fig = engine.plot_position_counts(horizon=5, show=False)
    plt.close(fig)
    assert "AAPL" in engine.ticker_summary("AAPL")


# ------------------------------------------------------------------
# 2. Model Loader: Explicit Paths, Discovery & Shipped Compat
# ------------------------------------------------------------------
def test_model_loader_path_resolution_discovery_and_shipped_checkpoints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """resolve_models_dir respects explicit path & VOLSENSE_MODELS_DIR; shipped models load."""
    # Shipped repository models load cleanly (v109, v507, volnetx)
    found = model_loader.discover_models()
    assert {"v109", "v507", "volnetx"}.issubset(set(found))

    for version in ("v109", "v507", "volnetx"):
        model, meta, _, t2i, feats = model_loader.load_model(version, device="cpu")
        assert model is not None
        assert len(t2i) >= 109
        assert len(feats) >= 11
        assert meta.get("horizons") == [1, 5, 10]

    # Explicit non-existent directory fails clearly (never silently resolves ../models)
    missing_dir = tmp_path / "does_not_exist"
    with pytest.raises(FileNotFoundError):
        model_loader.resolve_models_dir(missing_dir)

    # VOLSENSE_MODELS_DIR takes effect when checkpoints_dir is None
    custom_dir = tmp_path / "env_models"
    custom_dir.mkdir()
    monkeypatch.setenv("VOLSENSE_MODELS_DIR", str(custom_dir))
    assert model_loader.resolve_models_dir(None) == custom_dir.resolve()


def test_model_loader_reloads_portable_baselstm_checkpoint(
    ohlcv_builder, tmp_path: Path
) -> None:
    """Portable BaseLSTM checkpoint saved by VolSenseForecaster reloads via load_model."""
    raw = ohlcv_builder(tickers=("AAPL",), periods=120, start="2024-01-02", seed=42)["AAPL"]
    df = raw[["date", "close", "adj_close"]].copy()
    df["ticker"] = "AAPL"
    df["return"] = df["adj_close"].pct_change()
    df["realized_vol"] = df["return"].rolling(10).std() * np.sqrt(252)
    df = df.dropna().reset_index(drop=True)
    feat_df = build_features(df, include=["vol_3d"], include_macro=False)
    val_start = pd.Timestamp(feat_df["date"].iloc[70]).strftime("%Y-%m-%d")

    vf = VolSenseForecaster(
        method="lstm",
        device="cpu",
        window=10,
        horizons=[1, 5],
        val_start=val_start,
        extra_features=["vol_3d"],
        epochs=1,
        batch_size=16,
        hidden_dim=16,
        num_layers=1,
        seed=42,
    )
    vf.fit(feat_df)
    vf.save(save_dir=str(tmp_path), version="m4_lstm", device="cpu")

    reloaded, meta, scalers, _, feats = model_loader.load_model(
        "baselstm_m4_lstm", checkpoints_dir=tmp_path, device="cpu"
    )
    assert feats == ["return", "vol_3d"]
    assert scalers is not None and "AAPL" in scalers
    assert "y_mean" in meta["config"]
    x = torch.randn(2, 10, len(feats))
    with torch.no_grad():
        assert reloaded(x).shape == (2, 2)


# ------------------------------------------------------------------
# 3. Predictor: Non-Mutation & Logged Scaler Warnings
# ------------------------------------------------------------------
def test_predict_single_does_not_mutate_df_and_logs_scaler_error(
    ohlcv_builder, caplog: pytest.LogCaptureFixture
) -> None:
    """predict_single never mutates caller DataFrame and logs a warning on broken scalers."""
    raw = ohlcv_builder(tickers=("AAPL",), periods=60, start="2024-01-02", seed=42)["AAPL"]
    df = raw[["date", "close"]].copy()
    df["ticker"] = "AAPL"
    df["return"] = df["close"].pct_change().fillna(0.0)
    df["extra_unused_col"] = 123.45
    orig_cols = list(df.columns)
    orig_snapshot = df.copy()

    class DummyModel(torch.nn.Module):
        def forward(self, tid, x):
            return torch.full((x.shape[0], 2), -1.5)

    class BrokenScaler:
        def transform(self, _x):
            raise RuntimeError("corrupted scaler shape")

    meta = {
        "arch": "VolNetX",
        "window": 10,
        "horizons": [1, 5],
        "features": ["return", "missing_feat"],
        "config": {"target_col": "realized_vol_log"},
    }
    with caplog.at_level(logging.WARNING, logger="volsense_inference.predictor"):
        res = predictor.predict_single(
            DummyModel(), meta, df, "AAPL", scalers={"AAPL": BrokenScaler()}
        )

    assert list(df.columns) == orig_cols
    pd.testing.assert_frame_equal(df, orig_snapshot)
    assert res["ticker"] == "AAPL"
    assert res["pred_vol_1"] == pytest.approx(np.exp(-1.5))
    assert any("Scaler transform failed" in rec.message for rec in caplog.records)


# ------------------------------------------------------------------
# 4. Persistence: Atomic Writes, Compact History & Unified Cache Dir
# ------------------------------------------------------------------
def test_daily_cache_atomic_snapshot_roundtrip_and_model_isolation(tmp_path: Path) -> None:
    """DailyCacheManager persists UniverseSnapshot atomically with compact history."""
    assert ForecastConfig().model_version == "volnetx"

    snapshot = UniverseSnapshot(
        asof_date="2024-06-15",
        model_version="volnetx",
        horizons=[1, 5, 10],
        forecasts=[
            TickerForecast(
                ticker="AAPL",
                asof_date="2024-06-15",
                realized_vol=0.22,
                pred_vol_1=0.24,
                pred_vol_5=0.25,
                pred_vol_10=0.26,
                predictions={1: 0.24, 5: 0.25, 10: 0.26},
                vol_diff=0.02,
                vol_direction=1.0,
                momentum_5d=0.03,
                momentum_10d=0.04,
                momentum_20d=0.06,
                recent_history=[
                    RealizedVolPoint(date="2024-06-13", realized_vol=0.20),
                    RealizedVolPoint(date="2024-06-14", realized_vol=0.21),
                    RealizedVolPoint(date="2024-06-15", realized_vol=0.22),
                ],
            )
        ],
        signals=[
            SignalRecord(
                ticker="AAPL",
                date="2024-06-15",
                horizon=5,
                forecast_vol=0.25,
                today_vol=0.22,
                vol_zscore=-0.7,
                sector="Technology",
                momentum_5d=0.03,
                momentum_20d=0.06,
                position="LONG_EQUITY",
                action="Long Stock",
            )
        ],
    )

    cache_vnx = pers_mod.get_daily_cache(model_version="volnetx")
    assert cache_vnx.cache_dir == tmp_path / "cache"
    cache_vnx.store_snapshot(snapshot)

    # No leftover atomic temp files
    tmp_leftovers = list(cache_vnx.cache_dir.glob("*.tmp"))
    assert tmp_leftovers == []

    # Fresh manager reloads exact snapshot including recent_history
    reloaded = pers_mod.DailyCacheManager(cache_dir=cache_vnx.cache_dir, model_version="volnetx")
    loaded_snap = reloaded.load_snapshot()
    assert loaded_snap is not None
    assert loaded_snap.model_version == "volnetx"
    hist_df = loaded_snap.get_ticker_history("AAPL")
    assert len(hist_df) == 3
    assert hist_df["realized_vol"].iloc[-1] == pytest.approx(0.22)

    # Separate model version has an isolated cache file
    cache_v507 = pers_mod.get_daily_cache(model_version="v507")
    assert cache_v507.load_snapshot() is None


# ------------------------------------------------------------------
# 5. End-to-End Mocked VolSenseService & volsense-forecast CLI
# ------------------------------------------------------------------
def test_volsense_service_hydration_cache_hit_and_cli_roundtrip(
    ohlcv_builder, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """End-to-end VolSenseService hydrates with momentum, caches atomically, and serves CLI."""
    ckpt_dir = tmp_path / "ckpts"
    ckpt_name, base_df = _train_mini_volnetx_ckpt(ohlcv_builder, ckpt_dir, version="svc")

    build_calls = 0

    def fake_build_dataset(tickers, **_kwargs):
        nonlocal build_calls
        build_calls += 1
        assert _kwargs.get("keep_price") is True
        return base_df[["date", "return", "realized_vol", "close", "ticker"]].copy()

    monkeypatch.setattr(fe_mod, "build_dataset", fake_build_dataset)

    service = VolSenseService(checkpoints_dir=ckpt_dir, device="cpu")
    assert ckpt_name in service.list_models()
    assert len(service.get_universe_tickers("volnetx")) > 500

    # Cold hydration executes inference once and persists compact history + signals
    snap1 = service.hydrate_universe(
        model_version=ckpt_name, tickers=["AAPL", "MSFT", "NVDA"], force_refresh=False
    )
    assert build_calls == 1
    assert len(snap1.forecasts) == 3
    assert len(snap1.signals) == 9  # 3 tickers x 3 horizons
    # Momentum must be populated (non-zero) because keep_price=True preserved close
    assert any(abs(fc.momentum_20d) > 1e-6 for fc in snap1.forecasts)
    assert len(snap1.get_ticker_history("AAPL")) > 50

    # Warm hydration hits today's cache (0 extra build_dataset calls) and keeps history + describe
    snap2 = service.hydrate_universe(
        model_version=ckpt_name, tickers=["AAPL", "MSFT", "NVDA"], force_refresh=False
    )
    assert build_calls == 1
    assert len(snap2.get_ticker_history("AAPL")) == len(snap1.get_ticker_history("AAPL"))
    desc = service.describe_ticker(snap2, "AAPL", horizon=5)
    assert "AAPL:" in desc

    # Signal query filtering
    tech_h5 = service.query_signals(snap2, horizon=5, sector="Technology")
    assert len(tech_h5) == 3
    assert set(tech_h5["ticker"]) == {"AAPL", "MSFT", "NVDA"}

    # CLI default model is 'volnetx' and end-to-end CLI writes CSV cleanly via cache
    parsed_defaults = forecast_cli.parse_args(["--tickers", "AAPL"])
    assert parsed_defaults.model == "volnetx"

    csv_out = tmp_path / "cli_preds.csv"
    forecast_cli.main(
        [
            "--tickers", "AAPL", "MSFT",
            "--model", ckpt_name,
            "--checkpoints_dir", str(ckpt_dir),
            "--device", "cpu",
            "--use_cache",
            "--save", str(csv_out),
        ]
    )
    assert csv_out.exists()
    saved_df = pd.read_csv(csv_out)
    assert set(saved_df["ticker"]) == {"AAPL", "MSFT"}
    assert "momentum_20d" in saved_df.columns


# ------------------------------------------------------------------
# 6. Pass 2 Adversarial Regression Tests
# ------------------------------------------------------------------
def test_baselstm_predict_single_destandardizes_and_v109_loads_scalers(
    ohlcv_builder, tmp_path: Path
) -> None:
    """BaseLSTM predict_single de-standardizes via y_mean/y_std; v109 loads all 109 scalers."""
    # 1) Legacy v109 must load its 109 fitted scalers from v109_bundle.pkl
    _, _, v109_scalers, _, _ = model_loader.load_model("v109", device="cpu")
    assert v109_scalers is not None
    assert len(v109_scalers) == 109
    assert hasattr(v109_scalers["AAPL"], "transform")

    # 2) BaseLSTM linear target de-standardizes back to positive vol scale (~0.1-0.4)
    raw = ohlcv_builder(tickers=("AAPL",), periods=120, start="2024-01-02", seed=42)["AAPL"]
    df = raw[["date", "close", "adj_close"]].copy()
    df["ticker"] = "AAPL"
    df["return"] = df["adj_close"].pct_change()
    df["realized_vol"] = df["return"].rolling(10).std() * np.sqrt(252)
    df = df.dropna().reset_index(drop=True)
    feat_df = build_features(df, include=["vol_3d"], include_macro=False)
    val_start = pd.Timestamp(feat_df["date"].iloc[70]).strftime("%Y-%m-%d")

    vf = VolSenseForecaster(
        method="lstm",
        device="cpu",
        window=10,
        horizons=[1, 5],
        val_start=val_start,
        extra_features=["vol_3d"],
        epochs=1,
        batch_size=16,
        hidden_dim=16,
        num_layers=1,
        seed=42,
    )
    vf.fit(feat_df)
    vf.save(save_dir=str(tmp_path), version="destd", device="cpu")

    model, meta, scalers, t2i, feats = model_loader.load_model(
        "baselstm_destd", checkpoints_dir=tmp_path, device="cpu"
    )
    pred = predictor.predict_single(model, meta, feat_df, "AAPL", scalers, t2i, feats)
    assert 0.0 < pred["pred_vol_1"] < 1.0
    assert 0.0 < pred["pred_vol_5"] < 1.0


def test_service_subset_forecast_does_not_clobber_universe_cache(
    ohlcv_builder, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ad-hoc forecast_tickers() never wipes full-universe cache; partial cache misses full run."""
    ckpt_dir = tmp_path / "ckpts"
    ckpt_name, base_df = _train_mini_volnetx_ckpt(ohlcv_builder, ckpt_dir, version="sub")

    def fake_build_dataset(tickers, **_kwargs):
        req = [tickers] if isinstance(tickers, str) else list(tickers)
        req_upper = {t.upper() for t in req}
        sub = base_df[base_df["ticker"].isin(req_upper)][
            ["date", "return", "realized_vol", "close", "ticker"]
        ].copy()
        # Simulate lowercase ticker return from upstream to verify normalization too
        sub["ticker"] = sub["ticker"].str.lower()
        return sub

    monkeypatch.setattr(fe_mod, "build_dataset", fake_build_dataset)

    service = VolSenseService(checkpoints_dir=ckpt_dir, device="cpu")
    # Limit universe to our 3-ticker checkpoint via get_universe_tickers monkeypatch
    monkeypatch.setattr(service, "get_universe_tickers", lambda _v: ["AAPL", "MSFT", "NVDA"])

    # Hydrate full 3-ticker universe
    full_snap = service.hydrate_universe(model_version=ckpt_name, tickers=None)
    assert {fc.ticker for fc in full_snap.forecasts} == {"AAPL", "MSFT", "NVDA"}

    # Ad-hoc 1-ticker forecast must NOT overwrite the 3-ticker cached snapshot
    one_snap = service.forecast_tickers(["aapl"], model_version=ckpt_name, use_cache=False)
    assert {fc.ticker for fc in one_snap.forecasts} == {"AAPL"}
    still_full = service.load_cached_snapshot(model_version=ckpt_name)
    assert still_full is not None
    assert {fc.ticker for fc in still_full.forecasts} == {"AAPL", "MSFT", "NVDA"}

    # Fresh cache with only 1 ticker must NOT satisfy hydrate_universe(tickers=None)
    cache = pers_mod.get_daily_cache(model_version=ckpt_name)
    cache.clear()
    service.hydrate_universe(model_version=ckpt_name, tickers=["AAPL"], persist=True)
    full_again = service.hydrate_universe(model_version=ckpt_name, tickers=None)
    assert {fc.ticker for fc in full_again.forecasts} == {"AAPL", "MSFT", "NVDA"}


def test_analytics_single_ticker_zscore_persistence_refresh_and_strict_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Single-ticker Analytics gives 0 z-score; cache refreshes on external writes; strict JSON."""
    from volsense_inference.analytics import Analytics

    single = pd.DataFrame({"ticker": ["AAPL"], "realized_vol": [0.20], "pred_vol_1": [0.25]})
    an = Analytics(single)
    proc = an.compute()
    assert proc["pred_vol_1_zscore"].iloc[0] == pytest.approx(0.0)
    assert "+0.00σ" in an.describe("aapl", horizon="pred_vol_1")

    # External cache write & clear are immediately observed by get_daily_cache()
    c_shared = pers_mod.get_daily_cache(model_version="ext_test")
    assert c_shared.load_snapshot() is None

    snap = UniverseSnapshot(
        asof_date="2024-06-15",
        model_version="ext_test",
        horizons=[1],
        forecasts=[TickerForecast(ticker="AAPL", realized_vol=float("nan"), pred_vol_1=0.22)],
        signals=[],
    )
    ext_writer = pers_mod.DailyCacheManager(
        cache_dir=c_shared.cache_dir, model_version="ext_test"
    )
    ext_writer.store_snapshot(snap)
    # Strict RFC 8259 JSON: no literal NaN token on disk
    assert "NaN" not in ext_writer.file_path.read_text(encoding="utf-8")

    reloaded = c_shared.load_snapshot()
    assert reloaded is not None and reloaded.forecasts[0].realized_vol is None

    ext_writer.clear()
    assert c_shared.load_snapshot() is None

    # VOLSENSE_MODELS_DIR overrides default "models" even when ./models exists
    env_models = tmp_path / "env_models_override"
    env_models.mkdir()
    monkeypatch.setenv("VOLSENSE_MODELS_DIR", str(env_models))
    assert model_loader.resolve_models_dir("models") == env_models.resolve()


def test_predict_single_sanitizes_nan_inf_and_plot_top_sectors_honors_horizon() -> None:
    """predict_single sanitizes NaN/inf inputs and plot_top_sectors filters by horizon."""
    df = pd.DataFrame(
        {
            "date": pd.bdate_range("2024-01-02", periods=15),
            "ticker": ["AAPL"] * 15,
            "return": [0.01] * 13 + [np.nan, np.inf],
        }
    )

    class SumModel(torch.nn.Module):
        def forward(self, _tid, x):
            return x.sum(dim=(1, 2)).unsqueeze(-1)

    meta = {"arch": "Custom", "window": 10, "horizons": [1], "features": ["return"]}
    out = predictor.predict_single(SumModel(), meta, df, "AAPL", scalers=None)
    assert np.isfinite(out["pred_vol_1"])

    # plot_top_sectors must filter strictly by requested horizon
    long_df = pd.DataFrame(
        {
            "date": [pd.Timestamp("2024-06-15")] * 4,
            "ticker": ["AAPL", "XOM", "AAPL", "XOM"],
            "horizon": [1, 1, 5, 5],
            "forecast_vol": [0.50, 0.10, 0.10, 0.50],
            "today_vol": [0.20, 0.20, 0.20, 0.20],
        }
    )
    se = SignalEngine(long_df, model_version="volnetx")
    se.compute_signals(enrich_with_sectors=True)
    fig1 = se.plot_top_sectors(horizon=1, show=False)
    fig5 = se.plot_top_sectors(horizon=5, show=False)
    top1 = [t.get_text() for t in fig1.axes[0].get_yticklabels()][0]
    top5 = [t.get_text() for t in fig5.axes[0].get_yticklabels()][0]
    plt.close(fig1)
    plt.close(fig5)
    assert top1 == "Technology"
    assert top5 == "Energy"
