"""Milestone 3 tests: training integrity, leakage guards, MPS/seeding, and portable checkpoints."""

from __future__ import annotations

import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import torch
from arch import arch_model

from volsense_core.cli.train_model import main as train_cli_main
from volsense_core.data.feature_engineering import build_features
from volsense_core.evaluation.evaluation import ModelEvaluator
from volsense_core.evaluation.metrics import rolling_garch_forecast
from volsense_core.forecaster_core import VolSenseForecaster
from volsense_core.models import global_vol_forecaster as gvf_mod
from volsense_core.models import lstm_forecaster as lstm_mod
from volsense_core.models import volnetx as vnx_mod
from volsense_core.models.layers import FeatureDropout
from volsense_core.utils.device import resolve_device, seed_everything
from volsense_core.utils.scalers import TorchStandardScaler
from volsense_inference.model_loader import load_model


def _make_two_ticker_feature_df(ohlcv_builder, periods: int = 160) -> tuple[pd.DataFrame, str]:
    """Build a deterministic 2-ticker feature DataFrame and validation cutoff date."""
    raw = ohlcv_builder(tickers=("AAPL", "MSFT"), periods=periods, start="2024-01-02", seed=42)
    frames = []
    for ticker, frame in raw.items():
        sub = frame[["date", "close", "adj_close"]].copy()
        sub["ticker"] = ticker
        sub["return"] = sub["adj_close"].pct_change()
        sub["realized_vol"] = sub["return"].rolling(10).std() * np.sqrt(252)
        sub["realized_vol_log"] = np.log(sub["realized_vol"] + 1e-6)
        frames.append(sub.dropna().reset_index(drop=True))
    base = pd.concat(frames, ignore_index=True).sort_values(["ticker", "date"]).reset_index(
        drop=True
    )
    feats = build_features(
        base,
        include=["vol_3d", "vol_10d", "vol_ratio", "abs_return"],
        include_macro=False,
    )
    unique_dates = sorted(feats["date"].unique())
    val_start = pd.Timestamp(unique_dates[int(len(unique_dates) * 0.65)]).strftime("%Y-%m-%d")
    return feats, val_start


# ------------------------------------------------------------------
# 1. Device Resolution, Seeding, Shared Layers & Scaler Metadata
# ------------------------------------------------------------------
def test_resolve_device_and_seed_everything() -> None:
    """resolve_device handles cpu/auto/invalid and seed_everything is reproducible."""
    assert resolve_device("cpu") == torch.device("cpu")
    auto_dev = resolve_device("auto")
    assert auto_dev.type in ("cpu", "cuda", "mps")

    with pytest.raises(ValueError, match="Unsupported device"):
        resolve_device("tpu")

    if not torch.cuda.is_available():
        with pytest.raises(ValueError, match="CUDA is not available"):
            resolve_device("cuda")

    seed_everything(123)
    py_a, np_a, th_a = random.random(), float(np.random.rand()), float(torch.rand(1).item())
    seed_everything(123)
    py_b, np_b, th_b = random.random(), float(np.random.rand()), float(torch.rand(1).item())
    assert (py_a, np_a, th_a) == (py_b, np_b, th_b)


def test_shared_feature_dropout_deduplicated_and_channel_consistent() -> None:
    """All three model modules share FeatureDropout and drop entire feature channels."""
    assert gvf_mod.FeatureDropout is FeatureDropout
    assert vnx_mod.FeatureDropout is FeatureDropout
    assert lstm_mod.FeatureDropout is FeatureDropout

    with pytest.raises(ValueError, match="FeatureDropout"):
        FeatureDropout(1.0)

    layer = FeatureDropout(p=0.5)
    x = torch.ones(4, 10, 8)
    layer.eval()
    assert torch.equal(layer(x), x)

    seed_everything(7)
    layer.train()
    y = layer(x)
    # Every timestep within a (batch, feature) slice must have the exact same mask value
    assert torch.all(y == y[:, :1, :])
    assert set(torch.unique(y).tolist()).issubset({0.0, 2.0})


def test_torch_standard_scaler_does_not_overwrite_feature_names_on_transform() -> None:
    """transform() and inverse_transform() must never mutate fitted feature_names_in_."""
    scaler = TorchStandardScaler()
    train_df = pd.DataFrame({"ret": [0.01, -0.02, 0.03, 0.00], "vol": [0.2, 0.25, 0.18, 0.22]})
    scaler.fit(train_df)
    assert scaler.feature_names_in_ == ["ret", "vol"]

    other_cols_df = pd.DataFrame({"renamed_a": [0.01, 0.02], "renamed_b": [0.2, 0.3]})
    scaled = scaler.transform(other_cols_df)
    assert scaler.feature_names_in_ == ["ret", "vol"]

    recovered = scaler.inverse_transform(pd.DataFrame(scaled, columns=["tmp1", "tmp2"]))
    assert scaler.feature_names_in_ == ["ret", "vol"]
    np.testing.assert_allclose(recovered, other_cols_df.to_numpy(), atol=1e-5)

    # State dict round-trip preserves feature_names_in_
    restored = TorchStandardScaler()
    restored.load_state_dict(scaler.state_dict())
    assert restored.feature_names_in_ == ["ret", "vol"]
    np.testing.assert_allclose(restored.transform(train_df), scaler.transform(train_df), atol=1e-6)

    with pytest.raises(ValueError, match="Feature dimension mismatch"):
        scaler.transform(np.zeros((2, 3)))


# ------------------------------------------------------------------
# 2. Look-Ahead Scaler Leakage & Embargo / Holdout Split Integrity
# ------------------------------------------------------------------
def test_global_and_volnetx_scalers_have_zero_validation_lookahead(ohlcv_builder) -> None:
    """Mutating validation rows must not change fitted scaler mean_ or std_ for either model."""
    df, val_start = _make_two_ticker_feature_df(ohlcv_builder)
    extra = ["vol_3d", "vol_10d", "vol_ratio"]
    features = ["return", *extra]

    mutated = df.copy()
    val_mask = mutated["date"] >= pd.to_datetime(val_start)
    for col in features:
        mutated.loc[val_mask, col] = mutated.loc[val_mask, col] * 500.0 + 999.0

    # GlobalVolForecaster splits
    gvf_cfg = gvf_mod.TrainConfig(
        window=12, horizons=[1, 5], stride=1, val_start=val_start, extra_features=extra
    )
    _, _, _, scalers_base = gvf_mod.build_global_splits(df, gvf_cfg)
    _, _, _, scalers_mut = gvf_mod.build_global_splits(mutated, gvf_cfg)
    for ticker in ("AAPL", "MSFT"):
        assert torch.allclose(scalers_base[ticker].mean_, scalers_mut[ticker].mean_, atol=0.0)
        assert torch.allclose(scalers_base[ticker].std_, scalers_mut[ticker].std_, atol=0.0)

    # VolNetX splits
    vnx_cfg = vnx_mod.VolNetXConfig(
        window=12, horizons=[1, 5], val_start=val_start, embargo_days=0, extra_features=extra
    )
    _, _, _, _, _, vnx_scalers_base = vnx_mod.build_volnetx_dataset(df, features, config=vnx_cfg)
    _, _, _, _, _, vnx_scalers_mut = vnx_mod.build_volnetx_dataset(
        mutated, features, config=vnx_cfg
    )
    for ticker in ("AAPL", "MSFT"):
        assert torch.allclose(
            vnx_scalers_base[ticker].mean_, vnx_scalers_mut[ticker].mean_, atol=0.0
        )
        assert torch.allclose(
            vnx_scalers_base[ticker].std_, vnx_scalers_mut[ticker].std_, atol=0.0
        )


def test_volnetx_config_defaults_and_embargo_holdout_splits(ohlcv_builder) -> None:
    """VolNetX defaults to realized_vol_log and enforces val_end, val_mode, and embargo_days."""
    assert vnx_mod.VolNetXConfig().target_col == "realized_vol_log"

    df, _ = _make_two_ticker_feature_df(ohlcv_builder, periods=180)
    dates = sorted(df["date"].unique())
    val_start = pd.Timestamp(dates[70]).strftime("%Y-%m-%d")
    val_end = pd.Timestamp(dates[105]).strftime("%Y-%m-%d")
    features = ["return", "vol_3d", "vol_10d"]

    # Causal mode: embargo_days > 0 strictly reduces train samples relative to embargo_days = 0
    cfg_no_emb = vnx_mod.VolNetXConfig(
        window=10, horizons=[1, 5], val_mode="causal", val_start=val_start,
        val_end=val_end, embargo_days=0,
    )
    cfg_emb = vnx_mod.VolNetXConfig(
        window=10, horizons=[1, 5], val_mode="causal", val_start=val_start,
        val_end=val_end, embargo_days=15,
    )
    _, _, _, tr_no_emb, val_no_emb, _ = vnx_mod.build_volnetx_dataset(
        df, features, config=cfg_no_emb
    )
    _, _, _, tr_emb, val_emb, _ = vnx_mod.build_volnetx_dataset(df, features, config=cfg_emb)
    assert tr_no_emb is not None and tr_emb is not None
    assert val_no_emb is not None and val_emb is not None
    assert len(tr_emb) < len(tr_no_emb)
    assert len(val_emb) == len(val_no_emb)

    # Holdout slice mode trains on data both before val_start-embargo AND after val_end+embargo
    cfg_holdout = vnx_mod.VolNetXConfig(
        window=10, horizons=[1, 5], val_mode="holdout_slice", val_start=val_start,
        val_end=val_end, embargo_days=10,
    )
    _, _, _, tr_holdout, val_holdout, _ = vnx_mod.build_volnetx_dataset(
        df, features, config=cfg_holdout
    )
    assert tr_holdout is not None and val_holdout is not None
    assert len(tr_holdout) > len(tr_emb)
    assert len(val_holdout) == len(val_no_emb)


# ------------------------------------------------------------------
# 3. Synthetic 2-Ticker Train / Predict / Save / Load Round-Trip
# ------------------------------------------------------------------
@pytest.mark.parametrize("method", ["global_lstm", "volnetx"])
def test_two_ticker_train_predict_save_and_reload_cpu(
    method: str, ohlcv_builder, tmp_path: Path
) -> None:
    """2-ticker train/predict/portable-save/load_model round-trips cleanly on CPU."""
    df, val_start = _make_two_ticker_feature_df(ohlcv_builder, periods=160)
    extra = ["vol_3d", "vol_10d", "vol_ratio"]
    horizons = [1, 5, 10]

    forecaster = VolSenseForecaster(
        method=method,
        device="cpu",
        window=12,
        horizons=horizons,
        stride=1,
        val_start=val_start,
        extra_features=extra,
        epochs=2,
        batch_size=32,
        hidden_dim=16,
        emb_dim=4,
        num_layers=1,
        dropout=0.1,
        seed=42,
        embargo_days=0,
    )
    forecaster.fit(df)

    # Prediction must be deterministic across repeated calls (verifies model.eval())
    pred_a = forecaster.predict(df)
    pred_b = forecaster.predict(df)
    assert not pred_a.empty
    assert list(pred_a.columns) == [
        "asof_date", "date", "ticker", "horizon", "forecast_vol", "realized_vol", "model",
    ]
    assert sorted(pred_a["horizon"].unique().tolist()) == horizons
    pd.testing.assert_frame_equal(pred_a, pred_b, check_exact=True)

    # Verify exact unified as-of date alignment: forecast at asof_date compares to shift(-h)
    aapl_df = df.loc[df["ticker"] == "AAPL"].sort_values("date").reset_index(drop=True)
    first_asof = aapl_df.loc[11, "date"]  # window=12 -> first window ends at index 11
    aapl_h1 = pred_a[(pred_a["ticker"] == "AAPL") & (pred_a["horizon"] == 1)]
    assert aapl_h1["asof_date"].min() == first_asof
    expected_realized_h1 = aapl_df.loc[12, "realized_vol"]  # index 11 + 1
    actual_row = aapl_h1.loc[aapl_h1["asof_date"] == first_asof, "realized_vol"].iloc[0]
    assert actual_row == pytest.approx(expected_realized_h1)

    # Portable save: .pth + .meta.json ONLY by default (no legacy pickles)
    meta = forecaster.save(save_dir=str(tmp_path), version="unit_v1", device="cpu")
    arch_prefix = "globalvolforecaster" if method == "global_lstm" else "volnetx"
    stem = f"{arch_prefix}_unit_v1"
    assert (tmp_path / f"{stem}.pth").exists()
    assert (tmp_path / f"{stem}.meta.json").exists()
    assert not (tmp_path / f"{stem}.full.pkl").exists()
    assert not (tmp_path / f"{stem}_bundle.pkl").exists()
    assert meta["window"] == 12
    assert meta["horizons"] == horizons

    # Reload via volsense_inference.model_loader.load_model and verify identical outputs
    reloaded, loaded_meta, loaded_scalers, loaded_t2i, loaded_feats = load_model(
        stem, checkpoints_dir=str(tmp_path), device="cpu"
    )
    assert loaded_meta["window"] == 12
    assert loaded_feats == ["return", *extra]
    assert loaded_t2i == forecaster.global_ticker_to_id
    assert set(loaded_scalers.keys()) == {"AAPL", "MSFT"}

    sample_x = torch.randn(2, 12, len(loaded_feats))
    sample_t = torch.tensor([0, 1], dtype=torch.long)
    forecaster.model.eval()
    reloaded.eval()
    with torch.no_grad():
        out_orig = forecaster.model(sample_t, sample_x)
        out_reloaded = reloaded(sample_t, sample_x)
    assert torch.allclose(out_orig, out_reloaded, atol=1e-6)


def test_predict_next_day_uses_trained_horizons_and_legacy_pickle_opt_in(
    ohlcv_builder, tmp_path: Path
) -> None:
    """predict_next_day labels horizons from model/cfg and legacy pickles are opt-in."""
    df, val_start = _make_two_ticker_feature_df(ohlcv_builder, periods=140)
    extra = ["vol_3d", "vol_10d"]
    cfg = gvf_mod.TrainConfig(
        window=12,
        horizons=[1, 5, 10],
        stride=2,
        val_start=val_start,
        extra_features=extra,
        epochs=2,
        batch_size=32,
        hidden_dim=16,
        emb_dim=4,
        num_layers=1,
        use_ema=True,
        ema_decay=0.9999,
        seed=42,
    )
    model, _, _, t2i, scalers, features = gvf_mod.train_global_model(df, cfg)
    last_win = gvf_mod.make_last_windows(df, window=12)
    next_day = gvf_mod.predict_next_day(
        model, last_win, t2i, scalers, window=12, device="cpu", show_progress=False
    )
    assert sorted(next_day["horizon"].unique().tolist()) == [1, 5, 10]
    assert set(next_day["ticker"].unique()) == {"AAPL", "MSFT"}

    # Opt-in legacy pickle flag writes .full.pkl and _bundle.pkl
    from volsense_core.utils.checkpoint_utils import save_checkpoint

    save_checkpoint(
        model, cfg, version="legacy_test", save_dir=str(tmp_path),
        ticker_to_id=t2i, features=features, scalers=scalers, save_legacy_pickles=True,
    )
    assert (tmp_path / "legacy_test.full.pkl").exists()
    assert (tmp_path / "legacy_test_bundle.pkl").exists()


@pytest.mark.skipif(
    not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()),
    reason="Apple Silicon MPS not available in this environment",
)
def test_two_ticker_mps_train_save_and_cpu_reload(ohlcv_builder, tmp_path: Path) -> None:
    """Training and saving from Apple Silicon MPS reloads cleanly onto CPU."""
    df, val_start = _make_two_ticker_feature_df(ohlcv_builder, periods=140)
    forecaster = VolSenseForecaster(
        method="volnetx",
        device="mps",
        window=12,
        horizons=[1, 5],
        val_start=val_start,
        extra_features=["vol_3d", "vol_10d"],
        epochs=1,
        batch_size=32,
        hidden_dim=16,
        emb_dim=4,
        num_layers=1,
        seed=42,
    )
    forecaster.fit(df)
    forecaster.save(save_dir=str(tmp_path), version="mps_v1", device="mps")
    reloaded, _, _, _, feats = load_model(
        "volnetx_mps_v1", checkpoints_dir=str(tmp_path), device="cpu"
    )
    x = torch.randn(2, 12, len(feats))
    t = torch.tensor([0, 1], dtype=torch.long)
    with torch.no_grad():
        assert torch.isfinite(reloaded(t, x)).all()


def test_train_cli_volnetx_saves_loadable_portable_checkpoint(
    ohlcv_builder, tmp_path: Path
) -> None:
    """volsense-train CLI supports volnetx and persists a loadable portable checkpoint."""
    df, val_start = _make_two_ticker_feature_df(ohlcv_builder, periods=140)
    csv_path = tmp_path / "train_data.csv"
    df.to_csv(csv_path, index=False)

    train_cli_main(
        [
            "--data", str(csv_path),
            "--method", "volnetx",
            "--window", "12",
            "--horizons", "1", "5",
            "--extra_features", "vol_3d", "vol_10d",
            "--val_start", val_start,
            "--epochs", "1",
            "--batch_size", "32",
            "--hidden_dim", "16",
            "--num_layers", "1",
            "--device", "cpu",
            "--seed", "42",
            "--save_dir", str(tmp_path),
            "--version", "cli_v1",
        ]
    )
    assert (tmp_path / "volnetx_cli_v1.pth").exists()
    assert (tmp_path / "volnetx_cli_v1.meta.json").exists()
    model, meta, scalers, t2i, feats = load_model(
        "volnetx_cli_v1", checkpoints_dir=str(tmp_path), device="cpu"
    )
    assert meta["horizons"] == [1, 5]
    assert feats == ["return", "vol_3d", "vol_10d"]
    assert set(t2i.keys()) == {"AAPL", "MSFT"}
    assert set(scalers.keys()) == {"AAPL", "MSFT"}
    assert model is not None


# ------------------------------------------------------------------
# 4. Backtest Rolling GARCH & Headless ModelEvaluator
# ------------------------------------------------------------------
def test_rolling_garch_forecast_has_zero_future_lookahead() -> None:
    """rolling_garch_forecast fits strictly on returns[:i], unaffected by future shocks."""
    rng = np.random.default_rng(7)
    r_base = rng.normal(0.0, 1.0, size=75)
    r_shocked = r_base.copy()
    r_shocked[62:] = 40.0  # massive future shock starting at index 62

    m_base = arch_model(r_base, vol="Garch", p=1, q=1, mean="Zero")
    m_shocked = arch_model(r_shocked, vol="Garch", p=1, q=1, mean="Zero")

    f_base = rolling_garch_forecast(m_base, r_base, horizon=55)
    f_shocked = rolling_garch_forecast(m_shocked, r_shocked, horizon=55)
    assert len(f_base) == 20
    # Steps 55..62 (indices 0..7) use only data up to 61 -> MUST be identical!
    np.testing.assert_allclose(f_base[:8], f_shocked[:8], rtol=1e-6, atol=1e-6)
    # Post-shock steps (> 62) must reflect the shock
    assert not np.allclose(f_base[8:], f_shocked[8:])


def test_model_evaluator_runs_headlessly_without_display_or_plt_show(
    synthetic_forecast_df: pd.DataFrame, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """ModelEvaluator.run_full_evaluation never invokes bare display() or plt.show() by default."""
    def _forbid_show(*_args, **_kwargs) -> None:
        raise AssertionError("plt.show() must not be called when show=False")

    monkeypatch.setattr(plt, "show", _forbid_show)

    eval_df = synthetic_forecast_df.copy()
    eval_df["asof_date"] = eval_df["date"]
    eval_df["horizon"] = 1
    eval_df["model"] = "TestModel"

    evaluator = ModelEvaluator(eval_df, model_name="TestModel")
    metrics_df, summary_df, regime_df = evaluator.run_full_evaluation(
        save_dir=str(tmp_path), show=False
    )
    assert not metrics_df.empty
    assert not summary_df.empty
    assert not regime_df.empty
    assert (tmp_path / "TestModel_tickerwise_metrics.csv").exists()

    # Small (<5 rows) and constant-prediction edge cases must not crash or warn
    tiny_df = eval_df.head(3).copy()
    tiny_df["forecast_vol"] = 0.25
    tiny_ev = ModelEvaluator(tiny_df, model_name="TinyModel")
    m_tiny, s_tiny, _ = tiny_ev.run_full_evaluation(show=False)
    assert m_tiny.empty and s_tiny.empty


# ------------------------------------------------------------------
# 5. Pass 2 Adversarial Regression Tests
# ------------------------------------------------------------------
def test_holdout_slice_zero_gap_stitching_and_zero_embargo_inputs(ohlcv_builder) -> None:
    """holdout_slice never bridges train windows across val gap or includes embargo rows."""
    df, _ = _make_two_ticker_feature_df(ohlcv_builder, periods=200)
    dates = sorted(df["date"].unique())
    val_start = pd.Timestamp(dates[70]).strftime("%Y-%m-%d")
    val_end = pd.Timestamp(dates[105]).strftime("%Y-%m-%d")
    extra = ["vol_3d", "vol_10d"]

    # 1) GlobalVolForecaster: every training window must stay strictly inside a single segment
    gvf_cfg = gvf_mod.TrainConfig(
        window=15,
        horizons=[1, 5],
        stride=1,
        val_start=val_start,
        val_end=val_end,
        val_mode="holdout_slice",
        embargo_days=10,
        extra_features=extra,
    )
    train_ds, _, _, _ = gvf_mod.build_global_splits(df, gvf_cfg)
    assert len(train_ds) > 0
    for tid, seg, start in train_ds.samples:
        g = train_ds.groups[(tid, seg)]
        win_dates = g.iloc[start : start + 15 + 5]["date"]
        if seg == 0:
            assert (win_dates < pd.to_datetime(val_start)).all()
        else:
            assert (win_dates >= pd.to_datetime(val_end)).all()

    # 2) VolNetX: zero embargo (-1) or val (1) rows inside train input windows; NaN target ignored
    df_nan = df.copy()
    df_nan.loc[df_nan.index[10], "realized_vol_log"] = np.nan
    vnx_cfg = vnx_mod.VolNetXConfig(
        window=15,
        horizons=[1, 5],
        input_size=3,
        hidden_dim=16,
        emb_dim=4,
        num_layers=1,
        val_mode="holdout_slice",
        val_start=val_start,
        val_end=val_end,
        embargo_days=10,
        epochs=1,
        batch_size=32,
        seed=42,
    )
    t2i, tr_loader, val_loader, tr_ds, _, _ = vnx_mod.build_volnetx_dataset(
        df_nan, ["return", *extra], config=vnx_cfg
    )
    assert tr_ds is not None and tr_loader is not None
    # Verify training completes with finite weights despite the injected NaN target row
    model = vnx_mod.train_volnetx(vnx_cfg, tr_loader, val_loader, n_tickers=len(t2i))
    assert all(torch.isfinite(p).all() for p in model.parameters())


def test_global_int_horizon_ema_no_early_stop_and_left_padding(ohlcv_builder) -> None:
    """GlobalVolForecaster normalizes int horizons, keeps EMA without early_stop, left-pads."""
    df, val_start = _make_two_ticker_feature_df(ohlcv_builder, periods=140)
    cfg = gvf_mod.TrainConfig(
        window=12,
        horizons=5,
        stride=2,
        val_start=val_start,
        extra_features=["vol_3d"],
        epochs=2,
        batch_size=32,
        hidden_dim=16,
        emb_dim=4,
        num_layers=1,
        use_ema=True,
        ema_decay=0.5,
        early_stop=False,
        dynamic_window_jitter=3,
        seed=42,
    )
    assert cfg.horizons == [5]
    model, _, _, _, _, _ = gvf_mod.train_global_model(df, cfg)
    assert model.n_horizons == 1
    assert model.horizons == [5]


def test_baselstm_no_target_leakage_single_horizon_and_csv_cli(
    ohlcv_builder, tmp_path: Path
) -> None:
    """BaseLSTM excludes target cols, handles horizons=[1] uneven batches, and runs via CLI."""
    df, val_start = _make_two_ticker_feature_df(ohlcv_builder, periods=140)
    aapl = df[df["ticker"] == "AAPL"].copy()

    forecaster = VolSenseForecaster(
        method="lstm",
        device="cpu",
        window=10,
        horizons=[1],
        val_start=val_start,
        extra_features=["vol_3d", "vol_10d"],
        batch_size=16,
        epochs=1,
        hidden_dim=16,
        num_layers=1,
        seed=42,
    )
    forecaster.fit(aapl)
    assert "realized_vol_log" not in forecaster.cfg.features
    assert "realized_vol" not in forecaster.cfg.features
    assert forecaster.cfg.features == ["return", "vol_3d", "vol_10d"]

    preds = forecaster.predict()
    assert not preds.empty
    # Linear realized_vol target must stay on linear scale (not exponentiated to > 1.0)
    assert preds["realized_vol"].max() < 0.8

    # Minimal CSV without realized_vol_log works for both lstm (string dates) and global_lstm
    minimal_csv = tmp_path / "minimal.csv"
    df[["date", "ticker", "return", "realized_vol"]].to_csv(minimal_csv, index=False)
    train_cli_main(
        [
            "--data", str(minimal_csv),
            "--method", "global_lstm",
            "--window", "10",
            "--horizons", "1", "5",
            "--val_start", val_start,
            "--epochs", "1",
            "--batch_size", "32",
            "--hidden_dim", "16",
            "--num_layers", "1",
            "--seed", "42",
            "--save_dir", str(tmp_path),
            "--version", "min_gvf",
        ]
    )
    assert (tmp_path / "globalvolforecaster_min_gvf.pth").exists()

    aapl_csv = tmp_path / "aapl.csv"
    aapl[["date", "ticker", "return", "realized_vol", "vol_3d"]].to_csv(aapl_csv, index=False)
    train_cli_main(
        [
            "--data", str(aapl_csv),
            "--method", "lstm",
            "--window", "10",
            "--horizons", "1",
            "--extra_features", "vol_3d",
            "--val_start", val_start,
            "--epochs", "1",
            "--batch_size", "16",
            "--hidden_dim", "16",
            "--num_layers", "1",
            "--seed", "42",
            "--save_dir", str(tmp_path),
            "--version", "min_lstm",
        ]
    )
    assert (tmp_path / "baselstm_min_lstm.pth").exists()
    assert (tmp_path / "baselstm_min_lstm.meta.json").exists()
