"""Phase 0 tests for VolNetX v2 local retraining preparation and pre-promotion hardening."""

from __future__ import annotations

import inspect
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from pydantic import ValidationError

from volsense_core.cli.train_model import (
    TrainRunConfig,
    parse_args,
    resolve_run_config,
)
from volsense_core.cli.train_model import (
    main as train_cli_main,
)
from volsense_core.data import feature_engineering as fe
from volsense_core.data import fetch as fetch_mod
from volsense_core.data.universe import (
    EARNINGS_ELIGIBLE_TICKERS,
    get_ticker_type_map,
    is_earnings_eligible,
)
from volsense_core.forecaster_core import VolSenseForecaster
from volsense_core.models import volnetx as vnx
from volsense_core.utils.scalers import MIN_STD_FLOOR, TorchStandardScaler
from volsense_inference import forecast_engine as fe_inf
from volsense_inference import predictor
from volsense_inference.model_loader import load_model
from volsense_inference.service import VolSenseService

# Make scripts importable for testing
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "scripts"))

import benchmark_m5_mps  # noqa: E402
import build_volnetx_dataset  # noqa: E402
import evaluate_volnetx_ablation  # noqa: E402


def _make_23_feature_panel(ohlcv_builder, tickers=("AAPL", "MSFT"), periods=180) -> pd.DataFrame:
    """Build a synthetic panel containing all 23 canonical VolNetX features."""
    raw = ohlcv_builder(tickers=tickers, periods=periods, start="2023-01-02", seed=7)
    frames = []
    for tkr, frame in raw.items():
        sub = frame[["date", "close", "adj_close"]].copy()
        sub["ticker"] = tkr
        sub["return"] = sub["adj_close"].pct_change()
        sub["realized_vol"] = sub["return"].rolling(15).std() * np.sqrt(252)
        sub["realized_vol_log"] = np.log(sub["realized_vol"] + 1e-6)
        frames.append(sub.dropna().reset_index(drop=True))
    base = (
        pd.concat(frames, ignore_index=True)
        .sort_values(["ticker", "date"])
        .reset_index(drop=True)
    )
    df = fe.build_features(
        base,
        include=list(fe.VOLNETX_22_EXTRA_FEATURES),
        include_macro=False,
        include_earnings=False,
    )
    # Populate deterministic synthetic macro + earnings columns for offline tests
    rng = np.random.default_rng(42)
    for col in fe.VOLNETX_23_FEATURES:
        if col not in df.columns:
            df[col] = rng.normal(0.0, 0.1, size=len(df)).astype(np.float32)
    return df


# ------------------------------------------------------------------
# 1. H1: Git Ignore Safety Guard
# ------------------------------------------------------------------
def test_parquet_and_processed_dir_are_git_ignored() -> None:
    """data/processed/ and data/**/*.parquet must be git-ignored."""
    assert build_volnetx_dataset.verify_git_ignored("data/processed/volnetx_v2_dataset.parquet")
    assert build_volnetx_dataset.verify_git_ignored("data/any_sub/tmp.parquet")


# ------------------------------------------------------------------
# 2. C1: Single-Source Run Config, CLI Overrides, Save Prefix & Metadata
# ------------------------------------------------------------------
def test_all_runs_json_configs_validate_with_pydantic() -> None:
    """Every JSON config under runs/ validates strictly and honors R3 unconfounded weights."""
    runs_dir = _REPO_ROOT / "runs"
    cfg_files = sorted(runs_dir.glob("*.json"))
    assert len(cfg_files) >= 5
    parsed: dict[str, TrainRunConfig] = {}
    for path in cfg_files:
        payload = json.loads(path.read_text(encoding="utf-8"))
        cfg = TrainRunConfig.model_validate(payload)
        assert cfg.method == "volnetx"
        assert cfg.vol_window == 15
        assert cfg.val_stride == 1
        assert cfg.min_train_rows == 327
        parsed[path.stem] = cfg

    # R3: A2_huber uses exact same horizon weights as A1_h1_weighted (unconfounded loss comparison)
    assert parsed["A2_huber"].loss_type == "huber"
    assert parsed["A1_h1_weighted"].loss_type == "mse"
    assert parsed["A2_huber"].loss_horizon_weights == parsed["A1_h1_weighted"].loss_horizon_weights
    assert parsed["A0_baseline"].extra_features == list(fe.VOLNETX_22_EXTRA_FEATURES)
    assert parsed["A4_no_earnings"].extra_features == [
        f for f in fe.VOLNETX_22_EXTRA_FEATURES if f != "event_earnings_heat"
    ]


def test_run_config_forbids_unknown_fields_and_cli_none_never_clobbers(tmp_path: Path) -> None:
    """Unknown keys fail validation and unset CLI flags do not override JSON config."""
    with pytest.raises(ValidationError):
        TrainRunConfig.model_validate({"data_path": "x.parquet", "bogus_field": 123})

    cfg_path = tmp_path / "run.json"
    cfg_path.write_text(
        json.dumps(
            {
                "data_path": "dummy.parquet",
                "method": "volnetx",
                "epochs": 42,
                "lr": 0.00025,
                "dropout": 0.35,
                "loss_type": "huber",
                "loss_horizon_weights": [0.55, 0.25, 0.20],
                "version": "volnetx_test",
            }
        ),
        encoding="utf-8",
    )
    args = parse_args(["--run_config", str(cfg_path)])
    resolved = resolve_run_config(args)
    assert resolved.epochs == 42
    assert resolved.lr == pytest.approx(0.00025)
    assert resolved.dropout == pytest.approx(0.35)
    assert resolved.loss_type == "huber"
    assert resolved.loss_horizon_weights == [0.55, 0.25, 0.20]

    # Explicit CLI override does take precedence
    args_ov = parse_args(["--run_config", str(cfg_path), "--epochs", "10"])
    resolved_ov = resolve_run_config(args_ov)
    assert resolved_ov.epochs == 10
    assert resolved_ov.lr == pytest.approx(0.00025)


def test_volnetx_cli_run_config_metadata_contract_and_no_double_prefix(
    ohlcv_builder, tmp_path: Path
) -> None:
    """volsense-train --run_config saves exact 23 features, root vol_window=15, no y_mean/y_std."""
    df = _make_23_feature_panel(ohlcv_builder, tickers=("AAPL", "MSFT"), periods=160)
    data_path = tmp_path / "mini_volnetx.parquet"
    df.to_parquet(data_path, index=False)

    dates = sorted(df["date"].unique())
    val_start = pd.Timestamp(dates[int(len(dates) * 0.65)]).strftime("%Y-%m-%d")

    cfg_path = tmp_path / "run_cfg.json"
    cfg_path.write_text(
        json.dumps(
            {
                "data_path": str(data_path),
                "method": "volnetx",
                "device": "cpu",
                "target_col": "realized_vol_log",
                "vol_window": 15,
                "extra_features": list(fe.VOLNETX_22_EXTRA_FEATURES),
                "window": 12,
                "horizons": [1, 5, 10],
                "emb_dim": 4,
                "hidden_dim": 16,
                "num_layers": 1,
                "dropout": 0.2,
                "feat_dropout": 0.1,
                "val_mode": "causal",
                "val_start": val_start,
                "embargo_days": 5,
                "batch_size": 32,
                "stride": 1,
                "val_stride": 1,
                "epochs": 2,
                "patience": 5,
                "lr": 0.001,
                "loss_type": "mse",
                "loss_horizon_weights": [0.55, 0.25, 0.20],
                "seed": 42,
                "save_dir": str(tmp_path / "models"),
                "version": "volnetx_v2",
            }
        ),
        encoding="utf-8",
    )

    train_cli_main(["--run_config", str(cfg_path)])

    # Must NOT double-prefix to volnetx_volnetx_v2
    assert (tmp_path / "models" / "volnetx_v2.pth").exists()
    assert (tmp_path / "models" / "volnetx_v2.meta.json").exists()
    assert not (tmp_path / "models" / "volnetx_volnetx_v2.pth").exists()
    assert (tmp_path / "models" / "volnetx_v2.history.json").exists()

    model, meta, scalers, t2i, features = load_model(
        "volnetx_v2", checkpoints_dir=str(tmp_path / "models"), device="cpu", strict=True
    )
    assert features == list(fe.VOLNETX_23_FEATURES)
    assert meta["vol_window"] == 15
    assert meta["config"]["vol_window"] == 15
    assert meta["config"]["target_col"] == "realized_vol_log"
    assert meta["config"]["loss_horizon_weights"] == [0.55, 0.25, 0.20]
    assert "y_mean" not in meta["config"]
    assert "y_std" not in meta["config"]
    assert "best_val_metrics" in meta["config"]
    assert set(t2i.keys()) == {"AAPL", "MSFT"}
    assert scalers is not None and set(scalers.keys()) == {"AAPL", "MSFT"}
    assert model is not None


# ------------------------------------------------------------------
# 3. §2: Commodity Types, Shared Earnings Guard & Scaler Std Floor
# ------------------------------------------------------------------
def test_commodity_etfs_not_equity_and_shared_earnings_guard() -> None:
    """Commodity ETFs are typed Commodity and non-equities always get 0.0 earnings heat."""
    tmap = get_ticker_type_map("v507")
    for sym in ("GLD", "SLV", "USO", "DBC", "UCO", "GDX", "CORN"):
        assert tmap[sym] == "Commodity"
        assert not is_earnings_eligible(sym)
    for sym in ("SPY", "QQQ", "TLT", "BTC-USD"):
        assert not is_earnings_eligible(sym)
    for sym in ("AAPL", "MSFT", "DD"):
        assert sym in EARNINGS_ELIGIBLE_TICKERS
        assert is_earnings_eligible(sym)

    # Even if earnings_df erroneously contains SPY/GLD/BTC-USD, add_earnings_heat zeros them
    dates = pd.bdate_range("2024-03-01", periods=5)
    panel = pd.concat(
        [
            pd.DataFrame({"date": dates, "ticker": t, "return": 0.001, "realized_vol": 0.2})
            for t in ("AAPL", "SPY", "GLD", "BTC-USD")
        ],
        ignore_index=True,
    )
    fake_earnings = pd.DataFrame(
        {
            "ticker": ["AAPL", "SPY", "GLD", "BTC-USD"],
            "date": [pd.Timestamp("2024-03-05")] * 4,
        }
    )
    out = fe.add_earnings_heat(panel, fake_earnings)
    assert out.loc[out["ticker"] == "AAPL", "event_earnings_heat"].max() == pytest.approx(1.0)
    for non_eq in ("SPY", "GLD", "BTC-USD"):
        assert out.loc[out["ticker"] == non_eq, "event_earnings_heat"].max() == 0.0


def test_scaler_std_floor_prevents_zero_variance_blowup() -> None:
    """Zero-std features (both newly fitted and legacy loaded) never blow up to 1e8."""
    # Newly fitted constant column
    x_train = np.array([[1.0, 0.0], [2.0, 0.0], [3.0, 0.0]], dtype=np.float32)
    sc = TorchStandardScaler().fit(x_train)
    assert float(sc.std_[0, 1]) == pytest.approx(1.0)
    z = sc.transform(np.array([[2.0, 0.5]], dtype=np.float32))
    assert np.all(np.isfinite(z))
    assert z[0, 1] == pytest.approx(0.5)

    # Legacy shipped scaler state with std_ == 0.0 (e.g., DD in shipped volnetx.meta.json)
    legacy = TorchStandardScaler()
    legacy.load_state_dict({"mean_": [[0.0, 0.0]], "std_": [[0.1, 0.0]]})
    z_legacy = legacy.transform(np.array([[0.1, 1.0]], dtype=np.float32))
    assert float(z_legacy[0, 1]) == pytest.approx(1.0)
    assert np.max(np.abs(z_legacy)) < 10.0
    assert MIN_STD_FLOOR == 1e-6


# ------------------------------------------------------------------
# 4. L1 & M6: 15-Day Realized Vol Parity & Skipping vol_entropy
# ------------------------------------------------------------------
def test_15d_rv_parity_and_skip_vol_entropy(ohlcv_builder, monkeypatch: pytest.MonkeyPatch) -> None:
    """Builder 15d realized_vol matches Forecast.build_dataset(window=15) bit-for-bit."""
    raw = ohlcv_builder(tickers=("AAPL",), periods=120, start="2024-01-02", seed=11)
    monkeypatch.setattr(fetch_mod, "fetch_ohlcv", lambda **_kw: raw)

    ds_builder = fetch_mod.build_dataset(
        ["AAPL"], start="2024-01-02", window=15, show_progress=False
    )
    ds_infer = fetch_mod.build_dataset(
        ["AAPL"], start="2024-01-02", window=15, show_progress=False, keep_price=True
    )
    np.testing.assert_allclose(
        ds_builder["realized_vol"].to_numpy(),
        ds_infer["realized_vol"].to_numpy(),
        atol=0.0,
        rtol=0.0,
    )

    # Skipping vol_entropy when include excludes it
    base = fe.compute_base_features(ds_builder)
    base = fe.add_rolling_features(base)
    mkt = fe.add_market_features(base, include=["abs_return", "market_stress", "vol_stress"])
    assert "vol_entropy" not in mkt.columns
    assert "vol_stress" in mkt.columns


# ------------------------------------------------------------------
# 5. M1/M2/C3: Lazy-vs-Eager Equivalence, min_train_rows & Non-Finite Abort
# ------------------------------------------------------------------
def test_lazy_volnetx_dataset_matches_eager_reference_and_min_train_rows(ohlcv_builder) -> None:
    """VolNetXWindowDataset matches an independent eager sliding_window_view reference."""
    df = _make_23_feature_panel(ohlcv_builder, tickers=("AAPL", "MSFT"), periods=120)
    features = ["return", "vol_3d", "vol_10d", "vol_ratio"]
    dates = sorted(df["date"].unique())
    val_start = pd.Timestamp(dates[70]).strftime("%Y-%m-%d")
    val_end = pd.Timestamp(dates[95]).strftime("%Y-%m-%d")
    window = 10
    horizons = [1, 5]

    cfg = vnx.VolNetXConfig(
        window=window,
        horizons=horizons,
        val_mode="causal",
        val_start=val_start,
        val_end=val_end,
        embargo_days=5,
        batch_size=16,
        stride=1,
        val_stride=1,
    )
    t2i, tr_loader, va_loader, tr_ds, va_ds, scalers = vnx.build_volnetx_dataset(
        df, features=features, target_col="realized_vol_log", config=cfg
    )
    assert tr_ds is not None and va_ds is not None
    assert tr_loader is not None and va_loader is not None

    # Build independent eager sliding_window_view reference using the fitted scalers
    ref_x, ref_t, ref_y = [], [], []
    work = df.sort_values(["ticker", "date"]).reset_index(drop=True)
    work["split"] = vnx._assign_volnetx_splits(pd.to_datetime(work["date"]), cfg)
    for tkr in sorted(t2i.keys()):
        g = work[work["ticker"] == tkr].reset_index(drop=True)
        x_sc = scalers[tkr].transform(g[features].astype(float).fillna(0.0)).astype(np.float32)
        y_arr = g["realized_vol_log"].to_numpy(dtype=np.float32)
        sp = g["split"].to_numpy(dtype=np.int64)
        valid = np.arange(window, len(g) - max(horizons) + 1)
        x_w = np.swapaxes(np.lib.stride_tricks.sliding_window_view(x_sc, window, axis=0), 1, 2)
        sp_w = np.lib.stride_tricks.sliding_window_view(sp, window, axis=0)[valid - window]
        y_t = np.stack([y_arr[valid + h - 1] for h in horizons], axis=1)
        t_sp = np.stack([sp[valid + h - 1] for h in horizons], axis=1)
        is_tr = (
            np.all(t_sp == 0, axis=1)
            & np.all(sp_w == 0, axis=1)
            & np.all(np.isfinite(y_t), axis=1)
        )
        ref_x.append(x_w[valid - window][is_tr])
        ref_y.append(y_t[is_tr])
        ref_t.append(np.full(int(np.sum(is_tr)), t2i[tkr], dtype=np.int64))

    ref_x_cat = torch.from_numpy(np.ascontiguousarray(np.concatenate(ref_x)))
    ref_t_cat = torch.from_numpy(np.ascontiguousarray(np.concatenate(ref_t)))
    ref_y_cat = torch.from_numpy(np.ascontiguousarray(np.concatenate(ref_y)))
    assert len(tr_ds) == len(ref_x_cat)

    # Vectorized get_batch matches eager reference bit-for-bit
    all_idx = np.arange(len(tr_ds))
    bx, bt, by = tr_ds.get_batch(all_idx)
    assert torch.allclose(bx, ref_x_cat, atol=1e-6)
    assert torch.equal(bt, ref_t_cat)
    assert torch.allclose(by, ref_y_cat, atol=1e-6)

    # Verify min_train_rows excludes short-history tickers
    df_short = df.copy()
    msft_idx = df_short[df_short["ticker"] == "MSFT"].index[20:]
    df_short = df_short.drop(index=msft_idx).reset_index(drop=True)
    cfg_min = vnx.VolNetXConfig(
        window=10, horizons=[1, 5], val_start=val_start, embargo_days=5, min_train_rows=40
    )
    t2i_min, _, _, _, _, _ = vnx.build_volnetx_dataset(
        df_short, features=features, target_col="realized_vol_log", config=cfg_min
    )
    assert "AAPL" in t2i_min
    assert "MSFT" not in t2i_min


def test_train_volnetx_aborts_after_five_consecutive_nonfinite_steps() -> None:
    """Non-finite loss/grad guard aborts cleanly after max_consecutive_nonfinite=5 steps."""
    n_samples = 16
    x = torch.full((n_samples, 10, 4), float("nan"), dtype=torch.float32)
    t = torch.zeros(n_samples, dtype=torch.long)
    y = torch.zeros((n_samples, 2), dtype=torch.float32)
    ds = torch.utils.data.TensorDataset(x, t, y)
    loader = torch.utils.data.DataLoader(ds, batch_size=2, shuffle=False)

    cfg = vnx.VolNetXConfig(
        window=10,
        horizons=[1, 5],
        input_size=4,
        hidden_dim=8,
        emb_dim=4,
        num_layers=1,
        epochs=3,
        batch_size=2,
        device="cpu",
        max_consecutive_nonfinite=5,
    )
    with pytest.raises(RuntimeError, match="5 consecutive non-finite steps"):
        vnx.train_volnetx(cfg, loader, None, n_tickers=1)


# ------------------------------------------------------------------
# 6. C2, C4, C6, L6: Inference Hardening & Persistence Baseline
# ------------------------------------------------------------------
def test_unknown_ticker_skipped_not_aliased_to_zero(ohlcv_builder, tmp_path: Path) -> None:
    """Unknown tickers outside ticker_to_id raise in predict_single and are skipped in batch."""
    df = _make_23_feature_panel(ohlcv_builder, tickers=("AAPL", "MSFT"), periods=120)
    dates = sorted(df["date"].unique())
    val_start = pd.Timestamp(dates[75]).strftime("%Y-%m-%d")

    vf = VolSenseForecaster(
        method="volnetx",
        device="cpu",
        window=10,
        horizons=[1, 5, 10],
        val_start=val_start,
        embargo_days=5,
        extra_features=["vol_3d", "vol_10d", "vol_ratio"],
        epochs=1,
        batch_size=32,
        hidden_dim=16,
        emb_dim=4,
        num_layers=1,
        seed=42,
    )
    vf.fit(df)
    vf.save(save_dir=str(tmp_path), version="mini", device="cpu")
    model, meta, scalers, t2i, features = load_model(
        "volnetx_mini", checkpoints_dir=str(tmp_path), device="cpu"
    )

    # Inject a fake ticker "ZZZZ" into df
    fake = df[df["ticker"] == "AAPL"].copy()
    fake["ticker"] = "ZZZZ"
    df_with_unk = pd.concat([df, fake], ignore_index=True)

    with pytest.raises(KeyError, match="unknown ticker"):
        predictor.predict_single(model, meta, df_with_unk, "ZZZZ", scalers, t2i, features)

    batch_out = predictor.predict_batch(
        model, meta, df_with_unk, ["AAPL", "ZZZZ", "MSFT"], scalers, t2i, features
    )
    assert set(batch_out["ticker"]) == {"AAPL", "MSFT"}
    assert "ZZZZ" not in set(batch_out["ticker"])


def test_checkpoint_fingerprint_invalidates_daily_cache_and_lookback_240(
    tmp_path: Path,
) -> None:
    """Updating checkpoint bytes changes cache filename hash; default lookback_days is 240."""
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    meta_file = models_dir / "volnetx.meta.json"
    pth_file = models_dir / "volnetx.pth"
    meta_file.write_text(json.dumps({"ticker_to_id": {"AAPL": 0, "MSFT": 1}}), encoding="utf-8")
    pth_file.write_bytes(b"weights-v1")

    svc = VolSenseService(checkpoints_dir=models_dir, cache_dir=tmp_path / "cache")
    assert svc.lookback_days == 240
    assert inspect.signature(fe_inf.Forecast.__init__).parameters["lookback_days"].default == 240
    assert svc.get_universe_tickers("volnetx") == ["AAPL", "MSFT"]

    cache_v1 = svc._get_cache("volnetx")
    assert cache_v1.ckpt_hash is not None and len(cache_v1.ckpt_hash) == 8

    # Mutate weights -> fingerprint changes -> new cache file automatically!
    pth_file.write_bytes(b"weights-v2-promoted")
    cache_v2 = svc._get_cache("volnetx")
    assert cache_v2.ckpt_hash != cache_v1.ckpt_hash
    assert cache_v2.filename != cache_v1.filename


def test_persistence_baseline_alignment_and_budget_calculator(
    ohlcv_builder, tmp_path: Path
) -> None:
    """Persistence matches evaluate_checkpoint sample counts exactly; budget tiers work."""
    df = _make_23_feature_panel(ohlcv_builder, tickers=("AAPL", "MSFT"), periods=140)
    dates = sorted(df["date"].unique())
    val_start = pd.Timestamp(dates[70]).strftime("%Y-%m-%d")
    eval_start = pd.Timestamp(dates[80]).strftime("%Y-%m-%d")

    vf = VolSenseForecaster(
        method="volnetx",
        device="cpu",
        window=10,
        horizons=[1, 5, 10],
        val_start=val_start,
        embargo_days=5,
        extra_features=["vol_3d", "vol_10d", "vol_ratio"],
        epochs=1,
        batch_size=32,
        hidden_dim=16,
        emb_dim=4,
        num_layers=1,
        seed=42,
    )
    vf.fit(df)
    vf.save(save_dir=str(tmp_path), version="volnetx_eval_test", device="cpu")

    ckpt_summary, eval_df = evaluate_volnetx_ablation.evaluate_checkpoint(
        "volnetx_eval_test",
        df=df,
        eval_start=eval_start,
        checkpoints_dir=str(tmp_path),
        device="cpu",
    )
    pers = evaluate_volnetx_ablation.evaluate_persistence(
        df,
        eval_start=eval_start,
        window=10,
        tickers=set(eval_df["ticker"].unique()),
    )
    assert pers["model"] == "persistence"
    assert np.isfinite(pers["mean_rmse"])
    assert np.isfinite(pers["mean_qlike"])
    assert pers["per_horizon"]["1"]["dir_auc"] == pytest.approx(0.5)
    # Exact sample count parity across all three horizons
    for h in ("1", "5", "10"):
        assert pers["per_horizon"][h]["n"] == ckpt_summary["per_horizon"][h]["n"]

    # Audit dataset passes on clean synthetic panel
    df_raw = df[["date", "ticker", "return", "realized_vol", "realized_vol_log"]].copy()
    audit = build_volnetx_dataset.audit_dataset(df, df_raw, vol_window=15, n_spotcheck=2)
    assert audit["all_23_features_and_targets_finite"] is True

    plan_fast = benchmark_m5_mps.compute_budget_plan(
        n_train_s1=2_000_000, n_val_s1=280_000, batch_size=256, train_it_s=70.0, val_it_s=120.0
    )
    assert plan_fast["selected_tier"]["tier"] == 0
    assert plan_fast["fits_budget"]

    plan_mid = benchmark_m5_mps.compute_budget_plan(
        n_train_s1=2_000_000, n_val_s1=280_000, batch_size=256, train_it_s=30.0, val_it_s=60.0
    )
    assert plan_mid["selected_tier"]["tier"] in (1, 2)
    assert plan_mid["fits_budget"]


def test_residual_log_target_mode_and_qlike_loss_end_to_end(
    ohlcv_builder, tmp_path: Path
) -> None:
    """residual_log + qlike trains cleanly, persists target_mode, and reconstructs via anchor."""
    df = _make_23_feature_panel(ohlcv_builder, tickers=("AAPL", "MSFT"), periods=140)
    dates = sorted(df["date"].unique())
    val_start = pd.Timestamp(dates[70]).strftime("%Y-%m-%d")

    vf = VolSenseForecaster(
        method="volnetx",
        device="cpu",
        window=10,
        horizons=[1, 5, 10],
        val_start=val_start,
        embargo_days=5,
        extra_features=["vol_3d", "vol_10d", "vol_ratio"],
        target_mode="residual_log",
        loss_type="qlike",
        epochs=2,
        batch_size=32,
        hidden_dim=16,
        emb_dim=4,
        num_layers=1,
        seed=42,
    )
    vf.fit(df)
    vf.save(save_dir=str(tmp_path), version="volnetx_res_test", device="cpu")

    model, meta, scalers, t2i, features = load_model(
        "volnetx_res_test", checkpoints_dir=str(tmp_path), device="cpu", strict=True
    )
    assert meta["config"]["target_mode"] == "residual_log"
    assert meta["config"]["loss_type"] == "qlike"

    # Zero out model output -> residual_log prediction MUST equal exact persistence (rv_today)!
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
    pred_zero = predictor.predict_single(model, meta, df, "AAPL", scalers, t2i, features)
    rv_last = float(df[df["ticker"] == "AAPL"].sort_values("date")["realized_vol"].iloc[-1])
    for h in (1, 5, 10):
        assert pred_zero[f"pred_vol_{h}"] == pytest.approx(rv_last + 1e-6, rel=1e-5)

    # evaluate_checkpoint also reconstructs residual_log identically
    summary, _ = evaluate_volnetx_ablation.evaluate_checkpoint(
        "volnetx_res_test",
        df=df,
        eval_start=val_start,
        checkpoints_dir=str(tmp_path),
        device="cpu",
    )
    assert summary["nan_inf_count"] == 0
    assert np.isfinite(summary["mean_rmse"])
    assert np.isfinite(summary["mean_qlike"])
