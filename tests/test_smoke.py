"""Milestone 1 smoke tests: imports, packaging metadata, CLI help, fixtures, and metrics."""

from __future__ import annotations

import importlib
import importlib.metadata
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from packaging.requirements import Requirement

from volsense_core.evaluation.metrics import (
    acf_sum_k10,
    evaluate_forecast,
    evaluate_forecasts,
    mae,
    mape,
    r2_score,
    rmse,
)

CORE_MODULES = [
    "volsense_core",
    "volsense_core.cli.train_model",
    "volsense_core.data",
    "volsense_core.data.data_utils",
    "volsense_core.data.feature_engineering",
    "volsense_core.data.fetch",
    "volsense_core.data.universe",
    "volsense_core.evaluation.evaluation",
    "volsense_core.evaluation.feature_selection",
    "volsense_core.evaluation.metrics",
    "volsense_core.forecaster_core",
    "volsense_core.models",
    "volsense_core.models.garch_methods",
    "volsense_core.models.global_vol_forecaster",
    "volsense_core.models.layers",
    "volsense_core.models.lstm_forecaster",
    "volsense_core.models.volnetx",
    "volsense_core.utils.checkpoint_utils",
    "volsense_core.utils.device",
    "volsense_core.utils.scalers",
]

# NOTE: volsense_inference.dashboard executes Streamlit UI at import time
# and is intentionally excluded until Milestone 5 wraps it in main().
INFERENCE_MODULES = [
    "volsense_inference",
    "volsense_inference.analytics",
    "volsense_inference.cli.forecast",
    "volsense_inference.forecast_engine",
    "volsense_inference.model_loader",
    "volsense_inference.persistence",
    "volsense_inference.predictor",
    "volsense_inference.schemas",
    "volsense_inference.sector_mapping",
    "volsense_inference.service",
    "volsense_inference.signal_engine",
]


@pytest.mark.parametrize("module_name", CORE_MODULES + INFERENCE_MODULES)
def test_package_modules_importable(module_name: str) -> None:
    """All core and non-UI inference modules import cleanly offline."""
    mod = importlib.import_module(module_name)
    assert mod is not None


def test_packaging_metadata_and_dependencies() -> None:
    """Installed distribution includes pyarrow and drops unused vision/audio deps."""
    parsed = [Requirement(r) for r in (importlib.metadata.requires("volsense") or [])]
    core_names = {
        req.name.lower()
        for req in parsed
        if req.marker is None or "extra" not in str(req.marker)
    }

    assert "pyarrow" in core_names
    assert "torchvision" not in core_names
    assert "torchaudio" not in core_names
    assert importlib.import_module("pyarrow") is not None


def test_console_script_entry_points() -> None:
    """Console scripts point to valid existing CLI modules."""
    eps = {ep.name: ep.value for ep in importlib.metadata.entry_points(group="console_scripts")}
    assert eps["volsense-train"] == "volsense_core.cli.train_model:main"
    assert eps["volsense-forecast"] == "volsense_inference.cli.forecast:main"


@pytest.mark.parametrize(
    ("script_name", "expected_flag"),
    [
        ("volsense-train", "--method"),
        ("volsense-forecast", "--tickers"),
    ],
)
def test_cli_help_exits_zero(script_name: str, expected_flag: str) -> None:
    """Installed CLI entrypoints respond to --help with exit code 0."""
    script_path = shutil.which(script_name, path=str(Path(sys.executable).parent))
    assert script_path is not None, f"Expected console script {script_name!r} in venv bin dir"

    result = subprocess.run(
        [script_path, "--help"],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert expected_flag in result.stdout


def test_offline_guards_isolate_cache_and_block_network(tmp_path: Path) -> None:
    """Autouse guards redirect module cache paths to tmp_path and block live network calls."""
    import requests
    import yfinance as yf

    from volsense_core.data import data_utils, fetch
    from volsense_inference import persistence

    assert fetch._get_daily_cache_dir() == tmp_path / "cache"
    assert data_utils.get_cache_dir() == tmp_path / "cache"
    assert persistence.get_cache_dir() == tmp_path / "cache"

    with pytest.raises(RuntimeError, match="Network calls are disabled"):
        yf.download("AAPL")
    with pytest.raises(RuntimeError, match="Network calls are disabled"):
        requests.get("https://example.com", timeout=1)


def test_synthetic_fixtures_schema_and_determinism(
    synthetic_ohlcv_dict: dict[str, pd.DataFrame],
    synthetic_ohlcv_df: pd.DataFrame,
    synthetic_returns_df: pd.DataFrame,
    synthetic_macro_df: pd.DataFrame,
    ohlcv_builder,
    macro_builder,
) -> None:
    """Offline synthetic OHLCV and macro fixtures are deterministic and well-formed."""
    expected_tickers = ("AAPL", "MSFT", "NVDA")
    expected_macro_cols = (
        "macro_Oil",
        "macro_BTC",
        "macro_VIX",
        "macro_Rates",
        "macro_Curve",
        "macro_CreditSpread",
        "macro_USD",
    )
    assert tuple(synthetic_ohlcv_dict.keys()) == expected_tickers

    expected_ohlcv_cols = {"date", "open", "high", "low", "close", "adj_close", "volume"}
    for ticker, df_t in synthetic_ohlcv_dict.items():
        assert set(df_t.columns) == expected_ohlcv_cols
        assert len(df_t) == 120
        assert (df_t["high"] >= df_t[["open", "close"]].max(axis=1)).all(), ticker
        assert (df_t["low"] <= df_t[["open", "close"]].min(axis=1)).all(), ticker
        assert (df_t["volume"] > 0).all(), ticker
        assert df_t["date"].dt.tz is None

    # Verify per-ticker series are distinct.
    assert not np.allclose(
        synthetic_ohlcv_dict["AAPL"]["close"].to_numpy(),
        synthetic_ohlcv_dict["MSFT"]["close"].to_numpy(),
    )

    assert len(synthetic_ohlcv_df) == 120 * len(expected_tickers)
    assert len(synthetic_returns_df) == (120 - 15) * len(expected_tickers)
    assert {"date", "ticker", "close", "return", "realized_vol", "realized_vol_log"}.issubset(
        synthetic_returns_df.columns
    )
    expected_sorted = synthetic_returns_df.sort_values(["ticker", "date"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(synthetic_returns_df, expected_sorted)
    assert (synthetic_returns_df["realized_vol"] > 0).all()
    assert np.isfinite(synthetic_returns_df["realized_vol_log"]).all()

    assert tuple(synthetic_macro_df.columns) == expected_macro_cols
    assert isinstance(synthetic_macro_df.index, pd.DatetimeIndex)
    assert synthetic_macro_df.index.tz is None
    assert np.isfinite(synthetic_macro_df.to_numpy()).all()

    # Determinism check across repeated calls with identical seed.
    dict_a = ohlcv_builder(seed=99)
    dict_b = ohlcv_builder(seed=99)
    for ticker in expected_tickers:
        pd.testing.assert_frame_equal(dict_a[ticker], dict_b[ticker])
    pd.testing.assert_frame_equal(
        macro_builder(seed=99),
        macro_builder(seed=99),
    )


def test_point_error_metrics_known_values() -> None:
    """RMSE, MAE, MAPE, and R2 match closed-form expectations."""
    y_true = np.array([0.20, 0.25, 0.30, 0.35])
    y_perfect = y_true.copy()

    assert rmse(y_true, y_perfect) == pytest.approx(0.0)
    assert mae(y_true, y_perfect) == pytest.approx(0.0)
    assert mape(y_true, y_perfect) == pytest.approx(0.0)
    assert r2_score(y_true, y_perfect) == pytest.approx(1.0)

    # Constant +0.05 error: RMSE == MAE == 0.05
    y_shifted = y_true + 0.05
    assert rmse(y_true, y_shifted) == pytest.approx(0.05)
    assert mae(y_true, y_shifted) == pytest.approx(0.05)

    # Mixed errors [0, 3, 4]: RMSE = sqrt((0 + 9 + 16) / 3), MAE = 7 / 3
    assert rmse([1.0, 2.0, 3.0], [1.0, 5.0, -1.0]) == pytest.approx(np.sqrt(25.0 / 3.0))
    assert mae([1.0, 2.0, 3.0], [1.0, 5.0, -1.0]) == pytest.approx(7.0 / 3.0)

    # Known MAPE: 10% error on [1.0, 2.0]
    assert mape([1.0, 2.0], [1.1, 1.8]) == pytest.approx(10.0, rel=1e-5)

    # Mean baseline gives R2 == 0; worse-than-mean gives R2 < 0
    mean_pred = np.full_like(y_true, y_true.mean())
    assert r2_score(y_true, mean_pred) == pytest.approx(0.0, abs=1e-6)
    assert r2_score(y_true, y_true[::-1]) < 0.0


def test_acf_sum_k10_behavior(rng: np.random.Generator) -> None:
    """acf_sum_k10 handles short/constant series and separates white noise from AR(1)."""
    assert np.isnan(acf_sum_k10(np.arange(10, dtype=float), m=10))
    assert np.isnan(acf_sum_k10(np.ones(50, dtype=float), m=10))

    white_noise = rng.standard_normal(400)
    ar1 = np.empty(400, dtype=float)
    ar1[0] = 0.0
    for i in range(1, len(ar1)):
        ar1[i] = 0.9 * ar1[i - 1] + white_noise[i]

    wn_score = acf_sum_k10(white_noise, m=10)
    ar_score = acf_sum_k10(ar1, m=10)
    assert np.isfinite(wn_score) and wn_score >= 0.0
    assert np.isfinite(ar_score) and ar_score > wn_score * 5.0


def test_evaluate_forecasts_and_legacy_wrapper(synthetic_forecast_df: pd.DataFrame) -> None:
    """evaluate_forecasts and evaluate_forecast return consistent metric dicts."""
    metrics = evaluate_forecasts(synthetic_forecast_df)
    assert set(metrics.keys()) == {"RMSE", "MAE", "MAPE", "R2"}
    assert metrics["RMSE"] == pytest.approx(
        rmse(synthetic_forecast_df["realized_vol"], synthetic_forecast_df["forecast_vol"])
    )
    assert metrics["MAE"] == pytest.approx(
        mae(synthetic_forecast_df["realized_vol"], synthetic_forecast_df["forecast_vol"])
    )
    assert metrics["MAPE"] == pytest.approx(
        mape(synthetic_forecast_df["realized_vol"], synthetic_forecast_df["forecast_vol"])
    )
    assert metrics["R2"] == pytest.approx(
        r2_score(synthetic_forecast_df["realized_vol"], synthetic_forecast_df["forecast_vol"])
    )
    assert metrics["R2"] > 0.5

    legacy = evaluate_forecast(
        synthetic_forecast_df["realized_vol"].to_numpy(),
        synthetic_forecast_df["forecast_vol"].to_numpy(),
    )
    for key, value in metrics.items():
        assert legacy[key] == pytest.approx(value)


def test_evaluate_forecasts_validation_errors() -> None:
    """evaluate_forecasts rejects non-DataFrame inputs and missing required columns."""
    with pytest.raises(TypeError, match="DataFrame"):
        evaluate_forecasts([0.1, 0.2])

    with pytest.raises(ValueError, match="realized_vol"):
        evaluate_forecasts(pd.DataFrame({"realized_vol": [0.2, 0.3]}))

    with pytest.raises(ValueError, match="realized_vol"):
        evaluate_forecasts(pd.DataFrame({"forecast_vol": [0.2, 0.3]}))
