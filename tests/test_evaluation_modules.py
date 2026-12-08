"""Comprehensive unit tests for volsense_core.evaluation.{metrics,evaluation,feature_selection}."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from volsense_core.evaluation.evaluation import ModelEvaluator
from volsense_core.evaluation.feature_selection import (
    compute_feature_correlations,
    compute_mutual_information,
    model_feature_importance,
    perform_recursive_feature_elimination,
    rank_features,
)
from volsense_core.evaluation.metrics import (
    acf_sum_k10,
    compute_horizon_metrics,
    direction_auc,
    log_bias,
    mae,
    mape,
    pearson_corr,
    qlike,
    r2_score,
    rmse,
)


# ------------------------------------------------------------------
# 1. metrics.py: Math, Volatility Metrics, and Edge-Case Guards
# ------------------------------------------------------------------
def test_qlike_math_and_asymmetry() -> None:
    """QLIKE is 0 on exact match, positive otherwise, and penalizes under-prediction more."""
    y_true = np.array([0.2, 0.3, 0.4, 0.5])
    assert qlike(y_true, y_true) == pytest.approx(0.0, abs=1e-12)

    # Closed-form check for ratio r = (0.4^2) / (0.2^2) = 4 -> 4 - ln(4) - 1
    expected_under = 4.0 - np.log(4.0) - 1.0
    assert qlike([0.4], [0.2]) == pytest.approx(expected_under, rel=1e-10)

    # Over-predicting by 2x (r = 0.25) is penalized less than under-predicting by 2x (r = 4)
    loss_under = qlike([0.4], [0.2])
    loss_over = qlike([0.4], [0.8])
    assert loss_under > loss_over > 0.0

    # Non-positive y_true and non-finite entries are masked out cleanly
    assert qlike([0.4, -0.1, np.nan, np.inf], [0.2, 0.2, 0.2, 0.2]) == pytest.approx(
        expected_under, rel=1e-10
    )
    assert np.isnan(qlike([0.0, -0.2], [0.2, 0.3]))

    # Finite y_pred <= 0 is NOT dropped (prevents selection bias); clamped to eps and penalized
    penalized = qlike([0.4, 0.4], [0.4, -0.5], eps=1e-6)
    assert np.isfinite(penalized) and penalized > 1e6

    # Invalid eps raises ValueError
    with pytest.raises(ValueError, match="eps"):
        qlike([0.4], [0.2], eps=0.0)
    with pytest.raises(ValueError, match="eps"):
        mape([0.4], [0.2], eps=-1e-6)


def test_log_bias_sign_and_masking() -> None:
    """log_bias is positive for over-prediction, negative for under-prediction, 0 on exact."""
    y = np.array([0.2, 0.4, 0.6])
    assert log_bias(y, y) == pytest.approx(0.0, abs=1e-12)
    assert log_bias(y, y * np.e) == pytest.approx(1.0, rel=1e-10)
    assert log_bias(y, y / np.e) == pytest.approx(-1.0, rel=1e-10)
    assert log_bias([0.2, np.nan, -1.0], [0.2 * np.e, 0.5, 0.5]) == pytest.approx(1.0, rel=1e-10)
    assert np.isnan(log_bias([np.nan], [0.2]))


def test_direction_auc_behavior_and_edge_cases() -> None:
    """direction_auc handles perfect, inverted, persistence (0.5), and single-class (NaN)."""
    base = np.array([0.2, 0.2, 0.2, 0.2])
    y_true = np.array([0.3, 0.1, 0.25, 0.15])  # up, down, up, down

    # Perfect directional ranking
    y_perfect_dir = np.array([0.28, 0.12, 0.22, 0.18])
    assert direction_auc(y_true, y_perfect_dir, base) == pytest.approx(1.0)

    # Inverted directional ranking
    y_inverted_dir = np.array([0.12, 0.28, 0.18, 0.22])
    assert direction_auc(y_true, y_inverted_dir, base) == pytest.approx(0.0)

    # Persistence baseline (y_pred == baseline -> constant 0 score -> AUC = 0.5)
    assert direction_auc(y_true, base, base) == pytest.approx(0.5)

    # Single-class ground truth (all up) -> NaN
    assert np.isnan(direction_auc([0.3, 0.4, 0.5], [0.25, 0.35, 0.45], [0.2, 0.2, 0.2]))

    # Shape mismatch raises ValueError
    with pytest.raises(ValueError, match="Shape mismatch"):
        direction_auc([0.2, 0.3], [0.2], [0.2, 0.3])


def test_finite_guards_constant_target_r2_and_mape_denominator() -> None:
    """NaN/Inf masking, constant-target R2=NaN, and symmetric MAPE denominator."""
    # Constant target R2 must return NaN (not ~-1e8)
    assert np.isnan(r2_score([0.2, 0.2, 0.2], [0.25, 0.25, 0.25]))
    assert np.isnan(r2_score([0.2, 0.2, 0.2], [0.2, 0.2, 0.2]))

    # NaN / Inf values are safely excluded before aggregation
    y_clean = np.array([0.2, 0.3, 0.4])
    p_clean = np.array([0.25, 0.28, 0.42])
    y_dirty = np.array([0.2, np.nan, 0.3, np.inf, 0.4])
    p_dirty = np.array([0.25, 0.1, 0.28, 0.5, 0.42])
    assert rmse(y_dirty, p_dirty) == pytest.approx(rmse(y_clean, p_clean))
    assert mae(y_dirty, p_dirty) == pytest.approx(mae(y_clean, p_clean))
    assert mape(y_dirty, p_dirty) == pytest.approx(mape(y_clean, p_clean))
    assert r2_score(y_dirty, p_dirty) == pytest.approx(r2_score(y_clean, p_clean))
    assert pearson_corr(y_dirty, p_dirty) == pytest.approx(pearson_corr(y_clean, p_clean))

    # Empty or all-NaN returns NaN without RuntimeWarning
    assert np.isnan(rmse([], []))
    assert np.isnan(mae([np.nan], [0.1]))
    assert np.isnan(mape([np.inf], [0.1]))
    assert np.isnan(pearson_corr([0.2, 0.2, 0.2], [0.1, 0.2, 0.3]))

    # MAPE handles y_true == -1e-8 without division by zero
    val = mape([-1e-8], [0.0], eps=1e-8)
    assert np.isfinite(val) and val == pytest.approx(100.0)

    # acf_sum_k10 filters NaN/Inf cleanly and rejects m < 1
    rng = np.random.default_rng(123)
    resid = rng.standard_normal(60)
    resid[5] = np.nan
    resid[10] = np.inf
    assert np.isfinite(acf_sum_k10(resid, m=10))
    with pytest.raises(ValueError, match="m must be >= 1"):
        acf_sum_k10(resid, m=0)


def test_compute_horizon_metrics_joint_mask_and_keys() -> None:
    """compute_horizon_metrics uses a joint finite+positive mask and returns canonical keys."""
    y_true = np.array([0.2, 0.3, 0.4, 0.5, np.nan, -0.1])
    y_pred = np.array([0.22, 0.28, 0.44, 0.48, 0.3, 0.2])
    rv_today = np.array([0.21, 0.31, 0.35, 0.52, 0.25, 0.15])

    res = compute_horizon_metrics(y_true, y_pred, rv_today)
    expected_keys = {
        "n",
        "rmse",
        "mae",
        "mape_pct",
        "r2",
        "corr",
        "qlike",
        "dir_auc",
        "log_bias",
    }
    assert set(res.keys()) == expected_keys
    assert res["n"] == 4
    assert res["rmse"] == pytest.approx(rmse(y_true[:4], y_pred[:4]))
    assert res["qlike"] == pytest.approx(qlike(y_true[:4], y_pred[:4]))
    assert res["log_bias"] == pytest.approx(log_bias(y_true[:4], y_pred[:4]))
    assert res["dir_auc"] == pytest.approx(direction_auc(y_true[:4], y_pred[:4], rv_today[:4]))

    # Without rv_today, dir_auc is NaN while all other metrics are computed
    res_no_base = compute_horizon_metrics(y_true[:4], y_pred[:4])
    assert res_no_base["n"] == 4
    assert np.isnan(res_no_base["dir_auc"])
    assert res_no_base["qlike"] == pytest.approx(res["qlike"])

    # Empty valid set returns n=0 and NaN metrics
    empty = compute_horizon_metrics([np.nan, -0.1], [0.2, 0.3])
    assert empty["n"] == 0
    assert np.isnan(empty["rmse"]) and np.isnan(empty["qlike"])

    # All-NaN rv_today must NOT drop valid (y_true, y_pred) pairs from core metrics
    res_nan_rv = compute_horizon_metrics(y_true[:4], y_pred[:4], [np.nan] * 4)
    assert res_nan_rv["n"] == 4
    assert res_nan_rv["rmse"] == pytest.approx(res["rmse"])
    assert np.isnan(res_nan_rv["dir_auc"])

    # Pandas nullable Float64 with pd.NA coerces cleanly to NaN without raising
    s_true = pd.Series([0.2, pd.NA, 0.4, 0.5], dtype="Float64")
    s_pred = pd.Series([0.22, 0.3, 0.44, 0.48], dtype="Float64")
    res_nullable = compute_horizon_metrics(s_true, s_pred)
    assert res_nullable["n"] == 3
    assert np.isfinite(res_nullable["rmse"]) and np.isfinite(res_nullable["qlike"])


# ------------------------------------------------------------------
# 2. evaluation.py: ModelEvaluator
# ------------------------------------------------------------------
def test_model_evaluator_chronological_sort_for_dw_and_acf() -> None:
    """DW and ACF_SumSq must be invariant to row shuffling in the input DataFrame."""
    rng = np.random.default_rng(42)
    n = 60
    dates = pd.bdate_range("2024-01-01", periods=n)
    # Build strongly autocorrelated residuals (AR(1) with phi=0.9)
    err = np.zeros(n)
    for i in range(1, n):
        err[i] = 0.9 * err[i - 1] + 0.01 * rng.standard_normal()
    realized = 0.25 + 0.03 * np.sin(np.linspace(0, 6, n))
    forecast = np.clip(realized + err, 0.05, None)

    ordered_df = pd.DataFrame(
        {
            "asof_date": dates,
            "date": dates + pd.Timedelta(days=1),
            "ticker": "AAPL",
            "horizon": 1,
            "realized_vol": realized,
            "forecast_vol": forecast,
            "model": "test",
        }
    )
    shuffled_df = ordered_df.sample(frac=1.0, random_state=7).reset_index(drop=True)

    m_ord = ModelEvaluator(ordered_df, "ord").compute_metrics()
    m_shuf = ModelEvaluator(shuffled_df, "shuf").compute_metrics()

    assert m_ord["DW"].iloc[0] == pytest.approx(m_shuf["DW"].iloc[0], rel=1e-12)
    assert m_ord["ACF_SumSq"].iloc[0] == pytest.approx(m_shuf["ACF_SumSq"].iloc[0], rel=1e-12)
    # Positive autocorrelation => DW well below 1.0
    assert m_ord["DW"].iloc[0] < 1.0

    # Duplicate DataFrame index labels (e.g. pd.concat of CV folds) must not explode rows
    dup_idx_df = shuffled_df.copy()
    dup_idx_df.index = pd.Index([i % 5 for i in range(len(dup_idx_df))])
    m_dup = ModelEvaluator(dup_idx_df, "dup").compute_metrics()
    assert m_dup["N"].iloc[0] == n
    assert m_dup["DW"].iloc[0] == pytest.approx(m_ord["DW"].iloc[0], rel=1e-12)
    assert m_dup["ACF_SumSq"].iloc[0] == pytest.approx(m_ord["ACF_SumSq"].iloc[0], rel=1e-12)


def test_model_evaluator_empty_regime_and_nan_rv_today() -> None:
    """Empty regime_summary preserves schema columns; all-NaN rv_today keeps pooled metrics."""
    df = pd.DataFrame(
        {
            "asof_date": pd.bdate_range("2024-01-01", periods=6),
            "date": pd.bdate_range("2024-01-02", periods=6),
            "ticker": ["AAPL"] * 6,
            "horizon": [1] * 6,
            "rv_today": [np.nan] * 6,
            "realized_vol": [0.20, 0.22, 0.25, 0.23, 0.26, 0.24],
            "forecast_vol": [0.21, 0.21, 0.24, 0.24, 0.25, 0.25],
            "model": ["test"] * 6,
        }
    )
    ev = ModelEvaluator(df, "test")
    summary = ev.summarize()
    assert summary["N"].iloc[0] == 6
    assert np.isfinite(summary["RMSE"].iloc[0])
    assert np.isnan(summary["DirAUC"].iloc[0])

    # <10 rows in month -> empty regime_df must still expose canonical columns
    regime_df = ev.regime_summary(show=False)
    assert regime_df.empty
    assert {"horizon", "period", "N", "R2", "Corr", "RMSE", "QLIKE", "LogBias"}.issubset(
        regime_df.columns
    )


def test_model_evaluator_pooled_vs_ticker_mean_summary() -> None:
    """summarize() exposes pooled primary metrics alongside unweighted TickerMean_* diagnostics."""
    df = pd.DataFrame(
        {
            "asof_date": pd.bdate_range("2024-01-01", periods=10),
            "date": pd.bdate_range("2024-01-02", periods=10),
            "ticker": ["LOW_VOL"] * 5 + ["HIGH_VOL"] * 5,
            "horizon": [1] * 10,
            "rv_today": [0.10, 0.11, 0.12, 0.11, 0.12, 0.52, 0.58, 0.56, 0.65, 0.64],
            "realized_vol": [0.10, 0.12, 0.11, 0.13, 0.12, 0.50, 0.60, 0.55, 0.70, 0.65],
            "forecast_vol": [0.11, 0.11, 0.12, 0.12, 0.13, 0.45, 0.55, 0.60, 0.62, 0.70],
            "model": ["test"] * 10,
        }
    )
    ev = ModelEvaluator(df, "test")
    ev.compute_metrics()
    summary = ev.summarize()

    expected_pooled = compute_horizon_metrics(
        df["realized_vol"], df["forecast_vol"], df["rv_today"]
    )
    assert summary["RMSE"].iloc[0] == pytest.approx(expected_pooled["rmse"])
    assert summary["QLIKE"].iloc[0] == pytest.approx(expected_pooled["qlike"])
    assert summary["LogBias"].iloc[0] == pytest.approx(expected_pooled["log_bias"])
    assert summary["DirAUC"].iloc[0] == pytest.approx(expected_pooled["dir_auc"])

    # By Jensen's inequality, TickerMean_RMSE < pooled RMSE for heterogeneous error scales
    assert summary["TickerMean_RMSE"].iloc[0] < summary["RMSE"].iloc[0]


def test_evaluation_modules_do_not_eagerly_import_matplotlib_or_seaborn() -> None:
    """Importing metrics, evaluation, and feature_selection stays headless without plotting libs."""
    code = (
        "import sys; "
        "import volsense_core.evaluation.metrics; "
        "import volsense_core.evaluation.evaluation; "
        "import volsense_core.evaluation.feature_selection; "
        "assert 'matplotlib' not in sys.modules, 'matplotlib was eagerly imported'; "
        "assert 'seaborn' not in sys.modules, 'seaborn was eagerly imported'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


# ------------------------------------------------------------------
# 3. feature_selection.py: Target Leakage & Schema Guards
# ------------------------------------------------------------------
def test_feature_selection_blocks_target_leakage_and_handles_non_numeric_and_nans() -> None:
    """realized_vol is excluded when target_col='realized_vol_log', and strings/NaNs don't crash."""
    rng = np.random.default_rng(99)
    n = 60
    rv = np.linspace(0.15, 0.45, n) + rng.normal(0.0, 0.01, n)
    rv = np.clip(rv, 0.05, None)
    df = pd.DataFrame(
        {
            "date": pd.bdate_range("2024-01-01", periods=n),
            "ticker": ["AAPL"] * n,
            "ticker_type": ["equity"] * n,  # non-numeric column that previously crashed
            "realized_vol": rv,
            "realized_vol_log": np.log(rv),
            "vol_3d": rv * 0.9 + rng.normal(0.0, 0.02, n),
            "vol_10d": rv * 0.8 + rng.normal(0.0, 0.03, n),
            "vol_10d_dup": rv * 0.8 + rng.normal(0.0, 1e-4, n),  # highly collinear with vol_10d
            "noise_feat": rng.normal(0.0, 1.0, n),
        }
    )
    # Inject NaN and Inf rows that previously crashed sklearn selectors
    df.loc[3, "vol_3d"] = np.nan
    df.loc[7, "vol_10d"] = np.inf
    df.loc[11, "realized_vol_log"] = np.nan

    selected, corr_mat, dropped = compute_feature_correlations(
        df, target_col="realized_vol_log", threshold=0.95
    )
    assert "realized_vol" not in selected
    assert "realized_vol" not in corr_mat.columns
    assert "ticker_type" not in selected
    assert "ticker_type" not in corr_mat.columns

    mi = compute_mutual_information(df, target_col="realized_vol_log")
    assert "realized_vol" not in mi.index
    assert "ticker_type" not in mi.index

    rfe = perform_recursive_feature_elimination(df, target_col="realized_vol_log", top_n=2)
    assert len(rfe) == 2
    assert "realized_vol" not in rfe

    rf = model_feature_importance(df, target_col="realized_vol_log", top_n=2)
    assert len(rf) == 2
    assert "realized_vol" not in rf.index

    # Full pipeline also works without 'date'/'ticker' columns present
    ranked = rank_features(
        df.drop(columns=["date", "ticker"]),
        target_col="realized_vol_log",
        corr_thresh=0.95,
        top_n=2,
    )
    assert "realized_vol" not in ranked["mutual_info"].index
    assert "realized_vol" not in ranked["recursive_elimination"]
    assert "realized_vol" not in ranked["model_importance"].index

    # Reverse direction: target_col='realized_vol' must exclude 'realized_vol_log'
    sel_rev, _, _ = compute_feature_correlations(df, target_col="realized_vol")
    assert "realized_vol_log" not in sel_rev

    # RFE must be scale-invariant: scaling the strongest signal by 1e6 still selects it
    scale_df = pd.DataFrame(
        {
            "realized_vol_log": np.log(rv),
            "huge_signal": (np.log(rv) + rng.normal(0.0, 0.005, n)) * 1e6,
            "small_noise_a": rng.normal(0.0, 1e-3, n),
            "small_noise_b": rng.normal(0.0, 1e-3, n),
        }
    )
    top_rfe = perform_recursive_feature_elimination(
        scale_df, target_col="realized_vol_log", top_n=1
    )
    assert top_rfe == ["huge_signal"]
