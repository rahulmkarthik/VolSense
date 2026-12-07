"""Forecast evaluation metrics and rolling ARCH/GARCH forecasting utilities."""

from __future__ import annotations

import inspect
from typing import Any

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import acf


# =====================================================
# Low-Level GARCH Rolling Forecast Utility
# =====================================================
def rolling_garch_forecast(model, returns, horizon: int = 1) -> np.ndarray:
    """Generate rolling 1-step-ahead volatility forecasts using an expanding window.

    At each step ``i`` from ``horizon`` to ``len(returns) - 1``, fits strictly on
    ``returns[:i]`` (never peeking past index ``i - 1``) and forecasts 1-step-ahead
    conditional volatility for index ``i``.

    :param model: Either an unfitted ``arch`` model constructed on ``returns`` (whose
        ``.fit()`` accepts ``first_obs``/``last_obs``) or a callable factory
        ``model(window_returns) -> fittable_model``.
    :param returns: 1D array-like of returns used to roll the forecast.
    :param horizon: Starting window size (minimum observations before first forecast).
    :raises ValueError: If ``horizon < 1`` or ``model.y`` does not match ``returns``.
    :return: Array of 1-step-ahead conditional volatilities aligned to ``returns[horizon:]``.
    """
    if horizon < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")

    returns_arr = _to_float64_array(returns)
    n = len(returns_arr)
    if horizon >= n:
        return np.array([], dtype=float)

    is_factory = callable(model)
    accepts_last_obs = False
    if not is_factory:
        fit_params = inspect.signature(model.fit).parameters
        accepts_last_obs = "last_obs" in fit_params
        if accepts_last_obs and hasattr(model, "y"):
            model_y = _to_float64_array(model.y)
            if len(model_y) != n or not np.allclose(model_y, returns_arr, equal_nan=True):
                raise ValueError(
                    "Provided arch model's bound series does not match 'returns'. "
                    "Construct arch_model(returns, ...) on the same series or pass a factory."
                )

    forecasts: list[float] = []
    for i in range(horizon, n):
        window_data = returns[:i]
        if is_factory:
            res = model(window_data).fit(disp="off")
        elif accepts_last_obs:
            # Strictly restrict estimation window to returns[:i] (0 .. i-1)
            res = model.fit(first_obs=0, last_obs=i, disp="off")
        else:
            res = model.fit(window_data)

        fcast = res.forecast(horizon=1, reindex=False)
        vol = float(np.sqrt(fcast.variance.iloc[-1, 0]))
        forecasts.append(vol)
    return np.array(forecasts, dtype=float)


# =====================================================
# Internal Finite-Safe Sanitization Helpers
# =====================================================
def _validate_eps(eps: float) -> float:
    eps_f = float(eps)
    if not np.isfinite(eps_f) or eps_f <= 0.0:
        raise ValueError(f"eps must be finite and > 0, got {eps!r}")
    return eps_f


def _to_float64_array(values) -> np.ndarray:
    """Convert array-like (including pandas nullable Float64/PyArrow objects) to float64 ndarray."""
    if isinstance(values, (pd.Series, pd.DataFrame, pd.Index, pd.api.extensions.ExtensionArray)):
        return values.to_numpy(dtype=np.float64, na_value=np.nan)
    return np.asarray(values, dtype=np.float64)


def _clean_pair(
    y_true,
    y_pred,
    *,
    require_positive_true: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Coerce paired arrays to 1D float64 and drop non-finite (and optionally y_true <= 0) rows.

    Note: ``y_pred`` is NOT filtered for ``<= 0`` so invalid non-positive forecasts are
    retained and penalized via ``eps`` clamping in QLIKE/LogBias rather than silently
    cherry-picked out of evaluation.
    """
    yt = _to_float64_array(y_true)
    yp = _to_float64_array(y_pred)
    if yt.shape != yp.shape:
        raise ValueError(
            f"Shape mismatch: y_true has shape {yt.shape}, y_pred has shape {yp.shape}."
        )
    yt = yt.ravel()
    yp = yp.ravel()
    mask = np.isfinite(yt) & np.isfinite(yp)
    if require_positive_true:
        mask &= yt > 0.0
    return yt[mask], yp[mask]


# =====================================================
# Universal & Volatility-Domain Evaluation Metrics
# =====================================================
def rmse(y_true, y_pred) -> float:
    """Root Mean Squared Error between finite true and predicted values."""
    yt, yp = _clean_pair(y_true, y_pred)
    if len(yt) == 0:
        return float("nan")
    return float(np.sqrt(np.mean((yp - yt) ** 2)))


def mae(y_true, y_pred) -> float:
    """Mean Absolute Error between finite true and predicted values."""
    yt, yp = _clean_pair(y_true, y_pred)
    if len(yt) == 0:
        return float("nan")
    return float(np.mean(np.abs(yp - yt)))


def mape(y_true, y_pred, eps: float = 1e-8) -> float:
    """Mean Absolute Percentage Error between finite true and predicted values (in percent)."""
    eps = _validate_eps(eps)
    yt, yp = _clean_pair(y_true, y_pred)
    if len(yt) == 0:
        return float("nan")
    denom = np.maximum(np.abs(yt), eps)
    return float(np.mean(np.abs(yp - yt) / denom) * 100.0)


def r2_score(y_true, y_pred) -> float:
    """Coefficient of determination R² (returns ``NaN`` on empty or constant targets)."""
    yt, yp = _clean_pair(y_true, y_pred)
    if len(yt) < 2 or bool(np.all(yt == yt[0])):
        return float("nan")
    ss_res = float(np.sum((yt - yp) ** 2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    if ss_tot <= 0.0:
        return float("nan")
    return float(1.0 - ss_res / ss_tot)


def pearson_corr(y_true, y_pred) -> float:
    """Finite-safe Pearson correlation (returns ``NaN`` on constant or <2-element series)."""
    yt, yp = _clean_pair(y_true, y_pred)
    if (
        len(yt) < 2
        or bool(np.all(yt == yt[0]))
        or bool(np.all(yp == yp[0]))
        or float(np.std(yt)) == 0.0
        or float(np.std(yp)) == 0.0
    ):
        return float("nan")
    return float(np.corrcoef(yt, yp)[0, 1])


def qlike(y_true, y_pred, eps: float = 1e-6) -> float:
    """Normalized Quasi-Likelihood (Patton 2011) volatility loss.

    Computes ``mean(r - log(r) - 1)`` where ``r = max(y_true, eps)^2 / max(y_pred, eps)^2``
    over finite pairs with ``y_true > 0``. Finite ``y_pred <= 0`` values are clamped to
    ``eps`` (penalizing invalid forecasts rather than dropping them).
    """
    eps = _validate_eps(eps)
    yt, yp = _clean_pair(y_true, y_pred, require_positive_true=True)
    if len(yt) == 0:
        return float("nan")
    yt_c = np.maximum(yt, eps)
    yp_c = np.maximum(yp, eps)
    ratio = (yt_c / yp_c) ** 2
    log_ratio = 2.0 * (np.log(yt_c) - np.log(yp_c))
    return float(np.mean(ratio - log_ratio - 1.0))


def log_bias(y_true, y_pred, eps: float = 1e-6) -> float:
    """Mean log volatility error ``mean(log(max(y_pred, eps)) - log(max(y_true, eps)))``.

    Positive values indicate systematic over-prediction; negative values indicate
    systematic under-prediction. Finite ``y_pred <= 0`` values are clamped to ``eps``.
    """
    eps = _validate_eps(eps)
    yt, yp = _clean_pair(y_true, y_pred, require_positive_true=True)
    if len(yt) == 0:
        return float("nan")
    return float(np.mean(np.log(np.maximum(yp, eps)) - np.log(np.maximum(yt, eps))))


def direction_auc(y_true, y_pred, baseline) -> float:
    """ROC-AUC for predicting volatility direction relative to ``baseline`` (e.g. ``rv_today``).

    Returns ``NaN`` if fewer than two ground-truth classes exist after finite filtering,
    and ``0.5`` if two classes exist but ``y_pred - baseline`` is constant (e.g. persistence).
    """
    yt = _to_float64_array(y_true)
    yp = _to_float64_array(y_pred)
    base = _to_float64_array(baseline)
    if not (yt.shape == yp.shape == base.shape):
        raise ValueError(
            f"Shape mismatch: y_true={yt.shape}, y_pred={yp.shape}, baseline={base.shape}."
        )
    yt, yp, base = yt.ravel(), yp.ravel(), base.ravel()
    mask = np.isfinite(yt) & np.isfinite(yp) & np.isfinite(base)
    yt, yp, base = yt[mask], yp[mask], base[mask]
    if len(yt) == 0:
        return float("nan")

    dir_true = (yt > base).astype(int)
    if len(np.unique(dir_true)) < 2:
        return float("nan")

    dir_score = yp - base
    if bool(np.all(dir_score == dir_score[0])) or float(np.std(dir_score)) == 0.0:
        return 0.5

    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(dir_true, dir_score))


def acf_sum_k10(resid, m: int = 10) -> float:
    """Sum of squared autocorrelations from lags ``1..m`` over finite residuals."""
    if m < 1:
        raise ValueError(f"m must be >= 1, got {m}")
    resid_arr = _to_float64_array(resid).ravel()
    resid_arr = resid_arr[np.isfinite(resid_arr)]
    if len(resid_arr) < m + 2 or float(np.std(resid_arr)) < 1e-8:
        return float("nan")
    vals = acf(resid_arr, nlags=m, fft=True)[1:]
    return float(np.sum(vals**2))


# =====================================================
# Canonical Pooled Horizon Metric Suite
# =====================================================
def compute_horizon_metrics(
    y_true,
    y_pred,
    rv_today=None,
    *,
    eps: float = 1e-6,
) -> dict[str, Any]:
    """Compute canonical realized-vol scale pooled metrics for a forecast horizon.

    Filters to finite ``(y_true, y_pred)`` pairs with strictly positive ground truth
    ``y_true > 0``. Finite ``y_pred <= 0`` values are retained and clamped to ``eps``
    inside ``qlike`` and ``log_bias`` to avoid selection bias. ``rv_today`` NaNs only
    affect ``dir_auc`` and never drop valid forecast/realized pairs from core metrics.
    """
    eps = _validate_eps(eps)
    yt = _to_float64_array(y_true)
    yp = _to_float64_array(y_pred)
    if yt.shape != yp.shape:
        raise ValueError(
            f"Shape mismatch: y_true has shape {yt.shape}, y_pred has shape {yp.shape}."
        )
    orig_shape = yt.shape
    yt = yt.ravel()
    yp = yp.ravel()

    rt: np.ndarray | None = None
    if rv_today is not None:
        rt_raw = _to_float64_array(rv_today)
        if rt_raw.shape != orig_shape:
            raise ValueError(
                f"Shape mismatch: rv_today has shape {rt_raw.shape}, expected {orig_shape}."
            )
        rt = rt_raw.ravel()

    mask = np.isfinite(yt) & np.isfinite(yp) & (yt > 0.0)
    yt = yt[mask]
    yp = yp[mask]
    if rt is not None:
        rt = rt[mask]

    if len(yt) == 0:
        return {
            "n": 0,
            "rmse": float("nan"),
            "mae": float("nan"),
            "mape_pct": float("nan"),
            "r2": float("nan"),
            "corr": float("nan"),
            "qlike": float("nan"),
            "dir_auc": float("nan"),
            "log_bias": float("nan"),
        }

    return {
        "n": int(len(yt)),
        "rmse": rmse(yt, yp),
        "mae": mae(yt, yp),
        "mape_pct": mape(yt, yp, eps=eps),
        "r2": r2_score(yt, yp),
        "corr": pearson_corr(yt, yp),
        "qlike": qlike(yt, yp, eps=eps),
        "dir_auc": direction_auc(yt, yp, rt) if rt is not None else float("nan"),
        "log_bias": log_bias(yt, yp, eps=eps),
    }


# =====================================================
# Unified Forecast Evaluation Interface
# =====================================================
def evaluate_forecasts(df: pd.DataFrame) -> dict[str, float]:
    """Compute core evaluation metrics (RMSE, MAE, MAPE, R2) for volatility forecasts."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame.")
    if not all(c in df.columns for c in ["realized_vol", "forecast_vol"]):
        raise ValueError(
            "DataFrame must contain 'realized_vol' and 'forecast_vol' columns."
        )

    return {
        "RMSE": rmse(df["realized_vol"], df["forecast_vol"]),
        "MAE": mae(df["realized_vol"], df["forecast_vol"]),
        "MAPE": mape(df["realized_vol"], df["forecast_vol"]),
        "R2": r2_score(df["realized_vol"], df["forecast_vol"]),
    }


def evaluate_forecast(y_true, y_pred) -> dict[str, float]:
    """Legacy wrapper around :func:`evaluate_forecasts` for array inputs."""
    df = pd.DataFrame({"realized_vol": y_true, "forecast_vol": y_pred})
    return evaluate_forecasts(df)
