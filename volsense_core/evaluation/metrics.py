"""Forecast evaluation metrics and rolling ARCH/GARCH forecasting utilities."""

from __future__ import annotations

import inspect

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

    returns_arr = np.asarray(returns, dtype=float)
    n = len(returns_arr)
    if horizon >= n:
        return np.array([], dtype=float)

    is_factory = callable(model)
    accepts_last_obs = False
    if not is_factory:
        fit_params = inspect.signature(model.fit).parameters
        accepts_last_obs = "last_obs" in fit_params
        if accepts_last_obs and hasattr(model, "y"):
            model_y = np.asarray(model.y, dtype=float)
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
# Universal Evaluation Metrics
# =====================================================
def rmse(y_true, y_pred) -> float:
    """Root Mean Squared Error between true and predicted values."""
    y_true_arr, y_pred_arr = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean((y_true_arr - y_pred_arr) ** 2)))


def mae(y_true, y_pred) -> float:
    """Mean Absolute Error between true and predicted values."""
    y_true_arr, y_pred_arr = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    return float(np.mean(np.abs(y_true_arr - y_pred_arr)))


def mape(y_true, y_pred) -> float:
    """Mean Absolute Percentage Error between true and predicted values (in percent)."""
    y_true_arr, y_pred_arr = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    return float(np.mean(np.abs((y_true_arr - y_pred_arr) / (y_true_arr + 1e-8))) * 100.0)


def r2_score(y_true, y_pred) -> float:
    """Coefficient of determination R²."""
    y_true_arr, y_pred_arr = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    ss_res = np.sum((y_true_arr - y_pred_arr) ** 2)
    ss_tot = np.sum((y_true_arr - np.mean(y_true_arr)) ** 2)
    return float(1.0 - ss_res / (ss_tot + 1e-8))


def acf_sum_k10(resid, m: int = 10) -> float:
    """Sum of squared autocorrelations from lags ``1..m``."""
    resid_arr = np.asarray(resid, dtype=float)
    if len(resid_arr) < m + 2 or np.std(resid_arr) < 1e-8:
        return float("nan")
    vals = acf(resid_arr, nlags=m, fft=True)[1:]
    return float(np.sum(vals**2))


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
