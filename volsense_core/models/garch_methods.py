"""ARCH/GARCH/EGARCH/GJR econometric volatility forecasters."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd
from arch import arch_model

ArrayLike = np.ndarray | pd.Series | Iterable[float]


# ============================================================
# Configuration
# ============================================================
@dataclass
class GARCHConfig:
    """Configuration for ARCH-family forecasters."""

    model: str = "garch"
    p: int = 1
    q: int = 1
    o: int = 0
    dist: str = "normal"
    mean: str = "Zero"
    scale: float = 100.0
    annualize: bool = True
    fit_kwargs: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        self.model = str(self.model).lower()
        if self.model not in {"garch", "egarch", "gjr"}:
            raise ValueError("model must be one of {'garch','egarch','gjr'}")
        if self.fit_kwargs is None:
            self.fit_kwargs = {"disp": "off", "update_freq": 0}


# ============================================================
# Forecaster
# ============================================================
class ARCHForecaster:
    """Thin wrapper around ``arch.arch_model`` supporting GARCH, EGARCH, and GJR."""

    def __init__(self, config: GARCHConfig | None = None, **kwargs: Any) -> None:
        self.cfg = config or GARCHConfig(**kwargs)
        self._fitted_ret_scaled: np.ndarray | None = None
        self._result = None

    def _to_series(self, x: ArrayLike) -> tuple[np.ndarray, pd.Index | None]:
        """Convert input returns to a clean float ndarray and optional Series index."""
        if isinstance(x, pd.Series):
            clean = x.dropna()
            return clean.astype(float).to_numpy(), clean.index
        arr = np.asarray(list(x), dtype=float)
        arr = arr[~np.isnan(arr)]
        return arr, None

    def _build_model(self, y_scaled: np.ndarray):
        """Construct the underlying ``arch`` model specification."""
        if self.cfg.model == "egarch":
            vol = "EGARCH"
            p, q, o = self.cfg.p, self.cfg.q, 0
        elif self.cfg.model == "gjr":
            vol = "GARCH"
            p, q, o = self.cfg.p, self.cfg.q, max(1, self.cfg.o or 1)
        else:
            vol = "GARCH"
            p, q, o = self.cfg.p, self.cfg.q, 0

        return arch_model(
            y_scaled, vol=vol, p=p, o=o, q=q, dist=self.cfg.dist, mean=self.cfg.mean
        )

    def _postprocess_sigma(self, sigma: np.ndarray) -> np.ndarray:
        """Undo scaling and optionally annualize sigma."""
        sigma = sigma / self.cfg.scale
        if self.cfg.annualize:
            sigma = sigma * np.sqrt(252.0)
        return sigma

    def fit(self, returns: ArrayLike) -> ARCHForecaster:
        """Fit the selected ARCH-family model to a return series."""
        y, _ = self._to_series(returns)
        y_scaled = y * self.cfg.scale
        self._fitted_ret_scaled = y_scaled

        model = self._build_model(y_scaled)
        self._result = model.fit(**(self.cfg.fit_kwargs or {}))
        return self

    @property
    def result(self):
        """Access the underlying ARCHModelResult after :meth:`fit`."""
        if self._result is None:
            raise RuntimeError("Model not fitted yet. Call .fit() first.")
        return self._result

    def predict(self, horizon: int | list[int] = 1) -> np.ndarray:
        """Generate multi-horizon volatility forecasts."""
        res = self.result
        horizons = horizon if isinstance(horizon, (list, tuple)) else [horizon]
        forecasts: list[float] = []

        for h in horizons:
            if self.cfg.model == "egarch" and h > 1:
                f = res.forecast(
                    horizon=h, method="simulation", reindex=False, simulations=500
                )
            else:
                f = res.forecast(horizon=h, reindex=False)

            try:
                sigma = np.sqrt(np.asarray(f.variance.iloc[-1].to_numpy(), dtype=float))
                sigma = self._postprocess_sigma(sigma)
                forecasts.append(float(sigma[-1]))
            except Exception as exc:
                print(f"⚠️ GARCH forecast failed for horizon={h}: {exc}")
                forecasts.append(np.nan)

        arr = np.array(forecasts, dtype=float)
        self._last_forecast_ = arr
        return arr

    def rolling_forecast(
        self,
        returns: ArrayLike,
        start: int | None = None,
        min_obs: int | None = None,
        refit_every: int = 1,
    ) -> pd.Series | np.ndarray:
        """Produce rolling one-step-ahead forecasts using an expanding window."""
        y, idx = self._to_series(returns)
        n = len(y)
        if n < 50:
            raise ValueError("Not enough observations for rolling forecast (need ~50+).")

        warm = max(self.cfg.p + self.cfg.q + max(0, self.cfg.o), 30)
        if min_obs is not None:
            warm = max(warm, int(min_obs))
        if start is not None:
            warm = max(warm, int(start))

        sigmas = np.full(n, np.nan, dtype=float)
        last_res = None

        i = warm
        while i < n:
            if (i == warm) or ((i - warm) % refit_every == 0) or (last_res is None):
                m = self._build_model(y[:i] * self.cfg.scale)
                last_res = m.fit(**(self.cfg.fit_kwargs or {}))

            f = last_res.forecast(horizon=1, reindex=False)
            sigmas[i] = np.sqrt(float(f.variance.iloc[-1, 0]))
            i += 1

        sigmas = self._postprocess_sigma(sigmas)
        if idx is not None:
            return pd.Series(sigmas, index=idx, name="sigma_forecast")
        return sigmas

    def get_config(self) -> dict[str, Any]:
        """Get a dictionary copy of the current configuration."""
        return asdict(self.cfg)


# ============================================================
# Convenience top-level helpers
# ============================================================
def fit_arch(
    returns: ArrayLike,
    model_type: str = "garch",
    dist: str = "normal",
    p: int = 1,
    q: int = 1,
    o: int = 0,
    mean: str = "Zero",
    scale: float = 100.0,
    annualize: bool = True,
    **fit_kwargs: Any,
):
    """Quick-fit a GARCH/EGARCH/GJR model and return the fitted result."""
    cfg = GARCHConfig(
        model=model_type,
        p=p,
        q=q,
        o=o,
        dist=dist,
        mean=mean,
        scale=scale,
        annualize=annualize,
        fit_kwargs=fit_kwargs or {"disp": "off", "update_freq": 0},
    )
    return ARCHForecaster(cfg).fit(returns).result


def forecast_arch(
    fitted_model, horizon: int = 1, scale: float = 100.0, annualize: bool = True
) -> np.ndarray:
    """Generate volatility forecasts from a fitted ARCHModelResult."""
    f = fitted_model.forecast(horizon=horizon, reindex=False)
    sigma = np.sqrt(np.asarray(f.variance.iloc[-1].to_numpy(), dtype=float)) / scale
    if annualize:
        sigma = sigma * np.sqrt(252.0)
    return sigma


def standardize_outputs(
    dates,
    tickers,
    forecast_vols,
    realized_vols=None,
    model_name: str = "UnknownModel",
    horizons: list[int] | None = None,
) -> pd.DataFrame:
    """Standardize model outputs for evaluation/backtesting."""
    dates_arr = np.asarray(dates)
    tickers_arr = np.asarray(tickers)
    forecast_arr = np.atleast_2d(forecast_vols)
    n, h = forecast_arr.shape
    realized_arr = (
        np.full_like(forecast_arr, np.nan)
        if realized_vols is None
        else np.atleast_2d(realized_vols)
    )

    horizon_list = list(range(1, h + 1)) if horizons is None else horizons

    records = []
    for i in range(n):
        for j, horizon in enumerate(horizon_list):
            records.append(
                {
                    "date": pd.to_datetime(dates_arr[i]),
                    "ticker": tickers_arr[i],
                    "horizon": horizon,
                    "forecast_vol": forecast_arr[i, j],
                    "realized_vol": realized_arr[i, j],
                    "model": model_name,
                }
            )
    return pd.DataFrame.from_records(records)
