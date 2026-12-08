"""Single-ticker and batched volatility inference helpers for pretrained VolSense models."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

logger = logging.getLogger(__name__)


def _get_feature_list(
    meta: dict[str, Any], user_feats: list[str] | None = None
) -> list[str]:
    """Determine the ordered feature list expected by the model."""
    if user_feats:
        return list(user_feats)
    if meta.get("features"):
        return list(meta["features"])
    if meta.get("extra_features"):
        return ["return", *meta["extra_features"]]
    return ["return"]


def _get_model_device(model: Any) -> torch.device:
    """Inspect the compute device of ``model`` parameters, defaulting to CPU."""
    if hasattr(model, "parameters"):
        try:
            first_param = next(model.parameters())
            return first_param.device
        except StopIteration:
            pass
    return torch.device("cpu")


def _scale_features(
    df_t: pd.DataFrame,
    feats: list[str],
    ticker: str,
    scalers: dict[str, Any] | None,
) -> pd.DataFrame:
    """Apply per-ticker feature scaling with finite sanitization and logged fallback."""
    df_scaled = df_t.copy()
    clean_block = (
        df_scaled[feats].astype(float).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    )
    df_scaled[feats] = clean_block

    if scalers is None:
        return df_scaled

    sc = scalers.get(ticker)
    if sc is None:
        means = clean_block.mean()
        stds = clean_block.std().fillna(0.0)
        df_scaled[feats] = (clean_block - means) / (stds + 1e-8)
        return df_scaled

    try:
        df_scaled[feats] = sc.transform(clean_block)
    except Exception as exc:
        logger.warning(
            "Scaler transform failed for %s (%s); falling back to window z-score normalization.",
            ticker,
            exc,
        )
        means = clean_block.mean()
        stds = clean_block.std().fillna(0.0)
        df_scaled[feats] = (clean_block - means) / (stds + 1e-8)
    return df_scaled


def _forward(model: Any, x: torch.Tensor, tid_tensor: torch.Tensor | None) -> np.ndarray:
    """Execute a no-grad forward pass on ``model``, supporting ``(tid, X)`` and ``(X)``."""
    if hasattr(model, "eval"):
        model.eval()
    with torch.no_grad():
        if tid_tensor is not None:
            try:
                out = model(tid_tensor, x)
                return out.detach().cpu().numpy().reshape(-1)
            except TypeError:
                pass
            try:
                out = model(x, tid_tensor)
                return out.detach().cpu().numpy().reshape(-1)
            except TypeError:
                pass
        try:
            out = model(x)
            return out.detach().cpu().numpy().reshape(-1)
        except TypeError:
            pass
        out = model(None, x)
        return out.detach().cpu().numpy().reshape(-1)


def predict_single(
    model: Any,
    meta: dict[str, Any],
    df: pd.DataFrame,
    ticker: str,
    scalers: dict[str, Any] | None = None,
    ticker_to_id: dict[str, int] | None = None,
    features: list[str] | None = None,
) -> dict[str, Any]:
    """Predict multi-horizon volatility for a single ticker without mutating caller ``df``."""
    feats = _get_feature_list(meta, features)
    window = int(meta.get("window", meta.get("lookback", 30)))

    # Validate ticker membership & scaler presence before slicing/scaling
    if ticker_to_id is not None and len(ticker_to_id) > 0:
        if ticker not in ticker_to_id:
            raise KeyError(f"{ticker}: unknown ticker (not present in model ticker_to_id)")
        if scalers is not None and len(scalers) > 0 and ticker not in scalers:
            raise KeyError(f"{ticker}: missing per-ticker scaler in checkpoint")
        tid_val = ticker_to_id[ticker]
    else:
        tid_val = 0

    # Slice and copy the ticker's rows first so caller df is never mutated
    df_t = df.loc[df["ticker"] == ticker].copy()
    if "date" in df_t.columns:
        df_t = df_t.sort_values("date").drop_duplicates(subset=["date"], keep="last")

    if len(df_t) < window:
        raise ValueError(f"{ticker}: insufficient data ({len(df_t)} rows, need {window})")

    anchor_rv: float | None = None
    if "realized_vol" in df_t.columns:
        raw_anchor = df_t["realized_vol"].iloc[-1]
        if not pd.isna(raw_anchor):
            anchor_rv = float(raw_anchor)

    missing = [f for f in feats if f not in df_t.columns]
    if missing:
        logger.warning("%s: missing features %s, filling with 0.0.", ticker, missing)
        for col in missing:
            df_t[col] = 0.0

    df_t = _scale_features(df_t, feats, ticker, scalers)
    x_arr = np.nan_to_num(
        df_t.iloc[-window:][feats].to_numpy(dtype=np.float32, copy=True),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )

    model_device = _get_model_device(model)
    x_tensor = torch.from_numpy(x_arr).unsqueeze(0).to(model_device)
    tid_tensor = torch.tensor([tid_val], dtype=torch.long, device=model_device)

    yhat = _forward(model, x_tensor, tid_tensor)

    # De-standardize target if the model trained on standardized targets (e.g. BaseLSTM)
    cfg_meta = meta.get("config") or {}
    y_mean = cfg_meta.get("y_mean")
    y_std = cfg_meta.get("y_std")
    if y_mean is not None and y_std is not None:
        yhat = yhat * float(y_std) + float(y_mean)

    # Determine whether model predictions are in log-volatility space
    tc_from_config = cfg_meta.get("target_col")
    tc_fallback = meta.get("target_col")
    target_col_name = str(tc_from_config or tc_fallback or "").lower()

    looks_like_log = (
        "_log" in target_col_name
        or target_col_name.endswith("log")
        or "vol_log" in target_col_name
    )
    if not looks_like_log and not target_col_name:
        arch_name = str(meta.get("arch", "")).lower()
        if "globalvolforecaster" in arch_name or "volnetx" in arch_name:
            looks_like_log = True

    # Reconstruct log-volatility level for residual_log models (y_hat = log(rv_t) + delta_hat)
    if str(cfg_meta.get("target_mode", "level")).strip().lower() == "residual_log":
        if anchor_rv is None or not np.isfinite(anchor_rv):
            raise ValueError(f"{ticker}: non-finite realized_vol anchor for residual_log model")
        yhat = yhat + float(np.log(max(anchor_rv, 0.0) + 1e-6))

    if looks_like_log:
        yhat = np.exp(yhat)

    horizons = meta.get("horizons", [1])
    if isinstance(horizons, int):
        horizons = [horizons]
    preds = {
        f"pred_vol_{h}": float(yhat[i]) if i < len(yhat) else np.nan
        for i, h in enumerate(horizons)
    }

    return {"ticker": ticker, **preds}


def predict_batch(
    model: Any,
    meta: dict[str, Any],
    df: pd.DataFrame,
    tickers: list[str],
    scalers: dict[str, Any] | None = None,
    ticker_to_id: dict[str, int] | None = None,
    features: list[str] | None = None,
    *,
    show_progress: bool = False,
) -> pd.DataFrame:
    """Run predictions for a list of tickers and return a tidy DataFrame."""
    rows: list[dict[str, Any]] = []
    failed_tickers: list[str] = []
    unknown_tickers: list[str] = []

    iterator = tqdm(tickers, desc="Forecasting", disable=not show_progress)
    for ticker in iterator:
        try:
            rows.append(
                predict_single(model, meta, df, ticker, scalers, ticker_to_id, features)
            )
        except KeyError as exc:
            unknown_tickers.append(ticker)
            logger.warning("%s: %s", ticker, exc.args[0] if exc.args else exc)
        except ValueError as exc:
            if "insufficient data" in str(exc):
                failed_tickers.append(ticker)
            logger.warning("%s: %s", ticker, exc)
        except Exception as exc:
            logger.warning("%s: prediction failed (%s)", ticker, exc)

    if unknown_tickers:
        preview = ", ".join(unknown_tickers[:10])
        suffix = "..." if len(unknown_tickers) > 10 else ""
        logger.warning(
            "%d unknown/unmapped ticker(s) skipped (not in model universe): %s%s",
            len(unknown_tickers),
            preview,
            suffix,
        )

    if failed_tickers:
        preview = ", ".join(failed_tickers[:10])
        suffix = "..." if len(failed_tickers) > 10 else ""
        logger.warning(
            "%d ticker(s) skipped due to insufficient data: %s%s",
            len(failed_tickers),
            preview,
            suffix,
        )

    return pd.DataFrame(rows)


def attach_realized(df_preds: pd.DataFrame, df_recent: pd.DataFrame) -> pd.DataFrame:
    """Attach the latest realized volatility per ticker and compute 1-day vol diff."""
    if df_preds is None or not isinstance(df_preds, pd.DataFrame) or df_preds.empty:
        return pd.DataFrame()
    if "realized_vol" not in df_recent.columns:
        return df_preds.copy()

    last = (
        df_recent.sort_values("date")
        .groupby("ticker")["realized_vol"]
        .last()
        .rename("realized_vol")
        .reset_index()
    )

    out = df_preds.merge(last, on="ticker", how="left")

    if "pred_vol_1" in out.columns:
        out["vol_diff"] = out["pred_vol_1"] - out["realized_vol"]
        out["vol_direction"] = np.sign(out["vol_diff"])

    base_cols = ["ticker", "realized_vol"]
    pred_cols = [c for c in out.columns if c.startswith("pred_vol_")]
    extra_cols = [c for c in ["vol_diff", "vol_direction"] if c in out.columns]
    other_cols = [
        c for c in out.columns if c not in set(base_cols + pred_cols + extra_cols)
    ]
    return out[base_cols + pred_cols + extra_cols + other_cols]
