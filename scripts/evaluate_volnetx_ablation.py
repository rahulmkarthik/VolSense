#!/usr/bin/env python3
"""Phase 3 & Phase 5 evaluation harness for VolNetX ablations, shipped models, and persistence."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from volsense_core.data.universe import get_sector_map
from volsense_core.forecaster_core import _build_sliding_windows
from volsense_inference.model_loader import load_model

logger = logging.getLogger(__name__)


def compute_horizon_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    rv_today: np.ndarray,
) -> dict[str, float]:
    """Compute realized-vol scale RMSE, MAE, MAPE, R2, Corr, QLIKE, Dir-AUC, and log-bias."""
    eps = 1e-6
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    rt = np.asarray(rv_today, dtype=np.float64)

    mask = np.isfinite(yt) & np.isfinite(yp) & np.isfinite(rt) & (yt > 0) & (yp > 0)
    yt, yp, rt = yt[mask], yp[mask], rt[mask]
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

    err = yp - yt
    rmse = float(np.sqrt(np.mean(err**2)))
    mae = float(np.mean(np.abs(err)))
    mape = float(np.mean(np.abs(err) / np.maximum(yt, eps)) * 100.0)
    ss_res = float(np.sum(err**2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")
    corr = float(np.corrcoef(yt, yp)[0, 1]) if len(yt) > 1 and np.std(yp) > 0 else float("nan")

    ratio = (np.maximum(yt, eps) ** 2) / (np.maximum(yp, eps) ** 2)
    qlike = float(np.mean(ratio - np.log(ratio) - 1.0))

    log_bias = float(np.mean(np.log(np.maximum(yp, eps)) - np.log(np.maximum(yt, eps))))

    dir_true = (yt > rt).astype(int)
    dir_score = yp - rt
    if len(np.unique(dir_true)) == 2 and np.std(dir_score) > 0:
        dir_auc = float(roc_auc_score(dir_true, dir_score))
    else:
        dir_auc = 0.5

    return {
        "n": int(len(yt)),
        "rmse": rmse,
        "mae": mae,
        "mape_pct": mape,
        "r2": r2,
        "corr": corr,
        "qlike": qlike,
        "dir_auc": dir_auc,
        "log_bias": log_bias,
    }


def evaluate_persistence(
    df: pd.DataFrame,
    eval_start: str,
    eval_end: str | None = None,
    horizons: tuple[int, ...] = (1, 5, 10),
    window: int = 65,
    tickers: set[str] | None = None,
) -> dict[str, Any]:
    """Evaluate naive persistence baseline (rv_hat_{t+h} = rv_t) on the exact same
    joint-horizon window slice as ``evaluate_checkpoint()``."""
    work = df[["ticker", "date", "realized_vol"]].copy()
    work["date"] = pd.to_datetime(work["date"])
    if tickers is not None:
        work = work[work["ticker"].isin(tickers)]
    work = work.sort_values(["ticker", "date"]).reset_index(drop=True)

    start_ts = pd.to_datetime(eval_start)
    end_ts = pd.to_datetime(eval_end) if eval_end else None
    max_h = max(horizons)

    yt_by_h: dict[int, list[np.ndarray]] = {h: [] for h in horizons}
    rt_by_h: dict[int, list[np.ndarray]] = {h: [] for h in horizons}

    for _, grp in work.groupby("ticker", sort=True):
        grp = grp.reset_index(drop=True)
        if len(grp) < window + max_h:
            continue
        dates_arr = grp["date"].to_numpy()
        rv_arr = grp["realized_vol"].to_numpy(dtype=np.float64)
        asof_idx = np.arange(window - 1, len(grp) - max_h, dtype=np.int64)
        if len(asof_idx) == 0:
            continue

        target_dates = np.stack([dates_arr[asof_idx + h] for h in horizons], axis=1)
        in_slice = np.all(target_dates >= np.datetime64(start_ts), axis=1)
        if end_ts is not None:
            in_slice &= np.all(target_dates < np.datetime64(end_ts), axis=1)
        if not np.any(in_slice):
            continue

        sel = asof_idx[in_slice]
        rv_today = rv_arr[sel]
        for h in horizons:
            yt_by_h[h].append(rv_arr[sel + h])
            rt_by_h[h].append(rv_today)

    per_h: dict[int, dict[str, float]] = {}
    for h in horizons:
        yt = np.concatenate(yt_by_h[h]) if yt_by_h[h] else np.empty(0, dtype=np.float64)
        rt = np.concatenate(rt_by_h[h]) if rt_by_h[h] else np.empty(0, dtype=np.float64)
        per_h[h] = compute_horizon_metrics(yt, rt, rt)

    return {
        "model": "persistence",
        "mean_rmse": float(np.mean([per_h[h]["rmse"] for h in horizons])),
        "mean_qlike": float(np.mean([per_h[h]["qlike"] for h in horizons])),
        "mean_log_bias": float(np.mean([per_h[h]["log_bias"] for h in horizons])),
        "per_horizon": {str(h): per_h[h] for h in horizons},
        "nan_inf_count": 0,
        "max_abs_zscore": 0.0,
    }


def _ensure_compat_features(
    df: pd.DataFrame, features: list[str], model_version: str
) -> pd.DataFrame:
    """Derive legacy features (e.g. v507's ewma_vol_10d, market_stress_1d_lag) on the fly."""
    missing = [f for f in features if f not in df.columns]
    if not missing:
        return df

    work = df.copy()
    if "ewma_vol_10d" in missing and "realized_vol" in work.columns:
        work["ewma_vol_10d"] = work.groupby("ticker", sort=False)["realized_vol"].transform(
            lambda s: s.ewm(span=10, adjust=False).mean()
        )
        missing.remove("ewma_vol_10d")
    if "market_stress_1d_lag" in missing and "market_stress" in work.columns:
        work["market_stress_1d_lag"] = (
            work.groupby("ticker", sort=False)["market_stress"].shift(1).fillna(0.0)
        )
        missing.remove("market_stress_1d_lag")

    if missing:
        logger.warning(
            "Model %s requested missing feature(s) %s; zero-filling for evaluation.",
            model_version,
            missing,
        )
        for col in missing:
            work[col] = 0.0
    return work


def evaluate_checkpoint(
    model_version: str,
    df: pd.DataFrame,
    eval_start: str,
    eval_end: str | None = None,
    checkpoints_dir: str | None = None,
    device: str = "cpu",
    batch_size: int = 512,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Evaluate a saved checkpoint on ``eval_start <= target_date < eval_end``."""
    model, meta, scalers, ticker_to_id, features = load_model(
        model_version=model_version,
        checkpoints_dir=checkpoints_dir,
        device=device,
    )
    model.eval()
    window = int(meta.get("window") or getattr(model, "window", 65))
    raw_horizons = meta.get("horizons", [1, 5, 10])
    horizons = [raw_horizons] if isinstance(raw_horizons, int) else [int(h) for h in raw_horizons]
    max_h = max(horizons)

    cfg_meta = meta.get("config") or {}
    tc = str(cfg_meta.get("target_col") or meta.get("target_col") or "").lower()
    is_log = "_log" in tc or tc.endswith("log") or not tc
    target_mode = str(cfg_meta.get("target_mode", "level")).strip().lower()

    start_ts = pd.to_datetime(eval_start)
    end_ts = pd.to_datetime(eval_end) if eval_end else None

    work = df.sort_values(["ticker", "date"]).reset_index(drop=True)
    work["date"] = pd.to_datetime(work["date"])
    work = _ensure_compat_features(work, features, model_version)

    all_records: list[pd.DataFrame] = []
    max_abs_z = 0.0
    nan_inf_count = 0

    for ticker, grp in work.groupby("ticker", sort=True):
        if ticker_to_id and ticker not in ticker_to_id:
            continue
        if scalers is not None and ticker not in scalers:
            continue

        grp = grp.reset_index(drop=True)
        if len(grp) < window + max_h:
            continue

        feat_block = (
            grp[features].astype(float).replace([np.inf, -np.inf], np.nan).fillna(0.0)
        )
        if scalers is not None:
            feat_scaled = np.asarray(scalers[ticker].transform(feat_block), dtype=np.float32)
        else:
            feat_scaled = feat_block.to_numpy(dtype=np.float32)

        windows, asof_idx = _build_sliding_windows(feat_scaled, window)
        if len(windows) == 0:
            continue

        dates_arr = grp["date"].to_numpy()
        rv_arr = grp["realized_vol"].to_numpy(dtype=np.float64)

        # Keep windows where all horizon targets fall inside [eval_start, eval_end)
        valid_end_limit = len(grp) - max_h
        keep_mask = asof_idx < valid_end_limit
        asof_idx = asof_idx[keep_mask]
        windows = windows[keep_mask]
        if len(windows) == 0:
            continue

        target_dates = np.stack([dates_arr[asof_idx + h] for h in horizons], axis=1)
        in_slice = np.all(target_dates >= np.datetime64(start_ts), axis=1)
        if end_ts is not None:
            in_slice &= np.all(target_dates < np.datetime64(end_ts), axis=1)

        if not np.any(in_slice):
            continue

        windows = windows[in_slice]
        asof_idx = asof_idx[in_slice]
        # Measure max |z-score| strictly on evaluated serve-time windows
        max_abs_z = max(max_abs_z, float(np.nanmax(np.abs(windows))))
        tid = ticker_to_id[ticker] if ticker_to_id else 0

        preds_chunks: list[np.ndarray] = []
        with torch.no_grad():
            for i in range(0, len(windows), batch_size):
                xb = torch.from_numpy(windows[i : i + batch_size]).to(device)
                tb = torch.full((len(xb),), tid, dtype=torch.long, device=device)
                out = model(tb, xb).detach().cpu().numpy()
                if out.ndim == 1:
                    out = out[:, None]
                preds_chunks.append(out)

        preds_raw = np.vstack(preds_chunks)
        rv_today = rv_arr[asof_idx]
        if target_mode == "residual_log":
            preds_raw = preds_raw + np.log(np.maximum(rv_today, 0.0) + 1e-6)[:, None]
        preds_rv = np.exp(preds_raw) if is_log else preds_raw
        nan_inf_count += int(np.sum(~np.isfinite(preds_rv)))

        for h_i, h in enumerate(horizons):
            all_records.append(
                pd.DataFrame(
                    {
                        "ticker": ticker,
                        "asof_date": dates_arr[asof_idx],
                        "target_date": dates_arr[asof_idx + h],
                        "horizon": h,
                        "rv_today": rv_today,
                        "y_true": rv_arr[asof_idx + h],
                        "y_pred": preds_rv[:, h_i],
                    }
                )
            )

    if not all_records:
        raise RuntimeError(
            f"No evaluation records generated for {model_version} in [{eval_start}, {eval_end})."
        )

    eval_df = pd.concat(all_records, ignore_index=True)
    sector_map = get_sector_map("v507")
    eval_df["sector"] = eval_df["ticker"].map(sector_map).fillna("Unknown")

    per_h: dict[int, dict[str, float]] = {}
    for h in horizons:
        sub = eval_df[eval_df["horizon"] == h]
        per_h[h] = compute_horizon_metrics(
            sub["y_true"].to_numpy(), sub["y_pred"].to_numpy(), sub["rv_today"].to_numpy()
        )

    sector_rmse: dict[str, float] = {}
    for sec, sgrp in eval_df.groupby("sector"):
        h_rmses = []
        for h in horizons:
            sh = sgrp[sgrp["horizon"] == h]
            if not sh.empty:
                m = compute_horizon_metrics(
                    sh["y_true"].to_numpy(), sh["y_pred"].to_numpy(), sh["rv_today"].to_numpy()
                )
                h_rmses.append(m["rmse"])
        if h_rmses:
            sector_rmse[str(sec)] = float(np.mean(h_rmses))

    summary = {
        "model": model_version,
        "n_tickers_evaluated": int(eval_df["ticker"].nunique()),
        "mean_rmse": float(np.mean([per_h[h]["rmse"] for h in horizons])),
        "mean_qlike": float(np.mean([per_h[h]["qlike"] for h in horizons])),
        "mean_log_bias": float(np.mean([per_h[h]["log_bias"] for h in horizons])),
        "nan_inf_count": nan_inf_count,
        "max_abs_zscore": round(max_abs_z, 3),
        "per_horizon": {str(h): per_h[h] for h in horizons},
        "sector_mean_rmse": sector_rmse,
    }
    return summary, eval_df


def format_markdown_table(
    results: list[dict[str, Any]],
    horizons: tuple[int, ...] = (1, 5, 10),
) -> str:
    """Format evaluation summaries as a readable Markdown table."""
    lines = [
        "| Model | Mean RMSE | Mean QLIKE | 1d RMSE | 5d RMSE | 10d RMSE | "
        "1d R² | 5d R² | 10d R² | Log Bias | NaN/Inf | Max |z| |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | "
        ":---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in results:
        ph = r["per_horizon"]
        h1, h5, h10 = ph.get("1", {}), ph.get("5", {}), ph.get("10", {})
        lines.append(
            f"| `{r['model']}` | {r['mean_rmse']:.4f} | {r['mean_qlike']:.4f} | "
            f"{h1.get('rmse', float('nan')):.4f} | {h5.get('rmse', float('nan')):.4f} | "
            f"{h10.get('rmse', float('nan')):.4f} | "
            f"{h1.get('r2', float('nan')):.4f} | {h5.get('r2', float('nan')):.4f} | "
            f"{h10.get('r2', float('nan')):.4f} | "
            f"{r.get('mean_log_bias', 0.0):+.4f} | {r.get('nan_inf_count', 0)} | "
            f"{r.get('max_abs_zscore', 0.0):.1f} |"
        )
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate VolNetX checkpoints and baselines.")
    parser.add_argument("--data", type=str, required=True)
    parser.add_argument(
        "--models", nargs="+", required=True, help="Checkpoint stems in --checkpoints_dir"
    )
    parser.add_argument("--checkpoints_dir", type=str, default="models")
    parser.add_argument("--eval_start", type=str, default="2025-11-01")
    parser.add_argument("--eval_end", type=str, default=None)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--output", type=str, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    df = pd.read_parquet(args.data)

    results: list[dict[str, Any]] = []
    model_results: list[dict[str, Any]] = []
    evaluated_ticker_sets: list[set[str]] = []

    for mv in args.models:
        print(f"🔎 Evaluating {mv} on [{args.eval_start}, {args.eval_end or 'latest'})...")
        summary, eval_df = evaluate_checkpoint(
            model_version=mv,
            df=df,
            eval_start=args.eval_start,
            eval_end=args.eval_end,
            checkpoints_dir=args.checkpoints_dir,
            device=args.device,
        )
        model_results.append(summary)
        evaluated_ticker_sets.append(set(eval_df["ticker"].unique().tolist()))

    # Evaluate persistence on the exact same ticker set as the first/primary evaluated model
    pers_tickers = evaluated_ticker_sets[0] if evaluated_ticker_sets else None
    pers = evaluate_persistence(
        df,
        eval_start=args.eval_start,
        eval_end=args.eval_end,
        window=65,
        tickers=pers_tickers,
    )
    results.append(pers)
    results.extend(model_results)

    table = format_markdown_table(results)
    print("\n" + table + "\n")

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"💾 Saved evaluation report to {out_path}")


if __name__ == "__main__":
    main()
