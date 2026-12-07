#!/usr/bin/env python3
"""Phase 1: Leak-free VolNetX v2 dataset builder and pre-training integrity auditor."""

from __future__ import annotations

import argparse
import json
import os
import resource
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from volsense_core.data.feature_engineering import (
    VOLNETX_22_EXTRA_FEATURES,
    VOLNETX_23_FEATURES,
    build_features,
)
from volsense_core.data.fetch import build_dataset
from volsense_core.models.volnetx import VolNetXConfig, _assign_volnetx_splits

NON_EQUITY_SPOTCHECK = ("SPY", "QQQ", "TLT", "GLD", "SLV", "USO", "DBC", "BTC-USD")
PER_TICKER_AUDIT_FEATURES = (
    "vol_10d",
    "vol_20d",
    "vol_60d",
    "vol_3d",
    "vol_vol",
    "vol_ratio",
    "vol_chg",
    "abs_return",
    "rsi_14",
    "return_sharpe_20d",
    "skew_5d",
    "skew_scaled_return",
)


def get_peak_rss_mb() -> float:
    """Return process peak RSS in MiB (macOS ru_maxrss is bytes; Linux is KiB)."""
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return float(rss) / (1024.0 * 1024.0)
    return float(rss) / 1024.0


def verify_git_ignored(path: str | Path) -> bool:
    """Return True if ``git check-ignore`` confirms ``path`` is ignored."""
    proc = subprocess.run(
        ["git", "check-ignore", "-q", str(path)],
        check=False,
        capture_output=True,
        text=True,
    )
    return proc.returncode == 0


def load_candidate_universe(meta_path: str | Path) -> list[str]:
    """Load sorted candidate tickers from shipped ``models/volnetx.meta.json``."""
    meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))
    t2i = meta.get("ticker_to_id") or {}
    if not t2i:
        raise ValueError(f"No ticker_to_id found in {meta_path}")
    return sorted(t2i.keys())


def fetch_universe_in_batches(
    tickers: list[str],
    start: str,
    end: str | None,
    vol_window: int = 15,
    batch_size: int = 50,
    max_retries: int = 3,
) -> tuple[pd.DataFrame, list[str]]:
    """Fetch OHLCV and compute 15-day realized_vol strictly via ``fetch.build_dataset``."""
    frames: list[pd.DataFrame] = []
    fetched_tickers: set[str] = set()

    for i in range(0, len(tickers), batch_size):
        batch = tickers[i : i + batch_size]
        batch_num = i // batch_size + 1
        total_batches = (len(tickers) + batch_size - 1) // batch_size
        print(f"📦 Fetching batch {batch_num}/{total_batches} ({len(batch)} tickers)...")

        batch_df: pd.DataFrame | None = None
        for attempt in range(1, max_retries + 1):
            try:
                batch_df = build_dataset(
                    tickers=batch,
                    start=start,
                    end=end,
                    window=vol_window,
                    cache_dir=None,
                    show_progress=False,
                    keep_price=False,
                )
                break
            except Exception as exc:
                wait_s = 2.0**attempt
                print(
                    f"   ⚠️ Batch {batch_num} attempt {attempt}/{max_retries} failed ({exc}); "
                    f"retrying in {wait_s:.0f}s..."
                )
                time.sleep(wait_s)

        if batch_df is not None and not batch_df.empty:
            frames.append(batch_df)
            fetched_tickers.update(batch_df["ticker"].astype(str).unique().tolist())

    failed = sorted(set(tickers) - fetched_tickers)
    if not frames:
        raise RuntimeError("Failed to fetch any OHLCV data for the candidate universe.")

    combined = (
        pd.concat(frames, ignore_index=True)
        .sort_values(["ticker", "date"])
        .drop_duplicates(subset=["ticker", "date"], keep="last")
        .reset_index(drop=True)
    )
    return combined, failed


def audit_dataset(
    df_feat: pd.DataFrame,
    df_raw: pd.DataFrame,
    vol_window: int = 15,
    n_spotcheck: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    """Run all automated pre-training integrity assertions on the built feature dataset."""
    audit: dict[str, Any] = {}

    # 1. Exact 23 feature columns + target columns present & finite
    required_cols = [*VOLNETX_23_FEATURES, "realized_vol", "realized_vol_log"]
    missing_cols = [c for c in required_cols if c not in df_feat.columns]
    if missing_cols:
        raise AssertionError(f"Missing required columns: {missing_cols}")

    nonfinite_counts: dict[str, int] = {}
    for col in required_cols:
        vals = df_feat[col].to_numpy(dtype=np.float64, copy=False)
        n_bad = int(np.sum(~np.isfinite(vals)))
        if n_bad > 0:
            nonfinite_counts[col] = n_bad
    if nonfinite_counts:
        raise AssertionError(f"Non-finite values detected in dataset: {nonfinite_counts}")
    audit["all_23_features_and_targets_finite"] = True

    # 2. 15-day realized_vol parity check vs raw build_dataset(window=15)
    tickers = sorted(df_feat["ticker"].astype(str).unique().tolist())
    rng = np.random.default_rng(seed)
    sample_tickers = (
        sorted(rng.choice(tickers, size=min(n_spotcheck, len(tickers)), replace=False).tolist())
        if tickers
        else []
    )
    max_rv_diff = 0.0
    for tkr in sample_tickers:
        sub_feat = (
            df_feat[df_feat["ticker"] == tkr]
            .sort_values("date")[["date", "realized_vol"]]
            .reset_index(drop=True)
        )
        sub_raw = (
            df_raw[df_raw["ticker"] == tkr]
            .sort_values("date")[["date", "realized_vol"]]
            .reset_index(drop=True)
        )
        if len(sub_feat) != len(sub_raw):
            raise AssertionError(f"Row count mismatch for {tkr}: {len(sub_feat)} vs {len(sub_raw)}")
        diff = float(
            np.max(
                np.abs(
                    sub_feat["realized_vol"].to_numpy(dtype=np.float64)
                    - sub_raw["realized_vol"].to_numpy(dtype=np.float64)
                )
            )
        )
        max_rv_diff = max(max_rv_diff, diff)
    if max_rv_diff > 1e-5:
        raise AssertionError(f"15d realized_vol parity failed: max|Δ| = {max_rv_diff:.2e}")
    audit["rv_15d_parity_max_diff"] = max_rv_diff
    audit["spotcheck_tickers"] = sample_tickers

    # 3. Zero cross-ticker boundary contamination (standalone vs full panel)
    max_boundary_diff = 0.0
    for tkr in sample_tickers:
        sub_raw = df_raw[df_raw["ticker"] == tkr].copy()
        standalone = build_features(
            sub_raw,
            include=list(VOLNETX_22_EXTRA_FEATURES),
            include_macro=False,
            include_earnings=False,
        )
        panel_t = df_feat[df_feat["ticker"] == tkr].sort_values("date").reset_index(drop=True)
        standalone = standalone.sort_values("date").reset_index(drop=True)
        for col in PER_TICKER_AUDIT_FEATURES:
            a = panel_t[col].to_numpy(dtype=np.float32)
            b = standalone[col].to_numpy(dtype=np.float32)
            if not np.allclose(a, b, rtol=1e-4, atol=1e-4):
                diff_val = float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64))))
                raise AssertionError(
                    f"Cross-ticker boundary contamination detected on {tkr}.{col}: "
                    f"max|Δ| = {diff_val:.2e}"
                )
            d = float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64))))
            max_boundary_diff = max(max_boundary_diff, d)
    audit["cross_ticker_boundary_max_diff"] = max_boundary_diff

    # 4. Non-equity ETFs/commodities/crypto must have event_earnings_heat == 0.0
    non_equity_max_heat: dict[str, float] = {}
    for tkr in NON_EQUITY_SPOTCHECK:
        sub = df_feat[df_feat["ticker"] == tkr]
        if not sub.empty:
            mx = float(sub["event_earnings_heat"].max())
            non_equity_max_heat[tkr] = mx
            if mx != 0.0:
                raise AssertionError(
                    f"Non-equity ticker {tkr} has non-zero event_earnings_heat max={mx}"
                )
    audit["non_equity_earnings_heat_max"] = non_equity_max_heat
    return audit


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build leak-free VolNetX v2 parquet dataset.")
    parser.add_argument("--start", type=str, default="2005-01-01")
    parser.add_argument("--end", type=str, default=None)
    parser.add_argument("--val_start", type=str, default="2024-01-01")
    parser.add_argument("--embargo_days", type=int, default=30)
    parser.add_argument("--vol_window", type=int, default=15)
    parser.add_argument("--min_train_rows", type=int, default=327)
    parser.add_argument("--batch_size", type=int, default=50)
    parser.add_argument("--source_meta", type=str, default="models/volnetx.meta.json")
    parser.add_argument(
        "--output", type=str, default="data/processed/volnetx_v2_dataset.parquet"
    )
    parser.add_argument(
        "--manifest", type=str, default="data/processed/volnetx_v2_manifest.json"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    t0 = time.perf_counter()

    output_path = Path(args.output)
    manifest_path = Path(args.manifest)

    if not verify_git_ignored(output_path):
        raise RuntimeError(
            f"Safety guard failed: '{output_path}' is NOT git-ignored. "
            "Add data/processed/ and data/**/*.parquet to .gitignore first."
        )
    print(f"✅ git check-ignore passed for {output_path}")

    candidates = load_candidate_universe(args.source_meta)
    print(f"📋 Loaded {len(candidates)} candidate tickers from {args.source_meta}")

    df_raw, failed_download = fetch_universe_in_batches(
        tickers=candidates,
        start=args.start,
        end=args.end,
        vol_window=args.vol_window,
        batch_size=args.batch_size,
    )
    print(
        f"📥 Downloaded {df_raw['ticker'].nunique()} tickers "
        f"({len(df_raw):,} rows; {len(failed_download)} failed download)"
    )

    # Filter out tickers with fewer than min_train_rows in split == 0
    split_cfg = VolNetXConfig(
        val_mode="causal",
        val_start=args.val_start,
        embargo_days=args.embargo_days,
    )
    df_raw["date"] = pd.to_datetime(df_raw["date"])
    splits = _assign_volnetx_splits(df_raw["date"], split_cfg)
    train_counts = df_raw.loc[splits == 0].groupby("ticker").size()

    eligible_tickers: list[str] = []
    dropped_short_history: dict[str, int] = {}
    for tkr in sorted(df_raw["ticker"].unique().tolist()):
        n_tr = int(train_counts.get(tkr, 0))
        if n_tr >= args.min_train_rows:
            eligible_tickers.append(tkr)
        else:
            dropped_short_history[tkr] = n_tr

    df_raw = df_raw[df_raw["ticker"].isin(eligible_tickers)].reset_index(drop=True)
    print(
        f"🧹 Eligibility filter (>= {args.min_train_rows} train rows): "
        f"{len(eligible_tickers)} active tickers, {len(dropped_short_history)} dropped"
    )

    print("⚙️ Engineering leak-free 23-feature VolNetX panel (macro + earnings)...")
    df_feat = build_features(
        df_raw,
        include=list(VOLNETX_22_EXTRA_FEATURES),
        include_macro=True,
        include_earnings=True,
    )

    # Downcast float64 numeric columns to float32 for 16 GB M5 unified memory efficiency
    float_cols = df_feat.select_dtypes(include=[np.float64]).columns.tolist()
    for col in float_cols:
        df_feat[col] = df_feat[col].astype(np.float32)

    print("🔍 Running automated pre-training integrity assertions...")
    audit = audit_dataset(df_feat, df_raw, vol_window=args.vol_window)
    print(
        "   ✅ All integrity assertions passed! "
        f"(RV parity max|Δ|={audit['rv_15d_parity_max_diff']:.2e})"
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df_feat.to_parquet(output_path, index=False, compression="snappy")
    file_size_mb = os.path.getsize(output_path) / (1024.0 * 1024.0)

    elapsed_s = time.perf_counter() - t0
    peak_rss_mb = get_peak_rss_mb()

    manifest = {
        "created_utc": datetime.now(UTC).isoformat(),
        "output_path": str(output_path),
        "file_size_mb": round(file_size_mb, 2),
        "elapsed_seconds": round(elapsed_s, 1),
        "peak_rss_mb": round(peak_rss_mb, 1),
        "date_min": str(pd.to_datetime(df_feat["date"]).min().date()),
        "date_max": str(pd.to_datetime(df_feat["date"]).max().date()),
        "total_rows": int(len(df_feat)),
        "candidate_tickers": len(candidates),
        "active_tickers": int(df_feat["ticker"].nunique()),
        "vol_window": int(args.vol_window),
        "min_train_rows": int(args.min_train_rows),
        "val_start": args.val_start,
        "embargo_days": int(args.embargo_days),
        "features": list(VOLNETX_23_FEATURES),
        "failed_download_tickers": failed_download,
        "dropped_short_history_tickers": dropped_short_history,
        "audit": audit,
        "git_ignored_verified": True,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"\n💾 Saved {len(df_feat):,} rows ({file_size_mb:.1f} MiB) to {output_path}\n"
        f"📄 Manifest: {manifest_path} (Peak RSS: {peak_rss_mb:.1f} MiB, {elapsed_s:.1f}s)"
    )


if __name__ == "__main__":
    main()
