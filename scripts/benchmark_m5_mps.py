#!/usr/bin/env python3
"""Phase 2: Hard M5 MPS CPU<->MPS parity check, swap monitor, and 7-hour budget gate."""

from __future__ import annotations

import argparse
import copy
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd
import torch

from volsense_core.data.feature_engineering import VOLNETX_22_EXTRA_FEATURES, VOLNETX_23_FEATURES
from volsense_core.models.volnetx import (
    VolNetX,
    VolNetXBatchIterator,
    VolNetXConfig,
    build_volnetx_dataset,
)
from volsense_core.utils.device import seed_everything


def read_vm_stat_pageouts() -> int:
    """Read macOS ``vm_stat`` Pageouts counter (returns 0 on non-macOS or if unavailable)."""
    if sys.platform != "darwin":
        return 0
    try:
        out = subprocess.check_output(["vm_stat"], text=True)
        match = re.search(r"Pageouts:\s+(\d+)", out)
        return int(match.group(1)) if match else 0
    except Exception:
        return 0


def check_cpu_mps_parity(
    n_tickers: int = 16,
    input_size: int = 23,
    window: int = 65,
    batch_size: int = 32,
    atol: float = 1e-4,
) -> dict[str, Any]:
    """Verify fixed-batch CPU vs MPS numerical parity in both .train() and .eval() modes."""
    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS is not available on this host.")

    seed_everything(42)
    x_cpu = torch.randn(batch_size, window, input_size, dtype=torch.float32)
    t_cpu = torch.randint(0, n_tickers, (batch_size,), dtype=torch.long)
    y_cpu = torch.randn(batch_size, 3, dtype=torch.float32)

    # 1. Train-mode forward + backward parity (dropout=0.0 isolates kernel parity from RNG)
    model_train_cpu = VolNetX(
        n_tickers=n_tickers,
        window=window,
        input_size=input_size,
        horizons=[1, 5, 10],
        hidden_dim=128,
        emb_dim=16,
        num_layers=2,
        dropout=0.0,
        feat_dropout=0.0,
    )
    model_train_mps = copy.deepcopy(model_train_cpu).to("mps")
    model_train_cpu.train()
    model_train_mps.train()

    out_cpu = model_train_cpu(t_cpu, x_cpu)
    loss_cpu = ((out_cpu - y_cpu) ** 2).mean()
    loss_cpu.backward()

    out_mps = model_train_mps(t_cpu.to("mps"), x_cpu.to("mps"))
    loss_mps = ((out_mps - y_cpu.to("mps")) ** 2).mean()
    loss_mps.backward()
    torch.mps.synchronize()

    train_fwd_diff = float((out_cpu.detach() - out_mps.detach().cpu()).abs().max().item())
    max_grad_diff = 0.0
    worst_grad_param = ""
    for (name, p_cpu), (_, p_mps) in zip(
        model_train_cpu.named_parameters(), model_train_mps.named_parameters(), strict=True
    ):
        assert p_cpu.grad is not None and p_mps.grad is not None, f"Missing grad for {name}"
        gdiff = float((p_cpu.grad.detach() - p_mps.grad.detach().cpu()).abs().max().item())
        if gdiff > max_grad_diff:
            max_grad_diff = gdiff
            worst_grad_param = name

    # 2. Eval-mode no_grad parity on full production dropout=0.3 / feat_dropout=0.2 architecture
    model_eval_cpu = VolNetX(
        n_tickers=n_tickers,
        window=window,
        input_size=input_size,
        horizons=[1, 5, 10],
        hidden_dim=128,
        emb_dim=16,
        num_layers=2,
        dropout=0.3,
        feat_dropout=0.2,
    )
    model_eval_mps = copy.deepcopy(model_eval_cpu).to("mps")
    model_eval_cpu.eval()
    model_eval_mps.eval()

    with torch.no_grad():
        eval_cpu = model_eval_cpu(t_cpu, x_cpu)
        eval_mps = model_eval_mps(t_cpu.to("mps"), x_cpu.to("mps"))
        torch.mps.synchronize()

    eval_fwd_diff = float((eval_cpu - eval_mps.cpu()).abs().max().item())

    passed = (
        train_fwd_diff < atol
        and max_grad_diff < atol
        and eval_fwd_diff < atol
    )
    return {
        "passed": passed,
        "atol": atol,
        "train_fwd_max_diff": train_fwd_diff,
        "train_grad_max_diff": max_grad_diff,
        "worst_grad_param": worst_grad_param,
        "eval_fwd_max_diff": eval_fwd_diff,
    }


def benchmark_throughput(
    train_loader,
    val_loader,
    n_tickers: int,
    input_size: int,
    max_train_steps: int = 120,
    max_val_steps: int = 80,
) -> dict[str, float]:
    """Measure host M5 MPS train_it_s and val_it_s mirroring exact train_volnetx() ops."""
    device = torch.device("mps")
    model = VolNetX(
        n_tickers=n_tickers,
        window=65,
        input_size=input_size,
        horizons=[1, 5, 10],
        hidden_dim=128,
        emb_dim=16,
        num_layers=2,
        dropout=0.3,
        feat_dropout=0.2,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-3)
    horizon_weights = (0.55, 0.25, 0.20)

    # Mirror exact train_volnetx() train step (weighted MSE + non-finite guards + grad clip)
    model.train()
    n_tr_batches = len(train_loader)
    warmup = min(10, max(0, n_tr_batches - 1))
    measured = 0
    t_start = time.perf_counter()
    for step_idx, (x, tidx, y) in enumerate(train_loader):
        x, tidx, y = x.to(device), tidx.to(device), y.to(device)
        optimizer.zero_grad(set_to_none=True)
        preds = model(tidx, x)
        loss = torch.zeros((), device=device, dtype=preds.dtype)
        for i, w in enumerate(horizon_weights):
            raw_loss = (preds[:, i] - y[:, i]) ** 2
            weight = 1.0 + (y[:, i] > -1.0).float() * 1.5
            loss = loss + w * (weight * raw_loss).mean()
        if not bool(torch.isfinite(loss)):
            continue
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        if not bool(torch.isfinite(grad_norm)):
            continue
        optimizer.step()
        if step_idx == warmup - 1:
            torch.mps.synchronize()
            t_start = time.perf_counter()
        elif step_idx >= warmup:
            measured += 1
            if measured >= max_train_steps:
                break
    torch.mps.synchronize()
    if measured == 0:
        raise RuntimeError("Insufficient training batches to measure throughput.")
    train_elapsed = max(1e-6, time.perf_counter() - t_start)
    train_it_s = measured / train_elapsed

    # Mirror exact train_volnetx() val step (device-side finite/SSE/QLIKE accumulation + 1 sync)
    model.eval()
    n_va_batches = len(val_loader)
    val_warmup = min(5, max(0, n_va_batches - 1))
    val_measured = 0
    val_sse_acc = torch.zeros(3, device=device, dtype=torch.float32)
    val_qlike_acc = torch.zeros(3, device=device, dtype=torch.float32)
    val_all_finite = torch.tensor(True, device=device, dtype=torch.bool)
    t_val_start = time.perf_counter()
    with torch.no_grad():
        for step_idx, (x, tidx, y) in enumerate(val_loader):
            x, tidx, y = x.to(device), tidx.to(device), y.to(device)
            preds = model(tidx, x)
            val_all_finite = (
                val_all_finite & torch.isfinite(preds).all() & torch.isfinite(y).all()
            )
            pred_rv = torch.exp(preds.clamp(min=-20.0, max=10.0))
            true_rv = torch.exp(y.clamp(min=-20.0, max=10.0))
            val_sse_acc = val_sse_acc + ((pred_rv - true_rv) ** 2).sum(dim=0)
            ratio = (true_rv.clamp(min=1e-6) ** 2) / (pred_rv.clamp(min=1e-6) ** 2)
            val_qlike_acc = val_qlike_acc + (ratio - torch.log(ratio) - 1.0).sum(dim=0)
            if step_idx == val_warmup - 1:
                torch.mps.synchronize()
                t_val_start = time.perf_counter()
            elif step_idx >= val_warmup:
                val_measured += 1
                if val_measured >= max_val_steps:
                    break
    _ = bool(val_all_finite.item())
    _ = val_sse_acc.cpu()
    _ = val_qlike_acc.cpu()
    torch.mps.synchronize()
    if val_measured == 0:
        raise RuntimeError("Insufficient validation batches to measure throughput.")
    val_elapsed = max(1e-6, time.perf_counter() - t_val_start)
    val_it_s = val_measured / val_elapsed

    del model, optimizer
    torch.mps.empty_cache()

    return {
        "train_it_s": round(train_it_s, 2),
        "val_it_s": round(val_it_s, 2),
        "train_steps_measured": measured,
        "val_steps_measured": val_measured,
    }


def compute_budget_plan(
    n_train_s1: int,
    n_val_s1: int,
    batch_size: int,
    train_it_s: float,
    val_it_s: float,
    budget_hours: float = 7.0,
) -> dict[str, Any]:
    """Project wall-clock hours and deterministically select Cut Tier <= budget_hours."""
    val_batches = (n_val_s1 + batch_size - 1) // batch_size

    def _project(p3_runs: int, p3_epochs: int, p3_stride: int, p4_epochs: int = 50) -> float:
        p3_tr_batches = ((n_train_s1 // p3_stride) + batch_size - 1) // batch_size
        p4_tr_batches = (n_train_s1 + batch_size - 1) // batch_size
        p3_sec = p3_runs * p3_epochs * (p3_tr_batches / train_it_s + val_batches / val_it_s)
        p4_sec = p4_epochs * (p4_tr_batches / train_it_s + val_batches / val_it_s)
        return (p3_sec + p4_sec) / 3600.0

    tiers = [
        {
            "tier": 0,
            "label": "Full Default (5 runs, stride=2, 35 ep + Phase 4 50 ep)",
            "phase3_runs": [
                "A0_baseline",
                "A1_h1_weighted",
                "A2_huber",
                "A3_wider",
                "A4_no_earnings",
            ],
            "phase3_stride": 2,
            "phase3_epochs": 35,
            "phase3_patience": 8,
            "phase4_epochs": 50,
            "projected_hours": round(_project(5, 35, 2, 50), 2),
        },
        {
            "tier": 1,
            "label": "Cut Tier 1 (5 runs, stride=4, 20 ep, patience=5 + Phase 4 50 ep)",
            "phase3_runs": [
                "A0_baseline",
                "A1_h1_weighted",
                "A2_huber",
                "A3_wider",
                "A4_no_earnings",
            ],
            "phase3_stride": 4,
            "phase3_epochs": 20,
            "phase3_patience": 5,
            "phase4_epochs": 50,
            "projected_hours": round(_project(5, 20, 4, 50), 2),
        },
        {
            "tier": 2,
            "label": "Cut Tier 2 (4 runs, drop A3_wider, stride=4, 20 ep + Phase 4 50 ep)",
            "phase3_runs": ["A0_baseline", "A1_h1_weighted", "A2_huber", "A4_no_earnings"],
            "phase3_stride": 4,
            "phase3_epochs": 20,
            "phase3_patience": 5,
            "phase4_epochs": 50,
            "projected_hours": round(_project(4, 20, 4, 50), 2),
        },
    ]

    selected = tiers[-1]
    for t in tiers:
        if t["projected_hours"] <= budget_hours:
            selected = t
            break

    return {
        "budget_hours": budget_hours,
        "selected_tier": selected,
        "all_tiers": tiers,
        "fits_budget": selected["projected_hours"] <= budget_hours,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 2 M5 MPS parity & 7-hour budget gate.")
    parser.add_argument("--data", type=str, required=True)
    parser.add_argument("--batch_sizes", nargs="+", type=int, default=[256, 512])
    parser.add_argument("--budget_hours", type=float, default=7.0)
    parser.add_argument("--output", type=str, default="data/processed/m5_mps_benchmark.json")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    fallback_env = os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK")
    if fallback_env is not None:
        raise RuntimeError(
            f"PYTORCH_ENABLE_MPS_FALLBACK is set to '{fallback_env}'. "
            "Run with `env -u PYTORCH_ENABLE_MPS_FALLBACK` so MPS ops are verified natively."
        )
    print("✅ Verified PYTORCH_ENABLE_MPS_FALLBACK is unset.")

    print("🔬 Running CPU <-> MPS numerical parity checks (train fwd+bwd & eval no_grad)...")
    parity = check_cpu_mps_parity()
    print(
        f"   Train fwd max|Δ|:  {parity['train_fwd_max_diff']:.2e}\n"
        f"   Train grad max|Δ|: {parity['train_grad_max_diff']:.2e} "
        f"({parity['worst_grad_param']})\n"
        f"   Eval fwd max|Δ|:   {parity['eval_fwd_max_diff']:.2e}"
    )
    if not parity["passed"]:
        raise RuntimeError(f"CPU<->MPS parity gate FAILED (atol={parity['atol']}): {parity}")
    print("✅ CPU <-> MPS parity gate PASSED!")

    pageouts_before = read_vm_stat_pageouts()
    req_cols = ["date", "ticker", "realized_vol_log", *VOLNETX_23_FEATURES]
    df = pd.read_parquet(args.data, columns=req_cols)
    print(f"📦 Loaded {len(df):,} rows from {args.data}")

    # Build lazy flattened dataset once and free raw DataFrame before MPS benchmarking
    base_cfg = VolNetXConfig(
        window=65,
        horizons=[1, 5, 10],
        val_mode="causal",
        val_start="2024-01-01",
        val_end="2025-07-01",
        embargo_days=30,
        batch_size=args.batch_sizes[0],
        stride=1,
        val_stride=1,
        extra_features=list(VOLNETX_22_EXTRA_FEATURES),
    )
    t2i, _, _, tr_ds, va_ds, _ = build_volnetx_dataset(
        df, features=list(VOLNETX_23_FEATURES), target_col="realized_vol_log", config=base_cfg
    )
    del df
    assert tr_ds is not None and va_ds is not None

    results_by_bs: dict[str, Any] = {}
    for bs in args.batch_sizes:
        tr_loader = VolNetXBatchIterator(tr_ds, batch_size=bs, shuffle=True)
        va_loader = VolNetXBatchIterator(va_ds, batch_size=bs, shuffle=False)

        bench = benchmark_throughput(
            tr_loader, va_loader, n_tickers=len(t2i), input_size=len(VOLNETX_23_FEATURES)
        )
        budget = compute_budget_plan(
            n_train_s1=len(tr_ds),
            n_val_s1=len(va_ds),
            batch_size=bs,
            train_it_s=bench["train_it_s"],
            val_it_s=bench["val_it_s"],
            budget_hours=args.budget_hours,
        )
        results_by_bs[str(bs)] = {
            "n_tickers": len(t2i),
            "n_train_samples_s1": len(tr_ds),
            "n_val_samples_s1": len(va_ds),
            **bench,
            "budget": budget,
        }
        sel = budget["selected_tier"]
        print(
            f"⚡ batch_size={bs}: train={bench['train_it_s']:.1f} it/s, "
            f"val={bench['val_it_s']:.1f} it/s | "
            f"Recommended: Tier {sel['tier']} ({sel['projected_hours']:.2f} h)"
        )

    pageouts_after = read_vm_stat_pageouts()
    pageouts_delta = pageouts_after - pageouts_before

    report = {
        "torch_version": torch.__version__,
        "mps_available": bool(torch.backends.mps.is_available()),
        "parity": parity,
        "vm_stat_pageouts_delta": pageouts_delta,
        "benchmarks": results_by_bs,
    }
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n💾 Benchmark report saved to {out_path} (vm_stat pageouts delta={pageouts_delta})")


if __name__ == "__main__":
    main()
