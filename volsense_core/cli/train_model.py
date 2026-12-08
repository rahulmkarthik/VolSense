#!/usr/bin/env python3
"""VolSense CLI — Train Model Utility.

Command-line interface for training VolSense models (BaseLSTM, GlobalVolForecaster,
VolNetX, or GARCH family) via a Pydantic-validated JSON ``--run_config`` (single source
of truth) or direct CLI flags, saving complete portable checkpoints.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
from datetime import datetime
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator

from volsense_core.forecaster_core import VolSenseForecaster
from volsense_core.utils.device import resolve_device


class TrainRunConfig(BaseModel):
    """Pydantic-validated single-source-of-truth configuration for ``volsense-train``."""

    model_config = ConfigDict(extra="forbid")

    data_path: str
    method: Literal["lstm", "global_lstm", "volnetx", "garch", "egarch", "gjr"] = "global_lstm"
    device: Literal["auto", "cpu", "cuda", "mps"] = "cpu"
    target_col: str | None = None
    vol_window: int = Field(default=15, ge=1)
    extra_features: list[str] | None = None

    window: int | None = Field(default=None, ge=1)
    horizons: list[int] = Field(default_factory=lambda: [1, 5, 10])
    emb_dim: int | None = Field(default=None, ge=1)
    hidden_dim: int | None = Field(default=None, ge=1)
    num_layers: int | None = Field(default=None, ge=1)
    dropout: float | None = Field(default=None, ge=0.0, lt=1.0)
    feat_dropout: float | None = Field(default=None, ge=0.0, lt=1.0)

    use_transformer: bool | None = None
    use_ticker_embedding: bool | None = None
    use_feature_attention: bool | None = None
    separate_heads: bool | None = None
    use_layernorm: bool | None = None

    val_mode: Literal["causal", "holdout_slice"] | None = None
    val_start: str | None = None
    val_end: str | None = None
    embargo_days: int | None = Field(default=None, ge=0)
    min_train_rows: int | None = Field(default=None, ge=0)

    batch_size: int | None = Field(default=None, ge=1)
    stride: int | None = Field(default=None, ge=1)
    val_stride: int | None = Field(default=None, ge=1)
    epochs: int | None = Field(default=None, ge=1)
    patience: int | None = Field(default=None, ge=1)
    early_stop: bool | None = None
    lr: float | None = Field(default=None, gt=0.0)
    weight_decay: float | None = Field(default=None, ge=0.0)
    grad_clip: float | None = Field(default=None, ge=0.0)
    loss_type: Literal["mse", "mse_unweighted", "huber", "qlike"] | None = None
    target_mode: Literal["level", "residual_log"] | None = None
    loss_horizon_weights: list[float] | None = None
    cosine_schedule: bool | None = None
    seed: int | None = None

    save_dir: str = "models"
    version: str = Field(default_factory=lambda: datetime.now().strftime("%Y%m%d"))
    save_legacy_pickles: bool = False
    best_ckpt_path: str | None = None
    history_path: str | None = None

    @model_validator(mode="after")
    def _validate_weights_match_horizons(self) -> TrainRunConfig:
        if self.loss_horizon_weights is not None and len(self.loss_horizon_weights) != len(
            self.horizons
        ):
            raise ValueError(
                f"loss_horizon_weights length ({len(self.loss_horizon_weights)}) must match "
                f"horizons length ({len(self.horizons)})."
            )
        return self


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for training VolSense models.

    All override flags default to ``None`` so unset flags never clobber ``--run_config``
    or model-specific defaults.
    """
    parser = argparse.ArgumentParser(description="Train VolSense volatility forecasting models.")

    parser.add_argument(
        "--run_config",
        type=str,
        default=None,
        help="Path to Pydantic-validated JSON run config (single source of truth).",
    )
    parser.add_argument(
        "--data",
        type=str,
        default=None,
        help="Path to Parquet or CSV dataset with ['date','ticker','return','realized_vol',...].",
    )
    parser.add_argument(
        "--method",
        type=str,
        default=None,
        choices=["lstm", "global_lstm", "volnetx", "garch", "egarch", "gjr"],
        help="Model architecture to train.",
    )
    parser.add_argument("--window", type=int, default=None, help="Lookback window size.")
    parser.add_argument(
        "--horizons",
        nargs="+",
        type=int,
        default=None,
        help="Forecast horizons to train for.",
    )
    parser.add_argument(
        "--extra_features",
        nargs="+",
        default=None,
        help="Optional list of extra feature column names.",
    )
    parser.add_argument(
        "--target_col",
        type=str,
        default=None,
        help="Optional target column override.",
    )
    parser.add_argument("--vol_window", type=int, default=None, help="Realized-vol window days.")
    parser.add_argument("--val_start", type=str, default=None, help="Validation start date.")
    parser.add_argument("--val_end", type=str, default=None, help="Validation end date (excl.).")
    parser.add_argument(
        "--val_mode",
        type=str,
        default=None,
        choices=["causal", "holdout_slice"],
        help="Validation split mode.",
    )
    parser.add_argument("--embargo_days", type=int, default=None, help="Embargo gap in days.")
    parser.add_argument("--min_train_rows", type=int, default=None, help="Min train rows/ticker.")
    parser.add_argument("--stride", type=int, default=None, help="Training window stride.")
    parser.add_argument("--val_stride", type=int, default=None, help="Validation window stride.")
    parser.add_argument("--epochs", type=int, default=None, help="Training epochs.")
    parser.add_argument("--patience", type=int, default=None, help="Early-stopping patience.")
    parser.add_argument("--batch_size", type=int, default=None, help="Mini-batch size.")
    parser.add_argument("--lr", type=float, default=None, help="Learning rate.")
    parser.add_argument("--weight_decay", type=float, default=None, help="AdamW weight decay.")
    parser.add_argument("--grad_clip", type=float, default=None, help="Gradient clipping norm.")
    parser.add_argument("--dropout", type=float, default=None, help="Dropout rate.")
    parser.add_argument("--feat_dropout", type=float, default=None, help="Feature dropout rate.")
    parser.add_argument("--hidden_dim", type=int, default=None, help="Optional LSTM hidden size.")
    parser.add_argument("--emb_dim", type=int, default=None, help="Ticker embedding dimension.")
    parser.add_argument("--num_layers", type=int, default=None, help="Optional LSTM layer count.")
    parser.add_argument(
        "--loss_type",
        type=str,
        default=None,
        choices=["mse", "mse_unweighted", "huber", "qlike"],
        help="Training loss type.",
    )
    parser.add_argument(
        "--target_mode",
        type=str,
        default=None,
        choices=["level", "residual_log"],
        help="Target formulation ('level' or 'residual_log').",
    )
    parser.add_argument("--seed", type=int, default=None, help="Optional deterministic RNG seed.")
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        choices=["auto", "cpu", "cuda", "mps"],
        help="Compute device ('auto', 'cpu', 'cuda', or 'mps').",
    )
    parser.add_argument(
        "--save_dir",
        type=str,
        default=None,
        help="Directory to save model checkpoints.",
    )
    parser.add_argument(
        "--version",
        type=str,
        default=None,
        help="Optional model version tag (default: YYYYMMDD).",
    )
    parser.add_argument(
        "--save_legacy_pickles",
        action="store_true",
        default=None,
        help="Also emit legacy .full.pkl and _bundle.pkl alongside portable .pth + .meta.json.",
    )

    return parser.parse_args(argv)


def resolve_run_config(args: argparse.Namespace) -> TrainRunConfig:
    """Merge optional JSON ``--run_config`` with explicit non-None CLI overrides."""
    raw: dict[str, object] = {}
    if args.run_config:
        cfg_path = Path(args.run_config)
        if not cfg_path.exists():
            raise FileNotFoundError(f"Run config not found: {cfg_path}")
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))

    # Apply explicit CLI overrides only when provided (never clobber JSON values with None)
    cli_map = {
        "data_path": args.data,
        "method": args.method,
        "device": args.device,
        "target_col": args.target_col,
        "vol_window": args.vol_window,
        "extra_features": args.extra_features,
        "window": args.window,
        "horizons": args.horizons,
        "emb_dim": args.emb_dim,
        "hidden_dim": args.hidden_dim,
        "num_layers": args.num_layers,
        "dropout": args.dropout,
        "feat_dropout": args.feat_dropout,
        "val_mode": args.val_mode,
        "val_start": args.val_start,
        "val_end": args.val_end,
        "embargo_days": args.embargo_days,
        "min_train_rows": args.min_train_rows,
        "batch_size": args.batch_size,
        "stride": args.stride,
        "val_stride": args.val_stride,
        "epochs": args.epochs,
        "patience": args.patience,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "grad_clip": args.grad_clip,
        "loss_type": args.loss_type,
        "target_mode": args.target_mode,
        "seed": args.seed,
        "save_dir": args.save_dir,
        "version": args.version,
        "save_legacy_pickles": args.save_legacy_pickles,
    }
    for key, val in cli_map.items():
        if val is not None:
            raw[key] = val

    if "data_path" not in raw or not raw["data_path"]:
        raise ValueError("Either --run_config (with data_path) or --data must be provided.")

    return TrainRunConfig.model_validate(raw)


def _load_dataset(run_cfg: TrainRunConfig) -> pd.DataFrame:
    """Load Parquet (with column projection) or CSV training dataset."""
    path = Path(run_cfg.data_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    if path.suffix.lower() in (".parquet", ".pq"):
        req_cols: list[str] | None = None
        if run_cfg.extra_features is not None:
            target_candidates = [run_cfg.target_col] if run_cfg.target_col else ["realized_vol_log"]
            req_cols = list(
                dict.fromkeys(
                    [
                        "date",
                        "ticker",
                        "return",
                        "realized_vol",
                        *target_candidates,
                        *run_cfg.extra_features,
                    ]
                )
            )
            # Only request columns actually present in parquet schema
            import pyarrow.parquet as pq

            avail = set(pq.read_schema(path).names)
            req_cols = [c for c in req_cols if c in avail]
        return pd.read_parquet(path, columns=req_cols)

    return pd.read_csv(path)


def main(argv: list[str] | None = None) -> None:
    """Main entry point for the ``volsense-train`` CLI."""
    args = parse_args(argv)
    try:
        run_cfg = resolve_run_config(args)
    except Exception as exc:
        print(f"❌ Invalid configuration: {exc}")
        sys.exit(1)

    resolved_device = str(resolve_device(run_cfg.device))
    print(f"\n🚀 Starting VolSense training (method={run_cfg.method}, device={resolved_device})")

    try:
        df = _load_dataset(run_cfg)
    except FileNotFoundError as exc:
        print(f"❌ {exc}")
        sys.exit(1)

    if "date" not in df.columns or "ticker" not in df.columns:
        print("❌ Dataset must include 'date' and 'ticker' columns.")
        sys.exit(1)

    # Auto-derive realized_vol_log for minimal datasets that only supply realized_vol
    if (
        run_cfg.method in ("global_lstm", "volnetx")
        and (run_cfg.target_col is None or run_cfg.target_col == "realized_vol_log")
        and "realized_vol_log" not in df.columns
        and "realized_vol" in df.columns
    ):
        df["realized_vol_log"] = np.log(df["realized_vol"].astype(float).clip(lower=0.0) + 1e-6)

    # Forward only non-None fields so model-specific defaults are never clobbered
    excluded_keys = {
        "data_path",
        "method",
        "device",
        "save_dir",
        "version",
        "save_legacy_pickles",
        "history_path",
    }
    extra_kwargs = {
        k: v
        for k, v in run_cfg.model_dump().items()
        if k not in excluded_keys and v is not None
    }

    # Auto-default incremental best-checkpoint path for crash recovery on --run_config runs
    if args.run_config and run_cfg.method == "volnetx" and not run_cfg.best_ckpt_path:
        arch_prefix = "volnetx"
        v_tag = (
            run_cfg.version
            if run_cfg.version == arch_prefix or run_cfg.version.startswith(f"{arch_prefix}_")
            else f"{arch_prefix}_{run_cfg.version}"
        )
        extra_kwargs["best_ckpt_path"] = os.path.join(run_cfg.save_dir, f"{v_tag}.best.pth")

    forecaster = VolSenseForecaster(
        method=run_cfg.method,
        device=resolved_device,
        **extra_kwargs,
    )

    forecaster.fit(df)
    print(f"✅ Training complete for method={run_cfg.method}")

    os.makedirs(run_cfg.save_dir, exist_ok=True)
    if run_cfg.method in ("lstm", "global_lstm", "volnetx"):
        forecaster.save(
            save_dir=run_cfg.save_dir,
            version=run_cfg.version,
            device=resolved_device,
            save_legacy_pickles=run_cfg.save_legacy_pickles,
        )
        history = getattr(forecaster, "hist", None)
        if history and (run_cfg.history_path or args.run_config):
            model_cls = forecaster.model.__class__.__name__.lower()
            if "lstm" in model_cls:
                arch_type = "baselstm" if "base" in model_cls else "globalvolforecaster"
            else:
                arch_type = model_cls
            v_tag = (
                run_cfg.version
                if run_cfg.version == arch_type or run_cfg.version.startswith(f"{arch_type}_")
                else f"{arch_type}_{run_cfg.version}"
            )
            hist_path = Path(
                run_cfg.history_path or os.path.join(run_cfg.save_dir, f"{v_tag}.history.json")
            )
            hist_path.parent.mkdir(parents=True, exist_ok=True)
            hist_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
            print(f"📈 Saved training history to {hist_path}")
    else:
        ckpt_name = f"volsense_{run_cfg.method}_{run_cfg.version}.pkl"
        save_path = os.path.join(run_cfg.save_dir, ckpt_name)
        with open(save_path, "wb") as f:
            pickle.dump(forecaster.model, f)
        print(f"💾 GARCH model saved to {save_path}")

    print("\n🎯 All done! Ready for inference via volsense-forecast CLI.\n")


if __name__ == "__main__":
    main()
