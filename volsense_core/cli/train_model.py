#!/usr/bin/env python3
"""VolSense CLI — Train Model Utility.

Command-line interface for training VolSense models (BaseLSTM, GlobalVolForecaster,
VolNetX, or GARCH family) directly from datasets and saving complete portable checkpoints.
"""

from __future__ import annotations

import argparse
import os
import pickle
import sys
from datetime import datetime

import numpy as np
import pandas as pd

from volsense_core.forecaster_core import VolSenseForecaster
from volsense_core.utils.device import resolve_device


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for training VolSense models."""
    parser = argparse.ArgumentParser(description="Train VolSense volatility forecasting models.")

    parser.add_argument(
        "--data",
        type=str,
        required=True,
        help="Path to CSV dataset with columns ['date','ticker','return','realized_vol', ...]",
    )
    parser.add_argument(
        "--method",
        type=str,
        default="global_lstm",
        choices=["lstm", "global_lstm", "volnetx", "garch", "egarch", "gjr"],
        help="Model architecture to train.",
    )
    parser.add_argument("--window", type=int, default=30, help="Lookback window size.")
    parser.add_argument(
        "--horizons",
        nargs="+",
        type=int,
        default=[1, 5, 10],
        help="Forecast horizons to train for.",
    )
    parser.add_argument(
        "--extra_features",
        nargs="+",
        default=None,
        help="Optional list of extra feature column names (e.g. vol_3d vol_10d vol_ratio).",
    )
    parser.add_argument(
        "--target_col",
        type=str,
        default=None,
        help="Optional target column override (default: model-specific target).",
    )
    parser.add_argument(
        "--val_start",
        type=str,
        default="2023-01-01",
        help="Validation start date (YYYY-MM-DD).",
    )
    parser.add_argument("--epochs", type=int, default=15, help="Training epochs.")
    parser.add_argument("--batch_size", type=int, default=128, help="Mini-batch size.")
    parser.add_argument("--lr", type=float, default=5e-4, help="Learning rate.")
    parser.add_argument("--dropout", type=float, default=0.2, help="Dropout rate.")
    parser.add_argument("--hidden_dim", type=int, default=None, help="Optional LSTM hidden size.")
    parser.add_argument("--num_layers", type=int, default=None, help="Optional LSTM layer count.")
    parser.add_argument("--seed", type=int, default=None, help="Optional deterministic RNG seed.")
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        choices=["auto", "cpu", "cuda", "mps"],
        help="Compute device ('auto', 'cpu', 'cuda', or 'mps').",
    )
    parser.add_argument(
        "--save_dir",
        type=str,
        default="models",
        help="Directory to save model checkpoints.",
    )
    parser.add_argument(
        "--version",
        type=str,
        default=datetime.now().strftime("%Y%m%d"),
        help="Optional model version tag (default: YYYYMMDD).",
    )
    parser.add_argument(
        "--save_legacy_pickles",
        action="store_true",
        help="Also emit legacy .full.pkl and _bundle.pkl alongside portable .pth + .meta.json.",
    )

    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Main entry point for the ``volsense-train`` CLI."""
    args = parse_args(argv)
    resolved_device = str(resolve_device(args.device))
    print(f"\n🚀 Starting VolSense training (method={args.method}, device={resolved_device})")

    if not os.path.exists(args.data):
        print(f"❌ Dataset not found: {args.data}")
        sys.exit(1)

    df = pd.read_csv(args.data)
    if "date" not in df.columns or "ticker" not in df.columns:
        print("❌ Dataset must include 'date' and 'ticker' columns.")
        sys.exit(1)

    # Auto-derive realized_vol_log for minimal CSVs that only supply realized_vol
    if (
        args.method in ("global_lstm", "volnetx")
        and (args.target_col is None or args.target_col == "realized_vol_log")
        and "realized_vol_log" not in df.columns
        and "realized_vol" in df.columns
    ):
        df["realized_vol_log"] = np.log(df["realized_vol"].astype(float).clip(lower=0.0) + 1e-6)

    extra_kwargs: dict[str, object] = {
        "window": args.window,
        "horizons": args.horizons,
        "val_start": args.val_start,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "dropout": args.dropout,
        "extra_features": args.extra_features,
        "seed": args.seed,
    }
    if args.target_col is not None:
        extra_kwargs["target_col"] = args.target_col
    if args.hidden_dim is not None:
        extra_kwargs["hidden_dim"] = args.hidden_dim
    if args.num_layers is not None:
        extra_kwargs["num_layers"] = args.num_layers

    forecaster = VolSenseForecaster(
        method=args.method,
        device=resolved_device,
        **extra_kwargs,
    )

    forecaster.fit(df)
    print(f"✅ Training complete for method={args.method}")

    os.makedirs(args.save_dir, exist_ok=True)
    if args.method in ("lstm", "global_lstm", "volnetx"):
        forecaster.save(
            save_dir=args.save_dir,
            version=args.version,
            device=resolved_device,
            save_legacy_pickles=args.save_legacy_pickles,
        )
    else:
        ckpt_name = f"volsense_{args.method}_{args.version}.pkl"
        save_path = os.path.join(args.save_dir, ckpt_name)
        with open(save_path, "wb") as f:
            pickle.dump(forecaster.model, f)
        print(f"💾 GARCH model saved to {save_path}")

    print("\n🎯 All done! Ready for inference via volsense-forecast CLI.\n")


if __name__ == "__main__":
    main()
