#!/usr/bin/env python3
"""VolSense CLI — Forecast Interface.

Command-line tool for running volatility forecasts using pretrained VolSense models
via :class:`volsense_inference.service.VolSenseService`.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from volsense_inference.service import VolSenseService


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for VolSense forecasts."""
    parser = argparse.ArgumentParser(
        description="Run volatility forecasts using pretrained VolSense models."
    )

    parser.add_argument(
        "--tickers",
        nargs="+",
        required=True,
        help="List of ticker symbols to forecast (e.g. AAPL MSFT TSLA).",
    )
    parser.add_argument(
        "--model",
        default="volnetx",
        help="Model version identifier (default: volnetx).",
    )
    parser.add_argument(
        "--checkpoints_dir",
        default=None,
        help="Directory containing trained checkpoints (default: VOLSENSE_MODELS_DIR or models/).",
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "cuda", "mps"],
        help="Compute device for inference (default: auto).",
    )
    parser.add_argument(
        "--horizon",
        type=int,
        default=10,
        help="Forecast horizon to highlight (1, 5, 10, etc.).",
    )
    parser.add_argument(
        "--use_cache",
        action="store_true",
        help="Reuse today's cached snapshot when all requested tickers are present.",
    )
    parser.add_argument(
        "--save",
        default=None,
        help="Optional path to save forecast results as CSV.",
    )

    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Run the ``volsense-forecast`` CLI via :class:`VolSenseService`."""
    args = parse_args(argv)

    print(f"\n🚀 Initializing VolSense Forecast (model={args.model}, device={args.device})")
    service = VolSenseService(
        checkpoints_dir=args.checkpoints_dir,
        device=args.device,
    )

    try:
        snapshot = service.forecast_tickers(
            tickers=args.tickers,
            model_version=args.model,
            use_cache=args.use_cache,
        )
        preds = snapshot.to_predictions_df()
        if preds.empty:
            print("⚠️ No valid forecasts were generated.")
            sys.exit(1)

        print("\n📊 Forecast Results (realized first):")
        ordered_cols = (
            ["ticker", "realized_vol"]
            + [c for c in preds.columns if c.startswith("pred_vol_")]
            + [
                c
                for c in ["vol_diff", "vol_direction", "momentum_5d", "momentum_20d"]
                if c in preds.columns
            ]
        )
        print(preds[ordered_cols].to_string(index=False))

        print(f"\n🎯 Highlighted Horizon ({args.horizon}d):")
        for tkr in preds["ticker"].tolist():
            print("  " + service.describe_ticker(snapshot, str(tkr), horizon=args.horizon))

        if args.save:
            save_path = Path(args.save)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            preds.to_csv(save_path, index=False)
            print(f"\n💾 Results saved to {save_path}")

    except Exception as exc:
        print(f"\n❌ Forecast failed due to: {exc}")
        sys.exit(1)


if __name__ == "__main__":
    main()
