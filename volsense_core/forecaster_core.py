"""Unified training, evaluation, and checkpoint runtime for VolSense models."""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
import torch
from pandas.tseries.offsets import BDay
from tqdm import tqdm

from volsense_core.models.garch_methods import ARCHForecaster
from volsense_core.models.global_vol_forecaster import (
    TrainConfig as GlobalTrainConfig,
)
from volsense_core.models.global_vol_forecaster import (
    train_global_model,
)
from volsense_core.models.lstm_forecaster import (
    TrainConfig as LSTMTrainConfig,
)
from volsense_core.models.lstm_forecaster import (
    evaluate_baselstm,
    train_baselstm,
)
from volsense_core.models.volnetx import (
    VolNetXConfig,
    build_volnetx_dataset,
    train_volnetx,
)
from volsense_core.utils.checkpoint_utils import save_checkpoint
from volsense_core.utils.device import resolve_device

__all__ = ["VolSenseForecaster", "make_forecast_df"]


# ============================================================
# Utility: Unified forecast DataFrame builder & window aligner
# ============================================================
def make_forecast_df(preds, actuals, dates, tickers, horizons, model_name) -> pd.DataFrame:
    """Build a standardized forecast-evaluation DataFrame across horizons and tickers."""
    preds_arr = np.asarray(preds)
    if preds_arr.ndim == 1:
        preds_arr = preds_arr[:, None]
    actuals_arr = None
    if actuals is not None:
        actuals_arr = np.asarray(actuals)
        if actuals_arr.ndim == 1:
            actuals_arr = actuals_arr[:, None]

    horizon_list = [horizons] if isinstance(horizons, int) else list(horizons)
    records = []
    for h_idx, h in enumerate(horizon_list):
        df = pd.DataFrame(
            {
                "asof_date": pd.to_datetime(dates),
                "date": pd.to_datetime(dates) + BDay(h),
                "ticker": tickers,
                "horizon": h,
                "forecast_vol": preds_arr[:, h_idx],
                "realized_vol": actuals_arr[:, h_idx] if actuals_arr is not None else np.nan,
                "model": model_name,
            }
        )
        records.append(df)
    return (
        pd.concat(records, ignore_index=True)
        .sort_values(["ticker", "asof_date", "horizon"])
        .reset_index(drop=True)
    )


def _build_sliding_windows(
    feat_scaled: np.ndarray, window: int
) -> tuple[np.ndarray, np.ndarray]:
    """Build contiguous sliding windows ``[k .. k + window - 1]`` and their as-of indices.

    Unifies window-to-date alignment across ``global_lstm`` and ``volnetx``:
    window ``k`` ends at row index ``asof_indices[k] = k + window - 1``.
    """
    n_rows = len(feat_scaled)
    if n_rows < window:
        return np.empty((0, window, feat_scaled.shape[1]), dtype=np.float32), np.empty(
            0, dtype=np.int64
        )
    raw_windows = np.lib.stride_tricks.sliding_window_view(feat_scaled, window, axis=0)
    # sliding_window_view over axis=0 yields shape (N_win, F, W) -> transpose to (N_win, W, F)
    windows = np.ascontiguousarray(np.swapaxes(raw_windows, 1, 2), dtype=np.float32)
    asof_indices = np.arange(window - 1, n_rows, dtype=np.int64)
    return windows, asof_indices


# ============================================================
# Unified Forecaster Wrapper
# ============================================================
class VolSenseForecaster:
    """Unified forecasting API for BaseLSTM, GlobalVolForecaster, VolNetX, and GARCH models."""

    def __init__(self, method: str = "lstm", device: str = "cpu", mode: str = "eval", **kwargs):
        self.method = method.lower()
        self.device = str(resolve_device(device))
        self.mode = mode
        self.kwargs = kwargs
        self.model = None
        self.cfg = None
        self.global_window: int | None = None
        self.global_ticker_to_id: dict[str, int] | None = None
        self.global_scalers: dict | None = None
        self.ticker = kwargs.get("ticker", None)

        if self.method in ["garch", "egarch", "gjr"]:
            self.model = ARCHForecaster(
                model=self.method,
                p=kwargs.get("p", 1),
                q=kwargs.get("q", 1),
                o=kwargs.get("o", 1 if self.method == "gjr" else 0),
                dist=kwargs.get("dist", "t"),
            )

    # ============================================================
    # Training
    # ============================================================
    def fit(self, data: pd.DataFrame, **train_kwargs) -> VolSenseForecaster:
        """Fit the selected forecasting model."""
        extra_feats = self.kwargs.get("extra_features", None)

        # -------------------------------
        # LSTM (Ticker-specific)
        # -------------------------------
        if self.method == "lstm":
            print("🧩 Training BaseLSTM Forecaster...")
            self.ticker = data["ticker"].iloc[0]
            cfg = LSTMTrainConfig(
                window=self.kwargs.get("window", 30),
                horizons=self.kwargs.get("horizons", [1, 5, 10]),
                val_start=self.kwargs.get("val_start", "2023-01-01"),
                target_col=self.kwargs.get("target_col", "realized_vol"),
                device=self.device,
                seed=self.kwargs.get("seed", None),
                batch_size=self.kwargs.get("batch_size", 128),
                epochs=self.kwargs.get("epochs", 20),
                lr=self.kwargs.get("lr", 5e-4),
                dropout=self.kwargs.get("dropout", 0.2),
                hidden_dim=self.kwargs.get("hidden_dim", 128),
                num_layers=self.kwargs.get("num_layers", 3),
                output_activation="none",
                extra_features=extra_feats,
            )
            self.cfg = cfg

            if extra_feats is not None:
                missing = [c for c in extra_feats if c not in data.columns]
                if missing:
                    raise KeyError(f"Missing columns for extra_features: {missing}")

            self.model, self.hist, loaders = train_baselstm(data, cfg)
            self._val_loader = loaders[1]
            self.global_scalers = {self.ticker: loaders[0].dataset.scaler}
            return self

        # -------------------------------
        # GARCH family (ticker-specific)
        # -------------------------------
        if self.method in ["garch", "egarch", "gjr"]:
            print(f"📈 Fitting {self.method.upper()} Forecaster...")
            if "ticker" in data.columns and data["ticker"].nunique() > 1:
                if not self.ticker:
                    self.ticker = data["ticker"].iloc[0]
                data = data[data["ticker"] == self.ticker].copy()

            if not self.ticker:
                self.ticker = data["ticker"].iloc[0]

            self.data = data.copy()
            ret_series = self.data.dropna(subset=["return"]).set_index("date")["return"]
            self.model.fit(ret_series)
            print(
                f"✅ {self.method.upper()} fit complete for {self.ticker} ({len(ret_series)} obs)."
            )
            return self

        # -------------------------------
        # Global LSTM (shared model)
        # -------------------------------
        if self.method == "global_lstm":
            print("🌐 Training GlobalVolForecaster...")
            cfg = GlobalTrainConfig(
                window=self.kwargs.get("window", 75),
                horizons=self.kwargs.get("horizons", [1, 5, 10]),
                stride=self.kwargs.get("stride", 3),
                val_start=self.kwargs.get("val_start", "2023-01-01"),
                val_end=self.kwargs.get("val_end", None),
                val_mode=self.kwargs.get("val_mode", "causal"),
                embargo_days=self.kwargs.get("embargo_days", 0),
                target_col=self.kwargs.get("target_col", "realized_vol_log"),
                extra_features=extra_feats,
                epochs=self.kwargs.get("epochs", 45),
                lr=self.kwargs.get("lr", 3e-4),
                batch_size=self.kwargs.get("batch_size", 256),
                device=self.device,
                seed=self.kwargs.get("seed", None),
                emb_dim=self.kwargs.get("emb_dim", 16),
                hidden_dim=self.kwargs.get("hidden_dim", 160),
                num_layers=self.kwargs.get("num_layers", 3),
                dropout=self.kwargs.get("dropout", 0.15),
                use_layernorm=self.kwargs.get("use_layernorm", True),
                separate_heads=self.kwargs.get("separate_heads", True),
                attention=self.kwargs.get("attention", True),
                residual_head=self.kwargs.get("residual_head", True),
                feat_dropout_p=self.kwargs.get("feat_dropout_p", 0.1),
                variational_dropout_p=self.kwargs.get("variational_dropout_p", 0.1),
                early_stop=self.kwargs.get("early_stop", True),
                patience=self.kwargs.get("patience", 10),
                cosine_schedule=self.kwargs.get("cosine_schedule", True),
                cosine_restarts=self.kwargs.get("cosine_restarts", True),
                grad_clip=self.kwargs.get("grad_clip", 1.0),
                loss_horizon_weights=self.kwargs.get("loss_horizon_weights", None),
                oversample_high_vol=self.kwargs.get("oversample_high_vol", False),
                dynamic_window_jitter=self.kwargs.get("dynamic_window_jitter", 0),
                num_workers=self.kwargs.get("num_workers", 0),
                pin_memory=self.kwargs.get("pin_memory", False),
                use_ema=self.kwargs.get("use_ema", True),
                ema_decay=self.kwargs.get("ema_decay", 0.995),
            )
            self.cfg = cfg

            if extra_feats is not None:
                missing = [c for c in extra_feats if c not in data.columns]
                if missing:
                    raise KeyError(f"Missing columns for extra_features: {missing}")

            model, hist, val_loader, t2i, scalers, feats = train_global_model(data, cfg)
            self.model = model
            self.hist = hist
            self._val_loader = val_loader
            self.global_ticker_to_id = t2i
            self.global_scalers = scalers
            self.global_window = cfg.window
            if self.kwargs.get("global_ckpt_path"):
                ckpt_path = self.kwargs["global_ckpt_path"]
                save_dir = os.path.dirname(ckpt_path) or "."
                version = os.path.basename(ckpt_path)
                save_checkpoint(model, cfg, version, save_dir, t2i, feats, scalers)
            return self

        # -------------------------------
        # VolNetX (Transformer-Hybrid)
        # -------------------------------
        if self.method == "volnetx":
            print("🧠 Training VolNetX Hybrid Model...")
            horizons = self.kwargs.get("horizons", [1, 5, 10])
            default_weights = self.kwargs.get("loss_horizon_weights", None)
            cfg = VolNetXConfig(
                window=self.kwargs.get("window", 65),
                horizons=list(horizons) if isinstance(horizons, (list, tuple)) else [int(horizons)],
                input_size=self.kwargs.get("input_size", 16),
                hidden_dim=self.kwargs.get("hidden_dim", 160),
                emb_dim=self.kwargs.get("emb_dim", 16),
                num_layers=self.kwargs.get("num_layers", 2),
                dropout=self.kwargs.get("dropout", 0.2),
                feat_dropout=self.kwargs.get("feat_dropout", 0.0),
                lr=self.kwargs.get("lr", 5e-4),
                epochs=self.kwargs.get("epochs", 20),
                batch_size=self.kwargs.get("batch_size", 64),
                device=self.device,
                seed=self.kwargs.get("seed", None),
                use_transformer=self.kwargs.get("use_transformer", True),
                use_ticker_embedding=self.kwargs.get("use_ticker_embedding", True),
                use_feature_attention=self.kwargs.get("use_feature_attention", True),
                separate_heads=self.kwargs.get("separate_heads", True),
                use_layernorm=self.kwargs.get("use_layernorm", True),
                val_mode=self.kwargs.get("val_mode", "causal"),
                val_start=self.kwargs.get("val_start", None),
                val_end=self.kwargs.get("val_end", None),
                embargo_days=self.kwargs.get("embargo_days", 0),
                target_col=self.kwargs.get("target_col", "realized_vol_log"),
                loss_horizon_weights=default_weights,
                loss_type=self.kwargs.get("loss_type", "mse"),
                cosine_schedule=self.kwargs.get("cosine_schedule", False),
                grad_clip=self.kwargs.get("grad_clip", 0.5),
                weight_decay=self.kwargs.get("weight_decay", 1e-4),
                patience=self.kwargs.get("patience", 5),
                early_stop=self.kwargs.get("early_stop", True),
                extra_features=extra_feats,
            )
            self.cfg = cfg

            if extra_feats is not None:
                missing = [c for c in extra_feats if c not in data.columns]
                if missing:
                    raise KeyError(f"Missing columns for extra_features: {missing}")

            print(f"   ↳ Building VolNetX dataset ({cfg.val_mode} mode)...")
            features = ["return"] + list(extra_feats or [])
            cfg.input_size = len(features)

            t2i, train_loader, val_loader, _, _, scaler = build_volnetx_dataset(
                data,
                features=features,
                target_col=cfg.target_col,
                config=cfg,
            )
            self.global_ticker_to_id = t2i
            self.global_window = cfg.window
            self.global_scalers = (
                scaler if isinstance(scaler, dict) else {t: scaler for t in t2i}
            )

            print("   ↳ Starting training loop...")
            self.model = train_volnetx(cfg, train_loader, val_loader, n_tickers=len(t2i))

            if self.kwargs.get("global_ckpt_path"):
                ckpt_path = self.kwargs["global_ckpt_path"]
                self.save(
                    save_dir=os.path.dirname(ckpt_path) or ".",
                    version=os.path.basename(ckpt_path),
                    device=self.device,
                )
            return self

        raise ValueError(f"Unknown method: {self.method}")

    # ============================================================
    # Prediction
    # ============================================================
    def _predict_global_sliding(
        self,
        data: pd.DataFrame,
        model_name: str,
        horizons: list[int],
        desc: str,
    ) -> pd.DataFrame:
        """Unified sliding-window evaluation loop for ``global_lstm`` and ``volnetx``."""
        if not self.global_scalers:
            raise RuntimeError("Model has no scalers. Was it trained correctly?")
        if self.global_window is None:
            raise RuntimeError("Model window is unset. Call .fit() before .predict().")

        data = data.sort_values(["ticker", "date"]).reset_index(drop=True)
        features = ["return"] + list(getattr(self.cfg, "extra_features", None) or [])

        for h in horizons:
            data[f"realized_shift_{h}d"] = data.groupby("ticker")["realized_vol"].shift(-h)

        preds_all: list[np.ndarray] = []
        actuals_all: list[np.ndarray] = []
        dates_all: list[np.ndarray] = []
        tickers_all: list[np.ndarray] = []

        self.model.to(self.device)
        self.model.eval()

        for ticker, df_t in tqdm(data.groupby("ticker"), desc=desc):
            df_t = df_t.dropna(subset=["realized_vol", *features]).reset_index(drop=True)
            if len(df_t) < self.global_window:
                continue

            ticker_id = (
                self.global_ticker_to_id.get(ticker) if self.global_ticker_to_id else None
            )
            if ticker_id is None:
                continue

            scaler = self.global_scalers.get(ticker)
            if scaler is None:
                continue

            feat_scaled = scaler.transform(df_t[features].astype(float).fillna(0.0)).astype(
                np.float32
            )
            windows, asof_indices = _build_sliding_windows(feat_scaled, self.global_window)
            if len(windows) == 0:
                continue

            x_batch = torch.tensor(windows, dtype=torch.float32, device=self.device)
            t_batch = torch.full(
                (len(windows),), ticker_id, dtype=torch.long, device=self.device
            )

            with torch.no_grad():
                preds_batch = self.model(t_batch, x_batch).detach().cpu().numpy()

            if preds_batch.ndim == 1:
                preds_batch = preds_batch[:, None]

            target_name = str(getattr(self.cfg, "target_col", "realized_vol_log")).lower()
            preds_realized = np.exp(preds_batch) if "log" in target_name else preds_batch
            window_dates = df_t["date"].to_numpy()[asof_indices]
            realized_matrix = np.column_stack(
                [df_t[f"realized_shift_{h}d"].to_numpy()[asof_indices] for h in horizons]
            )

            valid_mask = ~np.all(np.isnan(realized_matrix), axis=1)
            if np.any(valid_mask):
                preds_all.append(preds_realized[valid_mask])
                actuals_all.append(realized_matrix[valid_mask])
                dates_all.append(window_dates[valid_mask])
                tickers_all.append(np.full(int(np.sum(valid_mask)), ticker))

        if not preds_all:
            return pd.DataFrame()

        df_out = make_forecast_df(
            preds=np.vstack(preds_all),
            actuals=np.vstack(actuals_all),
            dates=np.concatenate(dates_all),
            tickers=np.concatenate(tickers_all),
            horizons=horizons,
            model_name=model_name,
        )
        return df_out.dropna(subset=["realized_vol"]).reset_index(drop=True)

    def predict(self, data: pd.DataFrame | None = None, mode: str | None = None) -> pd.DataFrame:
        """Generate forecasts on the realized volatility scale."""
        _ = mode or self.mode
        raw_horizons = getattr(self.cfg, "horizons", [1])
        horizons = (
            [raw_horizons] if isinstance(raw_horizons, int) else [int(h) for h in raw_horizons]
        )
        model_name = (
            "GlobalVolForecaster"
            if self.method == "global_lstm"
            else ("BaseLSTM" if self.method == "lstm" else self.method.upper())
        )

        if self.method == "lstm":
            preds, actuals = evaluate_baselstm(
                self.model, self._val_loader, self.cfg, device=self.device
            )
            preds = np.asarray(preds)
            actuals = np.asarray(actuals)
            dates = getattr(self._val_loader.dataset, "sample_dates", [None] * len(preds))
            tickers = np.repeat(self.ticker, len(preds))
            is_log_target = "log" in str(getattr(self.cfg, "target_col", "realized_vol")).lower()
            preds_out = np.exp(preds) if is_log_target else preds
            actuals_out = np.exp(actuals) if is_log_target else actuals
            return make_forecast_df(
                preds_out, actuals_out, dates, tickers, horizons, model_name
            )

        if self.method == "global_lstm":
            if data is None:
                raise ValueError("GlobalLSTM requires input DataFrame with multiple tickers.")
            df_out = self._predict_global_sliding(
                data,
                model_name="GlobalVolForecaster",
                horizons=horizons,
                desc="Rolling eval forecasts",
            )
            print(
                f"✅ GlobalVolForecaster realized-aligned evaluation complete ({len(df_out)} rows)."
            )
            return df_out

        if self.method == "volnetx":
            if data is None:
                raise ValueError("VolNetX requires input DataFrame.")
            return self._predict_global_sliding(
                data,
                model_name=model_name,
                horizons=horizons,
                desc="VolNetX Forecasts",
            )

        if self.method in ("garch", "egarch", "gjr"):
            if self.model is None:
                raise RuntimeError("GARCH model not fitted yet. Call .fit() first.")
            ticker = self.ticker
            ret_series = self.data.dropna(subset=["return"]).set_index("date")["return"]

            realized_vol = ret_series.rolling(21).std() * np.sqrt(252)
            rolling_preds = self.model.rolling_forecast(ret_series, refit_every=5)
            df_eval = (
                pd.concat(
                    [
                        rolling_preds.rename("forecast_vol"),
                        realized_vol.rename("realized_vol"),
                    ],
                    axis=1,
                )
                .dropna()
                .reset_index()
            )
            df_eval["asof_date"] = pd.to_datetime(df_eval["date"])
            df_eval["date"] = df_eval["asof_date"] + BDay(1)
            df_eval["ticker"] = ticker
            df_eval["horizon"] = 1
            df_eval["model"] = self.method.upper()

            return df_eval[
                [
                    "asof_date",
                    "date",
                    "ticker",
                    "horizon",
                    "forecast_vol",
                    "realized_vol",
                    "model",
                ]
            ]

        raise ValueError(f"Unknown method: {self.method}")

    # ============================================================
    # Unified Checkpoint Saving
    # ============================================================
    def save(
        self,
        save_dir: str = "models",
        version: str = "latest",
        device: str = "cpu",
        *,
        save_legacy_pickles: bool = False,
    ) -> dict:
        """Save trained neural model in portable ``.meta.json`` + ``.pth`` format.

        Supports ``cpu``, ``cuda``, ``mps``, and ``auto`` devices.
        """
        os.makedirs(save_dir, exist_ok=True)
        resolved = resolve_device(device)
        self.model.to(resolved)
        print(f"💾 Preparing to save model on device: {str(resolved).upper()}")

        model_class = self.model.__class__.__name__.lower()
        if "lstm" in model_class:
            arch_type = "baselstm" if "base" in model_class else "globalvolforecaster"
        else:
            arch_type = model_class

        version_tag = f"{arch_type}_{version}"

        if arch_type in ("globalvolforecaster", "volnetx"):
            extra_feats = list(getattr(self.cfg, "extra_features", None) or [])
            features = ["return", *extra_feats]
            ticker_to_id = getattr(self, "global_ticker_to_id", None)
        elif arch_type == "baselstm":
            features = getattr(self.cfg, "features", None)
            if features is None:
                extra_feats = list(getattr(self.cfg, "extra_features", None) or [])
                features = ["return", *extra_feats] if extra_feats else ["return"]
            ticker_to_id = {getattr(self, "ticker", "TICKER"): 0}
        else:
            features = getattr(self.cfg, "features", ["return"])
            ticker_to_id = {}

        meta = save_checkpoint(
            model=self.model,
            cfg=self.cfg,
            version=version_tag,
            save_dir=save_dir,
            ticker_to_id=ticker_to_id,
            features=features,
            scalers=self.global_scalers,
            save_legacy_pickles=save_legacy_pickles,
        )

        formats = (
            ".meta.json + .pth, .full.pkl, _bundle.pkl"
            if save_legacy_pickles
            else ".meta.json + .pth"
        )
        print(f"\n✅ Model saved successfully in {save_dir}: {version_tag}")
        print(f"   Formats generated: {formats}")
        print(f"   Serialized from device: {str(resolved).upper()}")
        return meta
