"""GlobalVolForecaster: multi-ticker, multi-horizon sequence volatility forecaster."""

from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from volsense_core.models.layers import FeatureDropout
from volsense_core.utils.device import resolve_device, seed_everything
from volsense_core.utils.scalers import TorchStandardScaler as StandardScaler


# ============================================================
# Config Dataclass
# ============================================================
@dataclass
class TrainConfig:
    """Training configuration for :class:`GlobalVolForecaster`."""

    window: int = 30
    horizons: int | list[int] = 1
    stride: int = 2
    val_start: str = "2025-01-01"
    val_end: str | None = None
    val_mode: str = "causal"  # "causal" or "holdout_slice"
    embargo_days: int = 0
    target_col: str = "realized_vol_log"
    extra_features: list[str] | None = None

    # training
    epochs: int = 20
    lr: float = 3e-4
    batch_size: int = 256
    device: str = "cpu"
    seed: int | None = None

    # architecture
    emb_dim: int = 16
    hidden_dim: int = 160
    num_layers: int = 3
    dropout: float = 0.3
    use_layernorm: bool = True
    separate_heads: bool = True
    attention: bool = True
    residual_head: bool = True

    # v3 knobs
    feat_dropout_p: float = 0.1
    variational_dropout_p: float = 0.1
    loss_horizon_weights: list[float] | None = None

    # v4 knobs
    dynamic_window_jitter: int = 0
    grad_clip: float = 1.0

    cosine_schedule: bool = True
    cosine_restarts: bool = True
    oversample_high_vol: bool = False  # kept for compat; not used by default

    # EMA
    use_ema: bool = True
    ema_decay: float = 0.995

    # early stop
    early_stop: bool = True
    patience: int = 7
    min_delta: float = 0.0

    # dataloader
    num_workers: int = 0
    pin_memory: bool = False

    def __post_init__(self) -> None:
        if isinstance(self.horizons, int):
            self.horizons = [int(self.horizons)]
        else:
            self.horizons = [int(h) for h in self.horizons]


# ============================================================
# Utility modules (FeatureDropout imported from layers.py)
# ============================================================
class VariationalInputDropout(nn.Module):
    """Variational (recurrent) dropout on inputs — same mask across time."""

    def __init__(self, p: float) -> None:
        super().__init__()
        self.p = float(p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.p <= 0:
            return x
        batch_size, _, n_features = x.shape
        mask = torch.empty(
            batch_size, 1, n_features, device=x.device, dtype=x.dtype
        ).bernoulli_(1.0 - self.p)
        return x * mask


# ============================================================
# GlobalVolForecaster Model
# ============================================================
class GlobalVolForecaster(nn.Module):
    """Global sequence model for multi-ticker, multi-horizon volatility forecasting."""

    def __init__(
        self,
        n_tickers: int,
        window: int,
        n_horizons: int | list[int],
        emb_dim: int = 16,
        hidden_dim: int = 160,
        num_layers: int = 3,
        dropout: float = 0.3,
        attention: bool = True,
        residual_head: bool = True,
        input_size: int | None = None,
        use_layernorm: bool = True,
        separate_heads: bool = True,
        feat_dropout_p: float = 0.1,
        variational_dropout_p: float = 0.1,
    ) -> None:
        super().__init__()
        self.n_tickers = int(n_tickers)
        self.window = int(window)
        self.emb_dim = int(emb_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.dropout = float(dropout)
        self.input_size = int(input_size) if input_size is not None else 1
        self.attention_enabled = bool(attention)
        self.attention = bool(attention)
        self.residual_head = bool(residual_head)
        self.use_layernorm = bool(use_layernorm)
        self.separate_heads = bool(separate_heads)
        self.feat_dropout_p = float(feat_dropout_p)
        self.variational_dropout_p = float(variational_dropout_p)

        # Input regularizers
        self.feat_do = FeatureDropout(self.feat_dropout_p)
        self.var_do = VariationalInputDropout(self.variational_dropout_p)

        # Ticker embedding
        self.tok = nn.Embedding(self.n_tickers, self.emb_dim)

        # LSTM backbone
        self.lstm = nn.LSTM(
            input_size=self.input_size + self.emb_dim,
            hidden_size=self.hidden_dim,
            num_layers=self.num_layers,
            dropout=self.dropout if self.num_layers > 1 else 0.0,
            batch_first=True,
        )

        # Optional temporal attention
        if self.attention_enabled:
            num_heads = 4 if self.hidden_dim % 4 == 0 else (2 if self.hidden_dim % 2 == 0 else 1)
            self.attn = nn.MultiheadAttention(
                embed_dim=self.hidden_dim,
                num_heads=num_heads,
                dropout=self.dropout,
                batch_first=True,
            )

        self.ln = nn.LayerNorm(self.hidden_dim) if self.use_layernorm else nn.Identity()

        # Horizons
        if isinstance(n_horizons, (list, tuple)):
            self.horizons = [int(h) for h in n_horizons]
            self.n_horizons = len(self.horizons)
        else:
            self.n_horizons = int(n_horizons)
            self.horizons = list(range(1, self.n_horizons + 1))

        # Decoders
        head_hidden = max(1, self.hidden_dim // 2)
        if self.separate_heads and self.n_horizons > 1:
            self.heads = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.Linear(self.hidden_dim, head_hidden),
                        nn.ReLU(),
                        nn.Dropout(self.dropout),
                        nn.Linear(head_hidden, 1),
                    )
                    for _ in range(self.n_horizons)
                ]
            )
        else:
            self.head = nn.Sequential(
                nn.Linear(self.hidden_dim, head_hidden),
                nn.ReLU(),
                nn.Dropout(self.dropout),
                nn.Linear(head_hidden, self.n_horizons),
            )

        if self.residual_head:
            self.residual = nn.Linear(self.hidden_dim, self.n_horizons)

    def forward(self, tkr_id: torch.Tensor, X: torch.Tensor) -> torch.Tensor:
        if X.ndim == 2:
            X = X.unsqueeze(1)

        batch_size, seq_len, _ = X.shape
        X = self.feat_do(X)
        X = self.var_do(X)

        emb = self.tok(tkr_id).unsqueeze(1).expand(batch_size, seq_len, -1)
        X = torch.cat([X, emb], dim=-1)

        out, _ = self.lstm(X)
        if self.attention_enabled:
            out, _ = self.attn(out, out, out)
        out = self.ln(out)

        last = out[:, -1, :]

        if self.separate_heads and self.n_horizons > 1:
            ys = [head(last) for head in self.heads]
            yhat = torch.cat(ys, dim=-1)
        else:
            yhat = self.head(last)

        if self.residual_head:
            yhat = yhat + self.residual(last)

        return yhat.squeeze(-1) if self.n_horizons == 1 else yhat


# ============================================================
# Dataset Builder (strict train-only per-ticker feature scaling)
# ============================================================
def _compute_split_masks(
    dates: pd.Series,
    val_start: str,
    val_end: str | None = None,
    val_mode: str = "causal",
    embargo_days: int = 0,
) -> tuple[pd.Series, pd.Series]:
    """Compute boolean ``(train_mask, val_mask)`` respecting mode and embargo."""
    ts_start = pd.to_datetime(val_start)
    ts_end = pd.to_datetime(val_end) if val_end is not None else None
    embargo = max(0, int(embargo_days))
    mode = str(val_mode).strip().lower()

    if ts_end is None:
        val_mask = dates >= ts_start
        train_cutoff = ts_start - pd.Timedelta(days=embargo) if embargo > 0 else ts_start
        train_mask = dates < train_cutoff
        return train_mask, val_mask

    val_mask = (dates >= ts_start) & (dates < ts_end)
    if mode == "holdout_slice":
        if embargo > 0:
            lo = ts_start - pd.Timedelta(days=embargo)
            hi = ts_end + pd.Timedelta(days=embargo)
            excl_mask = (dates >= lo) & (dates < hi)
        else:
            excl_mask = val_mask
        train_mask = ~excl_mask
        return train_mask, val_mask

    # causal mode with bounded [val_start, val_end)
    train_cutoff = ts_start - pd.Timedelta(days=embargo) if embargo > 0 else ts_start
    train_mask = dates < train_cutoff
    return train_mask, val_mask


def build_global_splits(df: pd.DataFrame, cfg: TrainConfig):
    """Build temporal train/val splits and fit per-ticker scalers strictly on train rows.

    Splitting happens *before* scaler fitting so validation observations never influence
    ``scaler.mean_`` or ``scaler.std_`` (eliminating look-ahead leakage).
    """
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["ticker", "date"]).reset_index(drop=True)

    required = ["date", "ticker", cfg.target_col, "return"]
    for col in required:
        if col not in df.columns:
            raise KeyError(f"Missing required column: {col}")

    features = ["return"] + list(cfg.extra_features or [])
    for col in features:
        if col not in df.columns:
            raise KeyError(f"Missing required feature column: {col}")

    val_end = getattr(cfg, "val_end", None)
    val_mode = getattr(cfg, "val_mode", "causal")
    embargo = int(getattr(cfg, "embargo_days", 0))
    train_mask, val_mask = _compute_split_masks(
        df["date"],
        val_start=cfg.val_start,
        val_end=val_end,
        val_mode=val_mode,
        embargo_days=embargo,
    )

    all_tickers = sorted(df["ticker"].unique())
    scalers: dict[str, StandardScaler] = {}
    train_parts: list[pd.DataFrame] = []
    val_parts: list[pd.DataFrame] = []

    for ticker in all_tickers:
        t_mask = df["ticker"] == ticker
        sub_train = df.loc[t_mask & train_mask].copy()
        sub_val = df.loc[t_mask & val_mask].copy()
        if sub_train.empty:
            # Never fit scalers on validation rows; skip tickers absent from training history.
            continue

        scaler = StandardScaler()
        train_feat_df = sub_train[features].astype(float).fillna(0.0)
        sub_train[features] = scaler.fit_transform(train_feat_df)
        scalers[ticker] = scaler
        train_parts.append(sub_train)

        if not sub_val.empty:
            val_feat_df = sub_val[features].astype(float).fillna(0.0)
            sub_val[features] = scaler.transform(val_feat_df)
            val_parts.append(sub_val)

    valid_tickers = sorted(scalers.keys())
    ticker_to_id = {t: i for i, t in enumerate(valid_tickers)}

    ts_start = pd.to_datetime(cfg.val_start)
    if train_parts:
        train_df = pd.concat(train_parts, ignore_index=True)
        train_df["ticker_id"] = train_df["ticker"].map(ticker_to_id)
        # Segment ID prevents windows from stitching across the holdout_slice + embargo gap
        train_df["_segment_id"] = (train_df["date"] >= ts_start).astype(np.int64)
    else:
        train_df = pd.DataFrame(columns=[*df.columns, "ticker_id", "_segment_id"])

    if val_parts:
        val_df = pd.concat(val_parts, ignore_index=True)
        val_df["ticker_id"] = val_df["ticker"].map(ticker_to_id)
        val_df["_segment_id"] = 0
    else:
        val_df = pd.DataFrame(columns=[*df.columns, "ticker_id", "_segment_id"])

    class GlobalVolDataset(torch.utils.data.Dataset):
        def __init__(self, split_df: pd.DataFrame, split_cfg: TrainConfig, is_train: bool) -> None:
            self.df = split_df
            self.cfg = split_cfg
            self.is_train = is_train
            self.groups: dict[tuple[int, int], pd.DataFrame] = {
                (int(tid), int(seg)): g.sort_values("date").reset_index(drop=True)
                for (tid, seg), g in split_df.groupby(["ticker_id", "_segment_id"])
            }
            self.samples: list[tuple[int, int, int]] = []
            h_max = (
                max(split_cfg.horizons)
                if isinstance(split_cfg.horizons, (list, tuple))
                else int(split_cfg.horizons)
            )
            for (tid, seg), g in self.groups.items():
                limit = len(g) - split_cfg.window - h_max + 1
                if limit <= 0:
                    continue
                for start_idx in range(0, limit, split_cfg.stride):
                    self.samples.append((tid, seg, start_idx))

        def __len__(self) -> int:
            return len(self.samples)

        def __getitem__(self, idx: int):
            tid, seg, start = self.samples[idx]
            g = self.groups[(tid, seg)]
            horizons_list = (
                [int(self.cfg.horizons)]
                if isinstance(self.cfg.horizons, int)
                else [int(h) for h in self.cfg.horizons]
            )
            h_max = max(horizons_list)

            w_len = self.cfg.window
            if self.is_train and getattr(self.cfg, "dynamic_window_jitter", 0) > 0:
                jitter = int(self.cfg.dynamic_window_jitter)
                max_delta = min(jitter, len(g) - h_max - start - self.cfg.window)
                delta = np.random.randint(-jitter, max(max_delta, 0) + 1)
                w_len = max(1, min(self.cfg.window + int(delta), len(g) - h_max - start))

            feats = ["return"] + list(self.cfg.extra_features or [])
            x_df = g.iloc[start : start + w_len][feats]

            y_vals = [g.iloc[start + w_len + h - 1][self.cfg.target_col] for h in horizons_list]

            x_tensor = torch.tensor(x_df.to_numpy(dtype=np.float32), dtype=torch.float32)
            # Causal left-padding preserves the most recent observations at timestep -1
            if x_tensor.shape[0] < self.cfg.window:
                pad = torch.zeros(
                    self.cfg.window - x_tensor.shape[0], x_tensor.shape[1], dtype=torch.float32
                )
                x_tensor = torch.cat([pad, x_tensor], dim=0)
            elif x_tensor.shape[0] > self.cfg.window:
                x_tensor = x_tensor[-self.cfg.window :]

            y_tensor = torch.tensor(y_vals, dtype=torch.float32)
            y_tensor = torch.nan_to_num(y_tensor, nan=0.0)

            return torch.tensor(tid, dtype=torch.long), x_tensor, y_tensor

    train_ds = GlobalVolDataset(train_df, cfg, is_train=True)
    val_ds = GlobalVolDataset(val_df, cfg, is_train=False)
    return train_ds, val_ds, ticker_to_id, scalers


# ============================================================
# EMA helper
# ============================================================
def clone_model_like(model: nn.Module) -> nn.Module:
    """Create a non-trainable copy of a model for EMA tracking."""
    ema = type(model)(**model._init_args) if hasattr(model, "_init_args") else copy.deepcopy(model)
    for param in ema.parameters():
        param.requires_grad_(False)
    return ema


def update_ema(ema: nn.Module, model: nn.Module, decay: float) -> None:
    """Update EMA model weights and buffers in-place from a source model."""
    with torch.no_grad():
        for (_, p_e), (_, p_m) in zip(
            ema.named_parameters(), model.named_parameters(), strict=True
        ):
            p_e.data.mul_(decay).add_(p_m.data, alpha=1.0 - decay)
        for (_, b_e), (_, b_m) in zip(
            ema.named_buffers(), model.named_buffers(), strict=True
        ):
            b_e.data.copy_(b_m.data)


# ============================================================
# Training Loop
# ============================================================
def train_global_model(df: pd.DataFrame, cfg: TrainConfig):
    """Train :class:`GlobalVolForecaster` end-to-end and return artifacts."""
    if cfg.seed is not None:
        seed_everything(cfg.seed)

    device = resolve_device(cfg.device)
    train_ds, val_ds, ticker_to_id, scalers = build_global_splits(df, cfg)
    if len(train_ds) == 0:
        raise ValueError("No training windows could be constructed for GlobalVolForecaster.")

    features = ["return"] + list(cfg.extra_features or [])
    init_args = {
        "n_tickers": len(ticker_to_id),
        "window": cfg.window,
        "n_horizons": cfg.horizons,
        "emb_dim": cfg.emb_dim,
        "hidden_dim": cfg.hidden_dim,
        "num_layers": cfg.num_layers,
        "dropout": cfg.dropout,
        "attention": cfg.attention,
        "residual_head": cfg.residual_head,
        "input_size": len(features),
        "use_layernorm": cfg.use_layernorm,
        "separate_heads": cfg.separate_heads,
        "feat_dropout_p": cfg.feat_dropout_p,
        "variational_dropout_p": cfg.variational_dropout_p,
    }
    model = GlobalVolForecaster(**init_args)
    model._init_args = init_args
    model.to(device)

    effective_pin_memory = bool(cfg.pin_memory and device.type == "cuda")
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=effective_pin_memory,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=effective_pin_memory,
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)

    if cfg.cosine_schedule and cfg.cosine_restarts:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer, T_0=max(2, cfg.epochs // 4), eta_min=1e-6
        )
    elif cfg.cosine_schedule:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, cfg.epochs), eta_min=1e-6
        )
    else:
        scheduler = None

    def mh_mse(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if pred.ndim == 1 or pred.shape[-1] == 1:
            return torch.mean((pred - target.squeeze(-1)) ** 2)
        if cfg.loss_horizon_weights is None:
            return torch.mean((pred - target) ** 2)
        w = torch.tensor(cfg.loss_horizon_weights, device=pred.device, dtype=pred.dtype)
        return torch.mean(((pred - target) ** 2) * w)

    ema_model = clone_model_like(model) if cfg.use_ema else None
    if ema_model is not None:
        ema_model.load_state_dict(model.state_dict())
        ema_model.to(device)

    best_val = float("inf")
    best_sd: dict[str, torch.Tensor] | None = None
    last_best_candidate: nn.Module = model
    patience_left = cfg.patience
    has_val = len(val_ds) > 0

    history: dict[str, list[float]] = {"train": [], "val": []}
    print(f"\n🚀 Training GlobalVolForecaster on {len(ticker_to_id)} tickers ({device})...\n")

    def _eval(candidate: nn.Module) -> float:
        candidate.eval()
        total_loss = 0.0
        with torch.no_grad():
            for t_id, x_batch, y_batch in val_loader:
                t_id = t_id.to(device)
                x_batch = x_batch.to(device)
                y_batch = y_batch.to(device)
                yhat = candidate(t_id, x_batch)
                total_loss += mh_mse(yhat, y_batch).item() * len(t_id)
        return total_loss / max(1, len(val_ds))

    for ep in range(1, cfg.epochs + 1):
        model.train()
        train_loss = 0.0
        for t_id, x_batch, y_batch in train_loader:
            t_id = t_id.to(device)
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)
            optimizer.zero_grad()
            yhat = model(t_id, x_batch)
            loss = mh_mse(yhat, y_batch)
            loss.backward()
            if cfg.grad_clip:
                nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()
            if ema_model is not None:
                update_ema(ema_model, model, cfg.ema_decay)
            train_loss += loss.item() * len(t_id)
        train_loss /= len(train_ds)

        if has_val:
            raw_val_loss = _eval(model)
            val_loss = raw_val_loss
            best_candidate: nn.Module = model
            if ema_model is not None:
                ema_val_loss = _eval(ema_model)
                if ema_val_loss <= raw_val_loss:
                    val_loss = ema_val_loss
                    best_candidate = ema_model
        else:
            val_loss = train_loss
            best_candidate = ema_model if ema_model is not None else model
        last_best_candidate = best_candidate

        if scheduler is not None:
            if isinstance(scheduler, torch.optim.lr_scheduler.CosineAnnealingWarmRestarts):
                scheduler.step(ep - 1)
            else:
                scheduler.step()
        cur_lr = optimizer.param_groups[0]["lr"]

        print(
            f"Epoch {ep}/{cfg.epochs} | LR: {cur_lr:.4e} | "
            f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}"
        )
        history["train"].append(train_loss)
        history["val"].append(val_loss)

        if cfg.early_stop and has_val:
            if val_loss + cfg.min_delta < best_val:
                best_val = val_loss
                # Snapshot whichever model (EMA vs current) actually achieved best val_loss
                best_sd = {
                    k: v.detach().cpu().clone() for k, v in best_candidate.state_dict().items()
                }
                patience_left = cfg.patience
            else:
                patience_left -= 1
                if patience_left <= 0:
                    print("⏹️  Early stopping.")
                    break

    if best_sd is not None:
        print(f"🔙 Restoring best model weights (Loss: {best_val:.5f})...")
        model.load_state_dict(best_sd)
        model.to(device)
    elif last_best_candidate is not model:
        model.load_state_dict(last_best_candidate.state_dict())
        model.to(device)

    print(f"\n✅ Training complete with feature set: {features}\n")
    return model, history, val_loader, ticker_to_id, scalers, features


# ============================================================
# Helper Utilities for Inference and Checkpointing
# ============================================================
def make_last_windows(df: pd.DataFrame, window: int) -> pd.DataFrame:
    """Extract the last ``window`` timesteps per ticker for inference."""
    df = df.copy().sort_values(["ticker", "date"])
    last_windows = []
    for ticker, group in df.groupby("ticker"):
        tail = group.tail(window).copy()
        tail["ticker"] = ticker
        last_windows.append(tail)
    return pd.concat(last_windows, ignore_index=True)


def _resolve_horizon_labels(
    n_outputs: int,
    horizons: int | list[int] | tuple[int, ...] | None,
    model: nn.Module,
) -> list[int]:
    """Resolve explicit horizon labels matching the model's output vector."""
    if horizons is not None:
        labels = [horizons] if isinstance(horizons, int) else [int(h) for h in horizons]
    else:
        model_horizons = getattr(model, "horizons", None)
        if isinstance(model_horizons, (list, tuple)) and len(model_horizons) == n_outputs:
            labels = [int(h) for h in model_horizons]
        else:
            labels = list(range(1, n_outputs + 1))

    if len(labels) != n_outputs:
        raise ValueError(
            f"Horizon label count ({len(labels)}) does not match model outputs ({n_outputs})."
        )
    return labels


def predict_next_day(
    model: nn.Module,
    df_last_windows: pd.DataFrame,
    ticker_to_id: dict[str, int],
    scalers: dict[str, StandardScaler],
    window: int,
    device: str = "cpu",
    show_progress: bool = True,
    horizons: int | list[int] | tuple[int, ...] | None = None,
) -> pd.DataFrame:
    """Predict next-day (multi-horizon) volatility for each ticker using the latest window."""
    resolved_device = resolve_device(device)
    model.to(resolved_device)
    model.eval()
    preds: list[dict[str, object]] = []

    iterator = tqdm(
        df_last_windows.groupby("ticker"),
        desc="Predicting next-day vols",
        disable=not show_progress,
    )

    for ticker, group in iterator:
        if ticker not in ticker_to_id:
            print(f"⚠️ Skipping {ticker}: not found in training ticker map.")
            continue
        if ticker not in scalers:
            print(f"⚠️ Skipping {ticker}: no fitted scaler found.")
            continue

        g = group.copy()
        t_id = torch.tensor([ticker_to_id[ticker]], dtype=torch.long, device=resolved_device)
        scaler = scalers[ticker]

        fitted_feats = list(getattr(scaler, "feature_names_in_", None) or [])
        current_feats = list(g.columns)

        if fitted_feats:
            missing = [f for f in fitted_feats if f not in current_feats]
            extra = [f for f in current_feats if f not in fitted_feats]
            if missing:
                print(f"⚠️ Missing features for {ticker}: {missing} (filled with zeros)")
                for feat in missing:
                    g[feat] = 0.0
            if extra:
                g = g.drop(columns=extra, errors="ignore")
            g = g[fitted_feats]
        else:
            print(f"⚠️ Scaler for {ticker} has no feature_names_in_; using numeric columns only.")
            g = g.select_dtypes(include=np.number)

        g_num = g.select_dtypes(include=np.number).copy()

        if fitted_feats:
            g_num = g_num.reindex(columns=fitted_feats, fill_value=0.0)
        else:
            expected_len = None
            if getattr(scaler, "mean_", None) is not None:
                try:
                    expected_len = int(scaler.mean_.shape[1])
                except Exception:
                    expected_len = None

            if expected_len is not None and g_num.shape[1] != expected_len:
                print(
                    f"⚠️ scaler dim ({expected_len}) != numeric cols ({g_num.shape[1]}). "
                    "Trimming/padding numeric inputs to match."
                )
                if g_num.shape[1] > expected_len:
                    g_num = g_num.iloc[:, :expected_len]
                else:
                    for pad_idx in range(expected_len - g_num.shape[1]):
                        g_num[f"_pad_{pad_idx}"] = 0.0

        x_scaled = scaler.transform(g_num.fillna(0.0))
        x_tensor = torch.tensor(x_scaled, dtype=torch.float32, device=resolved_device).unsqueeze(0)

        with torch.no_grad():
            yhat = model(t_id, x_tensor)

        yhat_np = np.atleast_1d(yhat.detach().cpu().numpy().flatten())
        horizon_labels = _resolve_horizon_labels(len(yhat_np), horizons, model)

        for horizon_label, val in zip(horizon_labels, yhat_np, strict=True):
            preds.append(
                {
                    "ticker": ticker,
                    "horizon": horizon_label,
                    "forecast_vol_scaled": float(val),
                }
            )

    if not preds:
        return pd.DataFrame(columns=["ticker", "horizon", "forecast_vol_scaled"])
    return pd.DataFrame(preds)
