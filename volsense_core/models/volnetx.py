"""VolNetX: LSTM + Gated Feature Attention + Transformer hybrid volatility forecaster."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from volsense_core.models.layers import FeatureDropout
from volsense_core.utils.device import resolve_device, seed_everything
from volsense_core.utils.scalers import TorchStandardScaler


# --------------------------------------------------------------------
# Config
# --------------------------------------------------------------------
@dataclass
class VolNetXConfig:
    """Configuration for :class:`VolNetX` training and data splitting."""

    window: int = 65
    horizons: list[int] = field(default_factory=lambda: [1, 5, 10])
    input_size: int = 16
    hidden_dim: int = 128
    emb_dim: int = 16
    num_layers: int = 2
    dropout: float = 0.25
    feat_dropout: float = 0.1

    use_transformer: bool = True
    use_ticker_embedding: bool = True
    use_feature_attention: bool = True
    separate_heads: bool = True
    use_layernorm: bool = True

    loss_horizon_weights: list[float] | tuple[float, ...] | None = None
    device: str = "cpu"
    seed: int | None = None
    early_stop: bool = True
    patience: int = 15
    lr: float = 3e-4
    cosine_schedule: bool = True
    grad_clip: float = 0.5
    weight_decay: float = 1e-3
    loss_type: str = "mse"  # 'mse' or 'huber'
    batch_size: int = 128
    epochs: int = 50

    val_mode: str = "causal"  # 'causal' or 'holdout_slice'
    val_start: str | None = None
    val_end: str | None = None
    embargo_days: int = 30
    target_col: str = "realized_vol_log"
    extra_features: list[str] | None = None


# --------------------------------------------------------------------
# Model Architecture
# --------------------------------------------------------------------
class VolNetX(nn.Module):
    """Hybrid LSTM + Gated Feature Attention + Transformer Encoder forecaster."""

    def __init__(
        self,
        n_tickers: int,
        window: int,
        input_size: int,
        horizons: list[int] | tuple[int, ...],
        hidden_dim: int = 128,
        emb_dim: int = 16,
        num_layers: int = 2,
        dropout: float = 0.25,
        feat_dropout: float = 0.1,
        use_transformer: bool = True,
        use_ticker_embedding: bool = True,
        use_feature_attention: bool = True,
        separate_heads: bool = True,
        use_layernorm: bool = True,
    ) -> None:
        super().__init__()
        self.n_tickers = int(n_tickers)
        self.window = int(window)
        self.input_size = int(input_size)
        self.horizons = [int(h) for h in horizons]
        self.hidden_dim = int(hidden_dim)
        self.emb_dim = int(emb_dim)
        self.num_layers = int(num_layers)
        self.dropout = float(dropout)
        self.feat_dropout = float(feat_dropout)
        self.use_ticker_embedding = bool(use_ticker_embedding)
        self.use_feature_attention = bool(use_feature_attention)
        self.separate_heads = bool(separate_heads)
        self.use_transformer = bool(use_transformer)
        self.use_layernorm = bool(use_layernorm)

        # 1. Shared Feature Regularization
        self.feat_do = FeatureDropout(self.feat_dropout)

        # 2. Embeddings
        self.emb = (
            nn.Embedding(self.n_tickers, self.emb_dim) if self.use_ticker_embedding else None
        )
        final_input_dim = self.input_size + (self.emb_dim if self.use_ticker_embedding else 0)

        # 3. Gated Feature Selection
        if self.use_feature_attention:
            self.feat_gate = nn.Sequential(
                nn.Linear(final_input_dim, final_input_dim),
                nn.Sigmoid(),
            )

        # 4. LSTM Backbone
        self.lstm = nn.LSTM(
            input_size=final_input_dim,
            hidden_size=self.hidden_dim,
            num_layers=self.num_layers,
            dropout=self.dropout if self.num_layers > 1 else 0.0,
            batch_first=True,
        )

        # 5. Transformer Context
        if self.use_transformer:
            nhead = 4 if self.hidden_dim % 4 == 0 else (2 if self.hidden_dim % 2 == 0 else 1)
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=self.hidden_dim,
                nhead=nhead,
                dim_feedforward=self.hidden_dim * 4,
                dropout=self.dropout,
                batch_first=True,
                norm_first=True,
            )
            self.transformer = nn.TransformerEncoder(
                encoder_layer, num_layers=1, enable_nested_tensor=False
            )

        self.ln = nn.LayerNorm(self.hidden_dim) if self.use_layernorm else nn.Identity()

        # 6. Heads
        out_dim = len(self.horizons)
        head_hidden = max(1, self.hidden_dim // 2)
        if self.separate_heads:
            self.heads = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.Linear(self.hidden_dim, head_hidden),
                        nn.ReLU(),
                        nn.Dropout(self.dropout),
                        nn.Linear(head_hidden, 1),
                    )
                    for _ in self.horizons
                ]
            )
        else:
            self.head = nn.Sequential(
                nn.Linear(self.hidden_dim, head_hidden),
                nn.ReLU(),
                nn.Dropout(self.dropout),
                nn.Linear(head_hidden, out_dim),
            )

        # 7. Residual Highway
        self.residual_head = nn.Linear(self.hidden_dim, out_dim)

    def forward(self, tidx: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        x = self.feat_do(x)

        if self.use_ticker_embedding and self.emb is not None:
            emb = self.emb(tidx).unsqueeze(1).expand(-1, x.size(1), -1)
            x = torch.cat([x, emb], dim=-1)

        if self.use_feature_attention:
            gate = self.feat_gate(x)
            x = x * gate

        x, _ = self.lstm(x)

        if hasattr(self, "transformer"):
            x = self.transformer(x)

        last_step = self.ln(x[:, -1, :])

        if self.separate_heads:
            y_nonlinear = torch.cat([h(last_step) for h in self.heads], dim=-1)
        else:
            y_nonlinear = self.head(last_step)

        y_residual = self.residual_head(last_step)
        return y_nonlinear + y_residual


# --------------------------------------------------------------------
# Split Assignment (honors val_start, val_end, val_mode, embargo_days)
# --------------------------------------------------------------------
def _assign_volnetx_splits(dates: pd.Series, config: VolNetXConfig | None) -> pd.Series:
    """Assign integer split codes: ``0`` = train, ``1`` = val, ``-1`` = embargo/excluded."""
    splits = pd.Series(0, index=dates.index, dtype=np.int64)
    if config is None or not config.val_start:
        return splits

    val_start = pd.to_datetime(config.val_start)
    val_end = pd.to_datetime(config.val_end) if config.val_end else None
    val_mode = str(getattr(config, "val_mode", "causal")).strip().lower()
    embargo_days = max(0, int(getattr(config, "embargo_days", 0)))

    val_mask = (
        (dates >= val_start) & (dates < val_end) if val_end is not None else (dates >= val_start)
    )

    if val_mode == "holdout_slice":
        if embargo_days > 0:
            lo = val_start - pd.Timedelta(days=embargo_days)
            if val_end is not None:
                hi = val_end + pd.Timedelta(days=embargo_days)
                embargo_mask = (dates >= lo) & (dates < hi) & (~val_mask)
            else:
                embargo_mask = (dates >= lo) & (~val_mask)
            splits.loc[embargo_mask] = -1
        splits.loc[val_mask] = 1
        return splits

    # Default "causal" mode: train strictly before val_start - embargo_days;
    # dates inside [val_start - embargo_days, val_start) or >= val_end are excluded (-1).
    if embargo_days > 0:
        embargo_lo = val_start - pd.Timedelta(days=embargo_days)
        splits.loc[(dates >= embargo_lo) & (dates < val_start)] = -1
    if val_end is not None:
        splits.loc[dates >= val_end] = -1
    splits.loc[val_mask] = 1
    return splits


# --------------------------------------------------------------------
# Dataset Preparation (Per-Ticker Train-Only Scaling + Embargo Masking)
# --------------------------------------------------------------------
def build_volnetx_dataset(
    df: pd.DataFrame,
    features: list[str],
    target_col: str | None = None,
    config: VolNetXConfig | None = None,
    scaler: dict[str, TorchStandardScaler] | None = None,
) -> tuple[
    dict[str, int],
    DataLoader | None,
    DataLoader | None,
    TensorDataset | None,
    TensorDataset | None,
    dict[str, TorchStandardScaler],
]:
    """Build per-ticker scaled VolNetX datasets honoring split mode and embargo windows."""
    window = config.window if config else 65
    horizons = list(config.horizons) if config else [1, 5, 10]
    batch_size = config.batch_size if config else 128
    resolved_target = target_col or (config.target_col if config else "realized_vol_log")

    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["ticker", "date"]).reset_index(drop=True)
    df["split"] = _assign_volnetx_splits(df["date"], config)

    all_tickers = sorted(df["ticker"].unique().tolist())

    # Fit per-ticker scalers strictly on training rows (split == 0)
    if scaler is None:
        print("   ⚖️ Fitting PER-TICKER scalers (Train split only)...")
        scaler = {}
        for ticker in all_tickers:
            train_subset = df[(df["ticker"] == ticker) & (df["split"] == 0)][features]
            if train_subset.empty:
                continue
            t_scaler = TorchStandardScaler()
            t_scaler.fit(train_subset.astype(float).fillna(0.0))
            scaler[ticker] = t_scaler

    valid_tickers = [t for t in all_tickers if t in scaler]
    ticker_to_id = {t: i for i, t in enumerate(valid_tickers)}

    scaled_dfs = []
    for ticker in valid_tickers:
        sub_df = df[df["ticker"] == ticker].copy()
        sub_df[features] = scaler[ticker].transform(sub_df[features].astype(float).fillna(0.0))
        scaled_dfs.append(sub_df)

    if not scaled_dfs:
        return {}, None, None, None, None, scaler

    df_scaled = pd.concat(scaled_dfs, ignore_index=True).sort_values(["ticker", "date"])

    train_x, train_y, train_t = [], [], []
    val_x, val_y, val_t = [], [], []
    max_h = max(horizons)

    for ticker in valid_tickers:
        g = df_scaled[df_scaled["ticker"] == ticker].reset_index(drop=True)
        if len(g) < window + max_h:
            continue

        x_arr = g[features].to_numpy(dtype=np.float32)
        y_arr = g[resolved_target].to_numpy(dtype=np.float32)
        split_arr = g["split"].to_numpy(dtype=np.int64)

        valid_indices = np.arange(window, len(g) - max_h + 1)
        if len(valid_indices) == 0:
            continue

        # sliding_window_view over axis=0 produces shape (N_win, F, W) -> transpose to (N_win, W, F)
        raw_windows = np.lib.stride_tricks.sliding_window_view(x_arr, window, axis=0)
        x_windows = np.swapaxes(raw_windows[valid_indices - window], 1, 2)
        split_windows = np.lib.stride_tricks.sliding_window_view(split_arr, window, axis=0)[
            valid_indices - window
        ]

        y_targets = np.stack([y_arr[valid_indices + h - 1] for h in horizons], axis=1)
        target_splits = np.stack([split_arr[valid_indices + h - 1] for h in horizons], axis=1)
        t_ids = np.full(len(valid_indices), ticker_to_id[ticker], dtype=np.int64)

        finite_targets = np.all(np.isfinite(y_targets), axis=1)
        # Training samples: all inputs and horizon targets strictly in train (0), finite targets
        is_train = (
            np.all(target_splits == 0, axis=1)
            & np.all(split_windows == 0, axis=1)
            & finite_targets
        )
        # Validation samples: all horizon targets strictly inside validation (1), finite targets
        is_val = np.all(target_splits == 1, axis=1) & finite_targets

        if np.any(is_train):
            train_x.append(x_windows[is_train])
            train_y.append(y_targets[is_train])
            train_t.append(t_ids[is_train])
        if np.any(is_val):
            val_x.append(x_windows[is_val])
            val_y.append(y_targets[is_val])
            val_t.append(t_ids[is_val])

    def _to_tensor_dataset(
        x_list: list[np.ndarray], y_list: list[np.ndarray], t_list: list[np.ndarray]
    ) -> TensorDataset | None:
        if not x_list:
            return None
        x_cat = torch.tensor(np.ascontiguousarray(np.concatenate(x_list)), dtype=torch.float32)
        y_cat = torch.tensor(np.ascontiguousarray(np.concatenate(y_list)), dtype=torch.float32)
        t_cat = torch.tensor(np.ascontiguousarray(np.concatenate(t_list)), dtype=torch.long)
        return TensorDataset(x_cat, t_cat, y_cat)

    train_ds = _to_tensor_dataset(train_x, train_y, train_t)
    val_ds = _to_tensor_dataset(val_x, val_y, val_t)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True) if train_ds else None
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False) if val_ds else None

    return ticker_to_id, train_loader, val_loader, train_ds, val_ds, scaler


def train_volnetx(
    config: VolNetXConfig,
    train_loader: DataLoader,
    val_loader: DataLoader | None,
    n_tickers: int,
) -> VolNetX:
    """Train :class:`VolNetX` with optional cosine scheduling, Huber/MSE loss, and early stop."""
    if config.seed is not None:
        seed_everything(config.seed)

    if train_loader is None:
        raise ValueError("train_loader is None; no training samples were generated for VolNetX.")

    device = resolve_device(config.device)

    n_horizons = len(config.horizons)
    if config.loss_horizon_weights is None:
        horizon_weights = [1.0 / n_horizons] * n_horizons
    else:
        horizon_weights = [float(w) for w in config.loss_horizon_weights]
        if len(horizon_weights) != n_horizons:
            raise ValueError(
                f"loss_horizon_weights length ({len(horizon_weights)}) must match "
                f"horizons length ({n_horizons})."
            )

    model = VolNetX(
        n_tickers=n_tickers,
        window=config.window,
        input_size=config.input_size,
        horizons=config.horizons,
        hidden_dim=config.hidden_dim,
        emb_dim=config.emb_dim,
        num_layers=config.num_layers,
        dropout=config.dropout,
        feat_dropout=config.feat_dropout,
        use_transformer=config.use_transformer,
        use_ticker_embedding=config.use_ticker_embedding,
        use_feature_attention=config.use_feature_attention,
        separate_heads=config.separate_heads,
        use_layernorm=config.use_layernorm,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.lr, weight_decay=config.weight_decay
    )

    scheduler = None
    if getattr(config, "cosine_schedule", False):
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, config.epochs), eta_min=1e-6
        )

    loss_type = getattr(config, "loss_type", "mse").lower()
    criterion: nn.Module = (
        nn.HuberLoss(delta=1.0, reduction="none")
        if loss_type == "huber"
        else nn.MSELoss(reduction="none")
    )

    best_val_loss = float("inf")
    patience_counter = 0
    best_model_state: dict[str, torch.Tensor] | None = None

    for epoch in range(config.epochs):
        model.train()
        train_losses: list[float] = []
        for x, tidx, y in train_loader:
            x, tidx, y = x.to(device), tidx.to(device), y.to(device)
            optimizer.zero_grad()
            preds = model(tidx, x)
            loss = torch.zeros((), device=device, dtype=preds.dtype)
            for i, w in enumerate(horizon_weights):
                if loss_type == "huber":
                    raw_loss = criterion(preds[:, i], y[:, i])
                    loss = loss + w * raw_loss.mean()
                else:
                    raw_loss = (preds[:, i] - y[:, i]) ** 2
                    weight = 1.0 + (y[:, i] > -1.0).float() * 1.5
                    loss = loss + w * (weight * raw_loss).mean()

            loss.backward()
            if config.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=config.grad_clip)
            optimizer.step()
            train_losses.append(loss.item())

        if scheduler is not None:
            scheduler.step()

        model.eval()
        val_losses: list[float] = []
        with torch.no_grad():
            if val_loader is not None:
                for x, tidx, y in val_loader:
                    x, tidx, y = x.to(device), tidx.to(device), y.to(device)
                    preds = model(tidx, x)
                    batch_loss = torch.zeros((), device=device, dtype=preds.dtype)
                    for i, w in enumerate(horizon_weights):
                        if loss_type == "huber":
                            raw_loss = criterion(preds[:, i], y[:, i])
                        else:
                            raw_loss = (preds[:, i] - y[:, i]) ** 2
                        batch_loss = batch_loss + w * raw_loss.mean()
                    val_losses.append(batch_loss.item())

        val_loss = float(np.mean(val_losses)) if val_losses else float(np.mean(train_losses))
        print(
            f"Epoch {epoch + 1}/{config.epochs} | "
            f"Train: {np.mean(train_losses):.5f} | Val: {val_loss:.5f}"
        )

        if config.early_stop and val_loader is not None:
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                best_model_state = {
                    k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                }
            else:
                patience_counter += 1
                if patience_counter >= config.patience:
                    print(f"⏹️ Early stopping triggered at Epoch {epoch + 1}.")
                    break

    if best_model_state is not None:
        print(f"🔙 Restoring best model weights (Loss: {best_val_loss:.5f})...")
        model.load_state_dict(best_model_state)
        model.to(device)

    return model
