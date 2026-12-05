"""BaseLSTM: per-ticker multi-horizon LSTM volatility forecaster."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from volsense_core.models.layers import FeatureDropout
from volsense_core.utils.device import resolve_device, seed_everything
from volsense_core.utils.scalers import TorchStandardScaler as StandardScaler


def collate_with_dates(batch):
    """Collate ``(X, y, date)`` triplets while preserving Python date objects as a list."""
    xs, ys, dates = zip(*batch, strict=True)
    return torch.stack(xs), torch.stack(ys), list(dates)


# ============================================================
# 1) Training configuration
# ============================================================
@dataclass
class TrainConfig:
    """Training configuration for :class:`BaseLSTM`."""

    window: int = 30
    horizons: list[int] = field(default_factory=lambda: [1])
    val_start: str | None = None
    target_col: str = "realized_vol"
    extra_features: list[str] | None = None

    batch_size: int = 128
    epochs: int = 15
    lr: float = 5e-4
    weight_decay: float = 1e-5
    device: str = "cpu"
    seed: int | None = None

    dropout: float = 0.2
    hidden_dim: int = 128
    num_layers: int = 3
    use_layernorm: bool = True
    use_attention: bool = True
    feat_dropout_p: float = 0.1
    residual_head: bool = True
    output_activation: str = "none"  # "none" | "softplus" | "relu"

    num_workers: int = 0
    pin_memory: bool = False


# ============================================================
# 2) Dataset
# ============================================================
class MultiVolDataset(Dataset):
    """Windowed multi-horizon dataset for single- or multi-ticker realized vol data."""

    def __init__(
        self,
        df: pd.DataFrame,
        cfg: TrainConfig,
        scaler: StandardScaler | None = None,
    ) -> None:
        df = df.copy()

        if "date" not in df.columns:
            if "Date" in df.columns:
                df = df.rename(columns={"Date": "date"})
            else:
                raise KeyError("Expected a 'date' column in the input DataFrame.")
        if "ticker" not in df.columns:
            raise KeyError("Expected a 'ticker' column in the input DataFrame.")

        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values(["ticker", "date"]).reset_index(drop=True)

        self.window = cfg.window
        raw_horizons = cfg.horizons if cfg.horizons is not None else [1]
        self.horizons = (
            list(raw_horizons) if isinstance(raw_horizons, (list, tuple)) else [int(raw_horizons)]
        )
        self.scaler = scaler or StandardScaler()

        # Target standardization (fit on train, reuse on val/test)
        self.is_train = scaler is None
        if self.is_train:
            self.y_mean = float(df[cfg.target_col].mean())
            self.y_std = float(df[cfg.target_col].std())
            cfg.y_mean = self.y_mean  # type: ignore[attr-defined]
            cfg.y_std = self.y_std  # type: ignore[attr-defined]
        else:
            self.y_mean = float(cfg.y_mean)  # type: ignore[attr-defined]
            self.y_std = float(cfg.y_std)  # type: ignore[attr-defined]

        df[cfg.target_col] = (df[cfg.target_col] - self.y_mean) / (self.y_std + 1e-8)

        # Feature prep: reuse train scaler's feature list during validation; never leak targets
        target_exclusions = {"date", "ticker", cfg.target_col, "realized_vol", "realized_vol_log"}
        if not self.is_train and self.scaler.feature_names_in_:
            feat_cols = list(self.scaler.feature_names_in_)
            x_df = (
                df.reindex(columns=feat_cols, fill_value=0.0)
                .replace([np.inf, -np.inf], np.nan)
                .fillna(0.0)
                .astype(np.float32)
            )
        else:
            if cfg.extra_features is not None:
                requested = ["return", *cfg.extra_features]
                feat_cols = [
                    c for c in dict.fromkeys(requested)
                    if c in df.columns and c not in target_exclusions
                ]
            else:
                feat_cols = [c for c in df.columns if c not in target_exclusions]
            if not feat_cols:
                raise ValueError("No valid input feature columns available for MultiVolDataset.")
            x_df = (
                df[feat_cols]
                .replace([np.inf, -np.inf], np.nan)
                .fillna(0.0)
                .astype(np.float32)
            )
            const_cols = [c for c in x_df.columns if x_df[c].std() == 0]
            if const_cols:
                print(f"⚠️ Dropping constant features: {const_cols}")
                x_df = x_df.drop(columns=const_cols)
                df = df.drop(columns=const_cols)
                feat_cols = [c for c in feat_cols if c not in const_cols]

        if self.is_train:
            self.scaler.fit(x_df)
        x_scaled = pd.DataFrame(self.scaler.transform(x_df), columns=feat_cols, index=df.index)
        df[feat_cols] = x_scaled

        self.feat_cols = feat_cols
        self.samples: list[tuple[np.ndarray, list[float]]] = []
        self.sample_dates: list[pd.Timestamp] = []
        max_h = max(self.horizons)

        if len(df) < self.window + max_h:
            raise ValueError(
                f"Insufficient samples: need at least {self.window + max_h}, got {len(df)}."
            )

        for _, group in df.groupby("ticker"):
            arr = group[feat_cols].to_numpy(dtype=np.float32)
            y_series = group[cfg.target_col].to_numpy(dtype=np.float32)
            dates = group["date"].to_numpy()
            for i in range(len(arr) - cfg.window - max_h + 1):
                x_window = arr[i : i + cfg.window]
                y_vals = [float(y_series[i + cfg.window + h - 1]) for h in self.horizons]
                last_date = dates[i + cfg.window - 1]
                self.samples.append((x_window, y_vals))
                self.sample_dates.append(last_date)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        x_win, y_vals = self.samples[idx]
        sample_date = self.sample_dates[idx]
        y_tensor = torch.tensor(y_vals, dtype=torch.float32)
        if y_tensor.numel() == 1:
            y_tensor = y_tensor.squeeze(0)
        return torch.tensor(x_win, dtype=torch.float32), y_tensor, sample_date


# ============================================================
# 3) Model
# ============================================================
class BaseLSTM(nn.Module):
    """LSTM-based multi-horizon forecaster with optional self-attention and residual head."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        num_layers: int = 3,
        dropout: float = 0.2,
        n_horizons: int = 1,
        use_layernorm: bool = True,
        use_attention: bool = True,
        feat_dropout_p: float = 0.1,
        residual_head: bool = True,
        output_activation: str = "none",
    ) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.dropout = float(dropout)
        self.n_horizons = int(n_horizons)
        self.use_layernorm = bool(use_layernorm)
        self.use_attention = bool(use_attention)
        self.feat_dropout_p = float(feat_dropout_p)
        self.residual_head = bool(residual_head)
        self.output_activation = str(output_activation)

        self.feat_dropout = FeatureDropout(self.feat_dropout_p)
        self.lstm = nn.LSTM(
            input_size=self.input_dim,
            hidden_size=self.hidden_dim,
            num_layers=self.num_layers,
            batch_first=True,
            dropout=self.dropout if self.num_layers > 1 else 0.0,
        )
        self.ln = nn.LayerNorm(self.hidden_dim) if self.use_layernorm else nn.Identity()
        num_heads = 2 if self.hidden_dim % 2 == 0 else 1
        self.attn = (
            nn.MultiheadAttention(
                self.hidden_dim, num_heads=num_heads, dropout=self.dropout, batch_first=True
            )
            if self.use_attention
            else None
        )
        head_hidden = max(1, self.hidden_dim // 2)
        self.head = nn.Sequential(
            nn.Linear(self.hidden_dim, head_hidden),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(head_hidden, self.n_horizons),
        )
        self.res_proj = nn.Linear(self.hidden_dim, self.n_horizons) if self.residual_head else None

        if self.output_activation == "softplus":
            self.out_act: nn.Module = nn.Softplus(beta=1.0)
        elif self.output_activation == "relu":
            self.out_act = nn.ReLU()
        else:
            self.out_act = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.feat_dropout(x)
        out, _ = self.lstm(x)
        if self.attn is not None:
            out, _ = self.attn(out, out, out)
        out = self.ln(out)
        last = out[:, -1, :]
        yhat = self.head(last)
        if self.res_proj is not None:
            yhat = yhat + self.res_proj(last)
        yhat = self.out_act(yhat)
        return yhat.squeeze(-1) if self.n_horizons == 1 else yhat


# ============================================================
# 4) Training / evaluation utilities
# ============================================================
def build_splits(df: pd.DataFrame, cfg: TrainConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split a DataFrame into train/validation sets by date."""
    df = df.copy()
    if "date" not in df.columns:
        if "Date" in df.columns:
            df = df.rename(columns={"Date": "date"})
        else:
            raise KeyError("Expected a 'date' column in the input DataFrame.")
    df["date"] = pd.to_datetime(df["date"])

    if cfg.val_start is None:
        unique_dates = sorted(df["date"].dropna().unique())
        if len(unique_dates) < 2:
            raise ValueError("Cannot infer val_start from fewer than 2 unique dates.")
        val_start = pd.Timestamp(unique_dates[int(len(unique_dates) * 0.8)])
    else:
        val_start = pd.to_datetime(cfg.val_start)

    train_df = df[df["date"] < val_start].copy()
    val_df = df[df["date"] >= val_start].copy()
    return train_df, val_df


def build_dataloaders(df: pd.DataFrame, cfg: TrainConfig):
    """Create training and validation DataLoaders and return feature columns."""
    train_df, val_df = build_splits(df, cfg)

    train_ds = MultiVolDataset(train_df, cfg)
    val_ds = MultiVolDataset(val_df, cfg, scaler=train_ds.scaler)

    device = resolve_device(cfg.device)
    effective_pin_memory = bool(cfg.pin_memory and device.type == "cuda")

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=effective_pin_memory,
        collate_fn=collate_with_dates,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=effective_pin_memory,
        collate_fn=collate_with_dates,
    )
    return train_loader, val_loader, train_ds.feat_cols


def train_baselstm(df: pd.DataFrame, cfg: TrainConfig):
    """Train :class:`BaseLSTM` and return ``(model, history, (train_loader, val_loader))``."""
    if cfg.seed is not None:
        seed_everything(cfg.seed)

    device = resolve_device(cfg.device)
    train_loader, val_loader, feat_cols = build_dataloaders(df, cfg)
    cfg.features = feat_cols  # type: ignore[attr-defined]
    cfg.extra_features = [f for f in feat_cols if f != "return"]

    horizons = cfg.horizons if cfg.horizons is not None else [1]
    model = BaseLSTM(
        input_dim=len(feat_cols),
        hidden_dim=cfg.hidden_dim,
        num_layers=cfg.num_layers,
        dropout=cfg.dropout,
        n_horizons=len(horizons),
        use_layernorm=cfg.use_layernorm,
        use_attention=cfg.use_attention,
        feat_dropout_p=cfg.feat_dropout_p,
        residual_head=cfg.residual_head,
        output_activation=cfg.output_activation,
    )
    model.to(device)

    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, cfg.epochs), eta_min=1e-6)
    crit = nn.MSELoss(reduction="mean")

    hist: dict[str, list[float]] = {"train": [], "val": []}

    for ep in range(cfg.epochs):
        model.train()
        tr_sum, n_train = 0.0, 0
        for batch in train_loader:
            x_batch, y_batch = (batch[0], batch[1]) if len(batch) >= 2 else batch
            x_batch, y_batch = x_batch.to(device), y_batch.to(device)
            opt.zero_grad()

            preds = torch.nan_to_num(model(x_batch), nan=0.0, posinf=1e6, neginf=-1e6)
            y_clean = torch.nan_to_num(y_batch, nan=0.0, posinf=1e6, neginf=-1e6)

            loss = crit(preds, y_clean)
            if torch.isnan(loss):
                continue

            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            bs = x_batch.size(0)
            tr_sum += loss.item() * bs
            n_train += bs

        tr_loss = tr_sum / max(1, n_train)

        model.eval()
        val_sum, n_val = 0.0, 0
        with torch.no_grad():
            for batch in val_loader:
                x_batch, y_batch = (batch[0], batch[1]) if len(batch) >= 2 else batch
                x_batch, y_batch = x_batch.to(device), y_batch.to(device)
                preds = torch.nan_to_num(model(x_batch), nan=0.0, posinf=1e6, neginf=-1e6)
                loss = crit(preds, y_batch)
                bs = x_batch.size(0)
                val_sum += loss.item() * bs
                n_val += bs

        val_loss = val_sum / max(1, n_val)
        sched.step()

        hist["train"].append(tr_loss)
        hist["val"].append(val_loss)
        cur_lr = opt.param_groups[0]["lr"]
        print(
            f"Epoch {ep + 1}/{cfg.epochs} | LR: {cur_lr:.2e} | "
            f"Train: {tr_loss:.6f} | Val: {val_loss:.6f}"
        )

    return model, hist, (train_loader, val_loader)


def evaluate_baselstm(
    model: nn.Module,
    loader: DataLoader,
    cfg: TrainConfig,
    device: str = "cpu",
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate model on a DataLoader and return de-standardized ``(preds, actuals)``."""
    resolved_device = resolve_device(device)
    model.to(resolved_device)
    model.eval()
    preds_list, actuals_list = [], []
    with torch.no_grad():
        for batch in loader:
            x_batch, y_batch = (batch[0], batch[1]) if len(batch) >= 2 else batch
            x_batch = x_batch.to(resolved_device)
            yhat = model(x_batch).detach().cpu().numpy()
            y_np = y_batch.numpy()
            if yhat.ndim == 1:
                yhat = yhat[:, None]
            if y_np.ndim == 1:
                y_np = y_np[:, None]
            preds_list.append(yhat)
            actuals_list.append(y_np)

    preds = np.concatenate(preds_list, axis=0)
    actuals = np.concatenate(actuals_list, axis=0)

    if hasattr(cfg, "y_mean") and hasattr(cfg, "y_std"):
        preds = preds * cfg.y_std + cfg.y_mean
        actuals = actuals * cfg.y_std + cfg.y_mean

    return preds, actuals
