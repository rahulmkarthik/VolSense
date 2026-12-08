"""VolNetX: LSTM + Gated Feature Attention + Transformer hybrid volatility forecaster."""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from volsense_core.models.layers import FeatureDropout
from volsense_core.utils.device import resolve_device, seed_everything
from volsense_core.utils.scalers import TorchStandardScaler

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------
# Config
# --------------------------------------------------------------------
@dataclass
class VolNetXConfig:
    """Configuration for :class:`VolNetX` training and data splitting."""

    window: int = 65
    horizons: list[int] = field(default_factory=lambda: [1, 5, 10])
    input_size: int = 23
    hidden_dim: int = 128
    emb_dim: int = 16
    num_layers: int = 2
    dropout: float = 0.3
    feat_dropout: float = 0.2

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
    loss_type: str = "mse"  # 'mse', 'mse_unweighted', 'huber', or 'qlike'
    target_mode: str = "level"  # 'level' or 'residual_log'
    batch_size: int = 256
    epochs: int = 50
    stride: int = 1
    val_stride: int = 1

    val_mode: str = "causal"  # 'causal' or 'holdout_slice'
    val_start: str | None = None
    val_end: str | None = None
    embargo_days: int = 30
    min_train_rows: int = 0
    vol_window: int = 15
    target_col: str = "realized_vol_log"
    extra_features: list[str] | None = None

    max_consecutive_nonfinite: int = 5
    log_interval: int = 100
    best_ckpt_path: str | None = None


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
        dropout: float = 0.3,
        feat_dropout: float = 0.2,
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
# Lazy Flattened Dataset + Vectorized Batch Iterator
# --------------------------------------------------------------------
class VolNetXWindowDataset(Dataset):
    """Memory-efficient flattened window dataset with vectorized batch gathering.

    Stores a single contiguous ``float32`` feature array ``x_flat`` of shape ``(N_rows, F)``
    and ``y_flat`` of shape ``(N_rows,)`` instead of materializing ``(N_samples, W, F)``.
    """

    def __init__(
        self,
        x_flat: np.ndarray,
        y_flat: np.ndarray,
        end_indices: np.ndarray,
        ticker_ids: np.ndarray,
        window: int,
        horizons: list[int] | tuple[int, ...],
        return_anchor: bool = False,
    ) -> None:
        self.x_flat = np.ascontiguousarray(x_flat, dtype=np.float32)
        self.y_flat = np.ascontiguousarray(y_flat, dtype=np.float32)
        self.end_indices = np.ascontiguousarray(end_indices, dtype=np.int64)
        self.ticker_ids = np.ascontiguousarray(ticker_ids, dtype=np.int64)
        self.window = int(window)
        self.horizons = np.asarray(horizons, dtype=np.int64)
        self.return_anchor = bool(return_anchor)
        self._win_arange = np.arange(self.window, dtype=np.int64)

    def __len__(self) -> int:
        return int(len(self.end_indices))

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, ...]:
        end = int(self.end_indices[idx])
        x_win = torch.from_numpy(self.x_flat[end - self.window : end].copy())
        tid = torch.tensor(int(self.ticker_ids[idx]), dtype=torch.long)
        y_tgt = torch.from_numpy(self.y_flat[end + self.horizons - 1].copy())
        if self.return_anchor:
            y_anchor = torch.tensor(float(self.y_flat[end - 1]), dtype=torch.float32)
            return x_win, tid, y_tgt, y_anchor
        return x_win, tid, y_tgt

    def get_batch(self, indices: np.ndarray) -> tuple[torch.Tensor, ...]:
        """Gather a full mini-batch of ``(X, tidx, Y[, y_anchor])`` in one vectorized op."""
        ends = self.end_indices[indices]
        offsets = ends[:, None] - self.window + self._win_arange[None, :]
        x_batch = torch.from_numpy(self.x_flat[offsets])
        t_batch = torch.from_numpy(self.ticker_ids[indices])
        y_batch = torch.from_numpy(self.y_flat[ends[:, None] + self.horizons[None, :] - 1])
        if self.return_anchor:
            anchor_batch = torch.from_numpy(self.y_flat[ends - 1])
            return x_batch, t_batch, y_batch, anchor_batch
        return x_batch, t_batch, y_batch


class VolNetXBatchIterator:
    """Drop-in single-thread vectorized batch iterator (zero macOS spawn copies)."""

    def __init__(
        self,
        dataset: VolNetXWindowDataset,
        batch_size: int = 256,
        shuffle: bool = False,
    ) -> None:
        self.dataset = dataset
        self.batch_size = max(1, int(batch_size))
        self.shuffle = bool(shuffle)

    def __len__(self) -> int:
        n = len(self.dataset)
        return (n + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        n = len(self.dataset)
        if n == 0:
            return
        if self.shuffle:
            perm = torch.randperm(n).numpy()
        else:
            perm = np.arange(n, dtype=np.int64)
        for start in range(0, n, self.batch_size):
            yield self.dataset.get_batch(perm[start : start + self.batch_size])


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
# Dataset Preparation (Single-Pass, Per-Ticker Train-Only Scaling + Embargo Masking)
# --------------------------------------------------------------------
def build_volnetx_dataset(
    df: pd.DataFrame,
    features: list[str],
    target_col: str | None = None,
    config: VolNetXConfig | None = None,
    scaler: dict[str, TorchStandardScaler] | None = None,
) -> tuple[
    dict[str, int],
    VolNetXBatchIterator | None,
    VolNetXBatchIterator | None,
    VolNetXWindowDataset | None,
    VolNetXWindowDataset | None,
    dict[str, TorchStandardScaler],
]:
    """Build per-ticker scaled lazy VolNetX datasets in a single groupby pass.

    Honors ``val_mode``, ``val_start``, ``val_end``, ``embargo_days``, ``stride``,
    ``val_stride``, and ``min_train_rows`` without materializing eager ``(N, W, F)`` tensors.
    """
    window = config.window if config else 65
    horizons = list(config.horizons) if config else [1, 5, 10]
    batch_size = config.batch_size if config else 256
    stride = max(1, int(getattr(config, "stride", 1))) if config else 1
    val_stride = max(1, int(getattr(config, "val_stride", 1))) if config else 1
    min_train_rows = max(0, int(getattr(config, "min_train_rows", 0))) if config else 0
    resolved_target = target_col or (config.target_col if config else "realized_vol_log")
    max_h = max(horizons)

    if df.empty:
        return {}, None, None, None, None, {} if scaler is None else scaler

    # Work on minimal required columns to keep peak RSS low on 16 GB unified memory
    req_cols = list(dict.fromkeys(["ticker", "date", resolved_target, *features]))
    work = df[req_cols].copy()
    work["date"] = pd.to_datetime(work["date"])
    work["ticker"] = work["ticker"].astype(str)
    work = work.sort_values(["ticker", "date"], kind="mergesort").reset_index(drop=True)
    splits = _assign_volnetx_splits(work["date"], config).to_numpy(dtype=np.int64)

    scaler_provided = scaler is not None
    if not scaler_provided:
        print("   ⚖️ Fitting PER-TICKER scalers (Train split only, single pass)...")
        scaler = {}

    target_mode = str(getattr(config, "target_mode", "level")).strip().lower() if config else "level"
    return_anchor = target_mode == "residual_log"

    x_chunks: list[np.ndarray] = []
    y_chunks: list[np.ndarray] = []
    train_end_chunks: list[np.ndarray] = []
    train_tid_chunks: list[np.ndarray] = []
    val_end_chunks: list[np.ndarray] = []
    val_tid_chunks: list[np.ndarray] = []

    ticker_to_id: dict[str, int] = {}
    row_offset = 0
    skipped_min_rows = 0

    tickers_arr = work["ticker"].to_numpy()
    x_raw_all = work[features].to_numpy(dtype=np.float32, copy=False)
    y_raw_all = work[resolved_target].to_numpy(dtype=np.float32, copy=False)

    boundaries = np.flatnonzero(tickers_arr[1:] != tickers_arr[:-1]) + 1
    starts = np.concatenate(([0], boundaries))
    stops = np.concatenate((boundaries, [len(tickers_arr)]))

    for s_idx, e_idx in zip(starts, stops, strict=True):
        ticker = str(tickers_arr[s_idx])
        split_t = splits[s_idx:e_idx]
        train_mask_t = split_t == 0
        n_train_rows = int(np.sum(train_mask_t))

        if min_train_rows > 0 and n_train_rows < min_train_rows:
            skipped_min_rows += 1
            continue

        x_t = np.nan_to_num(
            np.array(x_raw_all[s_idx:e_idx], dtype=np.float32, copy=True),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        y_t = np.array(y_raw_all[s_idx:e_idx], dtype=np.float32, copy=True)

        if not scaler_provided:
            if n_train_rows == 0:
                continue
            t_scaler = TorchStandardScaler()
            t_scaler.fit(x_t[train_mask_t])
            t_scaler.feature_names_in_ = list(features)
            scaler[ticker] = t_scaler
        elif ticker not in scaler:
            continue

        tid = len(ticker_to_id)
        ticker_to_id[ticker] = tid

        x_scaled_t = np.asarray(scaler[ticker].transform(x_t), dtype=np.float32)
        n_t = len(x_scaled_t)
        x_chunks.append(x_scaled_t)
        y_chunks.append(y_t)

        if n_t >= window + max_h:
            valid_ends = np.arange(window, n_t - max_h + 1, dtype=np.int64)
            # Prefix-sum check guarantees all W input rows are strictly in split == 0
            non_train = (split_t != 0).astype(np.int64)
            csum = np.concatenate(([0], np.cumsum(non_train)))
            all_inputs_train = (csum[valid_ends] - csum[valid_ends - window]) == 0

            target_splits = np.stack([split_t[valid_ends + h - 1] for h in horizons], axis=1)
            y_targets = np.stack([y_t[valid_ends + h - 1] for h in horizons], axis=1)
            finite_targets = np.all(np.isfinite(y_targets), axis=1)
            if return_anchor:
                finite_targets &= np.isfinite(y_t[valid_ends - 1])

            is_train = np.all(target_splits == 0, axis=1) & all_inputs_train & finite_targets
            is_val = np.all(target_splits == 1, axis=1) & finite_targets

            tr_ends = valid_ends[is_train][::stride]
            if len(tr_ends) > 0:
                train_end_chunks.append(tr_ends + row_offset)
                train_tid_chunks.append(np.full(len(tr_ends), tid, dtype=np.int64))

            va_ends = valid_ends[is_val][::val_stride]
            if len(va_ends) > 0:
                val_end_chunks.append(va_ends + row_offset)
                val_tid_chunks.append(np.full(len(va_ends), tid, dtype=np.int64))

        row_offset += n_t

    del work, x_raw_all, y_raw_all, splits, tickers_arr

    if skipped_min_rows > 0:
        logger.info(
            "Excluded %d ticker(s) with fewer than %d training rows.",
            skipped_min_rows,
            min_train_rows,
        )

    if not x_chunks:
        return {}, None, None, None, None, scaler

    x_flat = np.ascontiguousarray(np.concatenate(x_chunks, axis=0), dtype=np.float32)
    y_flat = np.ascontiguousarray(np.concatenate(y_chunks, axis=0), dtype=np.float32)
    del x_chunks, y_chunks

    train_ds: VolNetXWindowDataset | None = None
    if train_end_chunks:
        train_ds = VolNetXWindowDataset(
            x_flat=x_flat,
            y_flat=y_flat,
            end_indices=np.concatenate(train_end_chunks),
            ticker_ids=np.concatenate(train_tid_chunks),
            window=window,
            horizons=horizons,
            return_anchor=return_anchor,
        )

    val_ds: VolNetXWindowDataset | None = None
    if val_end_chunks:
        val_ds = VolNetXWindowDataset(
            x_flat=x_flat,
            y_flat=y_flat,
            end_indices=np.concatenate(val_end_chunks),
            ticker_ids=np.concatenate(val_tid_chunks),
            window=window,
            horizons=horizons,
            return_anchor=return_anchor,
        )

    train_loader = (
        VolNetXBatchIterator(train_ds, batch_size=batch_size, shuffle=True)
        if train_ds is not None
        else None
    )
    val_loader = (
        VolNetXBatchIterator(val_ds, batch_size=batch_size, shuffle=False)
        if val_ds is not None
        else None
    )

    return ticker_to_id, train_loader, val_loader, train_ds, val_ds, scaler


# --------------------------------------------------------------------
# Training Loop (Canonical Realized-Vol RMSE Selection + Non-Finite Guard)
# --------------------------------------------------------------------
def train_volnetx(
    config: VolNetXConfig,
    train_loader: VolNetXBatchIterator | DataLoader,
    val_loader: VolNetXBatchIterator | DataLoader | None,
    n_tickers: int,
) -> VolNetX:
    """Train :class:`VolNetX` with canonical realized-vol RMSE selection and non-finite guards."""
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
    if loss_type not in ("mse", "mse_unweighted", "huber", "qlike"):
        raise ValueError(
            f"Unsupported loss_type '{loss_type}'. "
            "Expected 'mse', 'mse_unweighted', 'huber', or 'qlike'."
        )
    target_mode = str(getattr(config, "target_mode", "level")).strip().lower()
    if target_mode not in ("level", "residual_log"):
        raise ValueError(
            f"Unsupported target_mode '{target_mode}'. Expected 'level' or 'residual_log'."
        )
    if target_mode == "residual_log" and "log" not in str(
        getattr(config, "target_col", "realized_vol_log")
    ).lower():
        raise ValueError(
            "target_mode='residual_log' requires a log-volatility target_col "
            f"(got '{getattr(config, 'target_col', None)}')."
        )
    criterion: nn.Module = (
        nn.HuberLoss(delta=1.0, reduction="none")
        if loss_type == "huber"
        else nn.MSELoss(reduction="none")
    )

    is_log_target = "log" in str(getattr(config, "target_col", "realized_vol_log")).lower()
    max_consec_nonfinite = max(1, int(getattr(config, "max_consecutive_nonfinite", 5)))
    log_interval = max(1, int(getattr(config, "log_interval", 100)))
    best_ckpt_path = getattr(config, "best_ckpt_path", None)

    best_selection_metric = float("inf")
    patience_counter = 0
    best_model_state: dict[str, torch.Tensor] | None = None
    best_metrics: dict[str, Any] = {}
    history: list[dict[str, Any]] = []
    consecutive_nonfinite = 0

    for epoch in range(config.epochs):
        t0 = time.perf_counter()
        model.train()
        loss_acc = torch.zeros((), device=device, dtype=torch.float32)
        acc_steps = 0
        epoch_loss_sum = 0.0
        epoch_finite_steps = 0

        for step_idx, batch in enumerate(train_loader, start=1):
            if len(batch) == 4:
                x, tidx, y, y_anchor = batch
                y_anchor = y_anchor.to(device, non_blocking=False)
            else:
                x, tidx, y = batch
                y_anchor = None
            x = x.to(device, non_blocking=False)
            tidx = tidx.to(device, non_blocking=False)
            y = y.to(device, non_blocking=False)

            optimizer.zero_grad(set_to_none=True)
            if target_mode == "residual_log" and y_anchor is None:
                raise ValueError(
                    "target_mode='residual_log' requires a 4-tuple batch (x, tidx, y, y_anchor)."
                )
            preds_raw = model(tidx, x)
            preds_log = (
                preds_raw + y_anchor.unsqueeze(1)
                if (target_mode == "residual_log" and y_anchor is not None)
                else preds_raw
            )
            loss = torch.zeros((), device=device, dtype=preds_log.dtype)
            for i, w in enumerate(horizon_weights):
                if loss_type == "huber":
                    raw_loss = criterion(preds_log[:, i], y[:, i])
                    loss = loss + w * raw_loss.mean()
                elif loss_type == "mse_unweighted":
                    raw_loss = (preds_log[:, i] - y[:, i]) ** 2
                    loss = loss + w * raw_loss.mean()
                elif loss_type == "qlike":
                    # Exact log-vol QLIKE: exp(-2 * e) + 2 * e - 1 where e = pred_log - true_log
                    err = preds_log[:, i] - y[:, i]
                    clamped = (-2.0 * err).clamp(min=-6.0, max=6.0)
                    raw_loss = torch.exp(clamped) - clamped - 1.0
                    loss = loss + w * raw_loss.mean()
                else:
                    raw_loss = (preds_log[:, i] - y[:, i]) ** 2
                    weight = 1.0 + (y[:, i] > -1.0).float() * 1.5
                    loss = loss + w * (weight * raw_loss).mean()

            if not bool(torch.isfinite(loss)):
                consecutive_nonfinite += 1
                logger.warning(
                    "Epoch %d step %d: non-finite loss (%d/%d consecutive); skipping step.",
                    epoch + 1,
                    step_idx,
                    consecutive_nonfinite,
                    max_consec_nonfinite,
                )
                optimizer.zero_grad(set_to_none=True)
                if consecutive_nonfinite >= max_consec_nonfinite:
                    raise RuntimeError(
                        f"Aborted training: {consecutive_nonfinite} consecutive non-finite steps "
                        f"(epoch {epoch + 1}, step {step_idx})."
                    )
                continue

            loss.backward()
            if config.grad_clip > 0:
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    model.parameters(), max_norm=config.grad_clip
                )
            else:
                grad_norms = [
                    p.grad.detach().norm() for p in model.parameters() if p.grad is not None
                ]
                grad_norm = (
                    torch.stack(grad_norms).norm()
                    if grad_norms
                    else torch.zeros((), device=device)
                )

            if not bool(torch.isfinite(grad_norm)):
                consecutive_nonfinite += 1
                logger.warning(
                    "Epoch %d step %d: non-finite grad_norm detected (%d/%d consecutive); "
                    "skipping optimizer step.",
                    epoch + 1,
                    step_idx,
                    consecutive_nonfinite,
                    max_consec_nonfinite,
                )
                optimizer.zero_grad(set_to_none=True)
                if consecutive_nonfinite >= max_consec_nonfinite:
                    raise RuntimeError(
                        f"Aborted training: {consecutive_nonfinite} consecutive non-finite steps "
                        f"(epoch {epoch + 1}, step {step_idx})."
                    )
                continue

            consecutive_nonfinite = 0
            optimizer.step()

            # Accumulate loss on device and sync to host every `log_interval` steps
            loss_acc = loss_acc + loss.detach()
            acc_steps += 1
            if acc_steps >= log_interval:
                epoch_loss_sum += float(loss_acc.item())
                epoch_finite_steps += acc_steps
                loss_acc = torch.zeros((), device=device, dtype=torch.float32)
                acc_steps = 0

        if acc_steps > 0:
            epoch_loss_sum += float(loss_acc.item())
            epoch_finite_steps += acc_steps

        if epoch_finite_steps == 0:
            raise RuntimeError(
                f"Aborted training: zero finite optimization steps in epoch {epoch + 1}."
            )
        train_loss = epoch_loss_sum / epoch_finite_steps

        if scheduler is not None:
            scheduler.step()

        # Validation pass (canonical equal-horizon realized-vol RMSE + QLIKE)
        # Accumulate on device and perform a single host sync at end of validation loop
        model.eval()
        val_loss_acc = torch.zeros((), device=device, dtype=torch.float32)
        val_sse_acc = torch.zeros(n_horizons, device=device, dtype=torch.float32)
        val_qlike_acc = torch.zeros(n_horizons, device=device, dtype=torch.float32)
        val_all_finite = torch.tensor(True, device=device, dtype=torch.bool)
        val_batches = 0
        val_count = 0

        with torch.no_grad():
            if val_loader is not None:
                for batch in val_loader:
                    if len(batch) == 4:
                        x, tidx, y, y_anchor = batch
                        y_anchor = y_anchor.to(device, non_blocking=False)
                    else:
                        x, tidx, y = batch
                        y_anchor = None
                    x = x.to(device, non_blocking=False)
                    tidx = tidx.to(device, non_blocking=False)
                    y = y.to(device, non_blocking=False)
                    if target_mode == "residual_log" and y_anchor is None:
                        raise ValueError(
                            "target_mode='residual_log' requires a 4-tuple validation batch."
                        )
                    preds_raw = model(tidx, x)
                    preds = (
                        preds_raw + y_anchor.unsqueeze(1)
                        if (target_mode == "residual_log" and y_anchor is not None)
                        else preds_raw
                    )

                    val_all_finite = (
                        val_all_finite & torch.isfinite(preds).all() & torch.isfinite(y).all()
                    )

                    batch_loss = torch.zeros((), device=device, dtype=preds.dtype)
                    for i, w in enumerate(horizon_weights):
                        if loss_type == "huber":
                            raw_loss = criterion(preds[:, i], y[:, i])
                        elif loss_type == "qlike":
                            err = preds[:, i] - y[:, i]
                            clamped = (-2.0 * err).clamp(min=-6.0, max=6.0)
                            raw_loss = torch.exp(clamped) - clamped - 1.0
                        else:
                            raw_loss = (preds[:, i] - y[:, i]) ** 2
                        batch_loss = batch_loss + w * raw_loss.mean()
                    val_loss_acc = val_loss_acc + batch_loss
                    val_batches += 1

                    if is_log_target:
                        pred_rv = torch.exp(preds.clamp(min=-20.0, max=10.0))
                        true_rv = torch.exp(y.clamp(min=-20.0, max=10.0))
                    else:
                        pred_rv = preds.clamp(min=1e-6)
                        true_rv = y.clamp(min=1e-6)

                    val_sse_acc = val_sse_acc + ((pred_rv - true_rv) ** 2).sum(dim=0)

                    ratio = (true_rv.clamp(min=1e-6) ** 2) / (pred_rv.clamp(min=1e-6) ** 2)
                    val_qlike_acc = val_qlike_acc + (ratio - torch.log(ratio) - 1.0).sum(dim=0)
                    val_count += int(y.size(0))

        if val_count > 0 and not bool(val_all_finite.item()):
            raise RuntimeError(
                f"Non-finite validation prediction or target detected in epoch {epoch + 1}."
            )

        epoch_seconds = time.perf_counter() - t0
        current_lr = float(optimizer.param_groups[0]["lr"])

        if val_count > 0:
            val_loss = float(val_loss_acc.item()) / max(1, val_batches)
            val_sse = val_sse_acc.detach().cpu().double().numpy()
            val_qlike_sum = val_qlike_acc.detach().cpu().double().numpy()
            rmse_per_h = np.sqrt(val_sse / val_count)
            qlike_per_h = val_qlike_sum / val_count
            val_mean_rmse = float(np.mean(rmse_per_h))
            val_mean_qlike = float(np.mean(qlike_per_h))
            rmse_by_h = {int(h): float(rmse_per_h[i]) for i, h in enumerate(config.horizons)}
            selection_metric = val_mean_rmse
        else:
            val_loss = train_loss
            val_mean_rmse = float("nan")
            val_mean_qlike = float("nan")
            rmse_by_h = {}
            selection_metric = train_loss

        epoch_record = {
            "epoch": epoch + 1,
            "train_loss": float(train_loss),
            "val_loss": float(val_loss),
            "val_mean_rmse": val_mean_rmse,
            "val_mean_qlike": val_mean_qlike,
            "val_rmse_by_horizon": rmse_by_h,
            "lr": current_lr,
            "epoch_seconds": round(epoch_seconds, 2),
        }
        history.append(epoch_record)

        if val_count > 0:
            h_str = " ".join(f"{h}d={v:.4f}" for h, v in rmse_by_h.items())
            print(
                f"Epoch {epoch + 1}/{config.epochs} | Train: {train_loss:.5f} | "
                f"ValLoss: {val_loss:.5f} | ValMeanRMSE: {val_mean_rmse:.5f} ({h_str}) | "
                f"QLIKE: {val_mean_qlike:.5f} | {epoch_seconds:.1f}s"
            )
        else:
            print(
                f"Epoch {epoch + 1}/{config.epochs} | Train: {train_loss:.5f} | "
                f"{epoch_seconds:.1f}s"
            )

        if config.early_stop and val_loader is not None and val_count > 0:
            if selection_metric < best_selection_metric:
                best_selection_metric = selection_metric
                patience_counter = 0
                best_model_state = {
                    k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                }
                best_metrics = dict(epoch_record)
                if best_ckpt_path:
                    os.makedirs(os.path.dirname(best_ckpt_path) or ".", exist_ok=True)
                    torch.save(best_model_state, best_ckpt_path)
            else:
                patience_counter += 1
                if patience_counter >= config.patience:
                    print(f"⏹️ Early stopping triggered at Epoch {epoch + 1}.")
                    break

    if best_model_state is not None:
        print(
            f"🔙 Restoring best model weights "
            f"(Epoch {best_metrics.get('epoch')}, ValMeanRMSE: {best_selection_metric:.5f})..."
        )
        model.load_state_dict(best_model_state)
        model.to(device)
    elif history:
        best_metrics = dict(history[-1])

    model.training_history_ = history
    model.best_val_metrics_ = best_metrics
    return model
