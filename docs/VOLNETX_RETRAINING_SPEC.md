# VolNetX v2 Retraining Specification & Local M5 MacBook Execution Plan

> **Status:** Spec & Plan (Awaiting Approval Before Pre-Training Implementation & Training Execution)  
> **Target Hardware:** 15-inch MacBook Air/Pro, Apple M5 (2026), 16 GB Unified Memory, PyTorch `2.15.0` Apple Silicon Metal (`mps`)  
> **Target Model:** `volnetx_v2` (promoted to `models/volnetx.{pth,meta.json}` on `main` and `streamlit_branch` only after passing all promotion gates)

---

## 1. Executive Summary & Motivation

The currently deployed `models/volnetx` checkpoint (`452,174` parameters, committed Dec 6, 2025 via `feature/volnetx`) was trained on a Google Colab NVIDIA Tesla T4 (16 GB VRAM) using `master_lstm_dataset_v2.csv` (`2,378,068` rows × `38` columns, `2005-01-25` to `2025-10-23`). Following our Milestones 1–5 architectural audit, we confirmed four root causes requiring a clean leak-free retraining:

1. **Pre-Milestone-2 Feature Leakage:** The legacy Colab dataset was built before `volsense_core/data/feature_engineering.py` grouped 8 rolling/EWM features (`vol_20d`, `vol_60d`, `return_sharpe_20d`, `vol_skew_20d`, `vol_kurt_20d`, `vol_entropy`, `rsi_14`, `macd_diff`) and macro `.ffill()` per ticker, bleeding trailing rows of ticker $A$ into leading rows of ticker $B$.
2. **Pre-Milestone-3 Unimplemented Embargo & Split Masking:** Legacy `VolNetX` declared `embargo_days=30`, `val_end`, and `val_mode` without assigning split `-1` or masking embargo windows out of training inputs.
3. **Anomalous ETF Earnings Heat:** In `models/volnetx.meta.json`, non-equity ETFs such as `SPY` carry non-zero `event_earnings_heat` (`mean = 0.00777`), contaminating scaler statistics.
4. **Legacy Pickle Bloat & Missing Provenance:** Shipped `models/volnetx.*` carries ~16.5 MiB of CUDA-pickled `.full.pkl` / `_bundle.pkl` files alongside `.pth` + `.meta.json` (total 18.2 MiB) and stores an empty `config: {}` dict in `.meta.json`. Retraining with Milestone 3's portable serializer produces a clean **~2.8 MiB** `.pth + .meta.json` pair (an 85% repo-size reduction for Streamlit Community Cloud) with complete training provenance.

---

## 2. Historical Colab Forensics & Exact Shipped Baseline

### 2.1 Shipped `models/volnetx` Architecture & Feature Contract
Recovered directly from `models/volnetx.meta.json`, `models/volnetx.pth`, and CPU-unpickled `models/volnetx.full.pkl`:

| Parameter | Shipped `models/volnetx` | Notes |
| :--- | :--- | :--- |
| **Class** | `volsense_core.models.volnetx.VolNetX` | `452,174` float32 parameters (`1.74 MiB` `.pth`) |
| **Universe** | `507` tickers (strict subset of `SECTOR_MAP_507`'s 523 keys) | 16 delisted/acquired/renamed tickers excluded (`ABC`, `ALTR`, `BF.B`, `BIL`, `BIOC`, `BTDR`, `CHK`, `DFS`, `HES`, `MRO`, `PXD`, `SGEN`, `SLCA`, `SPLK`, `SQ`, `WRK`) |
| **Sequence Window** | `65` trading days | ~1 calendar quarter |
| **Horizons** | `[1, 5, 10]` trading days | Simultaneous 3-head multi-horizon output |
| **Target** | `realized_vol_log = log(realized_vol + 1e-6)` | `realized_vol` = 15-day rolling std of daily `adj_close` `pct_change()` × $\sqrt{252}$ |
| **Input Features (`F = 23`)** | Ordered list below | 1 base (`return`) + 22 engineered features |
| **Embeddings & Hidden** | `emb_dim=16`, `hidden_dim=128`, `num_layers=2` (LSTM) | Concat input dim `23 + 16 = 39` |
| **Attention & Transformer** | `use_feature_attention=True`, `use_transformer=True` | 1× `TransformerEncoderLayer(d=128, nhead=4, ff=512, norm_first=True)` |
| **Regularization** | `dropout=0.3`, `feat_dropout=0.2` | `use_layernorm=True`, `separate_heads=True`, residual linear head |
| **Per-Ticker Scaling** | 507 `TorchStandardScaler` states (`mean_`, `std_`) | Fitted strictly on training split per ticker |

**Exact 23 Ordered Features (must preserve exact order & names for drop-in inference compatibility):**
1. `return` *(base)*
2. `vol_10d`, `vol_20d`, `vol_60d`, `vol_3d`, `vol_vol`, `vol_ratio`, `vol_chg` *(7 rolling vol dynamics)*
3. `abs_return`, `market_stress`, `vol_stress`, `rsi_14` *(4 price/stress/technical)*
4. `macro_VIX`, `macro_CreditSpread`, `macro_Curve`, `macro_USD`, `event_earnings_heat`, `macro_Oil`, `macro_Rates`, `macro_BTC` *(7 macro + 1 earnings)*
5. `return_sharpe_20d`, `skew_5d`, `skew_scaled_return` *(3 return distribution)*

### 2.2 Recorded Benchmark Baselines (Out-of-Sample `2024-01-01` to `2025-10-23`, Realized-Vol Scale)

| Model | Horizon | RMSE | MAE | MAPE (%) | R² | Corr | Direction AUC-ROC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Shipped `volnetx`** | **1d** | `0.0433` | `0.0275` | `8.64` | `0.8629` | `0.9675` | `0.6060` |
| **Shipped `volnetx`** | **5d** | `0.0684` | `0.0417` | `13.38` | `0.6662` | `0.8627` | `0.7158` |
| **Shipped `volnetx`** | **10d** | `0.0970` | `0.0613` | `19.52` | `0.3512` | `0.6708` | `0.7416` |
| **Shipped `v507` (LSTM)** | **1d** | `0.0380` | `0.0231` | `7.55` | `0.8922` | `0.9663` | — |
| **Shipped `v507` (LSTM)** | **5d** | `0.0690` | `0.0390` | `12.59` | `0.6608` | `0.8379` | — |
| **Shipped `v507` (LSTM)** | **10d** | `0.0996` | `0.0615` | `19.79` | `0.3051` | `0.6073` | — |
| **GARCH(1,1) Baseline** | **1d** | `0.0922` | `0.0651` | `22.35` | `0.2464` | `0.5569` | — |

> **Key Quantitative Observation:** Legacy `volnetx` beat `v507` on 5d/10d R² and correlation, but trailed `v507` on 1d RMSE (`0.0433` vs `0.0380`) and 1d R² (`0.8629` vs `0.8922`). Our ablation plan explicitly tests higher 1d horizon loss weighting (`[0.50, 0.30, 0.20]`) and Huber vs. tail-weighted MSE to close that 1d gap without sacrificing 5d/10d skill.

---

## 3. 15-inch M5 MacBook (16 GB Unified Memory) Resource & Memory Engineering

### 3.1 Critical Memory Bottleneck in Current `build_volnetx_dataset()`

With `W = 65` and `F = 23` `float32` features, a single sequence window occupies `65 × 23 × 4 = 5,980 bytes`. Across ~507 tickers and ~20–21 years (`2005-01-01` to `2026-present`, ~`2.45M` rows, ~`2.08M` train windows + ~`289k` val windows at `stride=1`):

| Implementation | `train_X` Single Copy | `val_X` Single Copy | Peak Build RAM | Steady-State RAM | Safe on 16 GB M5? |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Current eager `TensorDataset`** (`volnetx.py:330-347`) | `11.58 GiB` | `1.61 GiB` | **`37.86 GiB`** *(3 copies + pandas)* | `13.70 GiB` | **NO — hard OOM / severe SSD swap** |
| **Planned Lazy `VolNetXWindowDataset`** | N/A *(on-the-fly slice)* | N/A *(on-the-fly slice)* | **`~0.45 GiB`** *(single groupby pass)* | **`0.23 GiB`** | **YES — ~169× peak reduction** |

**Why the current code hits `37.86 GiB`:**
1. `train_x.append(x_windows[is_train])` — boolean fancy indexing on `sliding_window_view` materializes a full dense copy (**11.58 GiB**).
2. `np.concatenate(train_x)` — allocates a second contiguous buffer (**+11.58 GiB**) while the Python list is still live.
3. `torch.tensor(...)` — unconditionally copies the NumPy buffer a third time (**+11.58 GiB**), plus `val_X` (`1.61 GiB`) and pandas DataFrames (`~1.5 GiB`).

**Required Lazy Dataset Architecture:**
- Store one contiguous `np.float32` array `(T_i, 23)` and target vector `(T_i,)` per ticker (**~209 MiB** total for 2.45M rows).
- Store a compact `np.int32` index matrix of valid `(ticker_id, end_row)` pairs (**~19 MiB** for 2.37M windows).
- Slice `x_arr[end_row - W : end_row]` lazily inside `__getitem__` and convert via zero-copy `torch.from_numpy(...)`.
- Total dataset footprint: **`~228 MiB` (`0.23 GiB`)**!

### 3.2 Apple Silicon `mps` Compute & Activation Budget

Model parameters (`452,174` float32) + gradients + AdamW state (`m`, `v`) occupy only **`6.90 MiB`**. Activations per batch for 2-layer LSTM (`h=128`) + 1-layer Transformer (`d=128, nhead=4, ff=512, L=65`):

| `batch_size` | Input `(B, 65, 23)` | Attn Matrix `(B, 4, 65, 65)` | Est. Fwd+Bwd Activations | Total Peak Unified RAM *(incl. macOS)* | Steps/Epoch (`stride=1`) | Steps/Epoch (`stride=2`) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `128` | `0.73 MiB` | `8.25 MiB` | `~164 MiB` | `~5.0 GiB` | `16,249` | `8,125` |
| **`256` (Recommended)** | `1.46 MiB` | `16.50 MiB` | `~327 MiB` | **`~5.2 GiB`** | `8,125` | `4,063` |
| **`512` (Fast Sweeps)** | `2.92 MiB` | `33.01 MiB` | `~655 MiB` | **`~5.6 GiB`** | `4,063` | `2,032` |

**Apple Silicon M5 `mps` Best Practices:**
- **Precision:** Keep `float32` (do **not** use `float16` AMP on LSTM + `LayerNorm` + Transformer on MPS; `float32` is numerically stable and fits comfortably under 1 GiB VRAM).
- **DataLoader:** `pin_memory=False` (unified memory is already shared CPU/GPU; pinned memory adds overhead on MPS), `num_workers=0` by default (benchmark `num_workers=2, persistent_workers=True` on a 1-epoch micro-benchmark before full sweeps to verify whether macOS `spawn` overhead beats `0`).
- **Batch Size & LR Scaling:** Prefer `batch_size=256` (final run) or `512` (ablations) to saturate M5 GPU cores and cut Python DataLoader dispatch overhead by 2–4× vs. Colab's `128`. Scale `lr` gently (`3e-4` for `bs=256`, `4.5e-4` for `bs=512`) with cosine annealing + `grad_clip=0.5`.
- **Expected Runtime Estimate (M5 10-core GPU, `float32`, lazy dataset):**
  - 1 epoch at `batch_size=256, stride=2` (~4,063 steps): estimated **~18–35 seconds/epoch** (~10–20 min for 35 epochs).
  - 1 epoch at `batch_size=256, stride=1` (~8,125 steps): estimated **~35–70 seconds/epoch** (~25–55 min for 45 epochs).
  - *Exact throughput will be measured first via a mandatory 2-epoch hardware benchmark (Phase 2) before launching any multi-run sweep.*

---

## 4. Pre-Training Engineering Prerequisites (Code PR Before Training)

Before executing any full-universe training run, land a small, unit-tested PR (`feat/volnetx-local-training-prep`) addressing these exact code gaps identified in our audit:

| # | Target File | Required Change | Why It Matters |
| :-: | :--- | :--- | :--- |
| **1** | `volsense_core/models/volnetx.py` | Replace eager `TensorDataset` in `build_volnetx_dataset()` with lazy `VolNetXWindowDataset` + single-pass `df.groupby("ticker", sort=True)` scaler/index extraction. | Cuts peak RAM from **37.9 GiB → 0.23 GiB** and eliminates ~3.6B redundant boolean DataFrame scans. |
| **2** | `volsense_core/models/volnetx.py` | Add `stride: int = 1`, `num_workers: int = 0`, `checkpoint_dir: str \| None = None` to `VolNetXConfig`; save best weights incrementally to disk on val improvement; log flushed epoch metrics (`train_loss`, `val_loss`, `lr`, `epoch_sec`) and return/store training history. | Enables fast `stride=2` ablations, crash-safe multi-hour local runs, and clean learning-curve plots in handoff reports. |
| **3** | `volsense_core/forecaster_core.py` | Fix stale default overrides in `VolSenseForecaster.fit()` (`:254-286`) so `VolNetXConfig` defaults are respected; fix `forecaster.save()` (`:531`) double-prefix (`volnetx_volnetx`); chunk `_predict_global_sliding()` into batches of `512` on MPS. | Prevents silent hyperparameter clobbering (`feat_dropout=0.0`, `embargo_days=0`), produces clean `models/volnetx_v2.{pth,meta.json}` stems, and caps eval GPU memory. |
| **4** | `volsense_core/utils/checkpoint_utils.py` | Persist full training provenance in `meta["config"]` (`vol_window`, `val_start`, `val_end`, `embargo_days`, `stride`, `seed`, `lr`, `weight_decay`, `loss_type`, `loss_horizon_weights`, `dataset_start`, `dataset_end`, `git_sha`). | Ensures every trained checkpoint is 100% reproducible and auditable. |
| **5** | `volsense_core/cli/train_model.py` | Support `.parquet` input alongside `.csv`, expose all `VolNetXConfig` CLI flags (`--val_end`, `--val_mode`, `--embargo_days`, `--feat_dropout`, `--emb_dim`, `--weight_decay`, `--grad_clip`, `--loss_type`, `--loss_horizon_weights`, `--cosine_schedule`, `--patience`, `--stride`). | Makes every ablation reproducible from a single CLI command. |
| **6** | `scripts/build_volnetx_dataset.py` `[NEW]` | Reproducible leak-free dataset builder writing to gitignored `data/processed/volnetx_v2_dataset.parquet` (with metadata JSON manifest, graceful logging of delisted tickers, explicit zeroing of `event_earnings_heat` for ETFs/FX/Crypto/Commodities, and `include=VOLNETX_22_EXTRA_FEATURES` to skip unused `vol_entropy`). | Avoids 507-ticker cache misses when 1 ticker delists, eliminates ETF earnings-heat contamination, and cuts feature engineering CPU time by skipping unused `vol_entropy`. |
| **7** | `scripts/evaluate_volnetx_ablation.py` `[NEW]` | Side-by-side out-of-sample evaluation comparing candidate `volnetx_v2` vs. shipped `models/volnetx` and `models/v507` on identical leak-free evaluation dates (overall, per-horizon `[1, 5, 10]`, per-sector, regime-wise calm/spike, QLIKE, directional AUC, Durbin–Watson). | Enforces objective, quantitative promotion gates before replacing production weights. |

*(All 7 items must pass `uv run ruff check .`, `uv run pytest -v`, and a fresh-context adversarial review with 0 High issues before starting Phase 1.)*

---

## 5. Leak-Free Dataset Generation Specification

### 5.1 Universe & Date Range
- **Universe:** Start from the canonical `507` tickers in `models/volnetx.meta.json` (`ticker_to_id` keys). Log any ticker that fails `yfinance` download or has `< 252` trading days as explicitly dropped in `data/processed/volnetx_v2_manifest.json` (expect ~495–507 active tickers in 2026).
- **Historical Span:** `start = "2005-01-01"` through latest completed market close (e.g., `2026-present`, ~21+ years, ~2.45M rows).
- **Storage Rule (Hard Stop):** Persist locally under `data/processed/` (explicitly gitignored — **never commit raw/processed datasets >10 MB to git**; expected Parquet size ~220–280 MB compressed).

### 5.2 Leak-Free Engineering Rules (Post-Milestone-2)
1. **Per-Ticker OHLCV Ingestion:** Fetch in chunked batches (e.g., 50 tickers per chunk with gentle sleep/backoff to avoid Yahoo Finance 429 rate-limits) and compute `return = adj_close.pct_change()` and `realized_vol = return.rolling(15).std() * sqrt(252)` strictly per ticker.
2. **Per-Ticker Rolling & EWM Features:** Run Milestone 2's fixed `build_features(df, include=VOLNETX_22_EXTRA_FEATURES, include_macro=True, include_earnings=True)` — guaranteed zero cross-ticker leakage and deterministic column order.
3. **Macro Features (`7` proxies):** Native-calendar `pct_change()` before union alignment and per-ticker `.ffill()`. Document known history starts (`HYG` Apr 2007, `BTC-USD` Sep 2014; zero-filled pre-inception).
4. **Earnings Heat Guard:** Force `event_earnings_heat = 0.0` for all non-equity asset classes (`ETF`, `FX`, `Crypto`, `Commodity` via `get_ticker_type_map("volnetx")`). **Important regime caveat:** `yfinance.Ticker.earnings_dates` only returns recent ~12–20 quarters (~3–5 years), meaning historical train rows (2005–2020) have `event_earnings_heat == 0.0` while recent train/val rows (2022–2026) have non-zero spikes. Our ablation grid explicitly tests **with vs. without `event_earnings_heat`** (or zero-ablation check) to confirm whether sparse recent earnings dates help or cause train/val covariate shift!
5. **Dataset Integrity Assertions (Automated Before Training):**
   - Assert exact 23 feature columns + `realized_vol` + `realized_vol_log` present and strictly finite on valid rows.
   - Assert zero cross-ticker boundary contamination (spot-check 5 random tickers recomputed standalone vs. panel).
   - Assert `event_earnings_heat.max() == 0.0` for `SPY`, `QQQ`, `TLT`, `GLD`, `BTC-USD`.

---

## 6. Temporal Split, Embargo & Validation Protocol

To prevent all look-ahead leakage and give an honest apples-to-apples comparison against shipped `models/volnetx` (`09_volnetx_evaluation.ipynb` evaluated `2024-01-01` → `2025-10-23`):

```text
|<-------------- TRAIN (strictly causal) -------------->|<- EMBARGO ->|<--- VAL (Tuning / Early Stop) --->|<- EMBARGO ->|<-- LOCKED HOLD-OUT TEST -->|
2005-01-25                                     2023-11-30  (30 days)   2024-01-01             2025-06-30    (30 days)    2025-08-01          Latest 2026
```

- **Training Split:** `date <= 2023-11-30` (`~18.9` years covering 2008 GFC, 2011 Euro crisis, 2013–17 calm, 2018 Volmageddon, 2020 COVID spike, 2022 rate-hike bear market).
- **Embargo 1 (`30` calendar days):** `2023-12-01` → `2023-12-31` (`split = -1`). Strictly excluded from **both** training targets AND training input windows (enforced by Milestone 3's `np.all(split_windows == 0)` check), eliminating overlap from the 15-day realized-vol rolling window + 10-day forecast horizon (`15 + 10 = 25 < 30` calendar days!).
- **Validation Split (Model Selection & Early Stopping):** `2024-01-01` → `2025-06-30` (`18` months, including Aug 2024 Yen-carry spike and Apr 2025 tariff vol shock). Per-ticker `TorchStandardScaler` is fitted **exclusively** on `date <= 2023-11-30`.
- **Embargo 2 (`30` calendar days):** `2025-07-01` → `2025-07-31`.
- **Locked Hold-Out Test Split (Untouched Until Final Promotion):** `2025-08-01` → `latest 2026` (never used for early stopping or hyperparameter selection; provides true forward generalization proof!).
- **Apples-to-Apples Benchmark Slice:** Also score both shipped `models/volnetx` and candidate `volnetx_v2` on the exact overlapping post-2025-08-01 hold-out slice (note: shipped `volnetx` had `2025-10-23` as its last dataset date, so **`2025-11-01` → `latest 2026`** is 100% strictly out-of-sample for **both** legacy `models/volnetx` AND `volnetx_v2`!).

---

## 7. Phased Execution Plan & Hyperparameter Ablation Grid

### Phase 0: Pre-Training Engineering PR (~1 session)
Implement items 1–7 from Section 4, run `uv run ruff check . && uv run pytest -v` (including unit tests verifying lazy `VolNetXWindowDataset` produces bit-for-bit identical batches to eager slicing and respects `embargo_days` + `stride`), and pass a 0-High adversarial review.

### Phase 1: Leak-Free Dataset Build & Audit (~10–20 min)
```bash
uv run python scripts/build_volnetx_dataset.py \
  --start 2005-01-01 \
  --output data/processed/volnetx_v2_dataset.parquet
```
Inspect `data/processed/volnetx_v2_manifest.json` (row count, ticker count, dropped tickers, NaN audit, ETF earnings-heat = 0 check).

### Phase 2: 2-Epoch M5 Hardware Benchmark (~2 min)
Run a 2-epoch timing + memory check on host M5 MPS (`batch_size=256` vs `512`, `num_workers=0` vs `2`, `stride=2`) while monitoring `vm_stat` / Activity Monitor swap (`0 MB` swap target). Lock the fastest swap-free DataLoader config before Phase 3.

### Phase 3: Controlled Ablation Sprint (`stride=2`, `epochs=35`, `patience=10`, `seed=42`)
Each run takes ~10–15 min on M5 MPS (~60–90 min total for 5 runs):

| Run ID | Key Change vs. Baseline | `batch_size` | `lr` | `loss_type` | `loss_horizon_weights` | Hypothesis Tested |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`A0_baseline`** | Faithful leak-free reproduction of shipped VolNetX (`h=128, L=2, do=0.3, fdo=0.2, wd=1e-3`) | `256` | `3e-4` | `mse` | `[0.40, 0.30, 0.30]` | Establishes clean post-leakage baseline |
| **`A1_h1_weighted`** | Higher 1-day weight | `256` | `3e-4` | `mse` | `[0.55, 0.25, 0.20]` | Closes 1d RMSE gap vs `v507` while keeping 5d/10d skill |
| **`A2_huber`** | Symmetric Huber loss (`delta=1.0`, no train/val tail-weight mismatch) | `256` | `3e-4` | `huber` | `[0.50, 0.30, 0.20]` | Tests whether removing 2.5× MSE tail asymmetry improves calibration & MAE |
| **`A3_wider`** | Slightly larger capacity (`hidden_dim=160`, `dropout=0.35`, `feat_dropout=0.15`) | `256` | `2.5e-4` | best of A0–A2 | best of A0–A2 | Tests capacity ceiling now that feature leakage is removed |
| **`A4_earnings_ablation`** | Zero out `event_earnings_heat` *(keeps 23-feature schema intact)* | `256` | best | best | best | Diagnoses whether sparse `yfinance` recent-only earnings dates cause train/val shift |

Track every run in a structured experiment table (`docs/experiments/volnetx_v2_runs.json` / rendered into final handoff HTML): train/val loss, epoch time, peak RSS, and per-horizon validation RMSE, MAE, R², QLIKE, and Direction AUC.

### Phase 4: Full-Fidelity Final Training (`stride=1`, 3-Seed Stability Check)
Take the winning configuration from Phase 3 and run full-resolution `stride=1`, `epochs=50`, `patience=15`, `cosine_schedule=True`, `grad_clip=0.5` across `seed=42` (plus optional seeds `123`, `777` to verify variance `< 1%` on val RMSE).
```bash
uv run volsense-train \
  --data data/processed/volnetx_v2_dataset.parquet \
  --method volnetx \
  --device mps \
  --window 65 \
  --horizons 1 5 10 \
  --val_start 2024-01-01 \
  --val_end 2025-06-30 \
  --embargo_days 30 \
  --batch_size 256 \
  --stride 1 \
  --epochs 50 \
  --patience 15 \
  --lr 3e-4 \
  --weight_decay 1e-3 \
  --grad_clip 0.5 \
  --cosine_schedule \
  --seed 42 \
  --save_dir models \
  --version volnetx_v2
```

### Phase 5: Out-of-Sample Evaluation & Promotion Gates
Run `scripts/evaluate_volnetx_ablation.py` on the locked hold-out window (`2025-11-01` → `latest 2026`, strictly unseen by **both** shipped `models/volnetx` and candidate `volnetx_v2`).

**Mandatory Promotion Criteria (ALL must pass before replacing `models/volnetx`):**
1. **Accuracy Gate:** `volnetx_v2` beats or matches shipped `models/volnetx` on **5d and 10d RMSE/R²/QLIKE** AND narrows or beats 1d RMSE on the strictly out-of-sample post-`2025-11-01` window.
2. **Stability & Calibration Gate:** Zero `NaN`/`Inf` predictions across all active tickers, mean log-vol bias `|mean(pred - true)| < 0.05`, and no single sector degrades >10% RMSE vs. shipped `volnetx`.
3. **Inference Compatibility Gate:** Loads cleanly via `volsense_inference.model_loader.load_model("volnetx", device="cpu")` with `weights_only=True` and `strict=True`, runs end-to-end through `VolSenseService` & `AppTest`, and produces healthy distribution across all 8 `SignalEngine` positions.
4. **Artifact Size Gate:** Portable `models/volnetx.pth` (~1.8 MiB) + `models/volnetx.meta.json` (~1.0 MiB) = **< 3.5 MiB total** (retiring the 16 MiB legacy `.full.pkl`/`_bundle.pkl` files once verified).

### Phase 6: Promotion PRs (Human-Gated Merges Only)
1. Open PR to `main` replacing `models/volnetx.{pth,meta.json}` (with full evaluation table, learning curves, sector breakdown, and `docs/handoffs/volnetx-v2-retraining.html`).
2. Open synced PR to `streamlit_branch` updating `models/volnetx.{pth,meta.json}` so Streamlit Community Cloud serves the retrained leak-free weights immediately upon merge.

---

## 8. Open Decisions for User Approval Before Starting

1. **Universe Handling for Newly Delisted Tickers (since Oct 2025):** Keep strictly active tickers from the 507 list (updating `ticker_to_id` to active count ~495–507), or replace delisted names with current S&P 500 constituents (updating `SECTOR_MAP_507` simultaneously)? *(Recommended: keep strictly active subset of the 507 list for clean apples-to-apples comparison vs. shipped `volnetx`.)*
2. **Legacy Pickle Retirement:** On promotion, should we remove the 16 MiB `models/volnetx.full.pkl` and `models/volnetx_bundle.pkl` files (since `model_loader.py` now loads `.pth + .meta.json` natively with `weights_only=True`)? *(Recommended: yes—keeps repo and Streamlit Cloud builds lean.)*
3. **Final Training Depth:** Approve starting with Phase 0 (pre-training PR) → Phase 1–2 (dataset + 2-epoch M5 benchmark) → Phase 3–4 (5-run ablation + `stride=1` final run)?
