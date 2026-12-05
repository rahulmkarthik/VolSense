# VolNetX v2 Retraining Specification & Local M5 MacBook Execution Plan (Rev 2)

> **Status:** Revised Spec & Plan (Incorporating All Adversarial Review Blockers, Pre-Promotion Fixes & Advisories — Awaiting Final Approval Before Phase 0)  
> **Target Hardware:** 15-inch MacBook Air/Pro, Apple M5 (2026), 16 GB Unified Memory, PyTorch `2.15.0` Apple Silicon Metal (`mps`)  
> **Target Model:** `volnetx_v2` (promoted to `models/volnetx.{pth,meta.json}` on `main` and `streamlit_branch` only after passing all promotion gates)

---

## 1. Executive Summary & Motivation

The currently deployed `models/volnetx` checkpoint (`452,174` parameters, committed Dec 6, 2025 via `feature/volnetx`) was trained on a Google Colab NVIDIA Tesla T4 (16 GB VRAM) using `master_lstm_dataset_v2.csv` (`2,378,068` rows × `38` columns, `2005-01-25` to `2025-10-23`). Following our Milestones 1–5 architectural audit and subsequent adversarial plan review, we confirmed five root causes requiring a clean leak-free retraining and pre-training hardening sprint:

1. **Pre-Milestone-2 Feature Leakage:** The legacy Colab dataset was built before `volsense_core/data/feature_engineering.py` grouped 8 rolling/EWM features (`vol_20d`, `vol_60d`, `return_sharpe_20d`, `vol_skew_20d`, `vol_kurt_20d`, `vol_entropy`, `rsi_14`, `macd_diff`) and macro `.ffill()` per ticker, bleeding trailing rows of ticker $A$ into leading rows of ticker $B$.
2. **Pre-Milestone-3 Unimplemented Embargo & Split Masking:** Legacy `VolNetX` declared `embargo_days=30`, `val_end`, and `val_mode` without assigning split `-1` or masking embargo windows out of training inputs.
3. **Production Earnings-Heat Zero-Std Blowup:** In shipped `models/volnetx.meta.json`, **86 of 507 tickers** have `std_ = 0` for `event_earnings_heat` (including real equity `DD`), while `SPY` carries anomalous non-zero heat (`mean = 0.00777`). Because `TorchStandardScaler.transform()` divides by `std + 1e-8` and inference has no shared eligibility guard, any non-zero earnings heat at serve time produces a **`1e6–1e8` z-score blowup** (`exp(pred)` overflow).
4. **Silent Serve-Time Embedding & Cache Hazards:** Unknown tickers outside `ticker_to_id` currently fall back silently to ticker `0`'s embedding (`predictor.py:56-61`), tickers with `< W + max_h` training rows receive untrained random embeddings, and daily snapshot cache keys (`vol_cache_{model_version}_{date}`) would serve old weights until midnight on promotion day.
5. **Legacy Pickle Bloat & Missing Provenance:** Shipped `models/volnetx.*` carries ~16.5 MiB of CUDA-pickled `.full.pkl` / `_bundle.pkl` files alongside `.pth` + `.meta.json` (total 18.2 MiB) and stores an empty `config: {}` dict in `.meta.json`. Retraining with Milestone 3's portable serializer produces a clean **~2.8 MiB** `.pth + .meta.json` pair (an 85% repo-size reduction for Streamlit Community Cloud) with complete training provenance.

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
| **Target** | `realized_vol_log = log(realized_vol + 1e-6)` | `realized_vol` = **15-day** rolling std of daily `adj_close` `pct_change()` × $\sqrt{252}$ (identical to `fetch.build_dataset(window=15)`) |
| **Input Features (`F = 23`)** | Ordered list below | 1 base (`return`) + 22 engineered features |
| **Embeddings & Hidden** | `emb_dim=16`, `hidden_dim=128`, `num_layers=2` (LSTM) | Concat input dim `23 + 16 = 39` |
| **Attention & Transformer** | `use_feature_attention=True`, `use_transformer=True` | 1× `TransformerEncoderLayer(d=128, nhead=4, ff=512, norm_first=True)` |
| **Regularization** | `dropout=0.3`, `feat_dropout=0.2` | `use_layernorm=True`, `separate_heads=True`, residual linear head |
| **Per-Ticker Scaling** | 507 `TorchStandardScaler` states (`mean_`, `std_`) | Fitted strictly on `split == 0` training rows per ticker |

**Exact 23 Ordered Features (`VOLNETX_23_FEATURES` — canonical contract):**
1. `return` *(base)*
2. `vol_10d`, `vol_20d`, `vol_60d`, `vol_3d`, `vol_vol`, `vol_ratio`, `vol_chg` *(7 rolling vol dynamics)*
3. `abs_return`, `market_stress`, `vol_stress`, `rsi_14` *(4 price/stress/technical)*
4. `macro_VIX`, `macro_CreditSpread`, `macro_Curve`, `macro_USD`, `event_earnings_heat`, `macro_Oil`, `macro_Rates`, `macro_BTC` *(7 macro + 1 earnings)*
5. `return_sharpe_20d`, `skew_5d`, `skew_scaled_return` *(3 return distribution)*

> **Metadata Contract Invariant:** Always persist `vol_window: 15` at the **root** of `.meta.json` (where `Forecast` reads `meta["vol_window"]` at `forecast_engine.py:60-65`) as well as in `meta["config"]`. **Never** write `y_mean` or `y_std` into `volnetx` metadata—`predict_single()` treats their presence as standardized target scaling and would corrupt log-vol outputs.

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
| **Persistence (`rv_t → rv_{t+h}`)** | **1d / 5d / 10d** | *Computed in Phase 5* | *Computed* | *Computed* | *Computed* | *Computed* | `0.5000` |

> **Key Quantitative Observation:** Because 14 of the 15 daily returns in tomorrow's 15-day realized volatility are already present in today's 15-day realized volatility, high 1d R² (~0.86) is heavily driven by persistence. Adding the **persistence random-walk baseline (`rv_t → rv_{t+h}`)** directly to `scripts/evaluate_volnetx_ablation.py` ensures we measure genuine forecast skill beyond persistence at every horizon (`1d`, `5d`, `10d`), while also tracking whether `volnetx_v2` closes the 1d RMSE gap vs `v507` (`0.0433` vs `0.0380`).

---

## 3. 15-inch M5 MacBook (16 GB Unified Memory) Resource, Memory & Runtime Engineering

### 3.1 Dataset Memory Budget & Vectorized Batch Gathering

With `W = 65` and `F = 23` `float32` features, a single sequence window occupies `65 × 23 × 4 = 5,980 bytes`. Across ~500 active tickers and ~21 years (`2005-01-01` to `2026-present`, ~`2.45M` rows, ~`2.08M` train windows + ~`289k` val windows at `stride=1`):

| Component / Phase | Current Eager Code | Planned Lazy + Vectorized Pipeline | Safe on 16 GB M5? |
| :--- | :---: | :---: | :---: |
| **Phase 1: `build_features()` peak RSS** | ~5–7 GiB | **~5–7 GiB** *(log peak RSS in manifest; close other heavy apps during Phase 1)* | **YES** (run solo) |
| **Phase 3–4: Parquet load + `build_volnetx_dataset()` peak** | **`37.86 GiB`** *(3 copies of `(2.08M, 65, 23)` + pandas)* | **~2.0–4.0 GiB** *(via `read_parquet(columns=...)` + float32 downcast + single `groupby` pass, freeing `df` after extraction)* | **YES** |
| **Steady-state training dataset RAM** | `13.70 GiB` | **`~0.23 GiB`** *(flattened contiguous `float32` array `(N_rows, 23)` + `int32` `(offset, end)` indices)* | **YES (~60× smaller)** |
| **Model + Grads + AdamW (`452k` fp32)** | `6.90 MiB` | `6.90 MiB` | **YES** |
| **MPS Batch Activations (`bs=256` / `512`)** | `~327 / 655 MiB` | `~327 / 655 MiB` | **YES** |

**Vectorized Batch Gather (Eliminating Per-Sample Python Overhead):**
- Per-sample `__getitem__` + `DataLoader` `default_collate` incurs ~10–20 µs × 2.08M samples ≈ **30–60 seconds/epoch** of pure Python overhead at `num_workers=0`, while `num_workers > 0` on macOS (`spawn`) duplicates the dataset across worker processes.
- **Design:** Flatten all tickers into one contiguous `float32` matrix `X_flat` `(N_total_rows, F)` and `y_flat` `(N_total_rows,)` plus an `int32` index array of valid window end offsets `end_indices` and `ticker_ids`. A custom vectorized `VolNetXBatchIterator` / `BatchSampler` gathers an entire batch of `B` windows in **one vectorized NumPy/PyTorch indexing op** (`X_flat[batch_ends[:, None] - W + arange(W)]`), running cleanly on the main thread (`num_workers=0`, `pin_memory=False`, zero `spawn` copies!).

### 3.2 Realistic Apple Silicon `mps` Throughput & Hard 7-Hour Budget Gate

A 2-layer LSTM (`hidden=128`) + 1-layer Transformer (`d=128, nhead=4, L=65`) forward + backward + AdamW step at `batch_size=256` on M5 MPS realistically runs in the **20–60 optimizer steps/s (`it/s`)** band (not 116–232 it/s). At **40 it/s**, an unpruned 5-run `stride=2` sweep + 3-seed `stride=1` final run takes **~14 hours**—too long for a single overnight window:

| Phase | Train Steps (plus Val Fwd) | At 25 it/s | At 40 it/s | At 60 it/s |
| :--- | :--- | :---: | :---: | :---: |
| Unpruned Phase 3 (`5 runs × 35 ep × 4,063`) | `711k` train + `~200k` val | `~8.8 h` | `~5.5 h` | `~3.7 h` |
| **Budget-Cut Phase 3 (`4 runs × 20 ep × 2,032`, `stride=4`)** | `163k` train + `~90k` val | **`~2.4 h`** | **`~1.5 h`** | **`~1.0 h`** |
| Phase 4 Single Seed (`seed=42`, `50 ep × 8,125`, `stride=1`) | `406k` train + `~57k` val | `~4.9 h` | **`~2.9 h`** | **`~2.0 h`** |
| Phase 4 Multi-Seed (`seeds 123, 777` — Night 2 only) | `812k` train + `~114k` val | `~9.8 h` | `~5.8 h` | `~4.0 h` |

**Mandatory Phase 2 Hard Compute-Budget Gate (`<= 7.0 hours` overnight ceiling):**
1. Measure actual host M5 `train_it_s` and `val_it_s` over 2 epochs (with `PYTORCH_ENABLE_MPS_FALLBACK` **unset**).
2. Automatically project total wall-clock hours for queued Phase 3 + Phase 4 (`seed=42`).
3. **Pre-Committed Budget Cuts (applied deterministically if projection > 7.0 h):**
   - **Cut Tier 1:** Run Phase 3 ablations at `stride=4`, `epochs=20`, `patience=5` (cuts Phase 3 by ~4.4× while evaluating every epoch on the **full `stride=1` validation set**!).
   - **Cut Tier 2:** If still > 7.0 h, drop `A3_wider` (`h=160`) from the overnight queue and run `A0`, `A1`, `A2`, `A4` only.
   - **Cut Tier 3:** Always defer additional stability seeds (`123`, `777`) to a **second night**—only executed if `seed=42` passes all promotion gates.
4. **MPS Runtime Stability Rules:**
   - **Keep `float32`** (no `float16` AMP on LSTM + LayerNorm + Transformer on MPS).
   - **Avoid per-step GPU→CPU sync:** Accumulate training loss tensor on `mps` device and call `.item()` only every **100 steps** (instead of 8,125 host syncs per epoch!).
   - **Per-step Non-Finite Guard:** Check `torch.isfinite(loss)` and `torch.isfinite(grad_norm)` on every step; skip optimizer step on non-finite batch, log warning, and **abort cleanly after `5` consecutive non-finite steps** (never burn 15 patience epochs on dead NaN AdamW moments). Also assert `torch.isfinite` on every validation batch.

---

## 4. Pre-Training Engineering Prerequisites (`feat/volnetx-local-training-prep` PR)

All **blockers (🔴)** below MUST be implemented, unit-tested (`uv run ruff check . && uv run pytest -v`), and pass a 0-High fresh-context review before running Phase 1. **Pre-promotion items (🟠)** can land in the same PR or a dedicated pre-promotion PR before replacing `models/volnetx`.

### 4.1 Must-Fix Before Launching Training (🔴 Blockers)

| # | Priority | Target File(s) | Required Change & Verification |
| :-: | :-: | :--- | :--- |
| **1** | 🔴 `H1` | `.gitignore` | Add `data/processed/` and `data/**/*.parquet` to `.gitignore` (currently only `data/**/*.csv` is ignored!). Verify `git check-ignore data/processed/volnetx_v2_dataset.parquet` exits `0` in dataset builder & tests. |
| **2** | 🔴 `C1` | `volsense_core/cli/train_model.py`, `volsense_core/forecaster_core.py`, `volsense_core/utils/checkpoint_utils.py`, `runs/*.json` | Introduce Pydantic-validated `--run_config runs/<id>.json` as the **single source of truth**; change all CLI override flags to `default=None` so unset flags never clobber config defaults; remove stale `VolSenseForecaster.fit()` default overrides (`:254-286`); fix `forecaster.save()` double-prefix (`volnetx_volnetx`); write `vol_window: 15` at **meta root** AND full resolved provenance into `meta["config"]` (explicitly forbidding `y_mean`/`y_std` for `volnetx`); add unit test asserting saved `meta["features"]` equals exact 23 ordered names. |
| **3** | 🔴 `§2` | `volsense_core/data/universe.py`, `volsense_core/data/feature_engineering.py`, `volsense_core/utils/scalers.py` | (a) Fix `get_ticker_type_map()` so commodity ETFs (`GLD`, `SLV`, `USO`, `DBC`, `UCO`, `GDX`, `CORN`, etc.) are not typed `Equity`, and define an explicit **`EARNINGS_ELIGIBLE_TICKERS`** set (true corporate equities only). Move the eligibility guard directly inside the **shared** `add_earnings_heat()` / `build_features()` path so training and serving execute identical code. (b) Add a minimum std floor in `TorchStandardScaler.fit()` **and** `transform()` (`std = torch.where(std < 1e-6, torch.ones_like(std), std)`) so zero-variance features (including existing shipped scalers like `DD`) produce `0.0` instead of `1e8` explosions. |
| **4** | 🔴 `L1` | `scripts/build_volnetx_dataset.py`, `volsense_core/data/feature_engineering.py` | Build `realized_vol` strictly through `fetch.build_dataset(window=15)` (never letting `compute_base_features()` fall back to its 10-day `min_periods=3` default!). Add unit test asserting builder `realized_vol` matches `Forecast` inference `realized_vol` bit-for-bit on a synthetic ticker. Also make `add_market_features()` skip `vol_entropy` when `include` is specified and excludes `"vol_entropy"` (honest CPU speedup, fixing `M6`). |
| **5** | 🔴 `M1/M2` | `volsense_core/models/volnetx.py`, `volsense_core/forecaster_core.py`, `scripts/benchmark_m5_mps.py` | (a) Replace eager `TensorDataset` with flattened contiguous `float32` arrays + vectorized batch gather (`VolNetXBatchIterator`) and single-pass `df.groupby("ticker", sort=True)` (zero triple scans). (b) Add `stride`, `val_stride=1`, incremental best-checkpoint saving, epoch metrics history, 100-step device-side loss accumulation (`M3`), and **per-step non-finite loss/grad-norm guard with abort after 5 consecutive failures** (`M1`). (c) Chunk `_predict_global_sliding()` into batches of `512` on MPS. (d) Build `scripts/benchmark_m5_mps.py` running fixed-batch **CPU vs. MPS parity** in `.train()` mode (outputs + grads, `max\|Δ\| < 1e-4`) AND `.eval()`/`no_grad` mode (`max\|Δ\| < 1e-4`) with `PYTORCH_ENABLE_MPS_FALLBACK` unset (`M2`), plus the **7-hour compute budget calculator** (`R1`). |
| **6** | 🔴 `R2/R3` | `volsense_core/models/volnetx.py`, `scripts/evaluate_volnetx_ablation.py` | Compute **one canonical selection & early-stopping metric** identically across all runs on the **full `stride=1` validation set**: **equal-horizon mean RMSE on realized-vol scale** `mean(RMSE_1d, RMSE_5d, RMSE_10d)`, plus secondary logging of equal-horizon **QLIKE**, per-horizon RMSE/MAE/R²/Dir-AUC, and **persistence baseline (`rv_t → rv_{t+h}`)** (`L6`). Ensure `A2_huber` uses the exact same horizon weights as `A1` (`[0.55, 0.25, 0.20]`) so loss type is unconfounded (`R3`). |

### 4.2 Must-Fix Before Promotion (🟠 High — Required Before Replacing `models/volnetx`)

| # | Priority | Target File(s) | Required Change |
| :-: | :-: | :--- | :--- |
| **7** | 🟠 `C2` | `volsense_inference/predictor.py`, `volsense_inference/service.py` | Source `VolSenseService.get_universe_tickers(model_version)` from `meta["ticker_to_id"]` first (falling back to `get_sector_map()` only if absent). In `predict_batch()` / `predict_single()`, **skip and report** tickers missing from `ticker_to_id`/`scalers` rather than silently aliasing them to ticker `0`'s embedding. |
| **8** | 🟠 `C3` | `volsense_core/models/volnetx.py`, `scripts/build_volnetx_dataset.py` | Enforce a minimum **training-split row threshold** of **`W + max_h + 252 = 327` rows** (`date <= 2023-11-30`) per ticker before assigning a `ticker_to_id` embedding; exclude insufficient tickers and log them cleanly in `volnetx_v2_manifest.json` so no random untrained embeddings ever ship. |
| **9** | 🟠 `C4` | `volsense_inference/persistence.py` (and promotion runbook) | Append a short 8-char SHA-256 fingerprint of `models/<model>.meta.json` (or `.pth`) to the daily cache filename (`vol_cache_{model}_{ckpt_hash}_{date}.json`) so promoting new weights mid-day **automatically invalidates** stale snapshots instead of serving old predictions until midnight! |
| **10** | 🟠 `L6` | `scripts/evaluate_volnetx_ablation.py` | Include naive **persistence (`rv_hat_{t+h} = rv_t`)** alongside shipped `models/volnetx`, `models/v507`, and `GARCH(1,1)` in the promotion report; require `volnetx_v2` to beat persistence across all three horizons (`1d`, `5d`, `10d`). |
| **11** | 🟡 `C6` | `volsense_inference/forecast_engine.py`, `volsense_inference/service.py` | Bump default `lookback_days` from `200` → **`240`** (~165 trading days ≥ 75-day `vol_60d` warm-up + 65-day model window) to eliminate leading `vol_60d = 0` warm-up skew at inference. Document subset `market_stress` and crypto weekend cross-section behavior. |

---

## 5. Leak-Free Dataset Generation Specification (Phase 1)

### 5.1 Universe, Date Span & Honest Bias Disclosure
- **Candidate Universe:** Start from the canonical `507` tickers in `models/volnetx.meta.json` (`ticker_to_id` keys).
- **Eligibility Filtering:** Drop any ticker that fails `yfinance` download OR has **`< 327` training-split rows** (`date <= 2023-11-30`, i.e., `W=65 + max_h=10 + 252` trading days) so every shipped embedding receives at least 1 full year of training windows (`C3`). Log all dropped tickers + reasons in `data/processed/volnetx_v2_manifest.json`.
- **Historical Span:** `start = "2005-01-01"` through latest completed market close (`2026-present`, ~21+ years, ~2.45M rows).
- **Storage & Git Safety (`H1`):** Save to `data/processed/volnetx_v2_dataset.parquet` (downcast numeric features to `float32`, ~120–160 MB compressed) after verifying `git check-ignore` matches the output path. Log peak RSS during Phase 1 in the manifest.
- **Documented Methodological Caveats (Recorded in Final Handoff):**
  - **Survivorship Bias (`L5`):** Applying the 2025–2026 surviving universe back to 2005 biases historical tails slightly downward (e.g., excludes Lehman/Enron/SVB). Accepted and documented for continuity with shipped `volnetx`/`v507`.
  - **Earnings Announcement Look-Ahead (`L4`):** `event_earnings_heat` uses realized announcement dates up to 60 days ahead (dates are typically confirmed ~30 days out, giving mild look-ahead with heat `<= 1/31` in days 31–60) AND `yfinance` only returns ~3–5 years of history. Tested explicitly in `A4`!

### 5.2 Leak-Free Engineering Pipeline
1. **OHLCV + Exact 15-Day Target (`L1`):** Fetch in 50-ticker batches with retry/backoff, and build base returns & `realized_vol` **strictly via `fetch.build_dataset(window=15)`** (exact parity with live `Forecast`, never `compute_base_features()`'s 10-day fallback).
2. **Per-Ticker Features + Shared Earnings Guard (`§2`):** Call `build_features(df, include=VOLNETX_22_EXTRA_FEATURES, include_macro=True, include_earnings=True)` which runs the shared `EARNINGS_ELIGIBLE_TICKERS` guard identically for training and inference and skips unused `vol_entropy` (`M6`).
3. **Automated Pre-Training Integrity Assertions:**
   - `git check-ignore data/processed/volnetx_v2_dataset.parquet` passes (`H1`).
   - Exact 23 feature columns (`VOLNETX_23_FEATURES`) + `realized_vol` + `realized_vol_log` present and finite.
   - Builder `realized_vol` == `Forecast` `build_dataset(window=15)` `realized_vol` on spot-checked tickers (`L1`).
   - Zero cross-ticker boundary contamination (spot-check 5 random tickers standalone vs. panel).
   - `event_earnings_heat.max() == 0.0` for `SPY`, `QQQ`, `TLT`, `GLD`, `SLV`, `USO`, `DBC`, `BTC-USD` (`§2`).

---

## 6. Temporal Split, Embargo & Validation Protocol

```text
|<-------------- TRAIN (strictly causal) -------------->|<- EMBARGO 1 ->|<--- VAL (Tuning / Early Stop) --->|<- EMBARGO 2 ->|<-- LOCKED HOLD-OUT TEST -->|
2005-01-25                                     2023-11-30  (30 cal days)  2024-01-01             2025-06-30   (30 cal days)   2025-08-01           Latest 2026
                                                           (~20 trad d)   (--val_end 2025-07-01 exclusive)
```

- **Training Split (`split == 0`):** `date <= 2023-11-30` (`~18.9` years covering 2008 GFC, 2011 Euro crisis, 2013–17 calm, 2018 Volmageddon, 2020 COVID spike, 2022 bear market). Per-ticker `TorchStandardScaler` (with `std_floor = 1e-6 -> 1.0`) is fitted **exclusively** on `split == 0`.
- **Embargo 1 (`30` calendar days, `split == -1`):** `2023-12-01` → `2023-12-31`. Why 30 calendar days is sufficient (`L2`): `target_splits` already requires every horizon target (`1d, 5d, 10d`) to satisfy `split == 0`, so the embargo only needs to cover the **15-trading-day** rolling `realized_vol` return window; 30 calendar days yields ~20 trading days (`20 >= 15`), guaranteeing zero return overlap between the last training target and the first validation target (`2024-01-02`).
- **Validation Split (`split == 1`):** `2024-01-01 <= date < 2025-07-01` (`--val_start 2024-01-01 --val_end 2025-07-01`, inclusive of `2025-06-30`, fixing `L3`). Always evaluated at **`val_stride = 1`** (full validation set) for apples-to-apples model selection across all ablations (`R2`).
- **Embargo 2 (`30` calendar days):** `2025-07-01` → `2025-07-31`.
- **Locked Hold-Out Test Split (Untouched Until Final Evaluation):** `2025-08-01` → `latest 2026`.
  - **Strictly Mutually Unseen Benchmark Slice:** `2025-11-01` → `latest 2026` (shipped `models/volnetx` ended `2025-10-23`, so `2025-11-01+` is 100% out-of-sample for **both** legacy `models/volnetx` AND `volnetx_v2`!).

---

## 7. Phased Execution Plan, Single-Source Run Config & Ablation Grid

### Phase 0: Pre-Training Engineering PR (`feat/volnetx-local-training-prep`)
Implement Section 4.1 (and optionally 4.2), pass `uv run ruff check . && uv run pytest -v` (including lazy-vs-eager equivalence, 15d RV parity, shared earnings guard + std floor, `--run_config` 23-feature assertion, and non-finite loss abort tests), and pass a 0-High fresh-context adversarial review.

### Phase 1: Leak-Free Dataset Build & Audit (~10–25 min, solo on M5)
```bash
uv run python scripts/build_volnetx_dataset.py \
  --start 2005-01-01 \
  --val_start 2024-01-01 \
  --min_train_rows 327 \
  --output data/processed/volnetx_v2_dataset.parquet
```
Inspect `data/processed/volnetx_v2_manifest.json` (row count, active tickers, dropped tickers, peak RSS, ETF earnings-heat = 0, 15d RV parity check).

### Phase 2: Hard M5 MPS Parity & 7-Hour Budget Gate (~3–5 min)
Run on host shell with `PYTORCH_ENABLE_MPS_FALLBACK` **unset**:
```bash
env -u PYTORCH_ENABLE_MPS_FALLBACK uv run python scripts/benchmark_m5_mps.py \
  --data data/processed/volnetx_v2_dataset.parquet \
  --batch_sizes 256 512 \
  --budget_hours 7.0
```
**Gate Must Pass ALL 3 Checks Before Phase 3:**
1. **CPU↔MPS Parity (Train Mode):** Fixed batch fwd+bwd outputs and parameter gradients match CPU within `max|Δ| < 1e-4` (`M2`).
2. **CPU↔MPS Parity (Eval Mode):** Fixed batch `model.eval()` + `torch.no_grad()` outputs match CPU within `max|Δ| < 1e-4` (`M2`).
3. **Swap & Budget Gate:** Zero SSD swap (`vm_stat` delta ≈ 0), measured `train_it_s` & `val_it_s` logged, and Phase 3/4 schedule auto-sized to fit `<= 7.0 h` using the pre-committed cut tiers in Section 3.2 (`R1`).

### Phase 3: Controlled Ablation Sprint (Unified Selection Metric on Full `stride=1` Val Set)
All runs are driven by JSON configs under `runs/` (single source of truth, `C1`) and ranked by **one canonical selection metric**: equal-horizon mean annualized RMSE `mean(RMSE_1d, RMSE_5d, RMSE_10d)` on the **full `stride=1` validation set** (`R2`), with equal-horizon QLIKE as secondary tie-breaker. Default ablation budget uses `stride=2` (or `stride=4, epochs=20, patience=5` if Phase 2 budget gate triggers Cut Tier 1):

| Run ID | Config Diff vs. `A0_baseline` | `loss_type` | `loss_horizon_weights` | Features | Hypothesis Tested |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`A0_baseline`** | Faithful leak-free reproduction (`h=128, L=2, emb=16, do=0.3, fdo=0.2, lr=3e-4, wd=1e-3, clip=0.5, bs=256`) | `mse` | `[0.40, 0.30, 0.30]` | `23` | Clean leak-free baseline |
| **`A1_h1_weighted`** | Higher 1d loss weight | `mse` | `[0.55, 0.25, 0.20]` | `23` | Closes 1d RMSE gap vs `v507` while preserving 5d/10d skill |
| **`A2_huber`** | Symmetric `HuberLoss(delta=1.0)` *(identical weights to `A1` — unconfounded, fixing `R3`!)* | `huber` | `[0.55, 0.25, 0.20]` | `23` | Isolates effect of removing 2.5× MSE tail train/val asymmetry |
| **`A3_wider`** *(Cut Tier 2 optional)* | `hidden_dim=160, dropout=0.35, feat_dropout=0.15, lr=2.5e-4` | best of A0–A2 | best of A0–A2 | `23` | Tests capacity ceiling post-leakage fix |
| **`A4_no_earnings`** | Drops `event_earnings_heat` (`include_earnings=False` — clean 22-feature schema, zero serve-time `std=0` risk!) | best of A0–A2 | best of A0–A2 | `22` | Diagnoses whether sparse `yfinance` recent-only earnings dates help or cause train/val covariate shift |

### Phase 4: Full-Fidelity Final Training (`stride=1`, Single-Source JSON Config)
Run the winning Phase 3 config at full `stride=1` with `seed=42` via `--run_config` (never bare CLI flags, fixing `C1`):

```json
// runs/volnetx_v2_final.json (example for winning config)
{
  "data_path": "data/processed/volnetx_v2_dataset.parquet",
  "method": "volnetx",
  "device": "mps",
  "target_col": "realized_vol_log",
  "vol_window": 15,
  "extra_features": [
    "vol_10d", "vol_20d", "vol_60d", "vol_3d", "vol_vol", "vol_ratio", "vol_chg",
    "abs_return", "market_stress", "vol_stress", "rsi_14",
    "macro_VIX", "macro_CreditSpread", "macro_Curve", "macro_USD",
    "event_earnings_heat", "macro_Oil", "macro_Rates", "macro_BTC",
    "return_sharpe_20d", "skew_5d", "skew_scaled_return"
  ],
  "window": 65,
  "horizons": [1, 5, 10],
  "emb_dim": 16,
  "hidden_dim": 128,
  "num_layers": 2,
  "dropout": 0.3,
  "feat_dropout": 0.2,
  "val_mode": "causal",
  "val_start": "2024-01-01",
  "val_end": "2025-07-01",
  "embargo_days": 30,
  "batch_size": 256,
  "stride": 1,
  "val_stride": 1,
  "epochs": 50,
  "patience": 15,
  "lr": 0.0003,
  "weight_decay": 0.001,
  "grad_clip": 0.5,
  "loss_type": "mse",
  "loss_horizon_weights": [0.55, 0.25, 0.20],
  "cosine_schedule": true,
  "seed": 42,
  "save_dir": "models",
  "version": "volnetx_v2"
}
```

```bash
env -u PYTORCH_ENABLE_MPS_FALLBACK uv run volsense-train --run_config runs/volnetx_v2_final.json
```

- **Night 2 Multi-Seed Check (Conditional):** Only if `seed=42` passes Phase 5 gates, optionally run `seeds 123, 777` on a second night to verify `< 1%` validation RMSE variance.
- **Optional Phase 4b (Recency Refit, `R4`):** Since Phase 4 trains only through `2023-11-30` (missing 2024–2025 regimes), once hyperparameters and optimal epoch count $E^*$ are locked, optionally train a deployment candidate for fixed $E^*$ epochs on `date <= 2025-09-30` (preserving a 30-day embargo before `2025-11-01`) and evaluate on the strictly unseen `2025-11-01..latest 2026` hold-out!

### Phase 5: Out-of-Sample Evaluation & Promotion Gates
Run `scripts/evaluate_volnetx_ablation.py` on the strictly mutually unseen hold-out window (`2025-11-01` → `latest 2026`), comparing:
- Candidate `volnetx_v2` (and optional Phase 4b refit)
- Shipped `models/volnetx`
- Shipped `models/v507`
- **Persistence baseline (`rv_hat_{t+h} = rv_t`)** (`L6`)

**Mandatory Promotion Criteria (ALL must pass before replacing `models/volnetx`):**
1. **Beat Persistence Gate (`L6`):** `volnetx_v2` strictly beats naive persistence (`rv_t → rv_{t+h}`) on RMSE and QLIKE across **all three horizons (`1d`, `5d`, `10d`)**.
2. **Beat Legacy VolNetX Gate:** `volnetx_v2` beats or matches shipped `models/volnetx` on equal-horizon mean RMSE and QLIKE (and specifically 5d/10d RMSE/R²) on the strictly unseen `2025-11-01+` hold-out window.
3. **Stability, Calibration & Tail Safety Gate:** Zero `NaN`/`Inf` predictions across all active tickers, mean log-vol bias `|mean(pred - true)| < 0.05`, max `|z-score|` sane on serve-time inputs (zero `1e6` earnings-heat blowups!), and no sector degrades >10% RMSE vs. shipped `volnetx`.
4. **Pre-Promotion Inference Fixes Landed (`C2`, `C3`, `C4`):** Unknown tickers skipped (never aliased to id `0`), minimum 327 training rows enforced, and checkpoint-hash cache invalidation active (plus manual cache clear in runbook).
5. **Inference & Artifact Size Gate:** Loads cleanly via `load_model("volnetx", device="cpu")` with `weights_only=True, strict=True`, `meta["vol_window"] == 15` at root, `meta["features"]` verified exact, passes full `VolSenseService` + `AppTest` suite, and portable `models/volnetx.{pth,meta.json}` is **< 3.5 MiB total** (retiring the 16.5 MiB legacy `.full.pkl`/`_bundle.pkl` files).

### Phase 6: Promotion PRs (Human-Gated Merges Only)
1. Rename verified `models/volnetx_v2.{pth,meta.json}` → `models/volnetx.{pth,meta.json}` (retiring legacy `.full.pkl`/`_bundle.pkl`), verify `uv run ruff check . && uv run pytest -v`, and open a PR to `main` with full evaluation tables, persistence comparisons, sector breakdowns, and `docs/handoffs/volnetx-v2-retraining.html`.
2. Open a synced PR to `streamlit_branch` updating `models/volnetx.{pth,meta.json}` + any pre-promotion inference fixes (`C2`/`C4`) so Streamlit Community Cloud serves the retrained leak-free weights immediately upon merge with zero stale-cache carryover.

---

## 8. Open Decisions for User Approval Before Starting Phase 0

1. **Universe Handling for Delisted / Short-History Tickers:** Keep strictly the active subset of the 507 tickers meeting `>= 327` training rows (expect ~490–500 tickers) for clean apples-to-apples comparison against shipped `models/volnetx` *(recommended)*, or backfill replacements?
2. **Phase 4b Recency Refit (`R4`):** After locking hyperparameters & epoch count $E^*$ on `2005–2023` train / `2024–2025-06` val, should we also run a Phase 4b refit through `2025-09-30` (30d embargo before `2025-11-01` hold-out) so the deployed 2026 model incorporates 2024–2025 volatility regimes *(recommended)*?
3. **Legacy Pickle Retirement:** Remove the 16.5 MiB `models/volnetx.full.pkl` and `models/volnetx_bundle.pkl` files on promotion so `models/volnetx.{pth,meta.json}` stays under ~3 MiB *(recommended)*?
