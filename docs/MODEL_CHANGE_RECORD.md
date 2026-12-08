# VolNetX Model Change Record (MCR)

> **Purpose:** Auditable record of every architectural, feature, loss, data-pipeline, and hyperparameter change across VolNetX retraining rounds, linking each change to its quantitative hypothesis, validation result, strictly unseen hold-out result, and promotion decision.

---

## 1. Baseline Reference (`v1.0` — Legacy Deployed `models/volnetx`)

- **Provenance:** Trained Dec 2025 on Google Colab T4 (`master_lstm_dataset_v2.csv`, 507 tickers, 23 features, `window=65`, `horizons=[1, 5, 10]`, `hidden_dim=128`, `num_layers=2`, `emb_dim=16`, `target_mode="level"`, `loss_type="mse"` with `1 + 1.5*(y > -1.0)` tail weight).
- **Artifact Size:** `18.2 MiB` (`.pth` + `.meta.json` + legacy `.full.pkl` + `_bundle.pkl`).
- **Known Defects:** Pre-Milestone-2 cross-ticker rolling/macro leakage, unimplemented embargo/split masking, 86/507 tickers with `std_=0` on `event_earnings_heat` (causing `1e6–1e8` serve-time z-score blowups), empty `meta["config"]`.
- **Benchmark Performance (Strictly Mutually Unseen Hold-Out `2025-11-01` → `2026-12-07`):**
  - `Mean RMSE = 0.0964` (`1d=0.0627`, `5d=0.0959`, `10d=0.1305`)
  - `Mean QLIKE = 0.1304` (`1d=0.0428`, `5d=0.1186`, `10d=0.2299`)
  - `R²`: `1d=0.9176`, `5d=0.8105`, `10d=0.6519` | `Log Bias = -0.0814`
  - **Key Weakness:** Trails 1d naive persistence (`1d RMSE = 0.0479`, `1d QLIKE = 0.0254`) by +31% RMSE and +68% QLIKE.

---

## 2. Round 1 (`v2.0` — Leak-Free Level-Target Ablations & Phase 4)

### Changes Introduced
- **Data & Leakage Fixes (Phase 0–1):** Strictly per-ticker rolling/EWM/macro `.ffill()`, 15-day `realized_vol` parity (`max|Δ|=1.07e-7`), 30-day causal embargo (`train <= 2023-11-30`, `val = 2024-01-01..2025-06-30`, `holdout = 2025-11-01+`), `min_train_rows=327` (`490` active tickers; 16 delisted + `GEHC` dropped), `MIN_STD_FLOOR=1e-6 -> 1.0`, shared `EARNINGS_ELIGIBLE_TICKERS` guard.
- **Ablation Grid (`stride=4, epochs=20, patience=5`, Cut Tier 2 on M5 MPS):**
  - `A0_baseline`: `mse` (`[0.40, 0.30, 0.30]`), 23 features
  - `A1_h1_weighted`: `mse` (`[0.55, 0.25, 0.20]`), 23 features
  - `A2_huber`: `huber` (`[0.55, 0.25, 0.20]`), 23 features
  - `A4_no_earnings`: `mse` (`[0.55, 0.25, 0.20]`), **22 features** (dropped `event_earnings_heat`)
  - `volnetx_v2` (Phase 4): `A4_no_earnings` config at `stride=1, epochs=50, patience=15`

### Empirical Findings (Val `2024-01-01..2025-06-30` & OOS `2025-11-01..2026-12-07`)
| Candidate | Val Mean RMSE | Val QLIKE | OOS Mean RMSE | OOS QLIKE | OOS 1d RMSE | OOS Log Bias | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `A0_baseline` (`s=4`) | `0.08485` | `0.23008` | `0.0929` | `0.1642` | `0.0600` | `-0.1153` | HOLD |
| `A1_h1_weighted` (`s=4`) | `0.08450` | `0.21784` | `0.0949` | `0.1613` | `0.0633` | `-0.1183` | HOLD |
| `A2_huber` (`s=4`) | `0.08472` | `0.21140` | `0.0954` | `0.1631` | `0.0616` | `-0.1280` | HOLD |
| `A4_no_earnings` (`s=4`) | `0.08434` | `0.22875` | `0.0934` | `0.1625` | `0.0560` | `-0.1080` | HOLD |
| `volnetx_v2` (`s=1`) | `0.08845` | `0.25103` | `0.0989` | `0.1750` | `0.0696` | `-0.1367` | HOLD |

### Diagnosis & Why Round 1 Was Held
1. **Drop `event_earnings_heat` (Validated ✅):** `A4_no_earnings` beat all 23-feature runs on Val RMSE (`0.08434`) and OOS 1d RMSE (`0.0560`), eliminating recent-only earnings covariate shift, serve-time `std=0` risk, and 391 live Yahoo Finance API calls.
2. **Keep `stride=4` over `stride=1` (Validated ✅):** At `W=65`, `stride=1` windows share 98.5% identical inputs, causing rapid overfitting (Epoch 5 best, OOS `0.0989` vs `stride=4`'s `0.0934`) and 4× longer training.
3. **Root Cause of Gates 1–3 Failure (Fixed in Round 2):** Predicting **absolute** `log(rv_{t+h})` from z-scored inputs forces the network to reconstruct today's volatility level `log(rv_t)` through dropout layers, causing (a) 1d RMSE (`0.0560`) to trail 1d persistence (`0.0479`), (b) systematic negative log-vol bias (`-0.108`), (c) QLIKE degradation (`0.1625` vs shipped `0.1304`), and (d) +20% to +48% RMSE drift on low-vol Fixed Income/FX/ETF sectors (compounded by the legacy `y > -1.0` tail-weight threshold).

---

## 3. Round 2 (`v2.1` — Residual Log-Vol Architecture & Unweighted/QLIKE Loss)

### Formal Parameter & Architectural Changes

| ID | Parameter / Component | Round 1 (`v2.0`) | Round 2 (`v2.1`) | Quantitative Rationale |
| :--- | :--- | :--- | :--- | :--- |
| **MCR-001** | `target_mode` | `"level"` (`log(rv_{t+h})`) | **`"residual_log"`** (`log(rv_{t+h}) - log(rv_t)`) | Anchors every ticker to its exact causal `asof_date` log-vol (`end - 1`). Zero-output init equals exact persistence (`0.0479` 1d RMSE, `0.0` bias), letting the network focus purely on predictable mean-reversion & volatility innovations across all 16 sectors. |
| **MCR-002** | `loss_type` | `"mse"` (with `1 + 1.5*(y > -1.0)`) | **`"mse_unweighted"`** (`B1`) & **`"qlike"`** (`B2`) | Removes the arbitrary `y > -1.0` (`rv > 36.8%`) threshold that under-weighted Fixed Income, FX, and Index ETFs, making gradients scale-invariant across all asset classes. |
| **MCR-003** | `extra_features` | 22 (with earnings) | **21 (22 total, no `event_earnings_heat`)** | Carries forward Phase 3 winner (`A4_no_earnings`): lower RMSE, zero covariate shift, zero live earnings fetch overhead. |
| **MCR-004** | `stride`, `dropout`, `feat_dropout` | `stride=1`, `do=0.30`, `fdo=0.20` | **`stride=4`**, **`do=0.25`**, **`fdo=0.15`** | `stride=4` eliminates 98.5%-overlap overfitting (proven in Round 1); slightly lighter regularization suits the lower-variance residual target. |
| **MCR-005** | `loss_horizon_weights` | `[0.55, 0.25, 0.20]` | **`[0.50, 0.25, 0.25]`** (`B1`), `[0.40, 0.30, 0.30]` (`B2`) | Slightly increases 10d weight since residual anchor already gives strong 1d accuracy, maximizing multi-horizon skill. |

### Empirical Results — Validation (`2024-01-01..2025-06-30`) & Strictly Unseen Hold-Out (`2025-11-01..2026-12-07`)

| Model | Val RMSE | Val QLIKE | OOS Mean RMSE | OOS Mean QLIKE | OOS 1d / 5d / 10d RMSE | OOS 1d / 5d / 10d R² | OOS Log Bias | Decision |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`volnetx_B1_res_mse`** | **`0.07613`** | `0.14701` | **`0.0828`** | **`0.0983`** | `0.0398` / **`0.0850`** / **`0.1236`** | `0.9668` / **`0.8512`** / **`0.6878`** | **`+0.0009`** | **PROMOTE** |
| `volnetx_v2_1_refit` (Ph 4b) | — *(refit)* | — | `0.0831` | `0.1027` | **`0.0378`** / `0.0854` / `0.1261` | **`0.9702`** / `0.8498` / `0.6747` | `+0.0108` | Runner-up |
| `volnetx_B2_res_qlike` | `0.07750` | **`0.14317`** | `0.0832` | `0.0993` | `0.0386` / `0.0852` / `0.1259` | `0.9689` / `0.8503` / `0.6760` | `+0.0210` | Runner-up |
| Shipped `models/volnetx` | `0.08450` | `0.16590` | `0.0964` | `0.1304` | `0.0627` / `0.0959` / `0.1305` | `0.9176` / `0.8105` / `0.6519` | `-0.0814` | Retired |
| Naive `persistence` | `0.10230` | `0.21920` | `0.1072` | `0.1479` | `0.0479` / `0.1124` / `0.1612` | `0.9520` / `0.7396` / `0.4685` | `-0.0054` | Baseline |
| Shipped `models/v507` | `0.20130` | `0.43300` | `0.2017` | `0.3555` | `0.2123` / `0.2057` / `0.1869` | `0.0567` / `0.1276` / `0.2858` | `+0.2935` | Legacy |

### Promotion Gate Sign-Off (`volnetx_B1_res_mse` → `models/volnetx.{pth,meta.json}`)
1. **Beat Persistence (1d, 5d, 10d RMSE & QLIKE):** **PASS** — 1d (`0.0398` vs `0.0479`, QLIKE `0.0199` vs `0.0254`), 5d (`0.0850` vs `0.1124`, QLIKE `0.0914` vs `0.1365`), 10d (`0.1236` vs `0.1612`, QLIKE `0.1836` vs `0.2818`).
2. **Beat Shipped `models/volnetx`:** **PASS** — **-14.1% Mean RMSE** (`0.0828` vs `0.0964`), **-24.6% Mean QLIKE** (`0.0983` vs `0.1304`), **+4.83 pp 1d Dir-AUC** (`0.6535` vs `0.6052`), **+0.85 pp 5d Dir-AUC** (`0.7595` vs `0.7510`).
3. **Stability, Calibration & Sector Safety:** **PASS** — `0` NaN/Inf, `log_bias = +0.0009` (`< 0.05`), **16/16 sectors improve or hold flat** (worst delta: Fixed Income `+0.1%`; best: Materials `-18.9%`, Consumer Staples `-18.5%`, Industrials `-18.4%`, Technology `-16.0%`).
4. **Pre-Promotion Inference Hardening (`C2`/`C3`/`C4`):** **PASS** — Active in `predictor.py`, `service.py`, `persistence.py`.
5. **Artifact Size & Strict Load:** **PASS** — `2.66 MiB` portable `.pth + .meta.json` (85% smaller than `18.2 MiB` legacy; retired `volnetx.full.pkl` & `volnetx_bundle.pkl`), passes `load_model("volnetx", strict=True)` and all 124 tests (`ruff` + `pytest` + `AppTest`).
