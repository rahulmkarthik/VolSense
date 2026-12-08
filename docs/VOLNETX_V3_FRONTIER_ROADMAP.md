# VolNetX v3.0 Frontier Roadmap & Quantitative Research Brainstorming Guide

> **Status:** Ideation & Future Planning Document (Post-`VolNetX v2.1` Promotion, PR #29)  
> **Baseline Reference:** `VolNetX v2.1` (`models/volnetx.{pth,meta.json}`, `2.66 MiB`, `target_mode="residual_log"`, 22 earnings-free features, `490` active tickers, OOS `2025-11-01` → `2026-12-07`)  
> **Companion Docs:** `docs/MODEL_CHANGE_RECORD.md` · `notebooks/08_volnetx_v2_1_evaluation_and_promotion.{ipynb,pdf}`

---

## 1. Executive Quant Scorecard: Where `VolNetX v2.1` Stands vs. the Frontier

| Dimension | `v2.1` Rating | Frontier Gap Summary |
| :--- | :---: | :--- |
| **Engineering & Leakage Hygiene** | **8.5 / 10** | Strict causal split, 30-day embargo, per-ticker train-only scaling, zero cross-ticker leakage, `min_train_rows=327`, deterministic MPS parity. Remaining gaps: survivorship bias, single OOS slice (vs. walk-forward), no Diebold-Mariano HAC significance tests. |
| **Target Formulation** | **7.0 / 10** | `residual_log` (`log(rv_{t+h}) - log(rv_t)`) was a major leap (`-14.1%` RMSE, `-24.6%` QLIKE, `+0.0009` bias, `1d DW=2.065`). However, predicting a **15-day overlapping rolling close-to-close std** embeds an echo effect (14/15 returns already known at `h=1`) and discards ~80% of daily variance info. |
| **Feature Set** | **6.5 / 10** | Multi-scale HAR-like vol (`3d/10d/20d/60d`) + cross-sectional stress + macro proxies + clean removal of sparse `event_earnings_heat`. Missing: **OHLC range estimators** (Garman-Klass, Parkinson, Yang-Zhang), **asymmetric leverage / semivariance**, and **implied volatility / VRP**. |
| **Architecture & Baselines** | **7.0 / 10** | Global 452k-param LSTM+Transformer with ticker embeddings and `stride=4` generalizes well across 16 sectors. Missing: head-to-head benchmarks against **Pooled Log-HAR-RV** and **Pooled LightGBM/CatBoost** on the identical `residual_log` target, plus faster rough-vol-friendly backbones (**TCN / PatchTST / DLinear**). |

### Reference OOS Metrics (`VolNetX v2.1`, `2025-11-01` → `2026-12-07`, `N = 130,104` / horizon)
| Horizon | Pooled RMSE (vs Pers / v1.0) | QLIKE (vs Pers / v1.0) | Pooled R² | TickerMean R² (vs Pers / v1.0) | Dir-AUC | Log Bias | DW |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1d** | **`0.0398`** (`0.0479` / `0.0627`) | **`0.0199`** (`0.0254` / `0.0428`) | `0.9668` | **`0.9223`** (`0.8832` / `0.8044`) | `0.6535` | `-0.0089` | `2.065` |
| **5d** | **`0.0850`** (`0.1124` / `0.0959`) | **`0.0914`** (`0.1365` / `0.1186`) | `0.8512` | **`0.6288`** (`0.3848` / `0.5500`) | `0.7595` | `+0.0053` | `0.493` |
| **10d** | **`0.1236`** (`0.1612` / `0.1305`) | **`0.1836`** (`0.2818` / `0.2299`) | `0.6878` | **`0.2117`** (`-0.2469` / `0.1684`) | `0.7688` | `+0.0063` | `0.251` |

> **Key Metric Insight:** Pooled `10d R² = 0.6878` is partly lifted by cross-sectional dispersion (bonds vs. crypto). The most honest measure of within-asset forecasting skill is **TickerMean R²** (`0.922 / 0.629 / 0.212` vs. Persistence `0.883 / 0.385 / -0.247`), showing genuine +46 pp within-ticker R² skill at 10d.

---

## 2. Prioritized Research & Engineering Roadmap (`v2.2` → `v3.0`)

### Tier 1 — High-Impact, Zero New Data Cost (Free from Existing OHLCV)

#### 1.1 OHLC Range-Based Volatility & Gap Decomposition
- **Motivation:** Close-to-close returns discard ~80% of daily price path information. Daily OHLC range estimators are **5–8× more statistically efficient** than close-to-close rolling std and require zero new data vendors.
- **Candidate Features:**
  - **Parkinson (1980):** $\sigma^2_P = \frac{1}{4 \ln 2} (\ln(H_t / L_t))^2$
  - **Garman-Klass (1980):** $\sigma^2_{GK} = \frac{1}{2}(\ln(H_t / L_t))^2 - (2\ln 2 - 1)(\ln(C_t / O_t))^2$
  - **Rogers-Satchell (1991)** & **Yang-Zhang (2000):** Handles drift and overnight open-to-close gaps cleanly.
  - **Overnight vs. Intraday Variance Ratio:** $(\ln(O_t / C_{t-1}))^2$ vs. $(\ln(C_t / O_t))^2$ — isolates macro/earnings jump risk from continuous intraday diffusion.
- **Ideation Question:** Should range-based vol be added *only as input features* first (keeping `15d` close-to-close target for backward compatibility), or also promoted as a cleaner **target** in `v3.0`?

#### 1.2 Explicit Asymmetric Leverage & Jump / Semivariance Features
- **Motivation:** Equity and credit volatility responds ~2–3× more strongly to negative returns than positive returns (Black 1976; Glosten-Jagannathan-Runkle 1993). Currently `abs_return` and `skew_5d` only capture asymmetry indirectly.
- **Candidate Features:**
  - Signed downside return indicator & magnitude: $r_t^- = \min(r_t, 0)$, $(r_t^-)^2$, and rolling downside semivariance $\text{RV}^-_{5d, 20d}$ vs. upside $\text{RV}^+_{5d, 20d}$.
  - Drawdown from 20d / 60d rolling high: $\ln(C_t / \max_{s \le t} C_s)$ (strong regime-stress predictor).
  - Jump proxy: ratio of $\max_{s \in [t-14, t]} r_s^2 / \sum r_s^2$ (identifies when 15d RV is dominated by a single expiring shock — directly captures the rolling-window "echo effect").

#### 1.3 Frontier Tabular & Econometric Baselines (Log-HAR-RV & Pooled LightGBM)
- **Motivation:** Before investing compute in heavier neural architectures, quantify the exact **neural lift** over the two hardest-to-beat volatility baselines on the identical `residual_log` target:
  1. **Pooled Log-HAR-RV + Leverage + VIX** (linear ridge regression on $\log \text{rv}^{(1,3,10,20,60)}$, $r_t^-$, `macro_VIX`, `market_stress` — ~10 parameters!).
  2. **Pooled LightGBM / CatBoost** with `residual_log` target and custom QLIKE / MSE objective on the exact same 22 (+ OHLC/leverage) features.
- **Why This Matters:** In volatility forecasting literature, Log-HAR + GBDT frequently captures 90–98% of deep neural skill at <1% of training cost — and ensembling **GBDT + VolNetX** often beats both individually.

---

### Tier 2 — Target & Evaluation Rigor Upgrades (`v3.0` Scientific Standard)

#### 2.1 Non-Overlapping Forward Realized Variance Target
- **Motivation:** Predicting a 15-day overlapping rolling std means 14/15 (`h=1`), 10/15 (`h=5`), and 5/15 (`h=10`) of the target's returns are already observed at time $t$. While useful for smoothing noisy daily vol, it blends *true forward risk forecasting* with *predicting which historical return rolls off the 15-day window*.
- **Proposed `v3.0` Target:**
  - Non-overlapping forward realized volatility over the exact forecast horizon: $\text{RV}_{t+1:t+h} = \sqrt{\frac{252}{h} \sum_{k=1}^{h} \sigma^2_{GK, t+k}}$ (using Garman-Klass daily variance so even `h=1` is low-noise and strictly non-overlapping!).
- **Trade-off:** Requires updating downstream signal thresholds (`SignalEngine`, `vol_zscore`, `vol_spread`) and dashboard charts to reflect forward horizon variance rather than 15d rolling std.

#### 2.2 Expanding-Window Walk-Forward & Statistical Significance Testing
- **Motivation:** A single 13-month OOS slice (`2025-11`–`2026-12`) cannot guarantee robustness across crisis regimes.
- **Proposed Protocol:**
  - **5-Fold Expanding Walk-Forward:** Evaluate across 2018 (Volmageddon), 2020 (COVID), 2022 (Rate-Hike Bear), 2024 (Calm/AI), and 2025–2026 (Current).
  - **Diebold-Mariano (DM) Tests with Newey-West HAC Variance:** Formally test whether `VolNetX` QLIKE / MSE improvements over `Log-HAR-RV`, `LightGBM`, and `Persistence` are statistically significant ($p < 0.01$) accounting for MA($h-1$) overlapping error autocorrelation.
  - **Economic / Trading Utility Evaluation:** Backtest vol-targeting (constant-vol portfolio scaling by $1/\hat{\sigma}_{t+h}$) and option straddle / variance-swap PnL proxy to verify forecast skill translates to Sharpe / drawdown improvements.

---

### Tier 3 — Architecture, Loss & Uncertainty Frontiers

#### 3.1 Rough-Volatility-Aligned Sequence Backbones
- **Motivation:** Volatility empirically obeys rough fractional Brownian motion with Hurst exponent $H \approx 0.1$ (Gatheral, Jaisson & Rosenbaum 2018), exhibiting power-law memory decay rather than exponential decay.
- **Candidate Architectures to Benchmark vs. LSTM+Transformer:**
  - **Dilated Causal TCN / WaveNet:** Directly models multi-scale power-law receptive fields, parallelizes cleanly on Apple Silicon MPS (~3–5× faster than LSTM).
  - **PatchTST / TimeMixer / DLinear:** Patching 65 days into 5-day patches reduces sequence length 5× and often beats RNN+Transformer hybrids on financial time series.
  - **Dual-Path Residual Head:** Explicit linear HAR skip connection (`Linear(har_features)`) + nonlinear deep residual branch (guarantees the model strictly dominates Log-HAR-RV).

#### 3.2 Probabilistic / Quantile & Variance-Risk Calibration
- **Motivation:** Point forecasts alone don't capture regime uncertainty (e.g., calm vs. earnings/FOMC jump risk).
- **Ideas:**
  - Multi-quantile heads (`q10`, `q50`, `q90`) via pinball loss or Student-t / log-normal predictive distribution $(\mu_h, \sigma_h)$ for **uncertainty-aware position sizing** in AlphaCouncil.
  - Pure **Composite MSE + QLIKE** loss (`0.5 * mse_unweighted + 0.25 * qlike`) to get `B1`'s RMSE + `B2`'s QLIKE simultaneously.

---

### Tier 4 — External Data Modalities (Institutional Leap)

| Modality | Expected Alpha Lift | Practical Notes |
| :--- | :---: | :--- |
| **Options Implied Volatility (ATM 30d IV, Skew, Term Structure, VRP)** | **Very High (+10–20% OOS R²)** | Single largest leap in equity/index vol forecasting; requires options data source (e.g., Polygon, CBOE, ORATS, IBKR). |
| **Intraday 5-min Realized Variance & Bipower Variation** | **High (+5–15% OOS R²)** | Industry standard for HAR-RV / Realized GARCH; cleanly separates continuous diffusion from price jumps. |
| **Point-in-Time Universe & Delisted History** | **Medium (Tail Calibration)** | Removes survivorship bias from 2005–2025 training tails (e.g., CRSP / Sharadar / Norgate). |
| **Scheduled Macro Calendar (FOMC, CPI, NFP, Known Earnings)** | **Low–Medium (Event Spikes)** | Only viable with **point-in-time historical announcement dates** back to 2005 (never recent-only `yfinance` dates). |

---

## 3. Suggested Next Sprint Sequence (For Ideation)

1. **Sprint A (Fastest Signal, ~1 Day):** Implement **Pooled Log-HAR-RV** and **Pooled LightGBM** baselines on the existing `volnetx_v2_dataset.parquet` (`residual_log` target) + Diebold-Mariano HAC test in `scripts/evaluate_volnetx_ablation.py`. Establishes the exact neural lift of `VolNetX v2.1`.
2. **Sprint B (Free OHLC Alpha, ~2 Days):** Add Garman-Klass / Yang-Zhang range vol + asymmetric downside semivariance + drawdown features to `feature_engineering.py`, rebuild dataset, and re-run `VolNetX` + `LightGBM` + Ensemble ablation.
3. **Sprint C (v3.0 Architecture & Target, ~1 Week):** Test non-overlapping forward Garman-Klass target + Dilated TCN / PatchTST + HAR skip-connection + 5-fold expanding walk-forward + vol-targeting economic backtest.

---

## 4. Open Brainstorming Questions
- **Downstream consumer priority (AlphaCouncil / Dashboard):** Does AlphaCouncil benefit more from (a) higher accuracy on **non-overlapping 5d/10d forward vol**, (b) **uncertainty intervals (`q10`/`q90`)** for risk-budgeted sizing, or (c) **higher directional AUC** on vol regime transitions?
- **Compute vs. Ensemble trade-off:** Is a lightweight **VolNetX v2.1 + LightGBM** ensemble (~5 MiB total, CPU-fast) preferable to a larger single neural architecture?
- **Data investment:** Are we staying strictly zero-cost OHLCV (`yfinance`), or considering an options IV / intraday feed for `v3.0`?
