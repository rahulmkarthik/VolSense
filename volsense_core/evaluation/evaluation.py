"""Unified headless-safe evaluation framework for VolSense models."""

from __future__ import annotations

import numpy as np
import pandas as pd
from statsmodels.stats.stattools import durbin_watson

from volsense_core.evaluation.metrics import (
    acf_sum_k10,
    compute_horizon_metrics,
    direction_auc,
    log_bias,
    mae,
    mape,
    pearson_corr,
    qlike,
    r2_score,
    rmse,
)

_METRICS_COLUMNS = [
    "ticker",
    "horizon",
    "N",
    "RMSE",
    "MAE",
    "MAPE",
    "R2",
    "Corr",
    "QLIKE",
    "LogBias",
    "DirAUC",
    "DW",
    "ACF_SumSq",
]

_SUMMARY_COLUMNS = [
    "horizon",
    "N",
    "RMSE",
    "MAE",
    "MAPE",
    "R2",
    "Corr",
    "QLIKE",
    "LogBias",
    "DirAUC",
    "TickerMean_RMSE",
    "TickerMean_MAE",
    "TickerMean_R2",
    "TickerMean_QLIKE",
    "DW",
    "ACF_SumSq",
]

_REGIME_COLUMNS = [
    "horizon",
    "period",
    "N",
    "R2",
    "Corr",
    "RMSE",
    "QLIKE",
    "LogBias",
]


def _col_to_float64(series: pd.Series) -> np.ndarray:
    """Safely convert a pandas Series (including nullable Float64/PyArrow) to float64 ndarray."""
    return series.to_numpy(dtype=np.float64, na_value=np.nan)


def _sort_chronologically(df: pd.DataFrame) -> pd.DataFrame:
    """Positionally sort a group chronologically by ``asof_date`` / ``date`` when present.

    Uses positional ``iloc`` indexing so duplicate DataFrame index labels (e.g. from
    concatenating walk-forward folds without ``ignore_index=True``) never trigger
    label-based row duplication.
    """
    sort_cols = [c for c in ("asof_date", "date") if c in df.columns]
    if not sort_cols:
        return df
    order = pd.DataFrame({c: pd.to_datetime(df[c]).to_numpy() for c in sort_cols})
    pos = order.sort_values(sort_cols, kind="mergesort").index.to_numpy()
    return df.iloc[pos]


class ModelEvaluator:
    """Unified evaluation object for VolSense models.

    Expects a standardized forecast DataFrame with columns:
    ``['asof_date', 'date', 'ticker', 'horizon', 'forecast_vol', 'realized_vol', 'model']``
    (and optional ``'rv_today'`` for directional AUC).

    Residual sign convention throughout this class is ``forecast_vol - realized_vol``
    (positive residuals indicate over-prediction, matching :func:`log_bias`).
    """

    def __init__(self, eval_df: pd.DataFrame, model_name: str = "UnknownModel") -> None:
        self.df = eval_df.copy()
        self.model_name = model_name
        self.metrics_df: pd.DataFrame | None = None
        self.summary_df: pd.DataFrame | None = None

    # --------------------------------------------------------
    # Core Metrics
    # --------------------------------------------------------
    def compute_metrics(self) -> pd.DataFrame:
        """Compute per-ticker, per-horizon performance metrics in chronological order.

        Filters to finite ``(realized_vol, forecast_vol)`` pairs with ``realized_vol > 0``
        (matching :func:`compute_horizon_metrics`) and requires at least 5 valid rows per
        ``(ticker, horizon)`` group.
        """
        has_rv_today = "rv_today" in self.df.columns
        metrics = []
        for (ticker, horizon), g in self.df.groupby(["ticker", "horizon"]):
            g_sorted = _sort_chronologically(g)
            y_true_raw = _col_to_float64(g_sorted["realized_vol"])
            y_pred_raw = _col_to_float64(g_sorted["forecast_vol"])
            valid_mask = np.isfinite(y_true_raw) & np.isfinite(y_pred_raw) & (y_true_raw > 0.0)

            y_true = y_true_raw[valid_mask]
            y_pred = y_pred_raw[valid_mask]
            if len(y_true) < 5:
                continue

            resid = y_pred - y_true
            dir_auc_val = (
                direction_auc(
                    y_true,
                    y_pred,
                    _col_to_float64(g_sorted["rv_today"])[valid_mask],
                )
                if has_rv_today
                else float("nan")
            )

            metrics.append(
                {
                    "ticker": ticker,
                    "horizon": horizon,
                    "N": int(len(y_true)),
                    "RMSE": rmse(y_true, y_pred),
                    "MAE": mae(y_true, y_pred),
                    "MAPE": mape(y_true, y_pred, eps=1e-6),
                    "R2": r2_score(y_true, y_pred),
                    "Corr": pearson_corr(y_true, y_pred),
                    "QLIKE": qlike(y_true, y_pred),
                    "LogBias": log_bias(y_true, y_pred),
                    "DirAUC": dir_auc_val,
                    "DW": (
                        float("nan")
                        if float(np.sum(resid**2)) == 0.0
                        else float(durbin_watson(resid))
                    ),
                    "ACF_SumSq": acf_sum_k10(resid),
                }
            )
        self.metrics_df = pd.DataFrame(metrics, columns=_METRICS_COLUMNS)
        return self.metrics_df

    # --------------------------------------------------------
    # Summary by Horizon (pooled primary + ticker-averaged diagnostics)
    # --------------------------------------------------------
    def summarize(self) -> pd.DataFrame:
        """Aggregate metrics per horizon with pooled primary scores and ticker-mean diagnostics.

        Primary columns (``RMSE``, ``MAE``, ``MAPE``, ``R2``, ``Corr``, ``QLIKE``,
        ``LogBias``, ``DirAUC``) are computed on the pooled observations of the eligible
        tickers for each horizon (matching ``compute_horizon_metrics`` and avoiding Jensen's
        inequality downward bias). Unweighted per-ticker averages are reported alongside as
        ``TickerMean_*`` plus ``DW`` and ``ACF_SumSq``.
        """
        if self.metrics_df is None:
            self.compute_metrics()
        assert self.metrics_df is not None
        if self.metrics_df.empty:
            self.summary_df = pd.DataFrame(columns=_SUMMARY_COLUMNS)
            return self.summary_df

        has_rv_today = "rv_today" in self.df.columns
        ticker_means = (
            self.metrics_df.groupby("horizon")
            .agg(
                TickerMean_RMSE=("RMSE", "mean"),
                TickerMean_MAE=("MAE", "mean"),
                TickerMean_R2=("R2", "mean"),
                TickerMean_QLIKE=("QLIKE", "mean"),
                DW=("DW", "mean"),
                ACF_SumSq=("ACF_SumSq", "mean"),
            )
            .reset_index()
        )

        rows = []
        for row in ticker_means.itertuples(index=False):
            h = row.horizon
            eligible_tickers = set(
                self.metrics_df.loc[self.metrics_df["horizon"] == h, "ticker"].tolist()
            )
            sub = self.df[
                (self.df["horizon"] == h) & (self.df["ticker"].isin(eligible_tickers))
            ]
            rv_today = _col_to_float64(sub["rv_today"]) if has_rv_today else None
            pooled = compute_horizon_metrics(
                _col_to_float64(sub["realized_vol"]),
                _col_to_float64(sub["forecast_vol"]),
                rv_today=rv_today,
            )
            rows.append(
                {
                    "horizon": h,
                    "N": pooled["n"],
                    "RMSE": pooled["rmse"],
                    "MAE": pooled["mae"],
                    "MAPE": pooled["mape_pct"],
                    "R2": pooled["r2"],
                    "Corr": pooled["corr"],
                    "QLIKE": pooled["qlike"],
                    "LogBias": pooled["log_bias"],
                    "DirAUC": pooled["dir_auc"],
                    "TickerMean_RMSE": float(row.TickerMean_RMSE),
                    "TickerMean_MAE": float(row.TickerMean_MAE),
                    "TickerMean_R2": float(row.TickerMean_R2),
                    "TickerMean_QLIKE": float(row.TickerMean_QLIKE),
                    "DW": float(row.DW),
                    "ACF_SumSq": float(row.ACF_SumSq),
                }
            )

        self.summary_df = pd.DataFrame(rows, columns=_SUMMARY_COLUMNS)
        print(f"\n📈 Horizon-Level Summary for {self.model_name}")
        print(self.summary_df.round(4).to_string(index=False))
        return self.summary_df

    # --------------------------------------------------------
    # Regime / Time-Slice Evaluation
    # --------------------------------------------------------
    def regime_summary(self, freq: str = "M", *, show: bool = False) -> pd.DataFrame:
        """Evaluate performance over time slices (e.g., monthly, quarterly)."""
        df = self.df.copy()
        df["period"] = pd.to_datetime(df["date"]).dt.to_period(freq).dt.to_timestamp()
        slices = []
        for (horizon, period), g in df.groupby(["horizon", "period"]):
            y_true_raw = _col_to_float64(g["realized_vol"])
            y_pred_raw = _col_to_float64(g["forecast_vol"])
            mask = np.isfinite(y_true_raw) & np.isfinite(y_pred_raw) & (y_true_raw > 0.0)
            y_true, y_pred = y_true_raw[mask], y_pred_raw[mask]
            if len(y_true) < 10:
                continue
            slices.append(
                {
                    "horizon": horizon,
                    "period": period,
                    "N": int(len(y_true)),
                    "R2": r2_score(y_true, y_pred),
                    "Corr": pearson_corr(y_true, y_pred),
                    "RMSE": rmse(y_true, y_pred),
                    "QLIKE": qlike(y_true, y_pred),
                    "LogBias": log_bias(y_true, y_pred),
                }
            )
        regime_df = pd.DataFrame(slices, columns=_REGIME_COLUMNS)
        if show and not regime_df.empty:
            import matplotlib.pyplot as plt
            import seaborn as sns

            fig = plt.figure(figsize=(10, 5))
            sns.lineplot(x="period", y="R2", hue="horizon", data=regime_df, marker="o")
            plt.title(f"{self.model_name}: R² Over Time (Regime Robustness)")
            plt.xticks(rotation=45)
            plt.tight_layout()
            plt.show()
            plt.close(fig)
        return regime_df

    # --------------------------------------------------------
    # Plotting Utilities (headless-safe: lazy imports + show=False)
    # --------------------------------------------------------
    def plot_true_vs_pred(self, horizon: int, *, show: bool = False):
        """Scatter plot of realized vs forecast volatility for a given horizon."""
        import matplotlib.pyplot as plt
        import seaborn as sns

        g = self.df[self.df["horizon"] == horizon].copy()
        finite_mask = np.isfinite(_col_to_float64(g["realized_vol"])) & np.isfinite(
            _col_to_float64(g["forecast_vol"])
        )
        g = g.loc[finite_mask]

        fig, ax = plt.subplots(figsize=(5, 5))
        sns.scatterplot(x="realized_vol", y="forecast_vol", data=g, s=15, alpha=0.6, ax=ax)
        if not g.empty:
            lims = [
                min(g["realized_vol"].min(), g["forecast_vol"].min()),
                max(g["realized_vol"].max(), g["forecast_vol"].max()),
            ]
            ax.plot(lims, lims, "r--")
        ax.set_title(f"True vs Predicted Vol – {horizon}d")
        ax.set_xlabel("Realized Vol")
        ax.set_ylabel("Forecast Vol")
        if show:
            plt.show()
        return fig

    def plot_residual_distribution(self, horizon: int, *, show: bool = False):
        """Plot histogram and KDE of residuals (``forecast_vol - realized_vol``)."""
        import matplotlib.pyplot as plt
        import seaborn as sns

        g = self.df[self.df["horizon"] == horizon]
        resid = _col_to_float64(g["forecast_vol"]) - _col_to_float64(g["realized_vol"])
        resid = resid[np.isfinite(resid)]
        fig, ax = plt.subplots(figsize=(8, 4))
        sns.histplot(resid, bins=40, kde=True, ax=ax)
        ax.set_title(f"Residual Distribution (Forecast - Realized) – {horizon}d")
        if show:
            plt.show()
        return fig

    def plot_qq(self, horizon: int, *, show: bool = False):
        """QQ plot of residuals (``forecast_vol - realized_vol``) against normal."""
        import matplotlib.pyplot as plt
        from statsmodels.api import qqplot

        g = self.df[self.df["horizon"] == horizon]
        resid = _col_to_float64(g["forecast_vol"]) - _col_to_float64(g["realized_vol"])
        resid = resid[np.isfinite(resid)]
        if len(resid) < 2 or bool(np.all(resid == resid[0])) or float(np.std(resid)) == 0.0:
            fig, ax = plt.subplots(figsize=(5, 4))
            ax.set_title(f"QQ Plot – {horizon}d (insufficient variance)")
        else:
            fig = qqplot(resid, line="45", fit=True)
            fig.axes[0].set_title(f"QQ Plot – {horizon}d")
        if show:
            plt.show()
        return fig

    def plot_best_worst(self, horizon: int, top_n: int = 10, *, show: bool = False):
        """Horizontal bar charts for top and bottom tickers by R² for a given horizon."""
        import matplotlib.pyplot as plt
        import seaborn as sns

        if self.metrics_df is None:
            self.compute_metrics()
        assert self.metrics_df is not None
        hdf = self.metrics_df[self.metrics_df["horizon"] == horizon]
        fig, ax = plt.subplots(1, 2, figsize=(12, 4))
        if not hdf.empty:
            top = hdf.nlargest(top_n, "R2")
            worst = hdf.nsmallest(top_n, "R2")
            sns.barplot(y="ticker", x="R2", data=top, ax=ax[0], color="green")
            sns.barplot(y="ticker", x="R2", data=worst, ax=ax[1], color="red")
        ax[0].set_title(f"Top {top_n} by R² – {horizon}d")
        ax[1].set_title(f"Worst {top_n} by R² – {horizon}d")
        fig.tight_layout()
        if show:
            plt.show()
        return fig

    # --------------------------------------------------------
    # Save / Export
    # --------------------------------------------------------
    def save_metrics(self, save_path: str) -> None:
        """Save computed ticker × horizon metrics to CSV."""
        if self.metrics_df is not None:
            self.metrics_df.to_csv(save_path, index=False)
            print(f"💾 Saved tickerwise metrics to {save_path}")
        else:
            print("⚠️ Metrics not yet computed. Run .compute_metrics() first.")

    # --------------------------------------------------------
    # Quick Evaluation Workflow
    # --------------------------------------------------------
    def run_full_evaluation(
        self, save_dir: str | None = None, *, show: bool = False
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Run the full evaluation workflow headlessly (or with plots when ``show=True``)."""
        import matplotlib.pyplot as plt

        print(f"\n🚀 Running full evaluation for {self.model_name}")
        self.compute_metrics()
        self.summarize()
        horizons = sorted(self.df["horizon"].unique())

        for h in horizons:
            figs = [
                self.plot_true_vs_pred(h, show=show),
                self.plot_residual_distribution(h, show=show),
                self.plot_qq(h, show=show),
                self.plot_best_worst(h, show=show),
            ]
            if not show:
                for fig in figs:
                    plt.close(fig)

        regime_df = self.regime_summary(show=show)
        if save_dir:
            self.save_metrics(f"{save_dir}/{self.model_name}_tickerwise_metrics.csv")
        print("✅ Evaluation complete.")
        assert self.metrics_df is not None and self.summary_df is not None
        return self.metrics_df, self.summary_df, regime_df
