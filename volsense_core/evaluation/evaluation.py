"""Unified headless-safe evaluation framework for VolSense models."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from statsmodels.api import qqplot
from statsmodels.stats.stattools import durbin_watson

from volsense_core.evaluation.metrics import acf_sum_k10, mae, mape, r2_score, rmse

_METRICS_COLUMNS = [
    "ticker",
    "horizon",
    "RMSE",
    "MAE",
    "MAPE",
    "R2",
    "Corr",
    "DW",
    "ACF_SumSq",
]


def _safe_corr(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute Pearson correlation without RuntimeWarning on constant series."""
    if len(y_true) < 2 or np.std(y_true) == 0.0 or np.std(y_pred) == 0.0:
        return float("nan")
    return float(np.corrcoef(y_true, y_pred)[0, 1])


class ModelEvaluator:
    """Unified evaluation object for VolSense models.

    Expects a standardized forecast DataFrame with columns:
    ``['asof_date', 'date', 'ticker', 'horizon', 'forecast_vol', 'realized_vol', 'model']``.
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
        """Compute per-ticker, per-horizon performance metrics."""
        metrics = []
        for (ticker, horizon), g in self.df.groupby(["ticker", "horizon"]):
            g = g.dropna(subset=["forecast_vol", "realized_vol"])
            if len(g) < 5:
                continue
            y_true = g["realized_vol"].to_numpy(dtype=float)
            y_pred = g["forecast_vol"].to_numpy(dtype=float)
            resid = y_true - y_pred

            metrics.append(
                {
                    "ticker": ticker,
                    "horizon": horizon,
                    "RMSE": rmse(y_true, y_pred),
                    "MAE": mae(y_true, y_pred),
                    "MAPE": mape(y_true, y_pred),
                    "R2": r2_score(y_true, y_pred),
                    "Corr": _safe_corr(y_true, y_pred),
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
    # Summary by Horizon (headless-safe: no bare display())
    # --------------------------------------------------------
    def summarize(self) -> pd.DataFrame:
        """Aggregate metrics across tickers for each horizon."""
        if self.metrics_df is None:
            self.compute_metrics()
        assert self.metrics_df is not None
        if self.metrics_df.empty:
            self.summary_df = pd.DataFrame(
                columns=["horizon", "RMSE", "MAE", "MAPE", "R2", "Corr", "DW"]
            )
            return self.summary_df

        self.summary_df = (
            self.metrics_df.groupby("horizon")
            .agg(
                {
                    "RMSE": "mean",
                    "MAE": "mean",
                    "MAPE": "mean",
                    "R2": "mean",
                    "Corr": "mean",
                    "DW": "mean",
                }
            )
            .reset_index()
        )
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
            if len(g) < 10:
                continue
            slices.append(
                {
                    "horizon": horizon,
                    "period": period,
                    "R2": r2_score(g["realized_vol"], g["forecast_vol"]),
                    "Corr": _safe_corr(
                        g["realized_vol"].to_numpy(dtype=float),
                        g["forecast_vol"].to_numpy(dtype=float),
                    ),
                    "RMSE": rmse(g["realized_vol"], g["forecast_vol"]),
                }
            )
        regime_df = pd.DataFrame(slices)
        if show and not regime_df.empty:
            fig = plt.figure(figsize=(10, 5))
            sns.lineplot(x="period", y="R2", hue="horizon", data=regime_df, marker="o")
            plt.title(f"{self.model_name}: R² Over Time (Regime Robustness)")
            plt.xticks(rotation=45)
            plt.tight_layout()
            plt.show()
            plt.close(fig)
        return regime_df

    # --------------------------------------------------------
    # Plotting Utilities (headless-safe: plt.show gated by show=False)
    # --------------------------------------------------------
    def plot_true_vs_pred(self, horizon: int, *, show: bool = False):
        """Scatter plot of realized vs forecast volatility for a given horizon."""
        g = self.df[self.df["horizon"] == horizon].dropna(
            subset=["forecast_vol", "realized_vol"]
        )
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
        """Plot histogram and KDE of residuals for a given horizon."""
        g = self.df[self.df["horizon"] == horizon]
        resid = g["forecast_vol"] - g["realized_vol"]
        fig, ax = plt.subplots(figsize=(8, 4))
        sns.histplot(resid, bins=40, kde=True, ax=ax)
        ax.set_title(f"Residual Distribution – {horizon}d")
        if show:
            plt.show()
        return fig

    def plot_qq(self, horizon: int, *, show: bool = False):
        """QQ plot of residuals against the normal distribution for a given horizon."""
        g = self.df[self.df["horizon"] == horizon]
        resid = (g["forecast_vol"] - g["realized_vol"]).dropna()
        if len(resid) < 2 or float(np.std(resid)) == 0.0:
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
