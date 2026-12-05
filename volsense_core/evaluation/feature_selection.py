"""Feature selection and diagnostic utilities for VolSense datasets."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import RFE, mutual_info_regression
from sklearn.linear_model import RidgeCV


def compute_feature_correlations(
    df: pd.DataFrame, target_col: str = "realized_vol_log", threshold: float = 0.95
):
    """Filter highly collinear features exceeding ``threshold`` absolute correlation."""
    feature_cols = [col for col in df.columns if col not in ["date", "ticker", target_col]]
    corr_matrix = df[feature_cols].corr().abs()
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    to_drop = [column for column in upper.columns if any(upper[column] > threshold)]
    selected = [f for f in feature_cols if f not in to_drop]
    return selected, corr_matrix, to_drop


def compute_mutual_information(df: pd.DataFrame, target_col: str = "realized_vol_log"):
    """Rank features by mutual information against ``target_col``."""
    x_df = df.drop(columns=["date", "ticker", target_col])
    y = df[target_col]
    mi = mutual_info_regression(x_df, y, discrete_features=False, random_state=42)
    return pd.Series(mi, index=x_df.columns).sort_values(ascending=False)


def perform_recursive_feature_elimination(
    df: pd.DataFrame, target_col: str = "realized_vol_log", top_n: int = 20
):
    """Select top features via RidgeCV recursive feature elimination."""
    x_df = df.drop(columns=["date", "ticker", target_col])
    y = df[target_col]
    model = RidgeCV(alphas=np.logspace(-3, 3, 7))
    selector = RFE(model, n_features_to_select=top_n)
    selector = selector.fit(x_df, y)
    return list(x_df.columns[selector.support_])


def model_feature_importance(
    df: pd.DataFrame, target_col: str = "realized_vol_log", top_n: int = 20
):
    """Compute RandomForest feature importances for ``target_col``."""
    x_df = df.drop(columns=["date", "ticker", target_col])
    y = df[target_col]
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(x_df, y)
    importances = pd.Series(model.feature_importances_, index=x_df.columns)
    return importances.sort_values(ascending=False).head(top_n)


def plot_feature_heatmap(
    corr_matrix: pd.DataFrame, figsize: tuple[int, int] = (12, 10), *, show: bool = False
):
    """Render a correlation matrix heatmap (headless-safe unless ``show=True``)."""
    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(corr_matrix, cmap="coolwarm", annot=False, fmt=".2f", ax=ax)
    ax.set_title("Feature Correlation Heatmap")
    fig.tight_layout()
    if show:
        plt.show()
    return fig


def rank_features(
    df: pd.DataFrame,
    target_col: str = "realized_vol_log",
    corr_thresh: float = 0.95,
    top_n: int = 20,
):
    """Run correlation filtering, mutual information, RFE, and RandomForest importance."""
    reduced_feats, corr_matrix, dropped = compute_feature_correlations(
        df, target_col, threshold=corr_thresh
    )
    sub_df = df[reduced_feats + [target_col, "date", "ticker"]]
    mi_scores = compute_mutual_information(sub_df, target_col)
    rfe_feats = perform_recursive_feature_elimination(sub_df, target_col, top_n)
    rf_scores = model_feature_importance(sub_df, target_col, top_n)

    return {
        "mutual_info": mi_scores.head(top_n),
        "recursive_elimination": rfe_feats,
        "model_importance": rf_scores,
        "dropped_correlated": dropped,
        "correlation_matrix": corr_matrix,
    }
