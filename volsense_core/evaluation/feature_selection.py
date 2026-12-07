"""Feature selection and diagnostic utilities for VolSense datasets."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import RFE, mutual_info_regression
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler

#: Protected metadata and target columns excluded automatically to prevent target leakage.
DEFAULT_EXCLUDE_COLS: frozenset[str] = frozenset(
    {
        "date",
        "asof_date",
        "target_date",
        "ticker",
        "ticker_id",
        "realized_vol",
        "realized_vol_log",
        "forecast_vol",
    }
)


def _select_numeric_feature_cols(
    df: pd.DataFrame,
    target_col: str,
    exclude_cols: Iterable[str] | None = None,
) -> list[str]:
    """Return numeric candidate feature columns excluding protected targets and metadata."""
    excluded = set(DEFAULT_EXCLUDE_COLS) | {target_col}
    if exclude_cols is not None:
        excluded |= set(exclude_cols)
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    return [col for col in numeric_cols if col not in excluded]


def _prepare_xy(
    df: pd.DataFrame,
    target_col: str,
    exclude_cols: Iterable[str] | None = None,
) -> tuple[pd.DataFrame, pd.Series]:
    """Extract leakage-safe numeric features ``X`` and finite target ``y``."""
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in DataFrame.")
    if not pd.api.types.is_numeric_dtype(df[target_col]):
        raise ValueError(f"Target column '{target_col}' must be numeric.")

    feature_cols = _select_numeric_feature_cols(df, target_col, exclude_cols=exclude_cols)
    if not feature_cols:
        raise ValueError("No valid numeric feature columns remain after exclusions.")

    x_df = df[feature_cols].astype(np.float64).replace([np.inf, -np.inf], np.nan)
    y = df[target_col].astype(np.float64).replace([np.inf, -np.inf], np.nan)

    valid_mask = y.notna() & x_df.notna().all(axis=1)
    x_clean = x_df.loc[valid_mask]
    y_clean = y.loc[valid_mask]
    if x_clean.empty:
        raise ValueError("No finite rows remain after dropping NaN/Inf values.")
    return x_clean, y_clean


def _mi_from_xy(x_df: pd.DataFrame, y: pd.Series) -> pd.Series:
    mi = mutual_info_regression(x_df, y, discrete_features=False, random_state=42)
    return pd.Series(mi, index=x_df.columns).sort_values(ascending=False)


def _rfe_from_xy(x_df: pd.DataFrame, y: pd.Series, top_n: int) -> list[str]:
    if top_n < 1:
        raise ValueError(f"top_n must be >= 1, got {top_n}")
    n_select = min(int(top_n), x_df.shape[1])
    # Standardize features so RidgeCV L2 penalty and |beta| ranking are scale-invariant
    x_scaled = StandardScaler().fit_transform(x_df.to_numpy(dtype=np.float64))
    model = RidgeCV(alphas=np.logspace(-3, 3, 7))
    selector = RFE(model, n_features_to_select=n_select)
    selector = selector.fit(x_scaled, y)
    return list(x_df.columns[selector.support_])


def _rf_from_xy(x_df: pd.DataFrame, y: pd.Series, top_n: int) -> pd.Series:
    if top_n < 1:
        raise ValueError(f"top_n must be >= 1, got {top_n}")
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(x_df, y)
    importances = pd.Series(model.feature_importances_, index=x_df.columns)
    return importances.sort_values(ascending=False).head(top_n)


def compute_feature_correlations(
    df: pd.DataFrame,
    target_col: str = "realized_vol_log",
    threshold: float = 0.95,
    exclude_cols: Iterable[str] | None = None,
):
    """Filter highly collinear numeric features exceeding ``threshold`` absolute correlation."""
    feature_cols = _select_numeric_feature_cols(df, target_col, exclude_cols=exclude_cols)
    if not feature_cols:
        return [], pd.DataFrame(), []

    x_num = df[feature_cols].astype(np.float64).replace([np.inf, -np.inf], np.nan)
    corr_matrix = x_num.corr().abs()
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    to_drop = [column for column in upper.columns if any(upper[column] > threshold)]
    selected = [f for f in feature_cols if f not in to_drop]
    return selected, corr_matrix, to_drop


def compute_mutual_information(
    df: pd.DataFrame,
    target_col: str = "realized_vol_log",
    exclude_cols: Iterable[str] | None = None,
):
    """Rank numeric features by mutual information against ``target_col``."""
    x_df, y = _prepare_xy(df, target_col, exclude_cols=exclude_cols)
    return _mi_from_xy(x_df, y)


def perform_recursive_feature_elimination(
    df: pd.DataFrame,
    target_col: str = "realized_vol_log",
    top_n: int = 20,
    exclude_cols: Iterable[str] | None = None,
):
    """Select top numeric features via standardized RidgeCV recursive feature elimination."""
    x_df, y = _prepare_xy(df, target_col, exclude_cols=exclude_cols)
    return _rfe_from_xy(x_df, y, top_n=top_n)


def model_feature_importance(
    df: pd.DataFrame,
    target_col: str = "realized_vol_log",
    top_n: int = 20,
    exclude_cols: Iterable[str] | None = None,
):
    """Compute RandomForest feature importances for ``target_col``."""
    x_df, y = _prepare_xy(df, target_col, exclude_cols=exclude_cols)
    return _rf_from_xy(x_df, y, top_n=top_n)


def plot_feature_heatmap(
    corr_matrix: pd.DataFrame, figsize: tuple[int, int] = (12, 10), *, show: bool = False
):
    """Render a correlation matrix heatmap (headless-safe unless ``show=True``)."""
    import matplotlib.pyplot as plt
    import seaborn as sns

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
    exclude_cols: Iterable[str] | None = None,
):
    """Run correlation filtering, mutual information, RFE, and RandomForest importance."""
    if top_n < 1:
        raise ValueError(f"top_n must be >= 1, got {top_n}")
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in DataFrame.")

    reduced_feats, corr_matrix, dropped = compute_feature_correlations(
        df, target_col, threshold=corr_thresh, exclude_cols=exclude_cols
    )
    sub_df = df[list(reduced_feats) + [target_col]]
    x_clean, y_clean = _prepare_xy(sub_df, target_col, exclude_cols=exclude_cols)

    mi_scores = _mi_from_xy(x_clean, y_clean)
    rfe_feats = _rfe_from_xy(x_clean, y_clean, top_n=top_n)
    rf_scores = _rf_from_xy(x_clean, y_clean, top_n=top_n)

    return {
        "mutual_info": mi_scores.head(top_n),
        "recursive_elimination": rfe_feats,
        "model_importance": rf_scores,
        "dropped_correlated": dropped,
        "correlation_matrix": corr_matrix,
    }
