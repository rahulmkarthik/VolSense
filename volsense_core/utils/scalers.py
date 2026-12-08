"""Minimal sklearn-like standard scaler implemented with PyTorch tensors."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import torch

MIN_STD_FLOOR: float = 1e-6


class TorchStandardScaler:
    """Minimal sklearn-like scaler implemented with PyTorch tensors.

    Records feature names strictly during ``fit()`` when called with a
    :class:`pandas.DataFrame`, returns NumPy arrays from ``transform()`` and
    ``inverse_transform()``, and exposes JSON-safe ``state_dict()`` /
    ``load_state_dict()`` for portable checkpoint persistence.
    """

    def __init__(self) -> None:
        """Initialize empty scaler state."""
        self.mean_: torch.Tensor | None = None
        self.std_: torch.Tensor | None = None
        self.feature_names_in_: list[str] | None = None

    def _is_dataframe(self, X: Any) -> bool:
        """Determine whether ``X`` is a pandas DataFrame."""
        return isinstance(X, pd.DataFrame)

    def _to_tensor(self, X: Any, *, record_feature_names: bool = False) -> torch.Tensor:
        """Convert input to a ``torch.float32`` tensor.

        Only records ``feature_names_in_`` when ``record_feature_names=True`` (i.e., inside
        ``fit()``) so ``transform()`` and ``inverse_transform()`` never mutate fitted metadata.
        """
        if self._is_dataframe(X):
            if record_feature_names:
                self.feature_names_in_ = list(X.columns)
            arr = X.to_numpy(dtype=np.float32, copy=True)
            return torch.from_numpy(arr)
        if record_feature_names:
            self.feature_names_in_ = None
        if isinstance(X, np.ndarray):
            return torch.from_numpy(np.array(X, dtype=np.float32, copy=True))
        if isinstance(X, torch.Tensor):
            return X.to(torch.float32)
        return torch.from_numpy(np.array(X, dtype=np.float32, copy=True))

    def fit(self, X: Any) -> TorchStandardScaler:
        """Compute per-feature mean and population standard deviation from ``X``."""
        Xt = self._to_tensor(X, record_feature_names=True)
        if Xt.ndim == 1:
            Xt = Xt.unsqueeze(-1)
        self.mean_ = Xt.mean(dim=0, keepdim=True).detach().cpu()
        raw_std = Xt.std(dim=0, keepdim=True, unbiased=False).detach().cpu()
        self.std_ = torch.where(raw_std < MIN_STD_FLOOR, torch.ones_like(raw_std), raw_std)
        return self

    def transform(self, X: Any) -> np.ndarray:
        """Scale ``X`` using stored ``mean_`` and ``std_`` without mutating metadata."""
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("Scaler must be fitted before calling transform()")
        Xt = self._to_tensor(X, record_feature_names=False)
        was_1d = Xt.ndim == 1
        if was_1d:
            Xt = Xt.unsqueeze(-1)
        if Xt.shape[-1] != self.mean_.shape[-1]:
            raise ValueError(
                f"Feature dimension mismatch: scaler fitted on {self.mean_.shape[-1]} features, "
                f"received {Xt.shape[-1]}."
            )
        mean = self.mean_.to(Xt.device)
        std = self.std_.to(Xt.device)
        safe_std = torch.where(std < MIN_STD_FLOOR, torch.ones_like(std), std)
        out = (Xt - mean) / safe_std
        arr = out.detach().cpu().numpy()
        return arr.squeeze(-1) if was_1d else arr

    def fit_transform(self, X: Any) -> np.ndarray:
        """Fit to ``X`` then transform ``X``."""
        self.fit(X)
        return self.transform(X)

    def inverse_transform(self, X: Any) -> np.ndarray:
        """Undo scaling and return values on the original feature scale."""
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("Scaler must be fitted before calling inverse_transform()")
        Xt = self._to_tensor(X, record_feature_names=False)
        was_1d = Xt.ndim == 1
        if was_1d:
            Xt = Xt.unsqueeze(-1)
        if Xt.shape[-1] != self.mean_.shape[-1]:
            raise ValueError(
                f"Feature dimension mismatch: scaler fitted on {self.mean_.shape[-1]} features, "
                f"received {Xt.shape[-1]}."
            )
        mean = self.mean_.to(Xt.device)
        std = self.std_.to(Xt.device)
        safe_std = torch.where(std < MIN_STD_FLOOR, torch.ones_like(std), std)
        out = Xt * safe_std + mean
        arr = out.detach().cpu().numpy()
        return arr.squeeze(-1) if was_1d else arr

    def state_dict(self) -> dict[str, Any]:
        """Return scaler state as a JSON-serializable dictionary."""
        return {
            "mean_": self.mean_.tolist() if self.mean_ is not None else None,
            "std_": self.std_.tolist() if self.std_ is not None else None,
            "feature_names_in_": list(self.feature_names_in_)
            if self.feature_names_in_ is not None
            else None,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore scaler state from a dictionary produced by :meth:`state_dict`."""
        if state.get("mean_") is not None:
            self.mean_ = torch.tensor(state["mean_"], dtype=torch.float32)
        if state.get("std_") is not None:
            self.std_ = torch.tensor(state["std_"], dtype=torch.float32)
        if "feature_names_in_" in state:
            names = state["feature_names_in_"]
            self.feature_names_in_ = list(names) if names is not None else None
