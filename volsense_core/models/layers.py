"""Shared neural network layers used across VolSense PyTorch models."""

from __future__ import annotations

import torch
import torch.nn as nn


class FeatureDropout(nn.Module):
    """Channel-wise feature dropout sharing a single mask across all time steps.

    Applies inverted dropout across the feature dimension ``F`` for inputs of shape
    ``[B, W, F]`` so each sample drops entire feature channels consistently across the
    sequence window during training.
    """

    def __init__(self, p: float = 0.1) -> None:
        """Initialize FeatureDropout.

        :param p: Drop probability for feature channels (``0.0 <= p < 1.0``).
        :raises ValueError: If ``p`` is outside ``[0.0, 1.0)``.
        """
        super().__init__()
        if not 0.0 <= p < 1.0:
            raise ValueError(f"FeatureDropout probability p must be in [0.0, 1.0), got {p}")
        self.p = float(p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply channel-wise dropout with inverted scaling ``1 / (1 - p)``."""
        if not self.training or self.p <= 0.0:
            return x
        keep_prob = 1.0 - self.p
        mask = torch.empty(
            x.size(0), 1, x.size(2), device=x.device, dtype=x.dtype
        ).bernoulli_(keep_prob)
        return x * mask / keep_prob


__all__ = ["FeatureDropout"]
