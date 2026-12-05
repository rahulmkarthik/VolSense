"""Device resolution (CPU / CUDA / Apple Silicon MPS) and deterministic seeding helpers."""

from __future__ import annotations

import random

import numpy as np
import torch


def resolve_device(
    requested: str | torch.device | None = None, *, validate: bool = True
) -> torch.device:
    """Resolve a PyTorch compute device with support for ``cpu``, ``cuda``, ``mps``, and ``auto``.

    :param requested: Explicit device string/object (e.g., ``'cpu'``, ``'cuda'``, ``'cuda:0'``,
        ``'mps'``, or ``'auto'`` / ``None`` for automatic accelerator detection).
    :param validate: When ``True``, raises ``ValueError`` if an explicitly requested accelerator
        (``cuda`` or ``mps``) is unavailable on the current host.
    :raises ValueError: If ``requested`` is unsupported or unavailable (when ``validate=True``).
    :return: Resolved :class:`torch.device`.
    """
    if isinstance(requested, torch.device):
        requested_str = str(requested).lower()
    elif requested is None:
        requested_str = "auto"
    else:
        requested_str = str(requested).strip().lower()

    if requested_str in ("", "auto"):
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    if requested_str == "cpu":
        return torch.device("cpu")

    if requested_str == "mps":
        mps_ok = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
        if validate and not mps_ok:
            raise ValueError("Requested device 'mps', but Apple Silicon MPS is not available.")
        return torch.device("mps")

    if requested_str == "cuda" or requested_str.startswith("cuda:"):
        if validate and not torch.cuda.is_available():
            raise ValueError(f"Requested device '{requested_str}', but CUDA is not available.")
        return torch.device(requested_str)

    raise ValueError(
        f"Unsupported device '{requested}'. Expected one of 'auto', 'cpu', 'cuda', or 'mps'."
    )


def seed_everything(seed: int = 42, *, deterministic: bool = False) -> int:
    """Seed Python, NumPy, and PyTorch (CPU / CUDA / MPS) RNGs for reproducible runs.

    :param seed: Non-negative integer random seed.
    :param deterministic: When ``True``, enables PyTorch deterministic algorithms
        (with ``warn_only=True`` so MPS kernels without deterministic ops still run).
    :return: The applied seed integer.
    """
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if (
        hasattr(torch, "mps")
        and hasattr(torch.backends, "mps")
        and torch.backends.mps.is_available()
    ):
        torch.mps.manual_seed(seed)
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
    return seed


__all__ = ["resolve_device", "seed_everything"]
