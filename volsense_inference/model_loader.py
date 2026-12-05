"""Unified VolSense checkpoint loader with explicit path resolution, MPS, and strict validation.

Supports:
  - ``<stem>.meta.json`` + ``<stem>.pth`` (modern portable, ``weights_only=True``, strict check)
  - ``<stem>_bundle.pkl`` (legacy combined bundle dict, enriched with sidecar ``.meta.json``)
  - ``<stem>.full.pkl`` (legacy pickled model object)
"""

from __future__ import annotations

import importlib
import inspect
import json
import logging
import os
import pickle
from pathlib import Path
from typing import Any

import torch

from volsense_core.utils.device import resolve_device
from volsense_core.utils.scalers import TorchStandardScaler

logger = logging.getLogger(__name__)

_REPO_MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


# ------------------------------------------------------------
# Explicit Path Resolution & Model Discovery
# ------------------------------------------------------------
def resolve_models_dir(checkpoints_dir: str | Path | None = None) -> Path:
    """Resolve the checkpoints directory deterministically without CWD/parent heuristics.

    Resolution priority:
      1. Explicit ``checkpoints_dir`` (if provided and exists).
      2. ``VOLSENSE_MODELS_DIR`` environment variable (when ``checkpoints_dir`` is omitted or
         the default ``'models'`` does not exist locally).
      3. Package/repository ``models/`` directory (when ``checkpoints_dir`` is ``None`` or
         ``'models'``).

    :raises FileNotFoundError: If no existing directory can be resolved.
    """
    searched: list[Path] = []
    env_dir = os.environ.get("VOLSENSE_MODELS_DIR")

    if checkpoints_dir is not None and str(checkpoints_dir) != "models":
        explicit = Path(checkpoints_dir).expanduser()
        searched.append(explicit.resolve())
        if explicit.is_dir():
            return explicit.resolve()
        raise FileNotFoundError(
            f"Could not locate checkpoint directory: {explicit.resolve()}"
        )

    if env_dir:
        env_path = Path(env_dir).expanduser()
        searched.append(env_path.resolve())
        if env_path.is_dir():
            return env_path.resolve()

    if checkpoints_dir is not None:
        default_local = Path(checkpoints_dir).expanduser()
        searched.append(default_local.resolve())
        if default_local.is_dir():
            return default_local.resolve()

    searched.append(_REPO_MODELS_DIR)
    if _REPO_MODELS_DIR.is_dir():
        return _REPO_MODELS_DIR

    searched_str = ", ".join(str(p) for p in searched)
    raise FileNotFoundError(
        f"Could not locate checkpoint directory (searched: {searched_str})"
    )


def _resolve_ckpt_path(model_version: str, checkpoints_dir: str | Path | None) -> str:
    """Resolve the absolute checkpoint stem path (without artifact suffix)."""
    ckpt_dir = resolve_models_dir(checkpoints_dir)
    return str(ckpt_dir / model_version)


def discover_models(checkpoints_dir: str | Path | None = None) -> list[str]:
    """Discover all loadable model version stems inside ``checkpoints_dir``."""
    try:
        ckpt_dir = resolve_models_dir(checkpoints_dir)
    except FileNotFoundError:
        return []

    stems: set[str] = set()
    for path in ckpt_dir.iterdir():
        if not path.is_file():
            continue
        name = path.name
        if name.endswith(".meta.json"):
            stem = name[: -len(".meta.json")]
            if (ckpt_dir / f"{stem}.pth").exists():
                stems.add(stem)
        elif name.endswith("_bundle.pkl"):
            stems.add(name[: -len("_bundle.pkl")])
        elif name.endswith(".full.pkl"):
            stems.add(name[: -len(".full.pkl")])

    return sorted(stems)


def _import_class(module_path: str, class_name: str):
    """Dynamically import and return ``class_name`` from ``module_path``."""
    mod = importlib.import_module(module_path)
    return getattr(mod, class_name)


def _reconstruct_scalers(
    meta_scalers: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """Reconstruct scalers from metadata dicts or pass through fitted scaler objects."""
    if not meta_scalers:
        return None

    scalers: dict[str, Any] = {}
    for ticker, state in meta_scalers.items():
        if hasattr(state, "transform") and callable(state.transform):
            # Pass through fitted TorchStandardScaler or legacy sklearn StandardScaler
            scalers[ticker] = state
            continue
        sc = TorchStandardScaler()
        if isinstance(state, dict):
            sc.load_state_dict(state)
        scalers[ticker] = sc
    return scalers


def _build_constructor_kwargs(
    model_cls: type,
    arch: str,
    raw_arch_params: dict[str, Any],
    meta: dict[str, Any],
    ticker_to_id: dict[str, int],
    features: list[str],
) -> dict[str, Any]:
    """Assemble architecture kwargs filtered strictly to ``model_cls.__init__`` signature."""
    arch_params = dict(raw_arch_params)
    n_tickers = len(ticker_to_id) if ticker_to_id else 1
    raw_horizons = meta.get("horizons", [1])
    horizons = [raw_horizons] if isinstance(raw_horizons, int) else list(raw_horizons)
    n_horizons = len(horizons)
    window = int(meta.get("window", (meta.get("config") or {}).get("window", 40)))

    if "VolNetX" in arch:
        defaults: dict[str, Any] = {
            "n_tickers": n_tickers,
            "window": window,
            "input_size": len(features),
            "horizons": horizons,
            "emb_dim": 16,
            "hidden_dim": 128,
            "num_layers": 2,
            "dropout": 0.25,
            "feat_dropout": 0.1,
            "use_transformer": True,
            "use_ticker_embedding": True,
            "use_feature_attention": True,
            "separate_heads": True,
            "use_layernorm": True,
        }
    elif "BaseLSTM" in arch:
        defaults = {
            "input_dim": len(features),
            "hidden_dim": 128,
            "num_layers": 3,
            "dropout": 0.2,
            "n_horizons": n_horizons,
            "use_layernorm": True,
            "use_attention": True,
            "feat_dropout_p": 0.1,
            "residual_head": True,
            "output_activation": "none",
        }
    else:
        # GlobalVolForecaster (pass explicit horizons list so model.horizons stays exact)
        defaults = {
            "n_tickers": n_tickers,
            "window": window,
            "n_horizons": horizons,
            "emb_dim": 16,
            "hidden_dim": 160,
            "num_layers": 3,
            "dropout": 0.3,
            "input_size": len(features),
            "attention": True,
            "residual_head": True,
            "use_layernorm": True,
            "separate_heads": True,
            "feat_dropout_p": 0.1,
            "variational_dropout_p": 0.1,
        }
        # If meta saved integer n_horizons matching len(horizons), preserve actual horizon list
        if isinstance(arch_params.get("n_horizons"), int) and arch_params["n_horizons"] == len(
            horizons
        ):
            arch_params["n_horizons"] = horizons

    for key, val in defaults.items():
        arch_params.setdefault(key, val)

    sig = inspect.signature(model_cls.__init__)
    valid_keys = set(sig.parameters.keys()) - {"self"}
    return {k: v for k, v in arch_params.items() if k in valid_keys}


def _load_sidecar_meta(path: str, suffix: str) -> dict[str, Any]:
    """Load optional sidecar ``.meta.json`` next to a legacy pickle artifact."""
    sidecar = path[: -len(suffix)] + ".meta.json"
    if os.path.exists(sidecar):
        try:
            with open(sidecar, encoding="utf-8") as f:
                return json.load(f)
        except Exception as exc:
            logger.warning("Failed reading sidecar metadata %s: %s", sidecar, exc)
    return {}


# ------------------------------------------------------------
# 1. Legacy full.pkl loader
# ------------------------------------------------------------
def _load_full_pickle(path: str, device: torch.device):
    """Load a legacy ``.full.pkl`` artifact."""
    with open(path, "rb") as f:
        bundle = pickle.load(f)

    if isinstance(bundle, dict):
        model = bundle["model"]
        meta = dict(bundle.get("meta", {}) or {})
        ticker_to_id = bundle.get("ticker_to_id", {}) or {}
        features = bundle.get("features", []) or []
    else:
        model = bundle
        meta = {}
        if hasattr(model, "window"):
            meta["window"] = int(model.window)
        if hasattr(model, "horizons"):
            meta["horizons"] = list(model.horizons)
        if hasattr(model, "config") and isinstance(model.config, dict):
            meta["config"] = {
                k: v
                for k, v in model.config.items()
                if isinstance(v, (int, float, bool, str, list))
            }
        ticker_to_id = getattr(model, "ticker_to_id", {}) or {}
        features = (
            getattr(model, "features", None)
            or getattr(model, "feature_names_", None)
            or []
        )

    side_meta = _load_sidecar_meta(path, ".full.pkl")
    scalers = None
    if side_meta:
        meta.update(side_meta)
        features = side_meta.get("features", features)
        ticker_to_id = side_meta.get("ticker_to_id", ticker_to_id)
        if hasattr(model, "input_size") and features:
            model.input_size = len(features)
        if "scalers" in side_meta:
            scalers = _reconstruct_scalers(side_meta["scalers"])

    meta.setdefault("window", (meta.get("config") or {}).get("window", 40))
    meta.setdefault("horizons", [1])

    model.to(device).eval()
    return model, meta, scalers, ticker_to_id, features


# ------------------------------------------------------------
# 2. Legacy bundle pickle loader
# ------------------------------------------------------------
def _load_bundle_pickle(path: str, device: torch.device):
    """Load a legacy ``_bundle.pkl`` dict, enriched with sidecar ``.meta.json`` when present."""
    with open(path, "rb") as f:
        bundle = pickle.load(f)

    meta = dict(bundle.get("meta", {}) or {})
    side_meta = _load_sidecar_meta(path, "_bundle.pkl")
    if side_meta:
        for k, v in side_meta.items():
            meta.setdefault(k, v)

    module_path = bundle.get(
        "module_path",
        meta.get("module_path", "volsense_core.models.global_vol_forecaster"),
    )
    arch = bundle.get("arch", meta.get("arch", "GlobalVolForecaster"))
    raw_arch_params = dict(bundle.get("arch_params", meta.get("arch_params", {})) or {})

    ticker_to_id = bundle.get("ticker_to_id") or meta.get("ticker_to_id") or {}
    features = bundle.get("features") or meta.get("features") or []
    if not features:
        extra = meta.get("extra_features") or []
        features = ["return", *extra] if extra else ["return"]

    meta.setdefault("window", (meta.get("config") or {}).get("window", 40))
    meta.setdefault("horizons", [1])

    model_cls = _import_class(module_path, arch)
    ctor_kwargs = _build_constructor_kwargs(
        model_cls, arch, raw_arch_params, meta, ticker_to_id, features
    )
    model = model_cls(**ctor_kwargs)
    model.load_state_dict(bundle["state_dict"], strict=False)
    model.to(device).eval()

    if hasattr(model, "input_size"):
        model.input_size = len(features)

    raw_scalers = bundle.get("scalers") or meta.get("scalers")
    scalers = _reconstruct_scalers(raw_scalers)
    return model, meta, scalers, ticker_to_id, features


# ------------------------------------------------------------
# 3. Modern portable (.meta.json + .pth) loader
# ------------------------------------------------------------
def _load_meta_pth(base: str, device: torch.device, *, strict: bool = True):
    """Load a portable ``.meta.json`` + ``.pth`` checkpoint using ``weights_only=True``."""
    meta_path = base + ".meta.json"
    pth_path = base + ".pth"

    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)

    module_path = meta.get("module_path", "volsense_core.models.global_vol_forecaster")
    arch = meta.get("arch", "GlobalVolForecaster")
    raw_arch_params = dict(meta.get("arch_params", {}) or {})

    ticker_to_id = meta.get("ticker_to_id", {}) or {}
    features = meta.get("features", []) or []
    if not features:
        extra = meta.get("extra_features", []) or []
        features = ["return", *extra] if extra else ["return"]

    model_cls = _import_class(module_path, arch)
    ctor_kwargs = _build_constructor_kwargs(
        model_cls, arch, raw_arch_params, meta, ticker_to_id, features
    )
    model = model_cls(**ctor_kwargs)

    state_dict = torch.load(pth_path, map_location=device, weights_only=True)

    # Validate VolNetX input dimensionality before loading weights
    if hasattr(model, "input_size") and "VolNetX" in arch and "lstm.weight_ih_l0" in state_dict:
        saved_input_dim = int(state_dict["lstm.weight_ih_l0"].shape[1])
        expected_input_dim = int(model.input_size)
        if getattr(model, "emb", None) is not None:
            expected_input_dim += int(model.emb.embedding_dim)
        if saved_input_dim != expected_input_dim:
            raise ValueError(
                f"State dict dimension mismatch for VolNetX: saved weights expect "
                f"{saved_input_dim} input dims, but model reconstructed with "
                f"{expected_input_dim} dims (input_size={model.input_size})."
            )

    model.load_state_dict(state_dict, strict=strict)
    model.to(device).eval()

    if hasattr(model, "input_size") and int(model.input_size) != len(features):
        raise ValueError(
            f"Model input_size mismatch: model expects {model.input_size} features, "
            f"but meta.json specifies {len(features)} features."
        )
    if hasattr(model, "input_dim") and int(model.input_dim) != len(features):
        raise ValueError(
            f"Model input_dim mismatch: model expects {model.input_dim} features, "
            f"but meta.json specifies {len(features)} features."
        )
    if hasattr(model, "n_tickers") and ticker_to_id and int(model.n_tickers) != len(ticker_to_id):
        raise ValueError(
            f"Model n_tickers mismatch: model has {model.n_tickers} tickers, "
            f"but meta.json specifies {len(ticker_to_id)} tickers."
        )

    scalers = _reconstruct_scalers(meta.get("scalers"))
    return model, meta, scalers, ticker_to_id, features


# ------------------------------------------------------------
# Entrypoint
# ------------------------------------------------------------
def load_model(
    model_version: str,
    checkpoints_dir: str | Path | None = None,
    device: str = "cpu",
    *,
    strict: bool = True,
):
    """Load a VolSense checkpoint (portable ``.meta.json + .pth`` preferred).

    Supports ``cpu``, ``cuda``, ``mps``, and ``auto`` device resolution.
    Returns ``(model, meta, scalers, ticker_to_id, features)``.
    """
    resolved_device = resolve_device(device)
    base = _resolve_ckpt_path(model_version, checkpoints_dir)

    meta_path = base + ".meta.json"
    pth_path = base + ".pth"
    if os.path.exists(meta_path) and os.path.exists(pth_path):
        return _load_meta_pth(base, resolved_device, strict=strict)

    bundle_path = base + "_bundle.pkl"
    if os.path.exists(bundle_path):
        return _load_bundle_pickle(bundle_path, resolved_device)

    full_path = base + ".full.pkl"
    if os.path.exists(full_path):
        return _load_full_pickle(full_path, resolved_device)

    raise FileNotFoundError(
        f"No valid checkpoint found for '{model_version}' in {Path(base).parent}"
    )


__all__ = ["discover_models", "load_model", "resolve_models_dir"]
