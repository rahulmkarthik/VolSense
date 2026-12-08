"""Checkpoint utilities for portable VolSense model persistence.

Defaults to saving portable ``<version>.pth`` (CPU tensor ``state_dict``) plus
``<version>.meta.json``. Legacy pickle formats (``.full.pkl`` and ``_bundle.pkl``)
are opt-in via ``save_legacy_pickles=True``.
"""

from __future__ import annotations

import inspect
import json
import os
import pickle
from typing import Any

import numpy as np
import torch


def _to_json_safe(obj: Any) -> Any:
    """Recursively convert Tensors/Arrays to JSON-friendly Python primitives."""
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().tolist()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {k: _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(x) for x in obj]
    return obj


def _cpu_state_dict(model: Any) -> dict[str, torch.Tensor]:
    """Extract a device-independent CPU ``state_dict`` from ``model``."""
    return {k: v.detach().cpu() for k, v in model.state_dict().items()}


def build_meta_from_model(
    model: Any,
    cfg: Any = None,
    ticker_to_id: dict[str, int] | None = None,
    features: list[str] | None = None,
) -> dict[str, Any]:
    """Build a reconstructible metadata dictionary for a VolSense model."""
    name = model.__class__.__name__
    module_path = model.__module__

    explicit_features = list(features) if features is not None else None
    if explicit_features is None and cfg is not None:
        extra_feats = list(getattr(cfg, "extra_features", None) or [])
        explicit_features = ["return", *extra_feats] if extra_feats else ["return"]

    raw_horizons = getattr(cfg, "horizons", None)
    if raw_horizons is None:
        raw_horizons = getattr(model, "horizons", [])
    if isinstance(raw_horizons, int):
        horizons_list = [int(raw_horizons)]
    else:
        horizons_list = list(raw_horizons) if raw_horizons is not None else []

    window_val = getattr(model, "window", None)
    if window_val is None and cfg is not None:
        window_val = getattr(cfg, "window", None)

    vol_window_val = None
    if cfg is not None:
        if isinstance(cfg, dict):
            vol_window_val = cfg.get("vol_window") or (cfg.get("config") or {}).get("vol_window")
        else:
            vol_window_val = getattr(cfg, "vol_window", None)

    meta: dict[str, Any] = {
        "arch": name,
        "module_path": module_path,
        "features": explicit_features or [],
        "extra_features": list(getattr(cfg, "extra_features", None) or []),
        "horizons": horizons_list,
        "ticker_to_id": dict(ticker_to_id or {}),
    }
    if window_val is not None:
        meta["window"] = int(window_val)
    if vol_window_val is not None:
        meta["vol_window"] = int(vol_window_val)
    elif name.lower().startswith("volnet"):
        meta["vol_window"] = 15

    # Inspect constructor and extract matching attributes
    sig = inspect.signature(model.__init__)
    arch_params: dict[str, Any] = {}

    for param_name in sig.parameters:
        if param_name == "self":
            continue
        if hasattr(model, param_name):
            val = getattr(model, param_name)
            if isinstance(val, (int, float, bool, str, list, tuple, dict, type(None))):
                arch_params[param_name] = val

    # Model-specific augmentations (fall back to cfg if attribute missing on model)
    if name.lower().startswith("glob"):
        extra_keys = [
            "n_tickers",
            "input_size",
            "n_horizons",
            "emb_dim",
            "hidden_dim",
            "num_layers",
            "dropout",
            "attention",
            "residual_head",
            "separate_heads",
            "use_layernorm",
            "feat_dropout_p",
            "variational_dropout_p",
        ]
        for k in extra_keys:
            if hasattr(model, k):
                arch_params[k] = getattr(model, k)
            elif k == "attention" and hasattr(model, "attention_enabled"):
                arch_params[k] = model.attention_enabled
            elif cfg is not None and hasattr(cfg, k):
                arch_params[k] = getattr(cfg, k)

    elif name.lower().startswith("volnet"):
        extra_keys = [
            "n_tickers",
            "input_size",
            "hidden_dim",
            "emb_dim",
            "num_layers",
            "dropout",
            "feat_dropout",
            "use_transformer",
            "use_ticker_embedding",
            "use_feature_attention",
            "separate_heads",
            "use_layernorm",
        ]
        for k in extra_keys:
            if hasattr(model, k):
                arch_params[k] = getattr(model, k)
            elif cfg is not None and hasattr(cfg, k):
                arch_params[k] = getattr(cfg, k)

    elif name.lower().startswith("base"):
        extra_keys = [
            "input_dim",
            "hidden_dim",
            "num_layers",
            "dropout",
            "n_horizons",
            "use_layernorm",
            "use_attention",
            "feat_dropout_p",
            "residual_head",
            "output_activation",
        ]
        for k in extra_keys:
            if hasattr(model, k):
                arch_params[k] = getattr(model, k)
            elif cfg is not None and hasattr(cfg, k):
                arch_params[k] = getattr(cfg, k)

    # Keep only valid constructor kwargs (window & horizons live at meta root)
    valid_ctor_keys = set(sig.parameters.keys()) - {"self"}
    for bad_key in ("horizons", "window", "stride", "val_start", "target_col"):
        arch_params.pop(bad_key, None)
    arch_params = {k: v for k, v in arch_params.items() if k in valid_ctor_keys}

    meta["arch_params"] = _to_json_safe(arch_params)

    # Full resolved JSON-safe config & provenance extraction
    is_volnetx = name.lower().startswith("volnet")
    target_col = None
    if cfg is not None:
        if isinstance(cfg, dict):
            target_col = cfg.get("target_col") or (cfg.get("config") or {}).get("target_col")
        else:
            target_col = getattr(cfg, "target_col", None)
            cfg_config = getattr(cfg, "config", None)
            if isinstance(cfg_config, dict):
                target_col = target_col or cfg_config.get("target_col")
            else:
                target_col = target_col or getattr(cfg_config, "target_col", None)

    config_meta: dict[str, Any] = {}
    if target_col is not None:
        config_meta["target_col"] = target_col
    if "vol_window" in meta:
        config_meta["vol_window"] = int(meta["vol_window"])

    provenance_keys = (
        "window",
        "horizons",
        "target_mode",
        "val_mode",
        "val_start",
        "val_end",
        "embargo_days",
        "min_train_rows",
        "stride",
        "val_stride",
        "batch_size",
        "epochs",
        "patience",
        "early_stop",
        "lr",
        "weight_decay",
        "grad_clip",
        "loss_type",
        "loss_horizon_weights",
        "cosine_schedule",
        "seed",
        "device",
    )
    if cfg is not None:
        for key in provenance_keys:
            val = cfg.get(key) if isinstance(cfg, dict) else getattr(cfg, key, None)
            if val is not None:
                config_meta[key] = _to_json_safe(val)

    # Never write y_mean / y_std for VolNetX (predict_single treats them as standardized targets)
    if not is_volnetx and cfg is not None and not isinstance(cfg, dict):
        if hasattr(cfg, "y_mean") and cfg.y_mean is not None:
            config_meta["y_mean"] = float(cfg.y_mean)
        if hasattr(cfg, "y_std") and cfg.y_std is not None:
            config_meta["y_std"] = float(cfg.y_std)

    best_val_metrics = getattr(model, "best_val_metrics_", None)
    if isinstance(best_val_metrics, dict) and best_val_metrics:
        config_meta["best_val_metrics"] = _to_json_safe(best_val_metrics)

    meta["config"] = config_meta
    return meta


def build_bundle(model: Any, meta: dict[str, Any], cfg: Any = None) -> dict[str, Any]:
    """Construct a portable bundle dictionary for opt-in legacy pickle saving."""
    bundle: dict[str, Any] = {
        "state_dict": _cpu_state_dict(model),
        "meta": meta,
        "arch": meta.get("arch"),
        "module_path": meta.get("module_path"),
        "arch_params": meta.get("arch_params", {}),
        "ticker_to_id": meta.get("ticker_to_id", {}),
        "features": meta.get("features", []),
        "extra_features": meta.get("extra_features", []),
        "horizons": meta.get("horizons", []),
    }
    if cfg is not None:
        bundle["config"] = meta.get("config", {})
    return bundle


def save_checkpoint(
    model: Any,
    cfg: Any = None,
    version: str = "model",
    save_dir: str = "models",
    ticker_to_id: dict[str, int] | None = None,
    features: list[str] | None = None,
    scalers: dict[str, Any] | None = None,
    *,
    save_legacy_pickles: bool = False,
) -> dict[str, Any]:
    """Save a trained VolSense model in portable ``.pth`` + ``.meta.json`` format.

    :param save_legacy_pickles: When ``True``, also emits legacy ``.full.pkl`` and
        ``_bundle.pkl`` files alongside ``.pth`` and ``.meta.json`` (default ``False``).
    :returns: The metadata dictionary written to ``<version>.meta.json``.
    """
    os.makedirs(save_dir, exist_ok=True)
    base = os.path.join(save_dir, version)

    meta = build_meta_from_model(model, cfg, ticker_to_id=ticker_to_id, features=features)

    if scalers is not None:
        meta["scalers"] = {}
        for name, sc in scalers.items():
            try:
                raw_state = sc.state_dict()
            except Exception:
                raw_state = sc.__dict__
            meta["scalers"][name] = _to_json_safe(raw_state)

    # Always write portable CPU state_dict + JSON metadata
    torch.save(_cpu_state_dict(model), base + ".pth")
    with open(base + ".meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    if save_legacy_pickles:
        bundle = build_bundle(model, meta, cfg)
        with open(base + ".full.pkl", "wb") as f:
            pickle.dump(model, f)
        with open(base + "_bundle.pkl", "wb") as f:
            pickle.dump(bundle, f)

    print(f"💾 Saved artifacts for {version}")
    return meta


def load_meta(model_version: str, checkpoints_dir: str = "models") -> dict[str, Any]:
    """Load ``<model_version>.meta.json`` for quick checkpoint inspection."""
    meta_path = os.path.join(checkpoints_dir, model_version + ".meta.json")
    if not os.path.exists(meta_path):
        raise FileNotFoundError(f"Metadata not found for {model_version}")
    with open(meta_path, encoding="utf-8") as f:
        return json.load(f)
