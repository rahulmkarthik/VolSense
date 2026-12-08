"""Unified daily snapshot persistence layer with atomic JSON writes.

Consolidates caching under ``VOLSENSE_CACHE_DIR`` and persists compact realized-vol
history alongside predictions and signals so cached loads preserve full UI analytics.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import tempfile
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np

from volsense_inference.schemas import UniverseSnapshot

logger = logging.getLogger(__name__)

# Optional explicit override for tests; when None, reads VOLSENSE_CACHE_DIR lazily.
CACHE_DIR_OVERRIDE: Path | None = None


def get_cache_dir() -> Path:
    """Resolve the unified VolSense persistence directory from ``VOLSENSE_CACHE_DIR``."""
    if CACHE_DIR_OVERRIDE is not None:
        return CACHE_DIR_OVERRIDE
    env_dir = os.environ.get("VOLSENSE_CACHE_DIR")
    if env_dir:
        return Path(env_dir)
    # Legacy fallback only if VOLSENSE_CACHE_DIR is unset
    legacy_root = os.environ.get("VOLSENSE_CACHE_ROOT")
    if legacy_root:
        return Path(legacy_root) / "logs"
    return Path(".volsense_cache")


def _sanitize_model_tag(model_version: str) -> str:
    """Sanitize a model version tag for safe filenames."""
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", model_version.strip())


def _sanitize_json_payload(obj: Any) -> Any:
    """Recursively replace non-finite floats (NaN/inf) with None for RFC 8259 JSON."""
    if isinstance(obj, (float, np.floating)):
        num = float(obj)
        return num if math.isfinite(num) else None
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, dict):
        return {k: _sanitize_json_payload(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json_payload(v) for v in obj]
    return obj


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Atomically write strict RFC 8259 JSON to ``path`` via temp file + ``os.replace``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    clean_payload = _sanitize_json_payload(payload)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(clean_payload, f, indent=2, default=str, allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def compute_checkpoint_fingerprint(
    model_version: str,
    checkpoints_dir: str | Path | None = None,
) -> str | None:
    """Compute an 8-char SHA-256 fingerprint of ``<model_version>.meta.json`` (and ``.pth``).

    Returns ``None`` if the checkpoint files cannot be resolved on disk.
    """
    try:
        from volsense_inference.model_loader import resolve_models_dir

        models_dir = resolve_models_dir(checkpoints_dir)
    except Exception:
        return None

    candidates = [
        models_dir / f"{model_version}.meta.json",
        models_dir / f"{model_version}.pth",
    ]
    existing = [p for p in candidates if p.is_file()]
    if not existing:
        return None

    hasher = hashlib.sha256()
    for path in existing:
        hasher.update(path.name.encode("utf-8"))
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 16), b""):
                hasher.update(chunk)
    return hasher.hexdigest()[:8]


class DailyCacheManager:
    """Manages daily atomic JSON cache files for VolSense forecasts, signals, and history."""

    def __init__(
        self,
        cache_dir: str | Path | None = None,
        model_version: str | None = None,
        today: str | None = None,
        ckpt_hash: str | None = None,
        checkpoints_dir: str | Path | None = None,
    ) -> None:
        self.today = today or date.today().isoformat()
        self.model_version = model_version
        if ckpt_hash is None and model_version:
            ckpt_hash = compute_checkpoint_fingerprint(
                model_version=model_version,
                checkpoints_dir=checkpoints_dir,
            )
        self.ckpt_hash = ckpt_hash
        self.cache_dir = Path(cache_dir) if cache_dir is not None else get_cache_dir()
        if model_version and ckpt_hash:
            safe_model = _sanitize_model_tag(model_version)
            safe_hash = _sanitize_model_tag(ckpt_hash)
            self.filename = f"vol_cache_{safe_model}_{safe_hash}_{self.today}.json"
        elif model_version:
            safe_model = _sanitize_model_tag(model_version)
            self.filename = f"vol_cache_{safe_model}_{self.today}.json"
        else:
            self.filename = f"vol_cache_{self.today}.json"
        self.file_path = self.cache_dir / self.filename
        self._file_sig: tuple[int, int] | None = None
        self._cache: dict[str, Any] = self._load_cache()

    def _current_file_sig(self) -> tuple[int, int] | None:
        if not self.file_path.exists():
            return None
        st = self.file_path.stat()
        return (st.st_mtime_ns, st.st_size)

    def _refresh_if_changed(self) -> None:
        """Reload cache from disk if another process created, modified, or deleted the file."""
        sig = self._current_file_sig()
        if sig != self._file_sig:
            self._cache = self._load_cache()

    def _load_cache(self) -> dict[str, Any]:
        sig = self._current_file_sig()
        self._file_sig = sig
        if sig is None:
            return {}
        try:
            with open(self.file_path, encoding="utf-8") as f:
                data = json.load(f)
            return data if isinstance(data, dict) else {}
        except Exception as exc:
            logger.warning("Failed reading daily cache %s: %s", self.file_path, exc)
            return {}

    def _save_cache(self) -> None:
        try:
            _atomic_write_json(self.file_path, self._cache)
            self._file_sig = self._current_file_sig()
        except Exception as exc:
            logger.warning("Failed writing daily cache %s: %s", self.file_path, exc)

    # ------------------------------------------------------------
    # Typed UniverseSnapshot API (preferred)
    # ------------------------------------------------------------
    def store_snapshot(self, snapshot: UniverseSnapshot) -> None:
        """Persist a full :class:`UniverseSnapshot` atomically in a single write."""
        self._refresh_if_changed()
        self._cache["__snapshot__"] = snapshot.model_dump(mode="json")
        # Also mirror per-ticker entries for backward-compatible ticker lookups
        for fc in snapshot.forecasts:
            self._cache[fc.ticker.upper()] = fc.model_dump(mode="json")
        self._save_cache()

    def load_snapshot(self) -> UniverseSnapshot | None:
        """Load today's :class:`UniverseSnapshot` if present and valid."""
        self._refresh_if_changed()
        raw = self._cache.get("__snapshot__")
        if not isinstance(raw, dict):
            return None
        try:
            return UniverseSnapshot.model_validate(raw)
        except Exception as exc:
            logger.warning("Invalid cached UniverseSnapshot in %s: %s", self.file_path, exc)
            return None

    # ------------------------------------------------------------
    # Backward-Compatible Per-Ticker / Batch API
    # ------------------------------------------------------------
    def get_valid_entry(self, ticker: str) -> dict[str, Any] | None:
        """Retrieve cached data for ``ticker`` (today only, case-insensitive)."""
        self._refresh_if_changed()
        return self._cache.get(ticker.upper())

    def store_entry(self, ticker: str, data: dict[str, Any]) -> None:
        """Store data for a single ticker atomically."""
        self._refresh_if_changed()
        self._cache[ticker.upper()] = data
        self._save_cache()

    def store_batch(self, entries: dict[str, dict[str, Any]]) -> None:
        """Store multiple ticker entries in a single atomic write."""
        self._refresh_if_changed()
        for ticker, data in entries.items():
            self._cache[ticker.upper()] = data
        self._save_cache()

    def get_all_entries(self) -> dict[str, Any]:
        """Return all ticker-keyed entries (excluding internal snapshot envelope)."""
        self._refresh_if_changed()
        return {k: v for k, v in self._cache.items() if k != "__snapshot__"}

    def clear(self) -> None:
        """Clear today's cache in memory and on disk."""
        self._cache = {}
        self._save_cache()

    def _today_str(self) -> str:
        return self.today

    def __len__(self) -> int:
        return len(self.get_all_entries())

    def __contains__(self, ticker: str) -> bool:
        self._refresh_if_changed()
        return ticker.upper() in self._cache


_daily_caches: dict[tuple[str, str | None, str | None], DailyCacheManager] = {}


def get_daily_cache(
    model_version: str | None = None,
    cache_dir: str | Path | None = None,
    ckpt_hash: str | None = None,
    checkpoints_dir: str | Path | None = None,
) -> DailyCacheManager:
    """Get or create today's :class:`DailyCacheManager` for the active cache dir and model."""
    resolved_dir = str((Path(cache_dir) if cache_dir is not None else get_cache_dir()).resolve())
    resolved_hash = ckpt_hash
    if resolved_hash is None and model_version:
        resolved_hash = compute_checkpoint_fingerprint(
            model_version=model_version,
            checkpoints_dir=checkpoints_dir,
        )
    key = (resolved_dir, model_version, resolved_hash)
    today_iso = date.today().isoformat()
    existing = _daily_caches.get(key)
    if existing is None or existing.today != today_iso:
        existing = DailyCacheManager(
            cache_dir=resolved_dir,
            model_version=model_version,
            today=today_iso,
            ckpt_hash=resolved_hash,
        )
        _daily_caches[key] = existing
    else:
        existing._refresh_if_changed()
    return existing


__all__ = [
    "DailyCacheManager",
    "compute_checkpoint_fingerprint",
    "get_cache_dir",
    "get_daily_cache",
]
