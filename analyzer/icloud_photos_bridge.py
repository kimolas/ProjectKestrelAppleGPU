"""PyWebView API bridge mixin for configurable 2-way macOS iCloud Photos sync.

``api_bridge.Api`` inherits ``ICloudPhotosBridgeMixin``, exposing:
  * ``get_icloud_photos_status()``
  * ``preview_icloud_photos_sync(folder_path, options=None)``
  * ``apply_icloud_photos_sync(folder_path, options=None)``

All folder paths pass through ``_validate_root_dir`` and all Kestrel-side
deletions/favorites reuse Kestrel's standard atomic scenedata & reject-move
helpers (preserving RAW+JPEG companion handling and undo safety).
"""

from __future__ import annotations

import os
import sys
import threading
import time
from typing import Any, Dict, List, Optional

from kestrel_analyzer.atomic_io import write_json_atomic
from kestrel_analyzer.config import KESTREL_DIR_NAME, SCENEDATA_FILENAME
from kestrel_analyzer.database import load_scenedata
from kestrel_analyzer.icloud_photos_sync import (
    PhotoKitBackend,
    PhotosBackend,
    SyncConfig,
    apply_icloud_sync,
    apply_icloud_sync_batch,
    plan_icloud_sync,
    plan_icloud_sync_batch,
)
from settings_utils import (
    error,
    info,
    load_persisted_settings,
    save_persisted_settings,
)

_SETTINGS_KEY_MAP = {
    "format_mode": "icloud_sync_format_mode",
    "export_scope": "icloud_sync_export_scope",
    "prune_rejects": "icloud_sync_prune_rejects",
    "two_way": "icloud_sync_two_way",
    "album_mode": "icloud_sync_album_mode",
    "custom_album": "icloud_sync_custom_album",
}


def _load_saved_sync_config() -> SyncConfig:
    try:
        persisted = load_persisted_settings() or {}
    except Exception:
        persisted = {}
    raw = {
        cfg_key: persisted[set_key]
        for cfg_key, set_key in _SETTINGS_KEY_MAP.items()
        if set_key in persisted
    }
    return SyncConfig.from_dict(raw)


def _persist_sync_config(cfg: SyncConfig) -> None:
    try:
        current = load_persisted_settings() or {}
        d = cfg.to_dict()
        for cfg_key, set_key in _SETTINGS_KEY_MAP.items():
            current[set_key] = d[cfg_key]
        save_persisted_settings(current)
    except Exception:
        pass


class ICloudPhotosBridgeMixin:
    """Bridge methods for macOS iCloud Photos 2-way sync."""

    _icloud_backend: Optional[PhotosBackend] = None

    def _icloud_progress_lock(self) -> threading.Lock:
        lock = getattr(self, "_icloud_sync_lock", None)
        if lock is None:
            lock = threading.Lock()
            self._icloud_sync_lock = lock
        return lock

    def _set_icloud_progress(self, payload: Dict[str, Any]) -> None:
        with self._icloud_progress_lock():
            cur = dict(getattr(self, "_icloud_sync_progress", None) or {})
            cur.update(payload)
            self._icloud_sync_progress = cur

    def get_icloud_photos_sync_progress(self) -> Dict[str, Any]:
        """Return live progress snapshot for an active or completed iCloud Photos sync."""
        with self._icloud_progress_lock():
            cur = dict(getattr(self, "_icloud_sync_progress", None) or {})
        if not cur:
            return {
                "success": True,
                "active": False,
                "phase": "idle",
                "percent": 0,
                "completed": 0,
                "total": 0,
                "folder": "",
                "folder_index": 0,
                "total_folders": 0,
                "imported": 0,
                "errors": 0,
                "elapsed_sec": 0.0,
                "message": "",
            }
        started = cur.pop("_started_monotonic", None)
        if started is not None:
            cur["elapsed_sec"] = round(max(0.0, time.monotonic() - float(started)), 1)
        cur["success"] = True
        return cur

    def _get_icloud_backend(self) -> PhotosBackend:
        backend = getattr(self, "_icloud_backend", None)
        if backend is None:
            backend = PhotoKitBackend()
            self._icloud_backend = backend
        return backend

    def _resolve_sync_config(self, options: Optional[Dict[str, Any]]) -> SyncConfig:
        base = _load_saved_sync_config().to_dict()
        if isinstance(options, dict):
            for k in _SETTINGS_KEY_MAP:
                if k in options:
                    base[k] = options[k]
        return SyncConfig.from_dict(base)

    def _mark_favorites_in_kestrel(self, folder_path: str, filenames: List[str]) -> Dict[str, Any]:
        """Set ``favorite = True`` for ``filenames`` in ``kestrel_scenedata.json``."""
        if not filenames:
            return {"success": True, "updated": 0}
        kestrel_dir = os.path.join(folder_path, KESTREL_DIR_NAME)
        os.makedirs(kestrel_dir, exist_ok=True)
        sd_path = os.path.join(kestrel_dir, SCENEDATA_FILENAME)
        sd = load_scenedata(kestrel_dir)
        if not isinstance(sd, dict):
            sd = {}
        images = sd.setdefault("images", {})
        if not isinstance(images, dict):
            images = {}
            sd["images"] = images
        favs = sd.get("favorites")
        if not isinstance(favs, dict):
            favs = {}
            sd["favorites"] = favs
        updated = 0
        for fn in filenames:
            rec = images.get(fn)
            if not isinstance(rec, dict):
                rec = {}
                images[fn] = rec
            if not rec.get("favorite"):
                rec["favorite"] = True
                updated += 1
            if not favs.get(fn):
                favs[fn] = True
        write_json_atomic(sd_path, sd, indent=2)
        return {"success": True, "updated": updated}

    def get_icloud_photos_status(self) -> Dict[str, Any]:
        backend = self._get_icloud_backend()
        supported = bool(backend.is_available())
        status = backend.auth_status() if supported else "unavailable"
        cfg = _load_saved_sync_config()
        return {
            "success": True,
            "supported": supported,
            "platform": sys.platform,
            "auth_status": status,
            "authorized": status in ("authorized", "limited"),
            "config": cfg.to_dict(),
        }

    def preview_icloud_photos_sync(
        self, folder_path: str, options: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """Return a dry-run diff preview of what syncing ``folder_path`` will do."""
        try:
            root_real, err = self._validate_root_dir(
                folder_path, context="preview_icloud_photos_sync", require_exists=True
            )
            if err:
                return {"success": False, "error": err}
            cfg = self._resolve_sync_config(options)
            if isinstance(options, dict) and options.get("save_settings", True):
                _persist_sync_config(cfg)
            backend = self._get_icloud_backend()
            if not backend.is_available():
                return {
                    "success": False,
                    "supported": False,
                    "error": "iCloud Photos sync is only available on macOS.",
                }
            ok, auth_msg = backend.ensure_authorized()
            if not ok:
                return {"success": False, "authorized": False, "error": auth_msg}
            plan = plan_icloud_sync(root_real, cfg, backend)
            out = plan.to_summary_dict()
            out["success"] = True
            out["authorized"] = True
            return out
        except Exception as exc:
            error(f"[iCloudSync] preview error: {exc}")
            return {"success": False, "error": str(exc)}

    def apply_icloud_photos_sync(
        self, folder_path: str, options: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """Apply 2-way sync between ``folder_path`` and macOS iCloud Photos."""
        try:
            root_real, err = self._validate_root_dir(
                folder_path, context="apply_icloud_photos_sync", require_exists=True
            )
            if err:
                return {"success": False, "error": err}
            cfg = self._resolve_sync_config(options)
            _persist_sync_config(cfg)
            backend = self._get_icloud_backend()
            if not backend.is_available():
                return {
                    "success": False,
                    "supported": False,
                    "error": "iCloud Photos sync is only available on macOS.",
                }
            ok, auth_msg = backend.ensure_authorized()
            if not ok:
                return {"success": False, "authorized": False, "error": auth_msg}
            self._set_icloud_progress(
                {
                    "active": True,
                    "phase": "planning",
                    "percent": 0,
                    "completed": 0,
                    "total": 0,
                    "folder": os.path.basename(root_real),
                    "folder_index": 1,
                    "total_folders": 1,
                    "imported": 0,
                    "errors": 0,
                    "message": "Starting sync…",
                    "_started_monotonic": time.monotonic(),
                }
            )
            try:
                res = apply_icloud_sync(
                    root_real,
                    cfg,
                    backend,
                    reject_fn=lambda root, names: self.move_rejects_to_folder(root, names),
                    update_favorites_fn=self._mark_favorites_in_kestrel,
                    progress_cb=lambda ev: self._set_icloud_progress({"active": True, **ev}),
                )
            finally:
                self._set_icloud_progress({"active": False, "phase": "done", "percent": 100})
            info(
                f"[iCloudSync] {os.path.basename(root_real)}: "
                f"imported={res.get('imported', 0)} "
                f"pruned={res.get('pruned_from_icloud', 0)} "
                f"rejected_local={res.get('rejected_in_kestrel', 0)} "
                f"fav_up={res.get('favorites_to_icloud', 0)} "
                f"fav_down={res.get('favorites_to_kestrel', 0)}"
            )
            return res
        except Exception as exc:
            error(f"[iCloudSync] apply error: {exc}")
            return {"success": False, "error": str(exc)}

    def _validate_folder_list(self, folder_paths, context: str) -> List[str]:
        raw = folder_paths if isinstance(folder_paths, (list, tuple)) else []
        valid: List[str] = []
        seen: set[str] = set()
        for fp in raw:
            if not isinstance(fp, str) or not fp.strip():
                continue
            root_real, err = self._validate_root_dir(fp, context=context, require_exists=True)
            if err or not root_real:
                continue
            key = os.path.normcase(root_real)
            if key in seen:
                continue
            seen.add(key)
            valid.append(root_real)
        return valid

    def preview_icloud_photos_sync_batch(
        self, folder_paths, options: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """Dry-run 2-way iCloud Photos sync preview across all fully-analyzed workspace folders."""
        try:
            roots = self._validate_folder_list(folder_paths, context="preview_icloud_photos_sync_batch")
            if not roots:
                return {"success": False, "error": "No valid workspace folders provided."}
            cfg = self._resolve_sync_config(options)
            if isinstance(options, dict) and options.get("save_settings", True):
                _persist_sync_config(cfg)
            backend = self._get_icloud_backend()
            if not backend.is_available():
                return {
                    "success": False,
                    "supported": False,
                    "error": "iCloud Photos sync is only available on macOS.",
                }
            ok, auth_msg = backend.ensure_authorized()
            if not ok:
                return {"success": False, "authorized": False, "error": auth_msg}
            plan = plan_icloud_sync_batch(roots, cfg, backend)
            out = plan.to_summary_dict()
            out["success"] = True
            out["authorized"] = True
            return out
        except Exception as exc:
            error(f"[iCloudSync] batch preview error: {exc}")
            return {"success": False, "error": str(exc)}

    def apply_icloud_photos_sync_batch(
        self, folder_paths, options: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """Apply 2-way iCloud Photos sync across all fully-analyzed workspace folders."""
        try:
            roots = self._validate_folder_list(folder_paths, context="apply_icloud_photos_sync_batch")
            if not roots:
                return {"success": False, "error": "No valid workspace folders provided."}
            cfg = self._resolve_sync_config(options)
            _persist_sync_config(cfg)
            backend = self._get_icloud_backend()
            if not backend.is_available():
                return {
                    "success": False,
                    "supported": False,
                    "error": "iCloud Photos sync is only available on macOS.",
                }
            ok, auth_msg = backend.ensure_authorized()
            if not ok:
                return {"success": False, "authorized": False, "error": auth_msg}
            self._set_icloud_progress(
                {
                    "active": True,
                    "phase": "planning",
                    "percent": 0,
                    "completed": 0,
                    "total": 0,
                    "folder": "",
                    "folder_index": 0,
                    "total_folders": len(roots),
                    "imported": 0,
                    "errors": 0,
                    "message": f"Starting sync ({len(roots)} folder(s))…",
                    "_started_monotonic": time.monotonic(),
                }
            )
            try:
                res = apply_icloud_sync_batch(
                    roots,
                    cfg,
                    backend,
                    reject_fn=lambda root, names: self.move_rejects_to_folder(root, names),
                    update_favorites_fn=self._mark_favorites_in_kestrel,
                    progress_cb=lambda ev: self._set_icloud_progress({"active": True, **ev}),
                )
            finally:
                self._set_icloud_progress({"active": False, "phase": "done", "percent": 100})
            info(
                f"[iCloudSync] batch ({res.get('synced_folders', 0)} folders, "
                f"{len(res.get('skipped_folders', []))} skipped): "
                f"imported={res.get('imported', 0)} "
                f"pruned={res.get('pruned_from_icloud', 0)} "
                f"rejected_local={res.get('rejected_in_kestrel', 0)} "
                f"fav_up={res.get('favorites_to_icloud', 0)} "
                f"fav_down={res.get('favorites_to_kestrel', 0)}"
            )
            return res
        except Exception as exc:
            error(f"[iCloudSync] batch apply error: {exc}")
            return {"success": False, "error": str(exc)}
