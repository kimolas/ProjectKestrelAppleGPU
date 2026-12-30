"""Configurable 2-way sync between a Project Kestrel folder and macOS iCloud Photos.

Uses Apple's native PhotoKit (``Photos.framework``) via PyObjC on macOS so imports,
favorites, album membership, and batched reject pruning go directly through the
system Photos library and automatically sync over iCloud Photos.

Key invariants
--------------
1. **Format filtering (default ``prefer_arw``)**:
   - ``prefer_arw``: For metadata-matched RAW+JPEG pairs (via ``raw_jpeg_pair``),
     sync ONLY the RAW file and skip the paired JPEG. Standalone JPEGs (with no
     RAW partner) ARE still synced so no photo is ever silently dropped.
   - ``raw_only``: Sync only RAW files; skip all JPEGs (even standalone).
   - ``raw_and_jpeg``: Sync both RAW and JPEG files independently.
2. **Paired reject pruning**:
   - When ``prune_rejects`` is enabled, any photo rejected in Kestrel (either in
     ``_KESTREL_Rejects/`` or marked ``culled == 'reject'``) is matched in Photos
     by cached ``localIdentifier`` OR by original filename + capture timestamp
     (±5 s) + dimensions — checking BOTH the rejected primary RAW and any paired
     JPEG partner — and deleted in ONE batched ``PHAssetChangeRequest.deleteAssets_``
     call (one macOS confirmation sheet; assets move safely to Recently Deleted).
3. **Two-way sync (Photos ↔ Kestrel)**:
   - Deletions: ONLY photos previously linked in ``.kestrel/icloud_sync.json`` whose
     ``localIdentifier`` no longer exists in Photos are moved to ``_KESTREL_Rejects/``
     (along with paired JPEGs/XMP sidecars via Kestrel's standard reject mover).
     Un-synced new photos are never auto-rejected.
   - Favorites: Kestrel favorites mark matching Photos assets favorite, and Photos
     favorites sync back to Kestrel's ``kestrel_scenedata.json``.
4. **Dry-run preview first**:
   - ``plan_icloud_sync()`` performs zero mutations and produces a full diff of
     imports, iCloud prunes, Kestrel rejects, and favorite updates for confirmation.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
import bisect
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
import sqlite3
from urllib.parse import quote as _url_quote
from typing import Any, Callable, Dict, Iterable, List, Optional, Protocol, Sequence, Set, Tuple

from .atomic_io import write_json_atomic
from .config import (
    JPEG_EXTENSIONS,
    KESTREL_DIR_NAME,
    RAW_EXTENSIONS,
    SCENEDATA_FILENAME,
)
from .database import load_database, load_scenedata
from .raw_exif import get_capture_time
from .raw_jpeg_pair import resolve_raw_jpeg_pairs

SYNC_STATE_FILENAME = "icloud_sync.json"
REJECTS_DIRNAME = "_KESTREL_Rejects"

ALLOWED_FORMAT_MODES = ("prefer_arw", "raw_only", "raw_and_jpeg")
ALLOWED_EXPORT_SCOPES = ("kept", "accepted", "favorites")
ALLOWED_ALBUM_MODES = ("folder", "none", "custom")

# Maximum capture-time delta (seconds) when matching a local file to an existing
# Photos asset by original filename (prevents matching recycled camera filenames
# from a different shoot/year).
TIMESTAMP_MATCH_TOLERANCE_SEC = 5.0
# Date window padding around folder capture times when scanning Photos library.
DATE_WINDOW_PAD_SEC = 48 * 3600.0


@dataclass(frozen=True)
class SyncConfig:
    format_mode: str = "prefer_arw"
    export_scope: str = "kept"
    prune_rejects: bool = True
    two_way: bool = True
    album_mode: str = "folder"
    custom_album: str = ""

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "SyncConfig":
        d = data if isinstance(data, dict) else {}
        fmt = str(d.get("format_mode") or "prefer_arw").strip().lower()
        if fmt not in ALLOWED_FORMAT_MODES:
            fmt = "prefer_arw"
        scope = str(d.get("export_scope") or "kept").strip().lower()
        if scope not in ALLOWED_EXPORT_SCOPES:
            scope = "kept"
        album_mode = str(d.get("album_mode") or "folder").strip().lower()
        if album_mode not in ALLOWED_ALBUM_MODES:
            album_mode = "folder"
        return cls(
            format_mode=fmt,
            export_scope=scope,
            prune_rejects=bool(d.get("prune_rejects", True)),
            two_way=bool(d.get("two_way", True)),
            album_mode=album_mode,
            custom_album=str(d.get("custom_album") or "").strip()[:120],
        )

    def resolve_album_name(self, folder_path: str) -> Optional[str]:
        if self.album_mode == "none":
            return None
        if self.album_mode == "custom":
            return self.custom_album or None
        name = os.path.basename(os.path.normpath(folder_path))
        return name or None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PhotoAsset:
    """Normalized metadata snapshot of one asset in macOS Photos / iCloud Photos."""

    local_id: str
    original_filenames: Tuple[str, ...]
    creation_timestamp: Optional[float] = None
    pixel_width: int = 0
    pixel_height: int = 0
    is_favorite: bool = False


class PhotosBackend(Protocol):
    """Pluggable Photos library backend (PhotoKit in production, fake in unit tests)."""

    def is_available(self) -> bool: ...

    def auth_status(self) -> str: ...

    def ensure_authorized(self) -> Tuple[bool, str]: ...

    def fetch_assets(
        self, date_range: Optional[Tuple[float, float]] = None
    ) -> List[PhotoAsset]: ...

    def fetch_assets_by_ids(self, local_ids: Sequence[str]) -> Dict[str, PhotoAsset]: ...

    def import_files(
        self,
        file_paths: Sequence[str],
        *,
        favorite_paths: Set[str],
        album_name: Optional[str] = None,
    ) -> Dict[str, str]: ...

    def set_favorites(self, local_ids: Sequence[str], favorite: bool = True) -> int: ...

    def add_to_album(self, local_ids: Sequence[str], album_name: str) -> int: ...

    def delete_assets(self, local_ids: Sequence[str]) -> int: ...


# ---------------------------------------------------------------------------
# macOS PhotoKit (Photos.framework) Backend via PyObjC
# ---------------------------------------------------------------------------

_PHOTOKIT_LOCK = threading.Lock()
_PHOTOKIT_READY: Optional[bool] = None

# PhotoKit enum constants
_PH_ACCESS_LEVEL_READ_WRITE = 2
_PH_AUTH_NOT_DETERMINED = 0
_PH_AUTH_RESTRICTED = 1
_PH_AUTH_DENIED = 2
_PH_AUTH_AUTHORIZED = 3
_PH_AUTH_LIMITED = 4
_PH_MEDIA_TYPE_IMAGE = 1
_PH_ASSET_RESOURCE_TYPE_PHOTO = 1
_PH_COLLECTION_TYPE_ALBUM = 1
_PH_COLLECTION_SUBTYPE_ALBUM_REGULAR = 2

_AUTH_STATUS_NAMES = {
    _PH_AUTH_NOT_DETERMINED: "not_determined",
    _PH_AUTH_RESTRICTED: "restricted",
    _PH_AUTH_DENIED: "denied",
    _PH_AUTH_AUTHORIZED: "authorized",
    _PH_AUTH_LIMITED: "limited",
}


def _load_photokit() -> bool:
    """Dynamically load macOS Photos.framework and register block metadata once."""
    global _PHOTOKIT_READY
    if _PHOTOKIT_READY is not None:
        return _PHOTOKIT_READY
    with _PHOTOKIT_LOCK:
        if _PHOTOKIT_READY is not None:
            return _PHOTOKIT_READY
        if sys.platform != "darwin":
            _PHOTOKIT_READY = False
            return False
        try:
            import objc
            from Foundation import NSBundle

            bundle = NSBundle.bundleWithPath_("/System/Library/Frameworks/Photos.framework")
            if not bundle or not bundle.load():
                _PHOTOKIT_READY = False
                return False

            # Register ObjC block signatures for the two PHPhotoLibrary methods we invoke.
            objc.registerMetaDataForSelector(
                b"PHPhotoLibrary",
                b"performChangesAndWait:error:",
                {
                    "retval": {"type": b"Z"},
                    "arguments": {
                        2: {
                            "callable": {
                                "retval": {"type": b"v"},
                                "arguments": {0: {"type": b"^v"}},
                            }
                        },
                        3: {"type_modifier": b"o"},
                    },
                },
            )
            objc.registerMetaDataForSelector(
                b"PHPhotoLibrary",
                b"requestAuthorizationForAccessLevel:handler:",
                {
                    "arguments": {
                        3: {
                            "callable": {
                                "retval": {"type": b"v"},
                                "arguments": {
                                    0: {"type": b"^v"},
                                    1: {"type": b"q"},
                                },
                            }
                        },
                    },
                },
            )
            # Sanity-check core classes exist.
            for cls_name in (
                "PHPhotoLibrary",
                "PHAsset",
                "PHAssetResource",
                "PHAssetChangeRequest",
                "PHAssetCreationRequest",
                "PHAssetCollection",
                "PHAssetCollectionChangeRequest",
                "PHFetchOptions",
            ):
                objc.lookUpClass(cls_name)
            _PHOTOKIT_READY = True
        except Exception:
            _PHOTOKIT_READY = False
        return _PHOTOKIT_READY


# Apple Core Data / Photos.sqlite epoch offset relative to Unix epoch (2001-01-01 UTC).
_APPLE_CORE_DATA_EPOCH = 978307200.0
_DEFAULT_PHOTOS_SQLITE = os.path.expanduser(
    "~/Pictures/Photos Library.photoslibrary/database/Photos.sqlite"
)
# macOS APFS BSD flag indicating an iCloud Drive / FileProvider evicted stub file.
# photolibraryd's libcopyfile fails with PHPhotosErrorInvalidResource (3302) / EDEADLK
# when given an unmaterialized SF_DATALESS file URL unless the file is hydrated first.
_SF_DATALESS = 0x40000000


def _is_dataless_file(path: str) -> bool:
    try:
        st = os.lstat(path)
        return bool(getattr(st, "st_flags", 0) & _SF_DATALESS)
    except OSError:
        return False


def _materialize_if_dataless(path: str, *, force_read: bool = False) -> bool:
    """Hydrate a macOS iCloud Drive ``SF_DATALESS`` stub before PhotoKit imports it.

    Returns ``True`` if the file was dataless (or ``force_read`` was set) and read.
    """
    if not force_read and not _is_dataless_file(path):
        return False
    try:
        with open(path, "rb") as f:
            f.read(4096)
        return True
    except OSError:
        return False


class PhotoKitBackend:
    """Native macOS Photos.framework backend (iCloud Photos synced automatically by macOS)."""

    def __init__(self, photos_sqlite_path: Optional[str] = None) -> None:
        self._sqlite_path = photos_sqlite_path or _DEFAULT_PHOTOS_SQLITE
        self._sqlite_verified: Optional[bool] = None
        self._resource_name_cache: Dict[str, Tuple[str, ...]] = {}
        self._cache_lock = threading.Lock()
        self.last_import_errors: List[str] = []

    def _sqlite_ro_uri(self) -> str:
        return f"file:{_url_quote(self._sqlite_path, safe='/')}?mode=ro"

    def _can_use_sqlite_fast_path(self) -> bool:
        """Verify ``Photos.sqlite`` is readable AND matches the active PhotoKit library."""
        if self._sqlite_verified is not None:
            return self._sqlite_verified
        if sys.platform != "darwin" or not self._sqlite_path or not os.path.isfile(self._sqlite_path):
            self._sqlite_verified = False
            return False
        if self.auth_status() not in ("authorized", "limited"):
            # Don't cache False before authorization is granted; re-check after user grants access.
            return False
        try:
            import objc

            PHAsset = objc.lookUpClass("PHAsset")
            PHFetchOptions = objc.lookUpClass("PHFetchOptions")
            opts = PHFetchOptions.alloc().init()
            opts.setFetchLimit_(1)
            probe = PHAsset.fetchAssetsWithOptions_(opts)
            probe_uuid = None
            if probe is not None and int(probe.count()) > 0:
                lid = str(probe.objectAtIndex_(0).localIdentifier())
                probe_uuid = lid.split("/", 1)[0]

            con = sqlite3.connect(self._sqlite_ro_uri(), uri=True, timeout=2.0)
            try:
                if probe_uuid:
                    hit = con.execute(
                        "SELECT 1 FROM ZASSET WHERE ZUUID = ? LIMIT 1", (probe_uuid,)
                    ).fetchone()
                    self._sqlite_verified = hit is not None
                else:
                    # Only treat as matching an empty library if Photos.sqlite is also empty.
                    cnt_row = con.execute(
                        "SELECT COUNT(*) FROM ZASSET WHERE ZTRASHEDSTATE = 0 AND ZKIND = 0"
                    ).fetchone()
                    self._sqlite_verified = bool(cnt_row is not None and int(cnt_row[0]) == 0)
            finally:
                con.close()
        except Exception:
            self._sqlite_verified = False
        return bool(self._sqlite_verified)

    def _fetch_assets_sqlite(
        self,
        date_ranges: Optional[Sequence[Tuple[float, float]]] = None,
        local_ids: Optional[Sequence[str]] = None,
    ) -> List[PhotoAsset]:
        """Fast read-only query against macOS ``Photos.sqlite`` (avoids 30k+ XPC calls)."""
        con = sqlite3.connect(self._sqlite_ro_uri(), uri=True, timeout=3.0)
        try:
            base_sql = (
                "SELECT a.ZUUID, attr.ZORIGINALFILENAME, a.ZFILENAME, "
                "a.ZDATECREATED, a.ZFAVORITE, a.ZWIDTH, a.ZHEIGHT "
                "FROM ZASSET a "
                "LEFT JOIN ZADDITIONALASSETATTRIBUTES attr ON a.ZADDITIONALATTRIBUTES = attr.Z_PK "
                "WHERE a.ZTRASHEDSTATE = 0 AND a.ZKIND = 0"
            )
            rows: List[tuple] = []
            if local_ids is not None:
                uuids = list(dict.fromkeys(str(x).split("/", 1)[0] for x in local_ids if x))
                for i in range(0, len(uuids), 500):
                    chunk = uuids[i : i + 500]
                    ph = ",".join("?" for _ in chunk)
                    rows.extend(con.execute(f"{base_sql} AND a.ZUUID IN ({ph})", chunk).fetchall())
            elif date_ranges is not None:
                seen_uuids: Set[str] = set()
                for start_ts, end_ts in date_ranges:
                    lo = float(start_ts) - _APPLE_CORE_DATA_EPOCH
                    hi = float(end_ts) - _APPLE_CORE_DATA_EPOCH
                    for r in con.execute(
                        f"{base_sql} AND a.ZDATECREATED >= ? AND a.ZDATECREATED <= ?",
                        (lo, hi),
                    ).fetchall():
                        if r[0] and r[0] not in seen_uuids:
                            seen_uuids.add(r[0])
                            rows.append(r)
            else:
                rows = con.execute(base_sql).fetchall()
        finally:
            con.close()

        out: List[PhotoAsset] = []
        for uuid_str, orig_fn, zfn, zdate, zfav, zw, zh in rows:
            if not uuid_str:
                continue
            names: List[str] = []
            if orig_fn:
                names.append(str(orig_fn))
            if zfn:
                s_zfn = str(zfn)
                if s_zfn not in names:
                    names.append(s_zfn)
            ts = (float(zdate) + _APPLE_CORE_DATA_EPOCH) if zdate is not None else None
            out.append(
                PhotoAsset(
                    local_id=f"{uuid_str}/L0/001",
                    original_filenames=tuple(names),
                    creation_timestamp=ts,
                    pixel_width=int(zw or 0),
                    pixel_height=int(zh or 0),
                    is_favorite=bool(zfav),
                )
            )
        return out

    def is_available(self) -> bool:
        return _load_photokit()

    def auth_status(self) -> str:
        if not self.is_available():
            return "unavailable"
        import objc

        PHPhotoLibrary = objc.lookUpClass("PHPhotoLibrary")
        code = int(PHPhotoLibrary.authorizationStatusForAccessLevel_(_PH_ACCESS_LEVEL_READ_WRITE))
        return _AUTH_STATUS_NAMES.get(code, f"unknown_{code}")

    def ensure_authorized(self) -> Tuple[bool, str]:
        if not self.is_available():
            return False, "macOS Photos.framework is not available on this platform."
        import objc

        PHPhotoLibrary = objc.lookUpClass("PHPhotoLibrary")
        status = int(PHPhotoLibrary.authorizationStatusForAccessLevel_(_PH_ACCESS_LEVEL_READ_WRITE))
        if status in (_PH_AUTH_AUTHORIZED, _PH_AUTH_LIMITED):
            return True, _AUTH_STATUS_NAMES[status]
        if status == _PH_AUTH_NOT_DETERMINED:
            done = threading.Event()
            holder: List[int] = [status]

            def _cb(new_status: int) -> None:
                holder[0] = int(new_status)
                done.set()

            PHPhotoLibrary.requestAuthorizationForAccessLevel_handler_(
                _PH_ACCESS_LEVEL_READ_WRITE, _cb
            )
            done.wait(timeout=60.0)
            status = holder[0]
            if status in (_PH_AUTH_AUTHORIZED, _PH_AUTH_LIMITED):
                return True, _AUTH_STATUS_NAMES[status]
        name = _AUTH_STATUS_NAMES.get(status, str(status))
        return (
            False,
            f"Photos library permission is '{name}'. Enable access for Project Kestrel in "
            "System Settings → Privacy & Security → Photos.",
        )

    def _asset_to_dataclass(self, asset: Any) -> PhotoAsset:
        import objc

        PHAssetResource = objc.lookUpClass("PHAssetResource")
        local_id = str(asset.localIdentifier())
        cdate = asset.creationDate()
        ts = float(cdate.timeIntervalSince1970()) if cdate is not None else None
        pw = int(asset.pixelWidth() or 0)
        ph = int(asset.pixelHeight() or 0)
        fav = bool(asset.isFavorite())
        with self._cache_lock:
            cached = self._resource_name_cache.get(local_id)
        if cached is not None:
            names_tuple = cached
        else:
            names: List[str] = []
            try:
                resources = PHAssetResource.assetResourcesForAsset_(asset)
                for res in resources or []:
                    fn = res.originalFilename()
                    if fn:
                        s = str(fn)
                        if s not in names:
                            names.append(s)
            except Exception:
                pass
            names_tuple = tuple(names)
            with self._cache_lock:
                self._resource_name_cache[local_id] = names_tuple
        return PhotoAsset(
            local_id=local_id,
            original_filenames=names_tuple,
            creation_timestamp=ts,
            pixel_width=pw,
            pixel_height=ph,
            is_favorite=fav,
        )

    @staticmethod
    def _ts_near_any(ts: Optional[float], sorted_targets: Sequence[float], tol: float = 6.0) -> bool:
        if ts is None or not sorted_targets:
            return True
        idx = bisect.bisect_left(sorted_targets, ts)
        if idx < len(sorted_targets) and abs(sorted_targets[idx] - ts) <= tol:
            return True
        if idx > 0 and abs(sorted_targets[idx - 1] - ts) <= tol:
            return True
        return False

    def fetch_assets(
        self,
        date_range: Optional[Tuple[float, float]] = None,
        *,
        target_timestamps: Optional[Sequence[float]] = None,
    ) -> List[PhotoAsset]:
        if self._can_use_sqlite_fast_path():
            try:
                return self._fetch_assets_sqlite(
                    date_ranges=[date_range] if date_range is not None else None
                )
            except Exception:
                self._sqlite_verified = False

        import objc
        from Foundation import NSDate, NSPredicate

        PHAsset = objc.lookUpClass("PHAsset")
        PHFetchOptions = objc.lookUpClass("PHFetchOptions")

        opts = PHFetchOptions.alloc().init()
        if date_range is not None:
            start_ts, end_ts = date_range
            start_dt = NSDate.dateWithTimeIntervalSince1970_(float(start_ts))
            end_dt = NSDate.dateWithTimeIntervalSince1970_(float(end_ts))
            opts.setPredicate_(
                NSPredicate.predicateWithFormat_(
                    "mediaType == %d AND creationDate >= %@ AND creationDate <= %@",
                    _PH_MEDIA_TYPE_IMAGE,
                    start_dt,
                    end_dt,
                )
            )
        else:
            opts.setPredicate_(
                NSPredicate.predicateWithFormat_("mediaType == %d", _PH_MEDIA_TYPE_IMAGE)
            )
        fetch_res = PHAsset.fetchAssetsWithOptions_(opts)
        out: List[PhotoAsset] = []
        count = int(fetch_res.count()) if fetch_res is not None else 0
        sorted_targets = sorted(target_timestamps) if target_timestamps else None
        for i in range(count):
            asset = fetch_res.objectAtIndex_(i)
            if sorted_targets is not None:
                cdate = asset.creationDate()
                ts = float(cdate.timeIntervalSince1970()) if cdate is not None else None
                if not self._ts_near_any(ts, sorted_targets):
                    continue
            out.append(self._asset_to_dataclass(asset))
        return out

    def fetch_assets_by_ids(self, local_ids: Sequence[str]) -> Dict[str, PhotoAsset]:
        ids = [str(x) for x in local_ids if x]
        if not ids:
            return {}
        if self._can_use_sqlite_fast_path():
            try:
                return {pa.local_id: pa for pa in self._fetch_assets_sqlite(local_ids=ids)}
            except Exception:
                self._sqlite_verified = False

        import objc

        PHAsset = objc.lookUpClass("PHAsset")
        fetch_res = PHAsset.fetchAssetsWithLocalIdentifiers_options_(ids, None)
        out: Dict[str, PhotoAsset] = {}
        count = int(fetch_res.count()) if fetch_res is not None else 0
        for i in range(count):
            pa = self._asset_to_dataclass(fetch_res.objectAtIndex_(i))
            out[pa.local_id] = pa
        return out

    def _find_album_obj(self, album_name: str) -> Any:
        import objc
        from Foundation import NSPredicate

        PHAssetCollection = objc.lookUpClass("PHAssetCollection")
        PHFetchOptions = objc.lookUpClass("PHFetchOptions")
        opts = PHFetchOptions.alloc().init()
        opts.setPredicate_(NSPredicate.predicateWithFormat_("title == %@", str(album_name)))
        res = PHAssetCollection.fetchAssetCollectionsWithType_subtype_options_(
            _PH_COLLECTION_TYPE_ALBUM,
            _PH_COLLECTION_SUBTYPE_ALBUM_REGULAR,
            opts,
        )
        if res is not None and int(res.count()) > 0:
            return res.objectAtIndex_(0)
        return None

    def _ensure_album_obj(self, album_name: str) -> Any:
        existing = self._find_album_obj(album_name)
        if existing is not None:
            return existing
        import objc

        PHPhotoLibrary = objc.lookUpClass("PHPhotoLibrary")
        PHAssetCollectionChangeRequest = objc.lookUpClass("PHAssetCollectionChangeRequest")
        lib = PHPhotoLibrary.sharedPhotoLibrary()
        created_id: List[str] = []

        def _create_block() -> None:
            req = PHAssetCollectionChangeRequest.creationRequestForAssetCollectionWithTitle_(
                str(album_name)
            )
            ph = req.placeholderForCreatedAssetCollection()
            if ph is not None:
                created_id.append(str(ph.localIdentifier()))

        ok, err = lib.performChangesAndWait_error_(_create_block, None)
        if not ok:
            raise RuntimeError(f"Failed to create Photos album '{album_name}': {err}")
        return self._find_album_obj(album_name)

    def import_files(
        self,
        file_paths: Sequence[str],
        *,
        favorite_paths: Set[str],
        album_name: Optional[str] = None,
        progress_cb: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> Dict[str, str]:
        self.last_import_errors = []
        paths = [str(p) for p in file_paths if p and os.path.isfile(p)]
        if not paths:
            return {}
        import objc
        from Foundation import NSURL

        PHPhotoLibrary = objc.lookUpClass("PHPhotoLibrary")
        PHAssetCreationRequest = objc.lookUpClass("PHAssetCreationRequest")
        PHAssetResourceCreationOptions = objc.lookUpClass("PHAssetResourceCreationOptions")
        PHAssetCollectionChangeRequest = objc.lookUpClass("PHAssetCollectionChangeRequest")

        lib = PHPhotoLibrary.sharedPhotoLibrary()
        album_obj = self._ensure_album_obj(album_name) if album_name else None
        imported: Dict[str, str] = {}
        processed = 0
        total_paths = len(paths)

        def _emit(phase: str, hydrating: int = 0) -> None:
            if progress_cb is not None:
                try:
                    progress_cb(
                        {
                            "phase": phase,
                            "chunk_done": processed,
                            "chunk_total": total_paths,
                            "chunk_imported": len(imported),
                            "chunk_errors": len(self.last_import_errors),
                            "hydrating_count": hydrating,
                        }
                    )
                except Exception:
                    pass

        def _run_batch(batch_paths: Sequence[str]) -> Tuple[bool, Any, Dict[str, str]]:
            batch_ids: Dict[str, str] = {}

            def _import_block() -> None:
                placeholders = []
                for fp in batch_paths:
                    req = PHAssetCreationRequest.creationRequestForAsset()
                    opts = PHAssetResourceCreationOptions.alloc().init()
                    opts.setShouldMoveFile_(False)
                    opts.setOriginalFilename_(os.path.basename(fp))
                    url = NSURL.fileURLWithPath_(fp)
                    req.addResourceWithType_fileURL_options_(
                        _PH_ASSET_RESOURCE_TYPE_PHOTO, url, opts
                    )
                    if fp in favorite_paths:
                        req.setFavorite_(True)
                    ph = req.placeholderForCreatedAsset()
                    if ph is not None:
                        batch_ids[fp] = str(ph.localIdentifier())
                        placeholders.append(ph)
                if album_obj is not None and placeholders:
                    alb_req = PHAssetCollectionChangeRequest.changeRequestForAssetCollection_(
                        album_obj
                    )
                    if alb_req is not None:
                        alb_req.addAssets_(placeholders)

            ok, err = lib.performChangesAndWait_error_(_import_block, None)
            return bool(ok), err, batch_ids

        # Import in moderate batches (25 files) so progress is resilient and memory stays bounded.
        batch_size = 25
        for start in range(0, total_paths, batch_size):
            chunk = paths[start : start + batch_size]

            # Hydrate any iCloud Drive evicted (SF_DATALESS) files in this chunk BEFORE
            # handing URLs to photolibraryd (otherwise libcopyfile fails with error 3302).
            dataless = [fp for fp in chunk if _is_dataless_file(fp)]
            if dataless:
                _emit("hydrating", hydrating=len(dataless))
                if len(dataless) == 1:
                    _materialize_if_dataless(dataless[0], force_read=True)
                else:
                    with ThreadPoolExecutor(max_workers=min(6, len(dataless))) as pool:
                        list(pool.map(lambda p: _materialize_if_dataless(p, force_read=True), dataless))

            _emit("importing")
            ok, err, chunk_ids = _run_batch(chunk)
            if ok:
                imported.update(chunk_ids)
                processed += len(chunk)
                _emit("importing")
                continue

            # Batch failed: fall back to single-file import so one bad/evicted file never
            # blocks the rest of the chunk or loses earlier chunks' localIdentifiers!
            for fp in chunk:
                _materialize_if_dataless(fp, force_read=True)
                ok1, err1, one_ids = _run_batch([fp])
                if ok1:
                    imported.update(one_ids)
                else:
                    self.last_import_errors.append(f"{os.path.basename(fp)}: {err1}")
                processed += 1
                _emit("importing")

        return imported

    def set_favorites(self, local_ids: Sequence[str], favorite: bool = True) -> int:
        ids = [str(x) for x in local_ids if x]
        if not ids:
            return 0
        import objc

        PHPhotoLibrary = objc.lookUpClass("PHPhotoLibrary")
        PHAsset = objc.lookUpClass("PHAsset")
        PHAssetChangeRequest = objc.lookUpClass("PHAssetChangeRequest")

        fetch_res = PHAsset.fetchAssetsWithLocalIdentifiers_options_(ids, None)
        count = int(fetch_res.count()) if fetch_res is not None else 0
        if count == 0:
            return 0
        lib = PHPhotoLibrary.sharedPhotoLibrary()

        def _fav_block() -> None:
            for i in range(count):
                req = PHAssetChangeRequest.changeRequestForAsset_(fetch_res.objectAtIndex_(i))
                req.setFavorite_(bool(favorite))

        ok, err = lib.performChangesAndWait_error_(_fav_block, None)
        if not ok:
            raise RuntimeError(f"Failed to update favorites in Photos: {err}")
        return count

    def add_to_album(self, local_ids: Sequence[str], album_name: str) -> int:
        ids = [str(x) for x in local_ids if x]
        if not ids or not album_name:
            return 0
        import objc

        PHPhotoLibrary = objc.lookUpClass("PHPhotoLibrary")
        PHAsset = objc.lookUpClass("PHAsset")
        PHAssetCollectionChangeRequest = objc.lookUpClass("PHAssetCollectionChangeRequest")

        album_obj = self._ensure_album_obj(album_name)
        if album_obj is None:
            return 0
        fetch_res = PHAsset.fetchAssetsWithLocalIdentifiers_options_(ids, None)
        count = int(fetch_res.count()) if fetch_res is not None else 0
        if count == 0:
            return 0
        lib = PHPhotoLibrary.sharedPhotoLibrary()

        def _alb_block() -> None:
            alb_req = PHAssetCollectionChangeRequest.changeRequestForAssetCollection_(album_obj)
            if alb_req is not None:
                alb_req.addAssets_(fetch_res)

        ok, err = lib.performChangesAndWait_error_(_alb_block, None)
        if not ok:
            raise RuntimeError(f"Failed to add assets to album '{album_name}': {err}")
        return count

    def delete_assets(self, local_ids: Sequence[str]) -> int:
        ids = [str(x) for x in local_ids if x]
        if not ids:
            return 0
        import objc

        PHPhotoLibrary = objc.lookUpClass("PHPhotoLibrary")
        PHAsset = objc.lookUpClass("PHAsset")
        PHAssetChangeRequest = objc.lookUpClass("PHAssetChangeRequest")

        fetch_res = PHAsset.fetchAssetsWithLocalIdentifiers_options_(ids, None)
        count = int(fetch_res.count()) if fetch_res is not None else 0
        if count == 0:
            return 0
        lib = PHPhotoLibrary.sharedPhotoLibrary()

        # Single batched deleteAssets_ call -> macOS displays ONE confirmation prompt
        # and moves the deleted assets safely into Recently Deleted.
        def _del_block() -> None:
            PHAssetChangeRequest.deleteAssets_(fetch_res)

        ok, err = lib.performChangesAndWait_error_(_del_block, None)
        if not ok:
            raise RuntimeError(f"Failed to delete rejected assets from Photos: {err}")
        return count


# ---------------------------------------------------------------------------
# Sync State Persistence (.kestrel/icloud_sync.json)
# ---------------------------------------------------------------------------


def sync_state_path(folder_path: str) -> str:
    return os.path.join(folder_path, KESTREL_DIR_NAME, SYNC_STATE_FILENAME)


def load_sync_state(folder_path: str) -> Dict[str, Any]:
    path = sync_state_path(folder_path)
    default: Dict[str, Any] = {
        "version": 1,
        "synced": {},  # filename -> {"local_id": str, "synced_utc": str, "paired_jpeg": str | None}
        "pruned": {},  # filename -> {"local_id": str, "pruned_utc": str}
        "rejected_from_photos": {},  # filename -> {"local_id": str, "rejected_utc": str}
        "last_sync_utc": None,
    }
    if not os.path.isfile(path):
        return default
    try:
        with open(path, "r", encoding="utf-8") as fh:
            raw = json.load(fh)
        if not isinstance(raw, dict):
            return default
        for k in ("synced", "pruned", "rejected_from_photos"):
            if not isinstance(raw.get(k), dict):
                raw[k] = {}
        raw.setdefault("version", 1)
        raw.setdefault("last_sync_utc", None)
        return raw
    except Exception:
        return default


def save_sync_state(folder_path: str, state: Dict[str, Any]) -> None:
    kestrel_dir = os.path.join(folder_path, KESTREL_DIR_NAME)
    os.makedirs(kestrel_dir, exist_ok=True)
    write_json_atomic(sync_state_path(folder_path), state, indent=2)


# ---------------------------------------------------------------------------
# Local Folder Inspection + Metadata-Safe Matching
# ---------------------------------------------------------------------------

_RAW_EXT_SET = {ext.lower() for ext in RAW_EXTENSIONS}
_JPEG_EXT_SET = {ext.lower() for ext in JPEG_EXTENSIONS}
_IMAGE_EXT_SET = _RAW_EXT_SET | _JPEG_EXT_SET


def is_raw_filename(name: str) -> bool:
    return os.path.splitext(str(name))[1].lower() in _RAW_EXT_SET


def is_jpeg_filename(name: str) -> bool:
    return os.path.splitext(str(name))[1].lower() in _JPEG_EXT_SET


def _list_image_files(directory: str) -> List[str]:
    if not os.path.isdir(directory):
        return []
    out: List[str] = []
    try:
        for entry in os.scandir(directory):
            if not entry.is_file():
                continue
            if entry.name.startswith("."):
                continue
            ext = os.path.splitext(entry.name)[1].lower()
            if ext in _IMAGE_EXT_SET:
                out.append(entry.name)
    except OSError:
        return []
    out.sort()
    return out


def _parse_iso_timestamp(value: Any) -> Optional[float]:
    if not value:
        return None
    txt = str(value).strip()
    if not txt:
        return None
    try:
        dt = datetime.fromisoformat(txt.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            # Capture times in Kestrel CSV are naive local camera clock; compare in local epoch.
            return dt.timestamp()
        return dt.timestamp()
    except Exception:
        return None


# Thread-safe process-wide cache for file capture timestamps keyed by
# (real_path, size, mtime_ns) so re-previewing or applying after preview
# never re-parses EXIF headers across thousands of files.
_EXIF_TS_CACHE_LOCK = threading.Lock()
_EXIF_TS_CACHE: Dict[Tuple[str, int, int], Optional[float]] = {}
_EXIF_TS_CACHE_MAX = 100_000


def _file_capture_timestamp(file_path: str, db_ts: Optional[float] = None) -> Optional[float]:
    if db_ts is not None:
        return db_ts
    cache_key: Optional[Tuple[str, int, int]] = None
    try:
        st = os.stat(file_path)
        cache_key = (file_path, int(st.st_size), int(st.st_mtime_ns))
        with _EXIF_TS_CACHE_LOCK:
            if cache_key in _EXIF_TS_CACHE:
                return _EXIF_TS_CACHE[cache_key]
    except OSError:
        return None
    ts: Optional[float] = None
    try:
        dt = get_capture_time(file_path)
        if dt is not None:
            ts = dt.timestamp()
    except Exception:
        ts = None
    if cache_key is not None:
        with _EXIF_TS_CACHE_LOCK:
            if len(_EXIF_TS_CACHE) >= _EXIF_TS_CACHE_MAX:
                _EXIF_TS_CACHE.clear()
            _EXIF_TS_CACHE[cache_key] = ts
    return ts


def _resolve_timestamps_parallel(
    file_paths: Sequence[Tuple[str, Optional[float]]],
    max_workers: Optional[int] = None,
    executor: Optional[ThreadPoolExecutor] = None,
) -> List[Optional[float]]:
    """Resolve capture timestamps for many files, using a thread pool when uncached."""
    n = len(file_paths)
    if n == 0:
        return []
    out: List[Optional[float]] = [None] * n
    pending: List[Tuple[int, str]] = []
    for i, (fp, db_ts) in enumerate(file_paths):
        if db_ts is not None:
            out[i] = db_ts
        else:
            pending.append((i, fp))
    if not pending:
        return out
    if executor is not None:
        futs = [executor.submit(_file_capture_timestamp, fp, None) for _, fp in pending]
        for (i, _), fut in zip(pending, futs):
            out[i] = fut.result()
        return out
    workers = max_workers or min(12, max(4, (os.cpu_count() or 4)))
    if len(pending) < 16 or workers <= 1:
        for i, fp in pending:
            out[i] = _file_capture_timestamp(fp, None)
        return out
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for i, ts in zip(
            (idx for idx, _ in pending),
            ex.map(lambda item: _file_capture_timestamp(item[1], None), pending),
        ):
            out[i] = ts
    return out


@dataclass
class LocalPhotoInfo:
    filename: str
    file_path: str
    in_rejects: bool
    is_raw: bool
    is_jpeg: bool
    culled: str  # 'accept' | 'reject' | ''
    favorite: bool
    capture_ts: Optional[float]
    paired_jpeg: Optional[str] = None
    paired_raw: Optional[str] = None


def _collect_folder_state(
    folder_path: str,
    *,
    parallel_files: bool = True,
    ts_executor: Optional[ThreadPoolExecutor] = None,
) -> Tuple[
    List[LocalPhotoInfo],  # kept dir files
    List[LocalPhotoInfo],  # reject dir files
    Dict[str, str],        # kept paired jpeg -> raw
    Dict[str, str],        # reject paired jpeg -> raw
]:
    """Inspect a Kestrel folder (kept files, _KESTREL_Rejects, DB, scenedata, pairs)."""
    import csv as _csv

    kestrel_dir = os.path.join(folder_path, KESTREL_DIR_NAME)
    rejects_dir = os.path.join(folder_path, REJECTS_DIRNAME)

    # Load DB + cull_session + scenedata for culled / favorite / capture_time metadata.
    culled_map: Dict[str, str] = {}
    db_ts_map: Dict[str, float] = {}
    fav_set: Set[str] = set()

    if os.path.isdir(kestrel_dir):
        # Fast direct CSV read (avoids pandas load + iterrows overhead across 100+ folders).
        db_csv_path = os.path.join(kestrel_dir, "kestrel_database.csv")
        if os.path.isfile(db_csv_path):
            try:
                with open(db_csv_path, "r", encoding="utf-8-sig", newline="") as f:
                    reader = _csv.DictReader(f)
                    for row in reader:
                        fn = str(row.get("filename") or "").strip()
                        if not fn:
                            continue
                        c = str(row.get("culled") or "").strip().lower()
                        if c in ("accept", "reject"):
                            culled_map[fn] = c
                        ct_raw = row.get("capture_time")
                        if ct_raw:
                            ts = _parse_iso_timestamp(ct_raw)
                            if ts is not None:
                                db_ts_map[fn] = ts
                        fav_v = str(row.get("favorite") or "").strip().lower()
                        best_v = str(row.get("best") or "").strip().lower()
                        if fav_v in ("1", "true", "yes") or best_v in ("1", "true", "yes"):
                            fav_set.add(fn)
            except Exception:
                # Fallback to pandas loader if CSV is unusual
                try:
                    db, _ = load_database(kestrel_dir, "pipeline")
                    if db is not None and not db.empty and "filename" in db.columns:
                        has_culled = "culled" in db.columns
                        has_ct = "capture_time" in db.columns
                        for _, row in db.iterrows():
                            fn = str(row["filename"] or "").strip()
                            if not fn:
                                continue
                            if has_culled:
                                c = str(row["culled"] or "").strip().lower()
                                if c in ("accept", "reject"):
                                    culled_map[fn] = c
                            if has_ct:
                                ts = _parse_iso_timestamp(row["capture_time"])
                                if ts is not None:
                                    db_ts_map[fn] = ts
                except Exception:
                    pass

        # Reuse capture_time recorded in cull_session.json moved_rows so files
        # moved to _KESTREL_Rejects/ don't need slow disk EXIF parses.
        cs_path = os.path.join(kestrel_dir, "cull_session.json")
        if os.path.isfile(cs_path):
            try:
                with open(cs_path, "r", encoding="utf-8") as f:
                    cs = json.load(f)
                for p in (cs.get("passes") or []):
                    if not isinstance(p, dict):
                        continue
                    for mr in (p.get("moved_rows") or []):
                        if not isinstance(mr, dict):
                            continue
                        mfn = str(mr.get("filename") or "").strip()
                        mct = mr.get("capture_time")
                        if mfn and mct and mfn not in db_ts_map:
                            ts = _parse_iso_timestamp(mct)
                            if ts is not None:
                                db_ts_map[mfn] = ts
            except Exception:
                pass

        try:
            sd = load_scenedata(kestrel_dir)
            if isinstance(sd, dict):
                imgs_sd = sd.get("images")
                if isinstance(imgs_sd, dict):
                    for fn, rec in imgs_sd.items():
                        if not isinstance(rec, dict):
                            continue
                        if rec.get("favorite") or rec.get("best"):
                            fav_set.add(str(fn))
                        c = str(rec.get("culled") or "").strip().lower()
                        if c in ("accept", "reject") and str(fn) not in culled_map:
                            culled_map[str(fn)] = c
                # Top-level favorites dict/list (used by KestrelFavorites)
                top_favs = sd.get("favorites")
                if isinstance(top_favs, dict):
                    for fn, val in top_favs.items():
                        if val:
                            fav_set.add(str(fn))
                elif isinstance(top_favs, list):
                    for fn in top_favs:
                        if fn:
                            fav_set.add(str(fn))
        except Exception:
            pass

    kept_names = _list_image_files(folder_path)
    reject_names = _list_image_files(rejects_dir)

    _, kept_jpeg_to_raw = resolve_raw_jpeg_pairs(kept_names, folder=folder_path)
    kept_raw_to_jpeg = {raw: jpg for jpg, raw in kept_jpeg_to_raw.items()}

    # Every image inside _KESTREL_Rejects/ is already rejected and checked
    # individually for iCloud pruning, so we don't need full EXIF pair-matching
    # across thousands of rejected files (which was the dominant preview bottleneck).
    # Fast stem-only lookup is only used as a timestamp hint when cull_session.json
    # recorded the RAW's capture_time but not its companion JPEG's.
    rej_jpeg_to_raw: Dict[str, str] = {}
    rej_raw_to_jpeg: Dict[str, str] = {}
    if reject_names:
        rej_raw_by_stem: Dict[str, str] = {}
        for fn in reject_names:
            if is_raw_filename(fn):
                rej_raw_by_stem.setdefault(os.path.splitext(fn)[0].lower(), fn)
        for fn in reject_names:
            if is_jpeg_filename(fn):
                owner = rej_raw_by_stem.get(os.path.splitext(fn)[0].lower())
                if owner:
                    rej_jpeg_to_raw[fn] = owner
                    rej_raw_to_jpeg.setdefault(owner, fn)

    def _build_list(
        names: List[str],
        base_dir: str,
        in_rejects: bool,
        jpeg_to_raw: Dict[str, str],
        raw_to_jpeg: Dict[str, str],
    ) -> List[LocalPhotoInfo]:
        ts_inputs: List[Tuple[str, Optional[float]]] = []
        for fn in names:
            fp = os.path.join(base_dir, fn)
            partner_raw = jpeg_to_raw.get(fn)
            partner_jpg = raw_to_jpeg.get(fn)
            hint_ts = db_ts_map.get(fn)
            if hint_ts is None and partner_raw:
                hint_ts = db_ts_map.get(partner_raw)
            if hint_ts is None and partner_jpg:
                hint_ts = db_ts_map.get(partner_jpg)
            ts_inputs.append((fp, hint_ts))

        resolved_ts = (
            _resolve_timestamps_parallel(ts_inputs, executor=ts_executor)
            if (parallel_files or ts_executor is not None)
            else [_file_capture_timestamp(fp, hint) for fp, hint in ts_inputs]
        )

        items: List[LocalPhotoInfo] = []
        for fn, (fp, _), ts in zip(names, ts_inputs, resolved_ts):
            partner_raw = jpeg_to_raw.get(fn)
            partner_jpg = raw_to_jpeg.get(fn)
            # Inherit culled / favorite from partner so RAW+JPEG pairs stay consistent.
            c = culled_map.get(fn) or (culled_map.get(partner_raw, "") if partner_raw else "")
            if not c and partner_jpg:
                c = culled_map.get(partner_jpg, "")
            if in_rejects:
                c = "reject"
            fav = (
                fn in fav_set
                or (partner_raw is not None and partner_raw in fav_set)
                or (partner_jpg is not None and partner_jpg in fav_set)
            )
            items.append(
                LocalPhotoInfo(
                    filename=fn,
                    file_path=fp,
                    in_rejects=in_rejects,
                    is_raw=is_raw_filename(fn),
                    is_jpeg=is_jpeg_filename(fn),
                    culled=c,
                    favorite=fav,
                    capture_ts=ts,
                    paired_jpeg=partner_jpg,
                    paired_raw=partner_raw,
                )
            )
        return items

    kept_items = _build_list(kept_names, folder_path, False, kept_jpeg_to_raw, kept_raw_to_jpeg)
    reject_items = _build_list(reject_names, rejects_dir, True, rej_jpeg_to_raw, rej_raw_to_jpeg)
    return kept_items, reject_items, kept_jpeg_to_raw, rej_jpeg_to_raw


def _index_assets_by_filename(assets: Iterable[PhotoAsset]) -> Dict[str, List[PhotoAsset]]:
    idx: Dict[str, List[PhotoAsset]] = {}
    for asset in assets:
        for fn in asset.original_filenames:
            key = fn.strip().lower()
            if key:
                idx.setdefault(key, []).append(asset)
    return idx


def _match_filename_in_photos(
    filename: str,
    capture_ts: Optional[float],
    assets_by_name: Dict[str, List[PhotoAsset]],
) -> Optional[PhotoAsset]:
    """Find a Photos asset matching ``filename`` (case-insensitive) and capture time (±5s)."""
    candidates = assets_by_name.get(filename.strip().lower())
    if not candidates:
        return None
    if capture_ts is None:
        # Without local capture time, only match if unambiguous (single candidate).
        return candidates[0] if len(candidates) == 1 else None
    best: Optional[PhotoAsset] = None
    best_delta = TIMESTAMP_MATCH_TOLERANCE_SEC + 1.0
    for cand in candidates:
        if cand.creation_timestamp is None:
            continue
        delta = abs(cand.creation_timestamp - capture_ts)
        if delta <= TIMESTAMP_MATCH_TOLERANCE_SEC and delta < best_delta:
            best = cand
            best_delta = delta
    return best


def _passes_format_filter(item: LocalPhotoInfo, config: SyncConfig) -> Tuple[bool, str]:
    """Return (should_sync, skip_reason)."""
    if config.format_mode == "raw_only":
        if not item.is_raw:
            return False, "format_raw_only"
        return True, ""
    if config.format_mode == "prefer_arw":
        if item.is_jpeg and item.paired_raw is not None:
            return False, "paired_jpeg_skipped"
        return True, ""
    # raw_and_jpeg
    return True, ""


def _passes_export_scope(item: LocalPhotoInfo, config: SyncConfig) -> bool:
    if item.in_rejects or item.culled == "reject":
        return False
    if config.export_scope == "favorites":
        return bool(item.favorite)
    if config.export_scope == "accepted":
        return item.culled == "accept"
    # kept: all non-rejected photos (accepted + undecided)
    return True


@dataclass
class SyncPlan:
    folder_path: str
    config: Dict[str, Any]
    album_name: Optional[str]
    to_import: List[Dict[str, Any]] = field(default_factory=list)
    to_prune_from_icloud: List[Dict[str, Any]] = field(default_factory=list)
    to_reject_in_kestrel: List[Dict[str, Any]] = field(default_factory=list)
    favorites_to_icloud: List[Dict[str, Any]] = field(default_factory=list)
    favorites_to_kestrel: List[Dict[str, Any]] = field(default_factory=list)
    album_add_existing: List[Dict[str, Any]] = field(default_factory=list)
    matched_to_record: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    already_in_sync: int = 0
    skipped_paired_jpegs: int = 0
    skipped_by_scope: int = 0
    skipped_by_format: int = 0
    total_local_kept: int = 0
    total_local_rejects: int = 0

    @property
    def has_changes(self) -> bool:
        return bool(
            self.to_import
            or self.to_prune_from_icloud
            or self.to_reject_in_kestrel
            or self.favorites_to_icloud
            or self.favorites_to_kestrel
        )

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "folder_path": self.folder_path,
            "config": self.config,
            "album_name": self.album_name,
            "has_changes": self.has_changes,
            "counts": {
                "to_import": len(self.to_import),
                "to_prune_from_icloud": len(self.to_prune_from_icloud),
                "to_reject_in_kestrel": len(self.to_reject_in_kestrel),
                "favorites_to_icloud": len(self.favorites_to_icloud),
                "favorites_to_kestrel": len(self.favorites_to_kestrel),
                "already_in_sync": self.already_in_sync,
                "skipped_paired_jpegs": self.skipped_paired_jpegs,
                "skipped_by_scope": self.skipped_by_scope,
                "skipped_by_format": self.skipped_by_format,
                "total_local_kept": self.total_local_kept,
                "total_local_rejects": self.total_local_rejects,
            },
            "to_import": self.to_import,
            "to_prune_from_icloud": self.to_prune_from_icloud,
            "to_reject_in_kestrel": self.to_reject_in_kestrel,
            "favorites_to_icloud": self.favorites_to_icloud,
            "favorites_to_kestrel": self.favorites_to_kestrel,
        }


def plan_icloud_sync(
    folder_path: str,
    config: SyncConfig,
    backend: PhotosBackend,
    *,
    _prefetched: Optional[Tuple[Dict[str, PhotoAsset], Dict[str, List[PhotoAsset]]]] = None,
    _folder_state: Optional[Tuple[List[LocalPhotoInfo], List[LocalPhotoInfo], Dict[str, str], Dict[str, str]]] = None,
) -> SyncPlan:
    """Compute a dry-run 2-way sync plan without mutating Photos or Kestrel."""
    if _folder_state is not None:
        kept_items, reject_items, _, _ = _folder_state
    else:
        kept_items, reject_items, _, _ = _collect_folder_state(folder_path)
    state = load_sync_state(folder_path)
    synced_map: Dict[str, Dict[str, Any]] = state.get("synced", {})

    if _prefetched is not None:
        by_id, assets_by_name = _prefetched
    else:
        # Determine date window across all local photos for fast Photos fetch.
        timestamps = [
            it.capture_ts for it in (*kept_items, *reject_items) if it.capture_ts is not None
        ]
        date_range: Optional[Tuple[float, float]] = None
        if timestamps:
            date_range = (
                min(timestamps) - DATE_WINDOW_PAD_SEC,
                max(timestamps) + DATE_WINDOW_PAD_SEC,
            )

        # Fetch exact status for every previously-synced local_id (immune to date edits).
        tracked_ids = [
            str(rec.get("local_id") or "")
            for rec in synced_map.values()
            if isinstance(rec, dict) and rec.get("local_id")
        ]
        by_id = backend.fetch_assets_by_ids(tracked_ids) if tracked_ids else {}

        # Fetch candidate assets in date window for filename + timestamp matching.
        window_assets = backend.fetch_assets(date_range=date_range)
        for asset in window_assets:
            by_id.setdefault(asset.local_id, asset)
        assets_by_name = _index_assets_by_filename(by_id.values())

    album_name = config.resolve_album_name(folder_path)
    plan = SyncPlan(
        folder_path=folder_path,
        config=config.to_dict(),
        album_name=album_name,
        total_local_kept=len(kept_items),
        total_local_rejects=len(reject_items),
    )

    # Track local_ids already scheduled for deletion so we never double-delete.
    prune_ids_seen: Set[str] = set()

    # ------------------------------------------------------------------
    # 1. Process kept-directory photos (Import / Match / 2-Way Delete / Favs)
    # ------------------------------------------------------------------
    kept_rejected_by_culled: List[LocalPhotoInfo] = []
    for item in kept_items:
        if item.culled == "reject":
            kept_rejected_by_culled.append(item)
            continue

        fmt_ok, fmt_reason = _passes_format_filter(item, config)
        if not fmt_ok:
            if fmt_reason == "paired_jpeg_skipped":
                plan.skipped_paired_jpegs += 1
            else:
                plan.skipped_by_format += 1
            continue

        if not _passes_export_scope(item, config):
            plan.skipped_by_scope += 1
            continue

        prev_rec = synced_map.get(item.filename)
        prev_id = str(prev_rec.get("local_id") or "") if isinstance(prev_rec, dict) else ""

        # Check cached ID first.
        matched_asset: Optional[PhotoAsset] = by_id.get(prev_id) if prev_id else None

        # Two-way deletion check: if this file WAS previously synced to Photos under
        # ``prev_id``, and that asset is NO LONGER in Photos (and no replacement with
        # the same filename+timestamp exists), the user deleted it in iCloud Photos!
        if prev_id and matched_asset is None:
            re_matched = _match_filename_in_photos(item.filename, item.capture_ts, assets_by_name)
            if re_matched is not None:
                matched_asset = re_matched
            elif config.two_way:
                plan.to_reject_in_kestrel.append(
                    {
                        "filename": item.filename,
                        "local_id": prev_id,
                        "paired_jpeg": item.paired_jpeg,
                        "reason": "deleted_in_icloud_photos",
                    }
                )
                continue

        # Not previously tracked -> check if already in Photos by filename + timestamp.
        if matched_asset is None:
            matched_asset = _match_filename_in_photos(item.filename, item.capture_ts, assets_by_name)

        if matched_asset is not None:
            plan.already_in_sync += 1
            plan.matched_to_record[item.filename] = {
                "local_id": matched_asset.local_id,
                "paired_jpeg": item.paired_jpeg,
            }
            if album_name:
                plan.album_add_existing.append(
                    {"filename": item.filename, "local_id": matched_asset.local_id}
                )
            # Two-way favorite sync
            if item.favorite and not matched_asset.is_favorite:
                plan.favorites_to_icloud.append(
                    {"filename": item.filename, "local_id": matched_asset.local_id}
                )
            elif config.two_way and matched_asset.is_favorite and not item.favorite:
                plan.favorites_to_kestrel.append(
                    {"filename": item.filename, "local_id": matched_asset.local_id}
                )
        else:
            plan.to_import.append(
                {
                    "filename": item.filename,
                    "file_path": item.file_path,
                    "is_raw": item.is_raw,
                    "favorite": item.favorite,
                    "paired_jpeg": item.paired_jpeg,
                }
            )

    # ------------------------------------------------------------------
    # 2. Process rejects (in _KESTREL_Rejects/ or culled=='reject') -> Prune
    # ------------------------------------------------------------------
    if config.prune_rejects:
        all_rejects = list(reject_items) + kept_rejected_by_culled
        for item in all_rejects:
            # Check this file's cached local_id AND filename+timestamp match in Photos.
            candidate_names = [item.filename]
            if item.paired_jpeg and item.paired_jpeg not in candidate_names:
                candidate_names.append(item.paired_jpeg)

            for cand_name in candidate_names:
                prev_rec = synced_map.get(cand_name)
                prev_id = str(prev_rec.get("local_id") or "") if isinstance(prev_rec, dict) else ""
                asset = by_id.get(prev_id) if prev_id else None
                if asset is None:
                    asset = _match_filename_in_photos(cand_name, item.capture_ts, assets_by_name)
                if asset is not None and asset.local_id not in prune_ids_seen:
                    prune_ids_seen.add(asset.local_id)
                    plan.to_prune_from_icloud.append(
                        {
                            "filename": item.filename,
                            "matched_filename": cand_name,
                            "local_id": asset.local_id,
                            "reason": (
                                "paired_jpeg_of_rejected_raw"
                                if cand_name != item.filename
                                else "rejected_in_kestrel"
                            ),
                        }
                    )

    return plan


def apply_icloud_sync(
    folder_path: str,
    config: SyncConfig,
    backend: PhotosBackend,
    *,
    reject_fn: Optional[Callable[[str, List[str]], Dict[str, Any]]] = None,
    update_favorites_fn: Optional[Callable[[str, List[str]], Dict[str, Any]]] = None,
    progress_cb: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    """Execute a 2-way iCloud Photos sync plan and persist updated sync state."""
    folder_label = os.path.basename(os.path.normpath(folder_path)) or folder_path

    def _emit(**kw: Any) -> None:
        if progress_cb is not None:
            try:
                progress_cb(kw)
            except Exception:
                pass

    _emit(
        phase="planning",
        folder=folder_label,
        folder_index=1,
        total_folders=1,
        completed=0,
        total=0,
        imported=0,
        errors=0,
        percent=0,
        message=f"Checking iCloud Photos library for {folder_label}…",
    )
    plan = plan_icloud_sync(folder_path, config, backend)
    state = load_sync_state(folder_path)
    synced_map: Dict[str, Dict[str, Any]] = state.setdefault("synced", {})
    pruned_map: Dict[str, Dict[str, Any]] = state.setdefault("pruned", {})
    rej_from_photos: Dict[str, Dict[str, Any]] = state.setdefault("rejected_from_photos", {})
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    errors: List[str] = []
    imported_files: List[str] = []
    pruned_count = 0
    rejected_in_kestrel: List[str] = []
    favs_to_icloud_count = 0
    favs_to_kestrel: List[str] = []
    total_to_import = len(plan.to_import)

    # Record existing filename/timestamp matches in sync state so future 2-way syncs
    # know their exact localIdentifier even if nothing else changed!
    for fn, meta in plan.matched_to_record.items():
        synced_map[fn] = {
            "local_id": meta["local_id"],
            "paired_jpeg": meta.get("paired_jpeg"),
            "synced_utc": synced_map.get(fn, {}).get("synced_utc") or now_iso,
        }

    # 1. Import new kept/accepted/favorite photos into Photos.
    if plan.to_import:
        _emit(
            phase="importing",
            folder=folder_label,
            folder_index=1,
            total_folders=1,
            completed=0,
            total=total_to_import,
            imported=0,
            errors=0,
            percent=2,
            message=f"Importing {folder_label} (0/{total_to_import})…",
        )
        try:
            paths = [it["file_path"] for it in plan.to_import]
            fav_paths = {it["file_path"] for it in plan.to_import if it.get("favorite")}
            if isinstance(backend, PhotoKitBackend):
                def _on_chunk(ev: Dict[str, Any]) -> None:
                    done = int(ev.get("chunk_done") or 0)
                    pct = int(round(2 + (done / max(1, total_to_import)) * 90))
                    if ev.get("phase") == "hydrating":
                        hyd = int(ev.get("hydrating_count") or 0)
                        msg = f"Downloading {hyd} iCloud Drive file(s) in {folder_label}…"
                    else:
                        msg = f"Importing {folder_label} ({done}/{total_to_import})…"
                    _emit(
                        phase=ev.get("phase") or "importing",
                        folder=folder_label,
                        folder_index=1,
                        total_folders=1,
                        completed=done,
                        total=total_to_import,
                        imported=int(ev.get("chunk_imported") or 0),
                        errors=len(errors) + int(ev.get("chunk_errors") or 0),
                        percent=min(92, pct),
                        message=msg,
                    )

                id_by_path = backend.import_files(
                    paths, favorite_paths=fav_paths, album_name=plan.album_name, progress_cb=_on_chunk
                )
            else:
                id_by_path = backend.import_files(
                    paths, favorite_paths=fav_paths, album_name=plan.album_name
                )
            for it in plan.to_import:
                lid = id_by_path.get(it["file_path"])
                if lid:
                    imported_files.append(it["filename"])
                    synced_map[it["filename"]] = {
                        "local_id": lid,
                        "paired_jpeg": it.get("paired_jpeg"),
                        "synced_utc": now_iso,
                    }
                    pruned_map.pop(it["filename"], None)
                    rej_from_photos.pop(it["filename"], None)
            for imp_err in (getattr(backend, "last_import_errors", None) or ()):
                errors.append(f"Import failed for {imp_err}")
        except Exception as exc:
            errors.append(f"Import failed: {exc}")

    # 2. Push Kestrel favorites -> Photos.
    if plan.favorites_to_icloud:
        _emit(
            phase="favorites",
            folder=folder_label,
            folder_index=1,
            total_folders=1,
            completed=total_to_import,
            total=total_to_import,
            imported=len(imported_files),
            errors=len(errors),
            percent=94,
            message=f"Syncing {len(plan.favorites_to_icloud)} favorite(s) to iCloud Photos…",
        )
        try:
            favs_to_icloud_count = backend.set_favorites(
                [it["local_id"] for it in plan.favorites_to_icloud], favorite=True
            )
        except Exception as exc:
            errors.append(f"Favorite sync to Photos failed: {exc}")

    # 3. Ensure matched existing assets are also in the target album (if configured).
    if plan.album_name and plan.album_add_existing:
        try:
            backend.add_to_album(
                [it["local_id"] for it in plan.album_add_existing], plan.album_name
            )
        except Exception as exc:
            errors.append(f"Album update failed: {exc}")

    # 4. Prune Kestrel rejects (and paired JPEGs) from Photos in ONE batched delete call.
    if plan.to_prune_from_icloud:
        _emit(
            phase="pruning",
            folder=folder_label,
            folder_index=1,
            total_folders=1,
            completed=total_to_import,
            total=total_to_import,
            imported=len(imported_files),
            errors=len(errors),
            percent=96,
            message=f"Pruning {len(plan.to_prune_from_icloud)} reject(s) from iCloud Photos…",
        )
        try:
            del_ids = [it["local_id"] for it in plan.to_prune_from_icloud]
            pruned_count = backend.delete_assets(del_ids)
            if pruned_count > 0:
                for it in plan.to_prune_from_icloud:
                    fn = it["filename"]
                    mfn = it["matched_filename"]
                    synced_map.pop(fn, None)
                    synced_map.pop(mfn, None)
                    pruned_map[mfn] = {"local_id": it["local_id"], "pruned_utc": now_iso}
        except Exception as exc:
            errors.append(f"Prune from Photos failed: {exc}")

    # 5. Two-way Photos -> Kestrel deletions (move deleted-in-Photos items to _KESTREL_Rejects/).
    if plan.to_reject_in_kestrel:
        names_to_reject = [it["filename"] for it in plan.to_reject_in_kestrel]
        if reject_fn is not None:
            try:
                res = reject_fn(folder_path, names_to_reject)
                moved = res.get("moved") if isinstance(res, dict) else None
                moved_set = set(moved) if isinstance(moved, list) else set(names_to_reject)
                for it in plan.to_reject_in_kestrel:
                    fn = it["filename"]
                    if fn in moved_set or (isinstance(res, dict) and res.get("success")):
                        rejected_in_kestrel.append(fn)
                        synced_map.pop(fn, None)
                        rej_from_photos[fn] = {
                            "local_id": it["local_id"],
                            "rejected_utc": now_iso,
                        }
                if isinstance(res, dict) and not res.get("success") and not rejected_in_kestrel:
                    errors.append(f"Kestrel reject failed: {res.get('error') or 'unknown error'}")
            except Exception as exc:
                errors.append(f"Kestrel reject failed: {exc}")
        else:
            errors.append("No Kestrel reject handler configured")

    # 6. Two-way Photos -> Kestrel favorites.
    if plan.favorites_to_kestrel:
        fav_names = [it["filename"] for it in plan.favorites_to_kestrel]
        if update_favorites_fn is not None:
            try:
                res = update_favorites_fn(folder_path, fav_names)
                if isinstance(res, dict) and res.get("success"):
                    favs_to_kestrel.extend(fav_names)
                else:
                    err_msg = res.get("error") if isinstance(res, dict) else "unknown error"
                    errors.append(f"Kestrel favorite update failed: {err_msg}")
            except Exception as exc:
                errors.append(f"Kestrel favorite update failed: {exc}")

    state["last_sync_utc"] = now_iso
    try:
        save_sync_state(folder_path, state)
    except Exception as exc:
        errors.append(f"Could not save sync state: {exc}")

    _emit(
        phase="done",
        folder=folder_label,
        folder_index=1,
        total_folders=1,
        completed=total_to_import,
        total=total_to_import,
        imported=len(imported_files),
        errors=len(errors),
        percent=100,
        message="Sync complete.",
    )

    kestrel_changed = bool(rejected_in_kestrel or favs_to_kestrel)
    return {
        "success": len(errors) == 0,
        "errors": errors,
        "error": "; ".join(errors) if errors else "",
        "folder_path": folder_path,
        "album_name": plan.album_name,
        "imported": len(imported_files),
        "imported_files": imported_files,
        "pruned_from_icloud": pruned_count,
        "rejected_in_kestrel": len(rejected_in_kestrel),
        "rejected_files": rejected_in_kestrel,
        "favorites_to_icloud": favs_to_icloud_count,
        "favorites_to_kestrel": len(favs_to_kestrel),
        "already_in_sync": plan.already_in_sync,
        "skipped_paired_jpegs": plan.skipped_paired_jpegs,
        "kestrel_changed": kestrel_changed,
    }


# ---------------------------------------------------------------------------
# Workspace-Wide Batch Sync (All Fully-Analyzed Folders)
# ---------------------------------------------------------------------------


def is_folder_fully_analyzed(
    folder_path: str,
    inspect_fn: Optional[Callable[[str], Dict[str, Any]]] = None,
) -> Tuple[bool, str, Dict[str, Any]]:
    """Check whether ``folder_path`` is fully analyzed and ready for global iCloud sync.

    Returns ``(is_ready, reason, info_dict)``.
    A folder is ready when it has a ``.kestrel`` database, zero errored rows,
    ``processed >= total``, and either ``total > 0`` or rejected photos waiting in
    ``_KESTREL_Rejects/`` (so all-rejected folders can still prune from iCloud).
    """
    base_name = os.path.basename(os.path.normpath(folder_path))
    if base_name in (REJECTS_DIRNAME, KESTREL_DIR_NAME):
        return False, "internal_folder", {"has_kestrel": False, "total": 0, "processed": 0, "errored": 0}

    if inspect_fn is None:
        from folder_inspector import inspect_folder as _default_inspect

        inspect_fn = _default_inspect

    info = inspect_fn(folder_path) or {}
    has_kestrel = bool(info.get("has_kestrel", False))
    total = int(info.get("total", 0) or 0)
    processed = int(info.get("processed", 0) or 0)
    errored = int(info.get("errored", 0) or 0)

    if not has_kestrel:
        return False, "not_analyzed", info
    if errored > 0:
        return False, f"has_errors ({errored} failed)", info
    if processed < total:
        return False, f"incomplete ({processed}/{total} analyzed)", info
    if total == 0:
        rejects_dir = os.path.join(folder_path, REJECTS_DIRNAME)
        if not _list_image_files(rejects_dir):
            return False, "empty", info
    return True, "fully_analyzed", info


def merge_date_ranges(
    ranges: Sequence[Tuple[float, float]],
    *,
    pad_sec: float = DATE_WINDOW_PAD_SEC,
) -> List[Tuple[float, float]]:
    """Merge overlapping/adjacent ``(start, end)`` timestamp ranges after padding."""
    if not ranges:
        return []
    padded = sorted((lo - pad_sec, hi + pad_sec) for lo, hi in ranges)
    merged: List[Tuple[float, float]] = [padded[0]]
    for lo, hi in padded[1:]:
        prev_lo, prev_hi = merged[-1]
        if lo <= prev_hi:
            merged[-1] = (prev_lo, max(prev_hi, hi))
        else:
            merged.append((lo, hi))
    return merged


@dataclass
class BatchSyncPlan:
    config: Dict[str, Any]
    folder_plans: List[SyncPlan] = field(default_factory=list)
    skipped_folders: List[Dict[str, Any]] = field(default_factory=list)

    @property
    def has_changes(self) -> bool:
        return any(p.has_changes for p in self.folder_plans)

    def to_summary_dict(self) -> Dict[str, Any]:
        totals = {
            "eligible_folders": len(self.folder_plans),
            "folders_with_changes": sum(1 for p in self.folder_plans if p.has_changes),
            "skipped_folders": len(self.skipped_folders),
            "to_import": sum(len(p.to_import) for p in self.folder_plans),
            "to_prune_from_icloud": sum(len(p.to_prune_from_icloud) for p in self.folder_plans),
            "to_reject_in_kestrel": sum(len(p.to_reject_in_kestrel) for p in self.folder_plans),
            "favorites_to_icloud": sum(len(p.favorites_to_icloud) for p in self.folder_plans),
            "favorites_to_kestrel": sum(len(p.favorites_to_kestrel) for p in self.folder_plans),
            "already_in_sync": sum(p.already_in_sync for p in self.folder_plans),
            "skipped_paired_jpegs": sum(p.skipped_paired_jpegs for p in self.folder_plans),
        }
        folders = []
        for p in self.folder_plans:
            s = p.to_summary_dict()
            s["folder_name"] = os.path.basename(os.path.normpath(p.folder_path)) or p.folder_path
            folders.append(s)
        return {
            "config": self.config,
            "has_changes": self.has_changes,
            "totals": totals,
            "folders": folders,
            "skipped_folders": self.skipped_folders,
        }


def plan_icloud_sync_batch(
    folder_paths: Sequence[str],
    config: SyncConfig,
    backend: PhotosBackend,
    *,
    inspect_fn: Optional[Callable[[str], Dict[str, Any]]] = None,
) -> BatchSyncPlan:
    """Compute a unified dry-run 2-way sync plan across all fully-analyzed folders.

    Any folder that is not yet fully analyzed (no ``.kestrel`` DB, ``processed < total``,
    ``errored > 0``, or empty) is skipped and listed under ``skipped_folders``.
    Photos assets are fetched once across merged date windows for fast execution
    even on 100k+ photo libraries.
    """
    batch = BatchSyncPlan(config=config.to_dict())

    seen_norm: Set[str] = set()
    unique_paths: List[str] = []
    for raw_path in folder_paths:
        if not raw_path or not os.path.isdir(raw_path):
            continue
        norm = os.path.normcase(os.path.realpath(raw_path))
        if norm in seen_norm:
            continue
        seen_norm.add(norm)
        unique_paths.append(raw_path)

    workers = min(12, max(4, (os.cpu_count() or 4)))

    # Inspect folder readiness in parallel across all workspace folders.
    if len(unique_paths) >= 4 and inspect_fn is None:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            inspected = list(ex.map(lambda p: is_folder_fully_analyzed(p, inspect_fn=None), unique_paths))
    else:
        inspected = [is_folder_fully_analyzed(p, inspect_fn=inspect_fn) for p in unique_paths]

    eligible: List[str] = []
    for raw_path, (ready, reason, info) in zip(unique_paths, inspected):
        if not ready:
            if reason != "internal_folder":
                batch.skipped_folders.append(
                    {
                        "folder_path": raw_path,
                        "folder_name": os.path.basename(os.path.normpath(raw_path)) or raw_path,
                        "reason": reason,
                        "processed": int(info.get("processed", 0) or 0),
                        "total": int(info.get("total", 0) or 0),
                        "errored": int(info.get("errored", 0) or 0),
                    }
                )
            continue
        eligible.append(raw_path)

    if not eligible:
        return batch

    # Collect local folder states in parallel across eligible folders, sharing a
    # dedicated EXIF thread pool so any single folder with many uncached files
    # fans out across all cores instead of bottlenecking on one thread.
    folder_states: Dict[str, Tuple[List[LocalPhotoInfo], List[LocalPhotoInfo], Dict[str, str], Dict[str, str]]] = {}
    if len(eligible) >= 2:
        with ThreadPoolExecutor(max_workers=min(workers, len(eligible))) as folder_ex, \
                ThreadPoolExecutor(max_workers=workers) as exif_ex:
            results = list(
                folder_ex.map(
                    lambda fp: _collect_folder_state(fp, parallel_files=True, ts_executor=exif_ex),
                    eligible,
                )
            )
        for fp, fstate in zip(eligible, results):
            folder_states[fp] = fstate
    else:
        folder_states[eligible[0]] = _collect_folder_state(eligible[0], parallel_files=True)

    all_tracked_ids: List[str] = []
    raw_ranges: List[Tuple[float, float]] = []
    all_local_ts: List[float] = []
    has_untimed_local = False
    needs_full_fetch = False

    for fp in eligible:
        kept_items, reject_items, _, _ = folder_states[fp]
        st = load_sync_state(fp)
        for rec in (st.get("synced") or {}).values():
            if isinstance(rec, dict) and rec.get("local_id"):
                all_tracked_ids.append(str(rec["local_id"]))
        ts_list = [it.capture_ts for it in (*kept_items, *reject_items) if it.capture_ts is not None]
        if len(ts_list) < len(kept_items) + len(reject_items):
            has_untimed_local = True
        all_local_ts.extend(ts_list)
        if ts_list:
            raw_ranges.append((min(ts_list), max(ts_list)))
        elif kept_items or reject_items:
            needs_full_fetch = True

    # Fetch Photos assets once (by tracked IDs + merged date windows).
    by_id: Dict[str, PhotoAsset] = (
        backend.fetch_assets_by_ids(list(dict.fromkeys(all_tracked_ids))) if all_tracked_ids else {}
    )
    target_ts = None if has_untimed_local else all_local_ts
    if isinstance(backend, PhotoKitBackend) and backend._can_use_sqlite_fast_path():
        try:
            merged = None if needs_full_fetch else merge_date_ranges(raw_ranges)
            for asset in backend._fetch_assets_sqlite(date_ranges=merged):
                by_id.setdefault(asset.local_id, asset)
        except Exception:
            backend._sqlite_verified = False
            merged = None if needs_full_fetch else merge_date_ranges(raw_ranges)
            if merged is None:
                for asset in backend.fetch_assets(date_range=None, target_timestamps=target_ts):
                    by_id.setdefault(asset.local_id, asset)
            else:
                for lo, hi in merged:
                    for asset in backend.fetch_assets(date_range=(lo, hi), target_timestamps=target_ts):
                        by_id.setdefault(asset.local_id, asset)
    elif needs_full_fetch:
        for asset in backend.fetch_assets(date_range=None):
            by_id.setdefault(asset.local_id, asset)
    else:
        for lo, hi in merge_date_ranges(raw_ranges):
            if isinstance(backend, PhotoKitBackend):
                assets_chunk = backend.fetch_assets(date_range=(lo, hi), target_timestamps=target_ts)
            else:
                assets_chunk = backend.fetch_assets(date_range=(lo, hi))
            for asset in assets_chunk:
                by_id.setdefault(asset.local_id, asset)

    assets_by_name = _index_assets_by_filename(by_id.values())
    prefetched = (by_id, assets_by_name)

    for fp in eligible:
        plan = plan_icloud_sync(
            fp,
            config,
            backend,
            _prefetched=prefetched,
            _folder_state=folder_states[fp],
        )
        batch.folder_plans.append(plan)

    return batch


def apply_icloud_sync_batch(
    folder_paths: Sequence[str],
    config: SyncConfig,
    backend: PhotosBackend,
    *,
    inspect_fn: Optional[Callable[[str], Dict[str, Any]]] = None,
    reject_fn: Optional[Callable[[str, List[str]], Dict[str, Any]]] = None,
    update_favorites_fn: Optional[Callable[[str, List[str]], Dict[str, Any]]] = None,
    progress_cb: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    """Execute 2-way iCloud Photos sync across all fully-analyzed folders in one batch.

    All rejected Photos assets across every folder are deleted in a SINGLE
    ``backend.delete_assets(...)`` call so macOS shows only one confirmation prompt.
    """
    def _emit(**kw: Any) -> None:
        if progress_cb is not None:
            try:
                progress_cb(kw)
            except Exception:
                pass

    _emit(
        phase="planning",
        folder="",
        folder_index=0,
        total_folders=len(folder_paths),
        completed=0,
        total=0,
        imported=0,
        errors=0,
        percent=0,
        message=f"Checking iCloud Photos library ({len(folder_paths)} folder(s))…",
    )
    batch_plan = plan_icloud_sync_batch(folder_paths, config, backend, inspect_fn=inspect_fn)
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    errors: List[str] = []
    states_by_folder: Dict[str, Dict[str, Any]] = {}
    total_imported = 0
    total_rejected_local = 0
    total_favs_down = 0
    total_already = 0
    total_skipped_jpegs = 0
    kestrel_changed_folders: List[str] = []

    total_photos_to_import = sum(len(p.to_import) for p in batch_plan.folder_plans)
    total_folders_to_process = len(batch_plan.folder_plans)
    completed_photos = 0

    def _pct_for(done_photos: int, folder_idx: int) -> int:
        if total_photos_to_import > 0:
            return min(93, int(round(2 + (done_photos / total_photos_to_import) * 91)))
        if total_folders_to_process > 0:
            return min(93, int(round(2 + (folder_idx / total_folders_to_process) * 91)))
        return 93

    # Collect cross-folder Photos mutations so favorites & deletes each run in ONE batch!
    all_fav_ids_up: List[str] = []
    all_prune_entries: List[Tuple[str, Dict[str, Any]]] = []  # (folder_path, prune_item)
    seen_prune_ids: Set[str] = set()

    for f_idx, plan in enumerate(batch_plan.folder_plans, start=1):
        fp = plan.folder_path
        folder_label = os.path.basename(os.path.normpath(fp)) or fp
        state = load_sync_state(fp)
        states_by_folder[fp] = state
        synced_map = state.setdefault("synced", {})
        pruned_map = state.setdefault("pruned", {})
        rej_from_photos = state.setdefault("rejected_from_photos", {})
        total_already += plan.already_in_sync
        total_skipped_jpegs += plan.skipped_paired_jpegs

        # Record matched assets.
        for fn, meta in plan.matched_to_record.items():
            synced_map[fn] = {
                "local_id": meta["local_id"],
                "paired_jpeg": meta.get("paired_jpeg"),
                "synced_utc": synced_map.get(fn, {}).get("synced_utc") or now_iso,
            }

        # 1. Import new files for this folder (so each folder gets its own album cleanly).
        if plan.to_import:
            folder_base_done = completed_photos
            folder_base_imported = total_imported
            _emit(
                phase="importing",
                folder=folder_label,
                folder_index=f_idx,
                total_folders=total_folders_to_process,
                completed=completed_photos,
                total=total_photos_to_import,
                imported=total_imported,
                errors=len(errors),
                percent=_pct_for(completed_photos, f_idx - 1),
                message=f"Importing {folder_label} (folder {f_idx} of {total_folders_to_process})…",
            )
            try:
                paths = [it["file_path"] for it in plan.to_import]
                fav_paths = {it["file_path"] for it in plan.to_import if it.get("favorite")}
                if isinstance(backend, PhotoKitBackend):
                    def _on_chunk(
                        ev: Dict[str, Any],
                        _fl: str = folder_label,
                        _fi: int = f_idx,
                        _base_done: int = folder_base_done,
                        _base_imp: int = folder_base_imported,
                    ) -> None:
                        done_now = _base_done + int(ev.get("chunk_done") or 0)
                        imp_now = _base_imp + int(ev.get("chunk_imported") or 0)
                        err_now = len(errors) + int(ev.get("chunk_errors") or 0)
                        if ev.get("phase") == "hydrating":
                            hyd = int(ev.get("hydrating_count") or 0)
                            msg = f"Downloading {hyd} iCloud Drive file(s) in {_fl} (folder {_fi} of {total_folders_to_process})…"
                        else:
                            msg = f"Importing {_fl} (folder {_fi} of {total_folders_to_process})…"
                        _emit(
                            phase=ev.get("phase") or "importing",
                            folder=_fl,
                            folder_index=_fi,
                            total_folders=total_folders_to_process,
                            completed=done_now,
                            total=total_photos_to_import,
                            imported=imp_now,
                            errors=err_now,
                            percent=_pct_for(done_now, _fi),
                            message=msg,
                        )

                    id_by_path = backend.import_files(
                        paths, favorite_paths=fav_paths, album_name=plan.album_name, progress_cb=_on_chunk
                    )
                else:
                    id_by_path = backend.import_files(
                        paths, favorite_paths=fav_paths, album_name=plan.album_name
                    )
                for it in plan.to_import:
                    lid = id_by_path.get(it["file_path"])
                    if lid:
                        total_imported += 1
                        synced_map[it["filename"]] = {
                            "local_id": lid,
                            "paired_jpeg": it.get("paired_jpeg"),
                            "synced_utc": now_iso,
                        }
                        pruned_map.pop(it["filename"], None)
                        rej_from_photos.pop(it["filename"], None)
                for imp_err in (getattr(backend, "last_import_errors", None) or ()):
                    errors.append(f"{os.path.basename(fp)}: import failed for {imp_err}")
                # Persist per-folder state immediately so progress survives any interruption.
                try:
                    state["last_sync_utc"] = now_iso
                    save_sync_state(fp, state)
                except Exception:
                    pass
            except Exception as exc:
                errors.append(f"{os.path.basename(fp)}: import failed: {exc}")
            completed_photos += len(plan.to_import)
            _emit(
                phase="importing",
                folder=folder_label,
                folder_index=f_idx,
                total_folders=total_folders_to_process,
                completed=completed_photos,
                total=total_photos_to_import,
                imported=total_imported,
                errors=len(errors),
                percent=_pct_for(completed_photos, f_idx),
                message=f"Finished {folder_label} (folder {f_idx} of {total_folders_to_process})",
            )

        # 2. Ensure existing matched assets are in this folder's album.
        if plan.album_name and plan.album_add_existing:
            try:
                backend.add_to_album(
                    [it["local_id"] for it in plan.album_add_existing], plan.album_name
                )
            except Exception as exc:
                errors.append(f"{os.path.basename(fp)}: album update failed: {exc}")

        for it in plan.favorites_to_icloud:
            all_fav_ids_up.append(it["local_id"])

        for it in plan.to_prune_from_icloud:
            lid = it["local_id"]
            if lid not in seen_prune_ids:
                seen_prune_ids.add(lid)
                all_prune_entries.append((fp, it))

        # 3. Two-way Photos -> Kestrel deletions & favorites per folder.
        folder_kestrel_changed = False
        if plan.to_reject_in_kestrel:
            names = [it["filename"] for it in plan.to_reject_in_kestrel]
            if reject_fn is not None:
                try:
                    res = reject_fn(fp, names)
                    moved = res.get("moved") if isinstance(res, dict) else None
                    moved_set = set(moved) if isinstance(moved, list) else set(names)
                    for it in plan.to_reject_in_kestrel:
                        fn = it["filename"]
                        if fn in moved_set or (isinstance(res, dict) and res.get("success")):
                            total_rejected_local += 1
                            folder_kestrel_changed = True
                            synced_map.pop(fn, None)
                            rej_from_photos[fn] = {
                                "local_id": it["local_id"],
                                "rejected_utc": now_iso,
                            }
                except Exception as exc:
                    errors.append(f"{os.path.basename(fp)}: Kestrel reject failed: {exc}")
            else:
                errors.append(f"{os.path.basename(fp)}: no Kestrel reject handler configured")

        if plan.favorites_to_kestrel:
            fav_names = [it["filename"] for it in plan.favorites_to_kestrel]
            if update_favorites_fn is not None:
                try:
                    res = update_favorites_fn(fp, fav_names)
                    if isinstance(res, dict) and res.get("success"):
                        total_favs_down += len(fav_names)
                        folder_kestrel_changed = True
                    else:
                        err_msg = res.get("error") if isinstance(res, dict) else "unknown error"
                        errors.append(f"{os.path.basename(fp)}: favorite update failed: {err_msg}")
                except Exception as exc:
                    errors.append(f"{os.path.basename(fp)}: favorite update failed: {exc}")

        if folder_kestrel_changed:
            kestrel_changed_folders.append(fp)

    # 4. Single batched favorite push to Photos across all folders.
    total_favs_up = 0
    if all_fav_ids_up:
        _emit(
            phase="favorites",
            folder="",
            folder_index=total_folders_to_process,
            total_folders=total_folders_to_process,
            completed=completed_photos,
            total=total_photos_to_import,
            imported=total_imported,
            errors=len(errors),
            percent=95,
            message=f"Syncing {len(all_fav_ids_up)} favorite(s) to iCloud Photos…",
        )
        try:
            total_favs_up = backend.set_favorites(list(dict.fromkeys(all_fav_ids_up)), favorite=True)
        except Exception as exc:
            errors.append(f"Favorite sync to Photos failed: {exc}")

    # 5. Single batched delete across ALL folders -> ONE macOS confirmation prompt!
    total_pruned = 0
    if all_prune_entries:
        _emit(
            phase="pruning",
            folder="",
            folder_index=total_folders_to_process,
            total_folders=total_folders_to_process,
            completed=completed_photos,
            total=total_photos_to_import,
            imported=total_imported,
            errors=len(errors),
            percent=97,
            message=f"Pruning {len(all_prune_entries)} reject(s) from iCloud Photos…",
        )
        try:
            del_ids = [it["local_id"] for _, it in all_prune_entries]
            total_pruned = backend.delete_assets(del_ids)
            if total_pruned > 0:
                for fp, it in all_prune_entries:
                    st = states_by_folder[fp]
                    synced_map = st.setdefault("synced", {})
                    pruned_map = st.setdefault("pruned", {})
                    synced_map.pop(it["filename"], None)
                    synced_map.pop(it["matched_filename"], None)
                    pruned_map[it["matched_filename"]] = {
                        "local_id": it["local_id"],
                        "pruned_utc": now_iso,
                    }
        except Exception as exc:
            errors.append(f"Prune from Photos failed: {exc}")

    # 6. Persist each synced folder's .kestrel/icloud_sync.json atomically.
    _emit(
        phase="saving",
        folder="",
        folder_index=total_folders_to_process,
        total_folders=total_folders_to_process,
        completed=completed_photos,
        total=total_photos_to_import,
        imported=total_imported,
        errors=len(errors),
        percent=99,
        message="Saving sync state…",
    )
    for fp, st in states_by_folder.items():
        st["last_sync_utc"] = now_iso
        try:
            save_sync_state(fp, st)
        except Exception as exc:
            errors.append(f"{os.path.basename(fp)}: could not save sync state: {exc}")

    _emit(
        phase="done",
        folder="",
        folder_index=total_folders_to_process,
        total_folders=total_folders_to_process,
        completed=completed_photos,
        total=total_photos_to_import,
        imported=total_imported,
        errors=len(errors),
        percent=100,
        message="Sync complete.",
    )

    return {
        "success": len(errors) == 0,
        "errors": errors,
        "error": "; ".join(errors) if errors else "",
        "synced_folders": len(batch_plan.folder_plans),
        "skipped_folders": batch_plan.skipped_folders,
        "imported": total_imported,
        "pruned_from_icloud": total_pruned,
        "rejected_in_kestrel": total_rejected_local,
        "favorites_to_icloud": total_favs_up,
        "favorites_to_kestrel": total_favs_down,
        "already_in_sync": total_already,
        "skipped_paired_jpegs": total_skipped_jpegs,
        "kestrel_changed": bool(kestrel_changed_folders),
        "kestrel_changed_folders": kestrel_changed_folders,
    }
