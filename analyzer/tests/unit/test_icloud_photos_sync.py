"""Comprehensive unit tests for configurable 2-way macOS iCloud Photos sync.

Covers:
1. Format modes:
   - ``prefer_arw`` (default): exports ARW, skips paired JPEG, STILL exports standalone JPEG.
   - ``raw_only``: exports only RAW files, skips even standalone JPEGs.
   - ``raw_and_jpeg``: exports both RAW and JPEG files independently.
2. Export scopes: ``kept``, ``accepted``, ``favorites``.
3. Auto-prune rejects:
   - Prunes Kestrel rejects (both in ``_KESTREL_Rejects/`` and ``culled == 'reject'``)
     from iCloud Photos in ONE batched ``delete_assets()`` call.
   - Paired ARW+JPEG reject rule: pruning a rejected ARW ALSO prunes its paired JPEG
     in iCloud Photos.
   - Timestamp safety guard (±5 s): recycled filenames from a different shoot/year
     are NEVER mis-matched or accidentally pruned.
4. Two-way sync (Photos → Kestrel):
   - Previously synced photo deleted in Photos moves to ``_KESTREL_Rejects/`` (with
     paired JPEG partner!).
   - Never-synced local photo is imported (NEVER auto-rejected).
   - Favorites set in Photos sync back to ``kestrel_scenedata.json``; favorites set in
     Kestrel push to Photos.
5. Idempotency: immediate re-sync after apply reports 0 changes and ``already_in_sync``.
6. Bridge & settings persistence: ``ICloudPhotosBridgeMixin`` + ``settings_utils``.
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from kestrel_analyzer.database import load_scenedata, save_database
from kestrel_analyzer import icloud_photos_sync as sync_mod
from kestrel_analyzer.icloud_photos_sync import (
    PhotoAsset,
    SyncConfig,
    apply_icloud_sync,
    apply_icloud_sync_batch,
    is_folder_fully_analyzed,
    load_sync_state,
    merge_date_ranges,
    plan_icloud_sync,
    plan_icloud_sync_batch,
)

pytestmark = pytest.mark.unit


# ---------------------------------------------------------------------------
# Fake PhotoKit backend for deterministic, platform-independent testing
# ---------------------------------------------------------------------------


class FakePhotosBackend:
    def __init__(
        self,
        initial_assets: Sequence[PhotoAsset] = (),
        *,
        available: bool = True,
        authorized: bool = True,
    ):
        self._available = available
        self._authorized = authorized
        self.assets: Dict[str, PhotoAsset] = {a.local_id: a for a in initial_assets}
        self.albums: Dict[str, Set[str]] = {}
        self.delete_batches: List[List[str]] = []
        self.import_calls: List[List[str]] = []
        self._next_id = 1

    def is_available(self) -> bool:
        return self._available

    def auth_status(self) -> str:
        if not self._available:
            return "unavailable"
        return "authorized" if self._authorized else "denied"

    def ensure_authorized(self) -> Tuple[bool, str]:
        if not self._available:
            return False, "unavailable"
        if not self._authorized:
            return False, "denied"
        return True, "authorized"

    def fetch_assets(
        self, date_range: Optional[Tuple[float, float]] = None
    ) -> List[PhotoAsset]:
        out: List[PhotoAsset] = []
        for a in self.assets.values():
            if date_range is not None and a.creation_timestamp is not None:
                if not (date_range[0] <= a.creation_timestamp <= date_range[1]):
                    continue
            out.append(a)
        return out

    def fetch_assets_by_ids(self, local_ids: Sequence[str]) -> Dict[str, PhotoAsset]:
        return {lid: self.assets[lid] for lid in local_ids if lid in self.assets}

    def import_files(
        self,
        file_paths: Sequence[str],
        *,
        favorite_paths: Set[str],
        album_name: Optional[str] = None,
    ) -> Dict[str, str]:
        self.import_calls.append([os.path.basename(p) for p in file_paths])
        created: Dict[str, str] = {}
        for fp in file_paths:
            lid = f"PH-{self._next_id:04d}"
            self._next_id += 1
            fn = os.path.basename(fp)
            ts = sync_mod._file_capture_timestamp(fp)
            self.assets[lid] = PhotoAsset(
                local_id=lid,
                original_filenames=(fn,),
                creation_timestamp=ts,
                pixel_width=6000,
                pixel_height=4000,
                is_favorite=(fp in favorite_paths),
            )
            created[fp] = lid
            if album_name:
                self.albums.setdefault(album_name, set()).add(lid)
        return created

    def set_favorites(self, local_ids: Sequence[str], favorite: bool = True) -> int:
        count = 0
        for lid in local_ids:
            if lid in self.assets:
                a = self.assets[lid]
                self.assets[lid] = PhotoAsset(
                    local_id=a.local_id,
                    original_filenames=a.original_filenames,
                    creation_timestamp=a.creation_timestamp,
                    pixel_width=a.pixel_width,
                    pixel_height=a.pixel_height,
                    is_favorite=bool(favorite),
                )
                count += 1
        return count

    def add_to_album(self, local_ids: Sequence[str], album_name: str) -> int:
        alb = self.albums.setdefault(album_name, set())
        count = 0
        for lid in local_ids:
            if lid in self.assets:
                alb.add(lid)
                count += 1
        return count

    def delete_assets(self, local_ids: Sequence[str]) -> int:
        batch = [lid for lid in local_ids if lid in self.assets]
        self.delete_batches.append(batch)
        for lid in batch:
            self.assets.pop(lid, None)
            for alb in self.albums.values():
                alb.discard(lid)
        return len(batch)


# ---------------------------------------------------------------------------
# Helpers to build synthetic Kestrel folders with deterministic timestamps
# ---------------------------------------------------------------------------


def _build_folder(
    tmp_path: Path,
    monkeypatch,
    *,
    kept_files: Sequence[str],
    reject_files: Sequence[str] = (),
    culled: Optional[Dict[str, str]] = None,
    favorites: Optional[Set[str]] = None,
    timestamps: Optional[Dict[str, float]] = None,
    folder_name: str = "2026-04-12",
) -> Path:
    folder = tmp_path / folder_name
    folder.mkdir(parents=True, exist_ok=True)
    kestrel_dir = folder / ".kestrel"
    kestrel_dir.mkdir(exist_ok=True)
    rejects_dir = folder / "_KESTREL_Rejects"
    if reject_files:
        rejects_dir.mkdir(exist_ok=True)

    for fn in kept_files:
        (folder / fn).write_bytes(b"IMGDATA-" + fn.encode("utf-8"))
    for fn in reject_files:
        (rejects_dir / fn).write_bytes(b"REJDATA-" + fn.encode("utf-8"))

    ts_map = dict(timestamps or {})

    # Patch capture-time resolution for both icloud_photos_sync AND raw_jpeg_pair so
    # synthetic RAW+JPEG pairs match deterministically by identical timestamp!
    def fake_capture_time(path: str):
        fn = os.path.basename(path)
        t = ts_map.get(fn)
        if t is None:
            return None
        return datetime.fromtimestamp(t)

    monkeypatch.setattr(sync_mod, "get_capture_time", fake_capture_time)
    from kestrel_analyzer import raw_jpeg_pair

    monkeypatch.setattr(
        raw_jpeg_pair,
        "read_pair_metadata",
        lambda path: raw_jpeg_pair.ImagePairMeta(
            capture_time=fake_capture_time(str(path)),
            make="SONY",
            model="ILCE-1",
            width=6000,
            height=4000,
        ),
    )

    culled_map = dict(culled or {})
    rows = []
    for fn in kept_files:
        t = ts_map.get(fn)
        rows.append(
            {
                "filename": fn,
                "species": "Bald Eagle",
                "quality": 0.9,
                "scene_count": 1,
                "culled": culled_map.get(fn, ""),
                "capture_time": datetime.fromtimestamp(t).isoformat() if t is not None else "",
            }
        )
    if rows:
        save_database(pd.DataFrame(rows), str(kestrel_dir / "kestrel_database.csv"))

    if favorites:
        sd = {
            "images": {fn: {"favorite": True} for fn in favorites},
            "favorites": {fn: True for fn in favorites},
        }
        (kestrel_dir / "kestrel_scenedata.json").write_text(json.dumps(sd), encoding="utf-8")

    return folder


# ---------------------------------------------------------------------------
# 1. Format filtering tests
# ---------------------------------------------------------------------------


class TestFormatModes:
    def test_prefer_arw_exports_arw_skips_paired_jpeg_keeps_standalone_jpeg(self, tmp_path, monkeypatch):
        t0 = 1_750_000_000.0
        folder = _build_folder(
            tmp_path,
            monkeypatch,
            kept_files=["DSC0001.ARW", "DSC0001.JPG", "DSC0002.JPG", "DSC0003.ARW"],
            timestamps={
                "DSC0001.ARW": t0,
                "DSC0001.JPG": t0,  # paired with DSC0001.ARW -> skipped!
                "DSC0002.JPG": t0 + 10,  # standalone JPEG -> MUST be exported!
                "DSC0003.ARW": t0 + 20,  # standalone ARW -> exported!
            },
        )
        backend = FakePhotosBackend()
        cfg = SyncConfig(format_mode="prefer_arw", export_scope="kept")

        plan = plan_icloud_sync(str(folder), cfg, backend)
        assert [x["filename"] for x in plan.to_import] == ["DSC0001.ARW", "DSC0002.JPG", "DSC0003.ARW"]
        assert plan.skipped_paired_jpegs == 1
        assert plan.skipped_by_format == 0

    def test_raw_only_skips_even_standalone_jpeg(self, tmp_path, monkeypatch):
        t0 = 1_750_000_000.0
        folder = _build_folder(
            tmp_path,
            monkeypatch,
            kept_files=["DSC0001.ARW", "DSC0001.JPG", "DSC0002.JPG"],
            timestamps={"DSC0001.ARW": t0, "DSC0001.JPG": t0, "DSC0002.JPG": t0 + 10},
        )
        backend = FakePhotosBackend()
        plan = plan_icloud_sync(str(folder), SyncConfig(format_mode="raw_only"), backend)
        assert [x["filename"] for x in plan.to_import] == ["DSC0001.ARW"]
        assert plan.skipped_by_format == 2

    def test_raw_and_jpeg_exports_both_sides_of_pair(self, tmp_path, monkeypatch):
        t0 = 1_750_000_000.0
        folder = _build_folder(
            tmp_path,
            monkeypatch,
            kept_files=["DSC0001.ARW", "DSC0001.JPG", "DSC0002.JPG"],
            timestamps={"DSC0001.ARW": t0, "DSC0001.JPG": t0, "DSC0002.JPG": t0 + 10},
        )
        backend = FakePhotosBackend()
        plan = plan_icloud_sync(str(folder), SyncConfig(format_mode="raw_and_jpeg"), backend)
        assert [x["filename"] for x in plan.to_import] == ["DSC0001.ARW", "DSC0001.JPG", "DSC0002.JPG"]


# ---------------------------------------------------------------------------
# 2. Export scopes
# ---------------------------------------------------------------------------


class TestExportScopes:
    def test_accepted_and_favorites_scopes_filter_correctly(self, tmp_path, monkeypatch):
        t0 = 1_750_000_000.0
        folder = _build_folder(
            tmp_path,
            monkeypatch,
            kept_files=["A.ARW", "B.ARW", "C.ARW"],
            culled={"A.ARW": "accept", "B.ARW": "", "C.ARW": "accept"},
            favorites={"C.ARW"},
            timestamps={"A.ARW": t0, "B.ARW": t0 + 5, "C.ARW": t0 + 10},
        )
        backend = FakePhotosBackend()

        p_kept = plan_icloud_sync(str(folder), SyncConfig(export_scope="kept"), backend)
        assert [x["filename"] for x in p_kept.to_import] == ["A.ARW", "B.ARW", "C.ARW"]

        p_acc = plan_icloud_sync(str(folder), SyncConfig(export_scope="accepted"), backend)
        assert [x["filename"] for x in p_acc.to_import] == ["A.ARW", "C.ARW"]
        assert p_acc.skipped_by_scope == 1

        p_fav = plan_icloud_sync(str(folder), SyncConfig(export_scope="favorites"), backend)
        assert [x["filename"] for x in p_fav.to_import] == ["C.ARW"]
        assert p_fav.skipped_by_scope == 2


# ---------------------------------------------------------------------------
# 3. Auto-prune rejects (paired ARW+JPEG + timestamp safety + single batch)
# ---------------------------------------------------------------------------


class TestAutoPruneRejects:
    def test_prunes_rejected_arw_and_paired_jpeg_in_single_batch_respecting_timestamp(
        self, tmp_path, monkeypatch
    ):
        t0 = 1_750_000_000.0
        folder = _build_folder(
            tmp_path,
            monkeypatch,
            kept_files=["KEEP.ARW"],
            reject_files=["REJ1.ARW", "REJ1.JPG", "REJ2.ARW"],
            timestamps={
                "KEEP.ARW": t0,
                "REJ1.ARW": t0 + 10,
                "REJ1.JPG": t0 + 10,
                "REJ2.ARW": t0 + 20,
            },
        )
        backend = FakePhotosBackend(
            initial_assets=[
                # Exact match for KEEP.ARW -> must stay untouched
                PhotoAsset("ID-KEEP", ("KEEP.ARW",), creation_timestamp=t0),
                # Both rejected ARW and its paired JPEG exist in Photos -> BOTH pruned!
                PhotoAsset("ID-REJ1-RAW", ("REJ1.ARW",), creation_timestamp=t0 + 10.5),
                PhotoAsset("ID-REJ1-JPG", ("REJ1.JPG",), creation_timestamp=t0 + 10.0),
                # Recycled filename REJ2.ARW from 1 year earlier -> MUST NOT be pruned!
                PhotoAsset("ID-OTHER-YEAR", ("REJ2.ARW",), creation_timestamp=t0 - 365 * 86400),
            ]
        )

        cfg = SyncConfig(format_mode="prefer_arw", prune_rejects=True)
        res = apply_icloud_sync(str(folder), cfg, backend)

        assert res["success"] is True
        assert res["pruned_from_icloud"] == 2
        # Single batched delete call -> macOS shows only ONE confirmation sheet!
        assert len(backend.delete_batches) == 1
        assert set(backend.delete_batches[0]) == {"ID-REJ1-RAW", "ID-REJ1-JPG"}
        # Kept photo and different-year same-name photo are completely untouched!
        assert "ID-KEEP" in backend.assets
        assert "ID-OTHER-YEAR" in backend.assets

    def test_prune_disabled_leaves_rejected_photos_in_icloud(self, tmp_path, monkeypatch):
        t0 = 1_750_000_000.0
        folder = _build_folder(
            tmp_path,
            monkeypatch,
            kept_files=[],
            reject_files=["REJ1.ARW"],
            timestamps={"REJ1.ARW": t0},
        )
        backend = FakePhotosBackend(
            initial_assets=[PhotoAsset("ID-REJ1", ("REJ1.ARW",), creation_timestamp=t0)]
        )
        plan = plan_icloud_sync(str(folder), SyncConfig(prune_rejects=False), backend)
        assert plan.to_prune_from_icloud == []


# ---------------------------------------------------------------------------
# 4. Two-way sync (Photos -> Kestrel deletions & favorites) + idempotency
# ---------------------------------------------------------------------------


class TestTwoWaySyncAndIdempotency:
    def test_full_two_way_lifecycle_import_delete_in_photos_and_favorites(self, tmp_path, monkeypatch):
        t0 = 1_750_000_000.0
        folder = _build_folder(
            tmp_path,
            monkeypatch,
            kept_files=["P1.ARW", "P1.JPG", "P2.ARW", "P3.JPG"],
            favorites={"P1.ARW"},
            timestamps={
                "P1.ARW": t0,
                "P1.JPG": t0,
                "P2.ARW": t0 + 10,
                "P3.JPG": t0 + 20,
            },
            folder_name="2026-04-12",
        )
        backend = FakePhotosBackend()
        cfg = SyncConfig(format_mode="prefer_arw", export_scope="kept", prune_rejects=True, two_way=True, album_mode="folder")

        # --- Sync #1: Initial export to Photos ---
        res1 = apply_icloud_sync(str(folder), cfg, backend)
        assert res1["success"] is True
        assert res1["imported"] == 3  # P1.ARW, P2.ARW, P3.JPG (P1.JPG skipped!)
        assert res1["skipped_paired_jpegs"] == 1
        assert res1["album_name"] == "2026-04-12"
        assert len(backend.albums["2026-04-12"]) == 3

        state1 = load_sync_state(str(folder))
        p1_id = state1["synced"]["P1.ARW"]["local_id"]
        p2_id = state1["synced"]["P2.ARW"]["local_id"]
        p3_id = state1["synced"]["P3.JPG"]["local_id"]
        assert backend.assets[p1_id].is_favorite is True
        assert backend.assets[p2_id].is_favorite is False

        # --- Sync #2 (immediately): 100% idempotent, 0 changes ---
        plan2 = plan_icloud_sync(str(folder), cfg, backend)
        assert plan2.has_changes is False
        assert plan2.already_in_sync == 3

        # --- Simulate user edits in iCloud Photos on iPhone/Mac: ---
        #   * Delete P1.ARW in Photos
        #   * Favorite P2.ARW in Photos
        #   * Also add a brand-new local file P4.ARW in Kestrel (never synced -> must IMPORT, not reject!)
        del backend.assets[p1_id]
        backend.set_favorites([p2_id], favorite=True)
        (folder / "P4.ARW").write_bytes(b"NEW-P4")
        # Give P4 a distinct capture time via monkeypatch wrapper
        orig_ct = sync_mod.get_capture_time
        monkeypatch.setattr(
            sync_mod,
            "get_capture_time",
            lambda p: datetime.fromtimestamp(t0 + 30) if os.path.basename(p) == "P4.ARW" else orig_ct(p),
        )

        # Dry-run preview shows exact 2-way diff!
        plan3 = plan_icloud_sync(str(folder), cfg, backend)
        assert [x["filename"] for x in plan3.to_import] == ["P4.ARW"]
        assert [x["filename"] for x in plan3.to_reject_in_kestrel] == ["P1.ARW"]
        assert [x["filename"] for x in plan3.favorites_to_kestrel] == ["P2.ARW"]

        # Apply with real-like reject & favorite callbacks
        rejected_calls: List[List[str]] = []
        fav_calls: List[List[str]] = []

        def fake_reject(root: str, names: List[str]):
            rejected_calls.append(list(names))
            rej_dir = Path(root) / "_KESTREL_Rejects"
            rej_dir.mkdir(exist_ok=True)
            for fn in names:
                os.replace(Path(root) / fn, rej_dir / fn)
                # Simulate companion JPEG move (just like Api.move_rejects_to_folder!)
                stem = os.path.splitext(fn)[0]
                jpg = Path(root) / f"{stem}.JPG"
                if jpg.exists():
                    os.replace(jpg, rej_dir / jpg.name)
            return {"success": True, "moved": list(names)}

        def fake_favs(root: str, names: List[str]):
            fav_calls.append(list(names))
            sd_path = Path(root) / ".kestrel" / "kestrel_scenedata.json"
            sd = json.loads(sd_path.read_text(encoding="utf-8"))
            for fn in names:
                sd.setdefault("images", {}).setdefault(fn, {})["favorite"] = True
                sd.setdefault("favorites", {})[fn] = True
            sd_path.write_text(json.dumps(sd), encoding="utf-8")
            return {"success": True, "updated": len(names)}

        res3 = apply_icloud_sync(
            str(folder),
            cfg,
            backend,
            reject_fn=fake_reject,
            update_favorites_fn=fake_favs,
        )
        assert res3["success"] is True
        assert res3["imported"] == 1
        assert res3["rejected_in_kestrel"] == 1
        assert res3["favorites_to_kestrel"] == 1
        assert res3["kestrel_changed"] is True
        assert rejected_calls == [["P1.ARW"]]
        assert fav_calls == [["P2.ARW"]]
        assert (folder / "_KESTREL_Rejects" / "P1.ARW").is_file()
        assert (folder / "_KESTREL_Rejects" / "P1.JPG").is_file()
        sd_after = load_scenedata(str(folder / ".kestrel"))
        assert sd_after["images"]["P2.ARW"]["favorite"] is True

        # --- Sync #4: Everything back in sync (0 changes)! ---
        plan4 = plan_icloud_sync(str(folder), cfg, backend)
        assert plan4.has_changes is False
        assert plan4.already_in_sync == 3  # P2.ARW, P3.JPG, P4.ARW


# ---------------------------------------------------------------------------
# 5. Bridge & settings persistence integration
# ---------------------------------------------------------------------------


class TestBridgeAndSettings:
    def test_settings_utils_persists_icloud_sync_options(self):
        from settings_utils import _sanitize_settings_payload

        sanitized = _sanitize_settings_payload(
            {
                "icloud_sync_format_mode": "raw_only",
                "icloud_sync_export_scope": "accepted",
                "icloud_sync_prune_rejects": False,
                "icloud_sync_two_way": True,
                "icloud_sync_album_mode": "custom",
                "icloud_sync_custom_album": "  Birding 2026  ",
            }
        )
        assert sanitized["icloud_sync_format_mode"] == "raw_only"
        assert sanitized["icloud_sync_export_scope"] == "accepted"
        assert sanitized["icloud_sync_prune_rejects"] is False
        assert sanitized["icloud_sync_two_way"] is True
        assert sanitized["icloud_sync_album_mode"] == "custom"
        assert sanitized["icloud_sync_custom_album"] == "Birding 2026"

        # Invalid enum values coerce safely to defaults
        bad = _sanitize_settings_payload(
            {
                "icloud_sync_format_mode": "bogus",
                "icloud_sync_export_scope": "bogus",
                "icloud_sync_album_mode": "bogus",
            }
        )
        assert bad["icloud_sync_format_mode"] == "prefer_arw"
        assert bad["icloud_sync_export_scope"] == "kept"
        assert bad["icloud_sync_album_mode"] == "folder"

    def test_api_bridge_preview_and_apply_with_fake_backend(self, tmp_path, monkeypatch):
        import api_bridge
        import icloud_photos_bridge

        t0 = 1_750_000_000.0
        folder = _build_folder(
            tmp_path,
            monkeypatch,
            kept_files=["IMG_100.ARW", "IMG_100.JPG"],
            timestamps={"IMG_100.ARW": t0, "IMG_100.JPG": t0},
        )
        saved_settings: Dict[str, object] = {}
        monkeypatch.setattr(icloud_photos_bridge, "load_persisted_settings", lambda: dict(saved_settings))
        monkeypatch.setattr(icloud_photos_bridge, "save_persisted_settings", lambda d: saved_settings.update(d))

        api = api_bridge.Api()
        api._icloud_backend = FakePhotosBackend()

        st = api.get_icloud_photos_status()
        assert st["success"] is True and st["supported"] is True and st["authorized"] is True

        prev = api.preview_icloud_photos_sync(
            str(folder), {"format_mode": "prefer_arw", "export_scope": "kept", "album_mode": "folder"}
        )
        assert prev["success"] is True
        assert prev["counts"]["to_import"] == 1
        assert prev["counts"]["skipped_paired_jpegs"] == 1
        assert saved_settings["icloud_sync_format_mode"] == "prefer_arw"

        res = api.apply_icloud_photos_sync(str(folder))
        assert res["success"] is True
        assert res["imported"] == 1
        assert res["imported_files"] == ["IMG_100.ARW"]


# ---------------------------------------------------------------------------
# 6. Global Workspace Batch Sync (fully-analyzed filter + single batched prune)
# ---------------------------------------------------------------------------


class TestWorkspaceBatchSync:
    def test_merge_date_ranges_collapses_overlapping_windows(self):
        # Two nearby trips + one distant trip -> 2 windows instead of 3
        day = 86400.0
        merged = merge_date_ranges([(10 * day, 11 * day), (12 * day, 13 * day), (60 * day, 61 * day)], pad_sec=2 * day)
        assert len(merged) == 2
        assert merged[0] == (8 * day, 15 * day)
        assert merged[1] == (58 * day, 63 * day)

    def test_batch_skips_unanalyzed_incomplete_and_errored_folders_and_batches_prunes(
        self, tmp_path, monkeypatch
    ):
        t0 = 1_750_000_000.0
        # Folder 1: fully analyzed (2 kept + 1 rejected ARW+JPEG pair)
        f_done1 = _build_folder(
            tmp_path,
            monkeypatch,
            kept_files=["D1_A.ARW", "D1_A.JPG", "D1_B.JPG"],
            reject_files=["D1_R.ARW", "D1_R.JPG"],
            timestamps={
                "D1_A.ARW": t0,
                "D1_A.JPG": t0,
                "D1_B.JPG": t0 + 10,
                "D1_R.ARW": t0 + 20,
                "D1_R.JPG": t0 + 20,
            },
            folder_name="2026-04-10",
        )
        # Folder 2: fully analyzed (1 kept + 1 rejected ARW)
        f_done2 = _build_folder(
            tmp_path,
            monkeypatch,
            kept_files=["D2_A.ARW"],
            reject_files=["D2_R.ARW"],
            timestamps={"D2_A.ARW": t0 + 86400, "D2_R.ARW": t0 + 86410},
            folder_name="2026-04-11",
        )
        # Folder 3: incomplete (2 images on disk, only 1 in CSV)
        f_partial = _build_folder(
            tmp_path,
            monkeypatch,
            kept_files=["P1.ARW"],
            timestamps={"P1.ARW": t0 + 172800},
            folder_name="2026-04-12-partial",
        )
        (f_partial / "P2.ARW").write_bytes(b"UNANALYZED")
        # Folder 4: has an Error row in CSV
        f_err = _build_folder(
            tmp_path,
            monkeypatch,
            kept_files=["E1.ARW"],
            timestamps={"E1.ARW": t0 + 259200},
            folder_name="2026-04-13-err",
        )
        save_database(
            pd.DataFrame([{"filename": "E1.ARW", "species": "Error", "quality": -1.0, "scene_count": 1}]),
            str(f_err / ".kestrel" / "kestrel_database.csv"),
        )
        # Folder 5: never analyzed (no .kestrel/)
        f_raw = tmp_path / "2026-04-14-raw"
        f_raw.mkdir()
        (f_raw / "RAW1.ARW").write_bytes(b"RAW")

        # Keep fake timestamps across all folders
        all_ts = {
            "D1_A.ARW": t0,
            "D1_A.JPG": t0,
            "D1_B.JPG": t0 + 10,
            "D1_R.ARW": t0 + 20,
            "D1_R.JPG": t0 + 20,
            "D2_A.ARW": t0 + 86400,
            "D2_R.ARW": t0 + 86410,
        }
        monkeypatch.setattr(
            sync_mod,
            "get_capture_time",
            lambda p: datetime.fromtimestamp(all_ts[os.path.basename(p)]) if os.path.basename(p) in all_ts else None,
        )
        from kestrel_analyzer import raw_jpeg_pair

        monkeypatch.setattr(
            raw_jpeg_pair,
            "read_pair_metadata",
            lambda p: raw_jpeg_pair.ImagePairMeta(
                capture_time=(
                    datetime.fromtimestamp(all_ts[os.path.basename(str(p))])
                    if os.path.basename(str(p)) in all_ts
                    else None
                ),
                make="SONY",
                model="ILCE-1",
                width=6000,
                height=4000,
            ),
        )

        # Pre-populate Photos with the rejected assets from BOTH fully-analyzed folders!
        backend = FakePhotosBackend(
            initial_assets=[
                PhotoAsset("ID-D1-R-RAW", ("D1_R.ARW",), creation_timestamp=t0 + 20),
                PhotoAsset("ID-D1-R-JPG", ("D1_R.JPG",), creation_timestamp=t0 + 20),
                PhotoAsset("ID-D2-R-RAW", ("D2_R.ARW",), creation_timestamp=t0 + 86410),
            ]
        )

        all_folders = [str(f_done1), str(f_done2), str(f_partial), str(f_err), str(f_raw)]
        cfg = SyncConfig(format_mode="prefer_arw", export_scope="kept", prune_rejects=True, two_way=True)

        batch_plan = plan_icloud_sync_batch(all_folders, cfg, backend)
        summary = batch_plan.to_summary_dict()
        assert summary["totals"]["eligible_folders"] == 2
        assert summary["totals"]["skipped_folders"] == 3
        assert summary["totals"]["to_import"] == 3  # D1_A.ARW, D1_B.JPG, D2_A.ARW (D1_A.JPG skipped!)
        assert summary["totals"]["to_prune_from_icloud"] == 3  # D1_R.ARW, D1_R.JPG, D2_R.ARW
        skip_reasons = {s["folder_name"]: s["reason"] for s in summary["skipped_folders"]}
        assert "incomplete" in skip_reasons["2026-04-12-partial"]
        assert "has_errors" in skip_reasons["2026-04-13-err"]
        assert skip_reasons["2026-04-14-raw"] == "not_analyzed"

        res = apply_icloud_sync_batch(all_folders, cfg, backend)
        assert res["success"] is True
        assert res["synced_folders"] == 2
        assert res["imported"] == 3
        assert res["pruned_from_icloud"] == 3
        # CRITICAL: All rejects across BOTH folders deleted in ONE single Photos batch!
        assert len(backend.delete_batches) == 1
        assert set(backend.delete_batches[0]) == {"ID-D1-R-RAW", "ID-D1-R-JPG", "ID-D2-R-RAW"}
        # Each folder got its own named album
        assert len(backend.albums["2026-04-10"]) == 2
        assert len(backend.albums["2026-04-11"]) == 1

        # Re-running batch preview immediately -> 0 changes!
        plan2 = plan_icloud_sync_batch(all_folders, cfg, backend)
        assert plan2.has_changes is False
        assert plan2.to_summary_dict()["totals"]["already_in_sync"] == 3

    def test_api_bridge_batch_preview_and_apply(self, tmp_path, monkeypatch):
        import api_bridge
        import icloud_photos_bridge

        t0 = 1_750_000_000.0
        f1 = _build_folder(
            tmp_path,
            monkeypatch,
            kept_files=["A1.ARW"],
            timestamps={"A1.ARW": t0},
            folder_name="2026-05-01",
        )
        f_unfin = tmp_path / "2026-05-02"
        f_unfin.mkdir()
        (f_unfin / "B1.ARW").write_bytes(b"RAW")

        saved_settings: Dict[str, object] = {}
        monkeypatch.setattr(icloud_photos_bridge, "load_persisted_settings", lambda: dict(saved_settings))
        monkeypatch.setattr(icloud_photos_bridge, "save_persisted_settings", lambda d: saved_settings.update(d))

        api = api_bridge.Api()
        api._icloud_backend = FakePhotosBackend()

        prev = api.preview_icloud_photos_sync_batch([str(f1), str(f_unfin)], {"format_mode": "prefer_arw"})
        assert prev["success"] is True
        assert prev["totals"]["eligible_folders"] == 1
        assert prev["totals"]["skipped_folders"] == 1
        assert prev["totals"]["to_import"] == 1

        res = api.apply_icloud_photos_sync_batch([str(f1), str(f_unfin)])
        assert res["success"] is True
        assert res["synced_folders"] == 1
        assert res["imported"] == 1


# ---------------------------------------------------------------------------
# 7. Photos.sqlite fast-path & timestamp pre-filtering unit tests
# ---------------------------------------------------------------------------


class TestPhotoKitSqliteFastPath:
    def _create_mock_photos_db(self, db_path: Path) -> None:
        import sqlite3

        epoch = sync_mod._APPLE_CORE_DATA_EPOCH
        con = sqlite3.connect(str(db_path))
        con.executescript(
            """
            CREATE TABLE ZADDITIONALASSETATTRIBUTES (
                Z_PK INTEGER PRIMARY KEY,
                ZORIGINALFILENAME TEXT
            );
            CREATE TABLE ZASSET (
                Z_PK INTEGER PRIMARY KEY,
                ZUUID TEXT,
                ZFILENAME TEXT,
                ZDATECREATED REAL,
                ZFAVORITE INTEGER,
                ZWIDTH INTEGER,
                ZHEIGHT INTEGER,
                ZTRASHEDSTATE INTEGER,
                ZKIND INTEGER,
                ZADDITIONALATTRIBUTES INTEGER
            );
            """
        )
        t0 = 1_750_000_000.0
        con.executemany(
            "INSERT INTO ZADDITIONALASSETATTRIBUTES (Z_PK, ZORIGINALFILENAME) VALUES (?, ?)",
            [
                (1, "DSC0001.ARW"),
                (2, "DSC0002.JPG"),
                (3, "TRASHED.ARW"),
                (4, "VIDEO.MOV"),
            ],
        )
        con.executemany(
            "INSERT INTO ZASSET VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (1, "UUID-AAA", "UUID-AAA.arw", t0 - epoch, 1, 6000, 4000, 0, 0, 1),
                (2, "UUID-BBB", "UUID-BBB.jpeg", (t0 + 86400.0) - epoch, 0, 4000, 3000, 0, 0, 2),
                # Trashed photo -> MUST be excluded
                (3, "UUID-TRASH", "UUID-TRASH.arw", t0 - epoch, 0, 6000, 4000, 1, 0, 3),
                # Video (ZKIND = 1) -> MUST be excluded
                (4, "UUID-VID", "UUID-VID.mov", t0 - epoch, 0, 1920, 1080, 0, 1, 4),
            ],
        )
        con.commit()
        con.close()

    def test_fetch_assets_sqlite_filters_trashed_videos_date_ranges_and_ids(self, tmp_path):
        db_path = tmp_path / "Photos Library.sqlite"
        self._create_mock_photos_db(db_path)
        backend = sync_mod.PhotoKitBackend(photos_sqlite_path=str(db_path))

        all_assets = backend._fetch_assets_sqlite()
        assert {a.local_id for a in all_assets} == {"UUID-AAA/L0/001", "UUID-BBB/L0/001"}
        by_id = {a.local_id: a for a in all_assets}
        a1 = by_id["UUID-AAA/L0/001"]
        assert a1.original_filenames == ("DSC0001.ARW", "UUID-AAA.arw")
        assert abs((a1.creation_timestamp or 0.0) - 1_750_000_000.0) < 1e-6
        assert a1.is_favorite is True
        assert (a1.pixel_width, a1.pixel_height) == (6000, 4000)

        # Date range query returns only matching window without duplicates across overlapping ranges
        t0 = 1_750_000_000.0
        ranged = backend._fetch_assets_sqlite(
            date_ranges=[(t0 - 10.0, t0 + 10.0), (t0 - 5.0, t0 + 5.0)]
        )
        assert [a.local_id for a in ranged] == ["UUID-AAA/L0/001"]

        # Local ID query accepts full localIdentifier or bare UUID
        by_ids = backend._fetch_assets_sqlite(local_ids=["UUID-BBB/L0/001", "UUID-TRASH/L0/001"])
        assert [a.local_id for a in by_ids] == ["UUID-BBB/L0/001"]

    def test_ts_near_any_binary_search_helper(self):
        targets = [100.0, 200.0, 500.0]
        assert sync_mod.PhotoKitBackend._ts_near_any(105.5, targets, tol=6.0) is True
        assert sync_mod.PhotoKitBackend._ts_near_any(94.1, targets, tol=6.0) is True
        assert sync_mod.PhotoKitBackend._ts_near_any(107.0, targets, tol=6.0) is False
        assert sync_mod.PhotoKitBackend._ts_near_any(None, targets, tol=6.0) is True
        assert sync_mod.PhotoKitBackend._ts_near_any(100.0, [], tol=6.0) is True

    def test_materialize_if_dataless_reads_only_when_flagged_or_forced(self, tmp_path, monkeypatch):
        f = tmp_path / "stub.jpg"
        f.write_bytes(b"hello world")

        # Normal local file (no SF_DATALESS bit) -> skipped unless force_read=True
        assert sync_mod._is_dataless_file(str(f)) is False
        assert sync_mod._materialize_if_dataless(str(f)) is False
        assert sync_mod._materialize_if_dataless(str(f), force_read=True) is True

        # Simulated SF_DATALESS file -> triggers read
        class _FakeStat:
            st_flags = sync_mod._SF_DATALESS

        monkeypatch.setattr(os, "lstat", lambda _p: _FakeStat())
        assert sync_mod._is_dataless_file(str(f)) is True
        assert sync_mod._materialize_if_dataless(str(f)) is True

    def test_progress_callbacks_and_bridge_progress_snapshot(self, tmp_path, monkeypatch):
        import api_bridge
        import icloud_photos_bridge

        t0 = 1_750_000_000.0
        f1 = _build_folder(
            tmp_path,
            monkeypatch,
            kept_files=["P1.ARW", "P2.ARW"],
            timestamps={"P1.ARW": t0, "P2.ARW": t0 + 10},
            folder_name="2026-06-01",
        )
        events: List[Dict[str, object]] = []
        backend = FakePhotosBackend()
        res = apply_icloud_sync_batch(
            [str(f1)],
            SyncConfig(format_mode="prefer_arw"),
            backend,
            progress_cb=lambda ev: events.append(dict(ev)),
        )
        assert res["success"] is True
        assert res["imported"] == 2
        phases = [e["phase"] for e in events]
        assert phases[0] == "planning"
        assert "importing" in phases
        assert phases[-1] == "done"
        assert events[-1]["percent"] == 100
        assert events[-1]["completed"] == 2
        assert events[-1]["total"] == 2

        # Verify bridge get_icloud_photos_sync_progress() works idle -> post-apply
        f2 = _build_folder(
            tmp_path,
            monkeypatch,
            kept_files=["Q1.ARW", "Q2.ARW"],
            timestamps={"Q1.ARW": t0 + 20, "Q2.ARW": t0 + 30},
            folder_name="2026-06-02",
        )
        saved_settings: Dict[str, object] = {}
        monkeypatch.setattr(icloud_photos_bridge, "load_persisted_settings", lambda: dict(saved_settings))
        monkeypatch.setattr(icloud_photos_bridge, "save_persisted_settings", lambda d: saved_settings.update(d))
        api = api_bridge.Api()
        api._icloud_backend = FakePhotosBackend()
        idle = api.get_icloud_photos_sync_progress()
        assert idle["success"] is True and idle["active"] is False and idle["phase"] == "idle"

        res2 = api.apply_icloud_photos_sync_batch([str(f2)], {"format_mode": "prefer_arw"})
        assert res2["success"] is True
        after = api.get_icloud_photos_sync_progress()
        assert after["success"] is True
        assert after["active"] is False
        assert after["phase"] == "done"
        assert after["percent"] == 100
        assert after["imported"] == 2



