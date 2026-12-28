"""Unit tests for metadata-aware RAW+JPEG pairing across discovery, display,
drift detection, culling/rejects, favorites export, and XMP metadata writing.
"""
from __future__ import annotations

import csv
import io
import os
from pathlib import Path
import struct
import sys

from PIL import Image
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import api_bridge
import folder_diff
import folder_inspector
import metadata_writer
from kestrel_analyzer.config import select_camera_images
from kestrel_analyzer.raw_jpeg_pair import (
    ImagePairMeta,
    are_metadata_compatible,
    clear_metadata_cache,
    find_paired_jpegs_for_raw,
    merge_cull_decision,
    merge_paired_dataframe_rows,
    merge_paired_scenedata,
    read_pair_metadata,
    resolve_raw_jpeg_pairs,
)


pytestmark = pytest.mark.unit


# ---------------------------------------------------------------------------
# Minimal real TIFF (ARW-compatible) & JPEG EXIF file builders
# ---------------------------------------------------------------------------

def _build_tiff_bytes(
    *,
    make: str | None = "SONY",
    model: str | None = "ILCE-7M3",
    dt_original: str | None = "2022:10:29 13:30:45",
    width: int | None = 6000,
    height: int | None = 4000,
    exposure_time: tuple[int, int] | None = (1, 250),
    f_number: tuple[int, int] | None = (45, 10),
    iso: int | None = 125,
    focal_length: tuple[int, int] | None = (70, 1),
) -> bytes:
    """Build a minimal valid little-endian TIFF/EXIF file (like Sony ARW header)."""
    ifd0_specs: list[tuple[int, int, bytes]] = []
    exif_specs: list[tuple[int, int, bytes]] = []

    if make is not None:
        ifd0_specs.append((0x010F, 2, make.encode("ascii") + b"\x00"))
    if model is not None:
        ifd0_specs.append((0x0110, 2, model.encode("ascii") + b"\x00"))

    if dt_original is not None:
        exif_specs.append((0x9003, 2, dt_original.encode("ascii") + b"\x00"))
    if exposure_time is not None:
        exif_specs.append((0x829A, 5, struct.pack("<II", *exposure_time)))
    if f_number is not None:
        exif_specs.append((0x829D, 5, struct.pack("<II", *f_number)))
    if iso is not None:
        exif_specs.append((0x8827, 3, struct.pack("<H", iso)))
    if focal_length is not None:
        exif_specs.append((0x920A, 5, struct.pack("<II", *focal_length)))
    if width is not None:
        exif_specs.append((0xA002, 4, struct.pack("<I", width)))
    if height is not None:
        exif_specs.append((0xA003, 4, struct.pack("<I", height)))

    def _pack_ifd(specs: list[tuple[int, int, bytes]], start_offset: int, extra_ifd_ptr: tuple[int, int] | None = None) -> tuple[bytes, int]:
        all_specs = list(specs)
        if extra_ifd_ptr is not None:
            tag, ptr = extra_ifd_ptr
            all_specs.append((tag, 4, struct.pack("<I", ptr)))
        all_specs.sort(key=lambda x: x[0])

        header_len = 2 + 12 * len(all_specs) + 4
        data_offset = start_offset + header_len
        entries = bytearray()
        payload = bytearray()
        for tag, type_, raw in all_specs:
            count = len(raw) if type_ == 2 else 1
            if len(raw) <= 4:
                val_field = raw.ljust(4, b"\x00")
            else:
                val_field = struct.pack("<I", data_offset + len(payload))
                payload.extend(raw)
                if len(payload) % 2:
                    payload.append(0)
            entries.extend(struct.pack("<HHI", tag, type_, count) + val_field)
        block = struct.pack("<H", len(all_specs)) + bytes(entries) + struct.pack("<I", 0) + bytes(payload)
        return block, start_offset + len(block)

    # First pass to know IFD0 end so we can place ExifIFD right after IFD0.
    ifd0_start = 8
    placeholder_block, exif_start = _pack_ifd(ifd0_specs, ifd0_start, extra_ifd_ptr=(0x8769, 0))
    ifd0_block, actual_exif_start = _pack_ifd(ifd0_specs, ifd0_start, extra_ifd_ptr=(0x8769, exif_start))
    assert actual_exif_start == exif_start
    exif_block, _ = _pack_ifd(exif_specs, exif_start)
    return b"II" + struct.pack("<HI", 42, ifd0_start) + ifd0_block + exif_block


def _write_arw(path: Path, **exif_kwargs) -> Path:
    path.write_bytes(_build_tiff_bytes(**exif_kwargs))
    return path


def _write_jpg(
    path: Path,
    *,
    size: tuple[int, int] = (600, 400),
    make: str | None = "SONY",
    model: str | None = "ILCE-7M3",
    dt_original: str | None = "2022:10:29 13:30:45",
    exposure_time: tuple[int, int] | None = None,
    f_number: tuple[int, int] | None = None,
    iso: int | None = None,
    focal_length: tuple[int, int] | None = None,
) -> Path:
    img = Image.new("RGB", size, color=(60, 120, 180))
    exif = Image.Exif()
    if make is not None:
        exif[0x010F] = make
    if model is not None:
        exif[0x0110] = model
    if dt_original is not None:
        exif[0x0132] = dt_original
    sub = exif.get_ifd(0x8769)
    if dt_original is not None:
        sub[0x9003] = dt_original
    if exposure_time is not None:
        sub[0x829A] = exposure_time[0] / exposure_time[1]
    if f_number is not None:
        sub[0x829D] = f_number[0] / f_number[1]
    if iso is not None:
        sub[0x8827] = iso
    if focal_length is not None:
        sub[0x920A] = focal_length[0] / focal_length[1]
    img.save(path, format="JPEG", exif=exif.tobytes())
    return path


@pytest.fixture(autouse=True)
def _reset_meta_cache():
    clear_metadata_cache()
    yield
    clear_metadata_cache()


@pytest.fixture
def api():
    return api_bridge.Api()


# ---------------------------------------------------------------------------
# Metadata reading & compatibility rules
# ---------------------------------------------------------------------------

class TestPairMetadataAndCompatibility:
    def test_reads_arw_and_jpg_headers(self, tmp_path):
        arw = _write_arw(tmp_path / "DSC04562.ARW", dt_original="2022:10:29 13:30:45")
        jpg = _write_jpg(tmp_path / "DSC04562.jpg", dt_original="2022:10:29 13:30:44")

        rm = read_pair_metadata(arw)
        jm = read_pair_metadata(jpg)

        assert rm.make == "SONY" and rm.model == "ILCE-7M3"
        assert rm.width == 6000 and rm.height == 4000
        assert rm.iso == 125
        assert jm.make == "SONY" and jm.model == "ILCE-7M3"
        assert jm.width == 600 and jm.height == 400
        # 1-second rounding + missing exposure tags on preview JPEG -> compatible
        assert are_metadata_compatible(rm, jm) is True

    def test_rejects_mismatched_capture_time(self, tmp_path):
        arw = _write_arw(tmp_path / "DSC01000.ARW", dt_original="2022:10:29 13:30:45")
        jpg = _write_jpg(tmp_path / "DSC01000.jpg", dt_original="2022:10:29 13:45:00")
        assert are_metadata_compatible(read_pair_metadata(arw), read_pair_metadata(jpg)) is False

    def test_rejects_mismatched_camera_model(self, tmp_path):
        arw = _write_arw(tmp_path / "DSC01001.ARW", model="ILCE-7M3")
        jpg = _write_jpg(tmp_path / "DSC01001.jpg", model="ILCE-7M4")
        assert are_metadata_compatible(read_pair_metadata(arw), read_pair_metadata(jpg)) is False

    def test_rejects_mismatched_camera_make(self, tmp_path):
        arw = _write_arw(tmp_path / "DSC01002.ARW", make="SONY", model="ILCE-7M3")
        jpg = _write_jpg(tmp_path / "DSC01002.jpg", make="Canon", model="EOS R5")
        assert are_metadata_compatible(read_pair_metadata(arw), read_pair_metadata(jpg)) is False

    def test_accepts_normalized_make_and_model_prefix(self, tmp_path):
        arw = _write_arw(tmp_path / "IMG_001.ARW", make="Sony Corporation", model="ILCE-7M3")
        jpg = _write_jpg(tmp_path / "IMG_001.jpg", make="SONY", model="SONY ILCE-7M3")
        assert are_metadata_compatible(read_pair_metadata(arw), read_pair_metadata(jpg)) is True

    def test_rejects_heavily_cropped_aspect_ratio(self, tmp_path):
        arw = _write_arw(tmp_path / "DSC01003.ARW", width=6000, height=4000)  # 3:2
        jpg = _write_jpg(tmp_path / "DSC01003.jpg", size=(600, 600))         # 1:1
        assert are_metadata_compatible(read_pair_metadata(arw), read_pair_metadata(jpg)) is False

    def test_accepts_rotated_same_aspect_ratio(self, tmp_path):
        arw = _write_arw(tmp_path / "DSC01004.ARW", width=6000, height=4000)
        jpg = _write_jpg(tmp_path / "DSC01004.jpg", size=(400, 600))  # portrait rotation
        assert are_metadata_compatible(read_pair_metadata(arw), read_pair_metadata(jpg)) is True

    def test_rejects_conflicting_exposure_settings(self, tmp_path):
        arw = _write_arw(tmp_path / "DSC01005.ARW", iso=100, focal_length=(600, 1))
        jpg = _write_jpg(tmp_path / "DSC01005.jpg", iso=3200, focal_length=(24, 1))
        assert are_metadata_compatible(read_pair_metadata(arw), read_pair_metadata(jpg)) is False

    def test_allows_exact_hour_timezone_shift_only_with_corroboration(self, tmp_path):
        # 5-hour UTC vs EST shift with identical model + exposure -> compatible
        arw = _write_arw(
            tmp_path / "DSC01006.ARW",
            dt_original="2022:10:29 13:30:45",
            exposure_time=(1, 1000),
            f_number=(63, 10),
            iso=640,
            focal_length=(600, 1),
        )
        jpg_corroborated = _write_jpg(
            tmp_path / "DSC01006.jpg",
            dt_original="2022:10:29 18:30:45",
            exposure_time=(1, 1000),
            f_number=(63, 10),
            iso=640,
            focal_length=(600, 1),
        )
        assert are_metadata_compatible(
            read_pair_metadata(arw), read_pair_metadata(jpg_corroborated)
        ) is True

        # Same 5-hour shift WITHOUT exposure corroboration -> NOT paired
        jpg_bare = _write_jpg(
            tmp_path / "DSC01006_bare.jpg",
            dt_original="2022:10:29 18:30:45",
        )
        assert are_metadata_compatible(
            read_pair_metadata(arw), read_pair_metadata(jpg_bare)
        ) is False


# ---------------------------------------------------------------------------
# Discovery & folder inspection
# ---------------------------------------------------------------------------

class TestDiscoveryAndInspection:
    def test_matching_pair_only_selects_arw(self, tmp_path):
        _write_arw(tmp_path / "DSC04337.ARW", dt_original="2022:10:29 12:37:16")
        _write_jpg(tmp_path / "DSC04337.jpg", dt_original="2022:10:29 12:37:16")
        _write_jpg(tmp_path / "DSC04338.jpg", dt_original="2022:10:29 12:37:20")

        selected = select_camera_images(os.listdir(tmp_path), folder=tmp_path)
        assert set(selected) == {"DSC04337.ARW", "DSC04338.jpg"}
        assert folder_inspector.list_images_in_folder(str(tmp_path)) == [
            "DSC04337.ARW",
            "DSC04338.jpg",
        ]

    def test_mismatched_same_stem_keeps_both_independent(self, tmp_path):
        """Camera counter wrap / unrelated photo with same name must NOT drop the JPEG."""
        _write_arw(tmp_path / "DSC01234.ARW", dt_original="2022:10:29 08:00:00")
        _write_jpg(tmp_path / "DSC01234.jpg", dt_original="2022:10:29 17:30:00")

        selected = folder_inspector.list_images_in_folder(str(tmp_path))
        assert selected == ["DSC01234.ARW", "DSC01234.jpg"]
        info = folder_inspector.inspect_folder(str(tmp_path))
        assert info["total"] == 2

    def test_copy_suffix_pair_combines_only_with_exif_confirmation(self, tmp_path):
        # Matching EXIF: DSC05086(1).ARW <-> DSC05086.jpg -> combined
        _write_arw(tmp_path / "DSC05086(1).ARW", dt_original="2023:04:08 16:21:07")
        _write_jpg(tmp_path / "DSC05086.jpg", dt_original="2023:04:08 16:21:06")
        # Headerless copy-suffix pair -> NOT combined (no EXIF confirmation)
        (tmp_path / "DSC09999(1).ARW").write_bytes(b"\x00" * 64)
        (tmp_path / "DSC09999.jpg").write_bytes(b"\x00" * 64)

        selected = folder_inspector.list_images_in_folder(str(tmp_path))
        assert selected == ["DSC05086(1).ARW", "DSC09999(1).ARW", "DSC09999.jpg"]


# ---------------------------------------------------------------------------
# Display (read_kestrel_csv / write_kestrel_csv) & folder_diff
# ---------------------------------------------------------------------------

class TestDisplayAndDrift:
    def _make_csv(self, folder: Path, filenames: list[str]) -> Path:
        kdir = folder / ".kestrel"
        kdir.mkdir(exist_ok=True)
        csv_path = kdir / "kestrel_database.csv"
        lines = ["filename,species,rating,culled"]
        for fn in filenames:
            lines.append(f"{fn},Bald Eagle,4,accept")
        csv_path.write_text("\r\n".join(lines) + "\r\n", encoding="utf-8")
        return csv_path

    def test_read_csv_hides_paired_jpeg_when_arw_present(self, api, tmp_path):
        _write_arw(tmp_path / "DSC05086(1).ARW", dt_original="2023:04:08 16:21:07")
        _write_jpg(tmp_path / "DSC05086.jpg", dt_original="2023:04:08 16:21:06")
        # Mismatched same-stem pair must BOTH remain displayed
        _write_arw(tmp_path / "DSC02000.ARW", dt_original="2023:04:08 08:00:00")
        _write_jpg(tmp_path / "DSC02000.jpg", dt_original="2023:04:08 18:00:00")

        self._make_csv(
            tmp_path,
            ["DSC05086(1).ARW", "DSC05086.jpg", "DSC02000.ARW", "DSC02000.jpg"],
        )

        res = api.read_kestrel_csv(str(tmp_path))
        assert res["success"] is True
        rows = list(csv.DictReader(io.StringIO(res["data"])))
        shown = [r["filename"] for r in rows]
        assert shown == ["DSC05086(1).ARW", "DSC02000.ARW", "DSC02000.jpg"]

        # Saving back from the UI must NOT resurrect the hidden paired JPEG row
        wres = api.write_kestrel_csv(str(tmp_path), res["data"])
        assert wres["success"] is True
        on_disk_rows = list(
            csv.DictReader((tmp_path / ".kestrel" / "kestrel_database.csv").open(encoding="utf-8-sig"))
        )
        assert [r["filename"] for r in on_disk_rows] == [
            "DSC05086(1).ARW",
            "DSC02000.ARW",
            "DSC02000.jpg",
        ]

    def test_folder_diff_does_not_flag_superseded_paired_jpeg_as_missing(self, tmp_path):
        _write_arw(tmp_path / "DSC05086(1).ARW", dt_original="2023:04:08 16:21:07")
        _write_jpg(tmp_path / "DSC05086.jpg", dt_original="2023:04:08 16:21:06")
        self._make_csv(tmp_path, ["DSC05086(1).ARW", "DSC05086.jpg"])

        diff = folder_diff.compute_folder_diff(str(tmp_path), scan_subfolders=False)
        assert diff["scan_status"] == "ok"
        assert diff["missing"] == []
        assert diff["new"] == []
        assert diff["has_drift"] is False


# ---------------------------------------------------------------------------
# Downstream actions: reject / undo / favorites copy & move / XMP metadata
# ---------------------------------------------------------------------------

class TestDownstreamActionsFollowARW:
    def test_reject_and_undo_follow_paired_jpeg_and_skip_mismatched_jpeg(self, api, tmp_path):
        # Matching exact-stem pair
        _write_arw(tmp_path / "DSC04337.ARW", dt_original="2022:10:29 12:37:16")
        _write_jpg(tmp_path / "DSC04337.jpg", dt_original="2022:10:29 12:37:16")
        # Matching copy-suffix pair with its own XMP
        _write_arw(tmp_path / "DSC05086(1).ARW", dt_original="2023:04:08 16:21:07")
        _write_jpg(tmp_path / "DSC05086.jpg", dt_original="2023:04:08 16:21:06")
        (tmp_path / "DSC05086.xmp").write_text("<xmp/>", encoding="utf-8")
        # Mismatched same-stem pair (different shoot time -> unrelated!)
        _write_arw(tmp_path / "DSC07777.ARW", dt_original="2022:10:29 09:00:00")
        _write_jpg(tmp_path / "DSC07777.jpg", dt_original="2022:10:29 19:00:00")

        mv = api.move_rejects_to_folder(
            str(tmp_path), ["DSC04337.ARW", "DSC05086(1).ARW", "DSC07777.ARW"]
        )
        assert mv["success"] is True and mv["all_moved"] is True

        rej = tmp_path / "_KESTREL_Rejects"
        # Paired JPEGs moved with their ARWs
        assert (rej / "DSC04337.ARW").exists()
        assert (rej / "DSC04337.jpg").exists()
        assert not (tmp_path / "DSC04337.jpg").exists()

        assert (rej / "DSC05086(1).ARW").exists()
        assert (rej / "DSC05086.jpg").exists()
        assert (rej / "DSC05086.xmp").exists()
        assert not (tmp_path / "DSC05086.jpg").exists()

        # Unrelated same-stem JPEG was NOT swept into rejects!
        assert (rej / "DSC07777.ARW").exists()
        assert not (rej / "DSC07777.jpg").exists()
        assert (tmp_path / "DSC07777.jpg").exists()

        # Undo restores both ARWs and their paired JPEGs back to root
        undo = api.undo_reject_move(str(tmp_path), ["DSC04337.ARW", "DSC05086(1).ARW"])
        assert undo["success"] is True and undo["all_restored"] is True
        assert (tmp_path / "DSC04337.ARW").exists()
        assert (tmp_path / "DSC04337.jpg").exists()
        assert (tmp_path / "DSC05086(1).ARW").exists()
        assert (tmp_path / "DSC05086.jpg").exists()
        assert (tmp_path / "DSC05086.xmp").exists()

    def test_favorites_copy_and_move_follow_paired_jpeg_only(self, api, tmp_path):
        src = tmp_path / "shoot"
        dst = tmp_path / "keepers"
        src.mkdir()
        dst.mkdir()

        _write_arw(src / "DSC04337.ARW", dt_original="2022:10:29 12:37:16")
        _write_jpg(src / "DSC04337.jpg", dt_original="2022:10:29 12:37:16")
        _write_arw(src / "DSC05086(1).ARW", dt_original="2023:04:08 16:21:07")
        _write_jpg(src / "DSC05086.jpg", dt_original="2023:04:08 16:21:06")
        _write_arw(src / "DSC07777.ARW", dt_original="2022:10:29 09:00:00")
        _write_jpg(src / "DSC07777.jpg", dt_original="2022:10:29 19:00:00")

        res = api.copy_favorites_to_folder(
            str(src), ["DSC04337.ARW", "DSC05086(1).ARW", "DSC07777.ARW"], str(dst), move=False
        )
        assert res["success"] is True
        copied = sorted(p.name for p in dst.iterdir())
        assert copied == [
            "DSC04337.ARW",
            "DSC04337.jpg",
            "DSC05086(1).ARW",
            "DSC05086.jpg",
            "DSC07777.ARW",
        ]
        # Mismatched DSC07777.jpg stayed behind!
        assert not (dst / "DSC07777.jpg").exists()

    def test_write_xmp_propagates_to_paired_jpeg(self, tmp_path, monkeypatch):
        _write_arw(tmp_path / "DSC04337.ARW", dt_original="2022:10:29 12:37:16")
        _write_jpg(tmp_path / "DSC04337.jpg", dt_original="2022:10:29 12:37:16")
        _write_arw(tmp_path / "DSC05086(1).ARW", dt_original="2023:04:08 16:21:07")
        _write_jpg(tmp_path / "DSC05086.jpg", dt_original="2023:04:08 16:21:06")
        _write_arw(tmp_path / "DSC07777.ARW", dt_original="2022:10:29 09:00:00")
        _write_jpg(tmp_path / "DSC07777.jpg", dt_original="2022:10:29 19:00:00")

        embedded_calls: list[str] = []

        def fake_embed(jpeg_path, **kwargs):
            embedded_calls.append(os.path.basename(jpeg_path))

        monkeypatch.setattr(metadata_writer, "_embed_xmp_in_jpeg", fake_embed)

        res = metadata_writer.write_xmp_metadata(
            str(tmp_path),
            [
                {"filename": "DSC04337.ARW", "rating": 5, "culled": "accept", "culled_origin": "manual"},
                {"filename": "DSC05086(1).ARW", "rating": 4, "culled": "accept", "culled_origin": "manual"},
                {"filename": "DSC07777.ARW", "rating": 2, "culled": "reject", "culled_origin": "manual"},
            ],
            embed_jpeg=True,
        )
        assert res["success"] is True
        # Sidecar written for all 3 ARWs + different-stem paired DSC05086.jpg
        assert (tmp_path / "DSC04337.xmp").exists()
        assert (tmp_path / "DSC05086(1).xmp").exists()
        assert (tmp_path / "DSC05086.xmp").exists()
        assert (tmp_path / "DSC07777.xmp").exists()
        # Embedded into the two paired JPEGs only — NOT the mismatched DSC07777.jpg
        assert sorted(embedded_calls) == ["DSC04337.jpg", "DSC05086.jpg"]
        assert res["embedded"] == 2


# ---------------------------------------------------------------------------
# Auto-keep merge for previously analyzed folders with differing RAW/JPEG tags
# ---------------------------------------------------------------------------

class TestAutoKeepTagMerge:
    def test_merge_cull_decision_auto_keeps_when_either_accepted(self):
        # JPEG accepted + RAW rejected -> auto-keep accept (JPEG origin)
        assert merge_cull_decision("reject", "manual", "accept", "verified") == ("accept", "verified")
        assert merge_cull_decision("reject", "auto", "accept", "auto") == ("accept", "auto")
        # RAW accepted + JPEG rejected -> auto-keep accept (RAW origin)
        assert merge_cull_decision("accept", "manual", "reject", "manual") == ("accept", "manual")
        # One untagged + other accepted -> auto-keep accept
        assert merge_cull_decision("", "", "accept", "manual") == ("accept", "manual")
        assert merge_cull_decision("accept", "verified", "", "") == ("accept", "verified")
        # Both accepted -> strongest origin wins (manual > verified > auto)
        assert merge_cull_decision("accept", "verified", "accept", "manual") == ("accept", "manual")
        # Both rejected -> reject with strongest origin (manual > verified > auto)
        assert merge_cull_decision("reject", "auto", "reject", "manual") == ("reject", "manual")
        # Only ONE side rejected and the other unreviewed -> do NOT auto-reject!
        assert merge_cull_decision("", "", "reject", "verified") == ("", "")
        assert merge_cull_decision("reject", "manual", "", "") == ("", "")
        # Both untagged
        assert merge_cull_decision("", "", "", "") == ("", "")

    def test_read_csv_merges_auto_keep_favorite_and_rating_from_paired_jpeg(self, api, tmp_path):
        import json

        # Pair 1: ARW rejected, JPEG accepted + favorited + 5-star in scenedata
        _write_arw(tmp_path / "DSC04001.ARW", dt_original="2023:04:08 10:00:01")
        _write_jpg(tmp_path / "DSC04001.jpg", dt_original="2023:04:08 10:00:01")
        # Pair 2: ARW accepted (manual), JPEG rejected
        _write_arw(tmp_path / "DSC04002(1).ARW", dt_original="2023:04:08 10:01:01")
        _write_jpg(tmp_path / "DSC04002.jpg", dt_original="2023:04:08 10:01:00")
        # Pair 3: Both rejected
        _write_arw(tmp_path / "DSC04003.ARW", dt_original="2023:04:08 10:02:01")
        _write_jpg(tmp_path / "DSC04003.jpg", dt_original="2023:04:08 10:02:01")

        kdir = tmp_path / ".kestrel"
        kdir.mkdir()
        (kdir / "kestrel_database.csv").write_text(
            "\r\n".join([
                "filename,species,culled,culled_origin,favorite,best",
                "DSC04001.ARW,Bald Eagle,reject,manual,,",
                "DSC04001.jpg,Bald Eagle,accept,verified,1,1",
                "DSC04002(1).ARW,Osprey,accept,manual,,",
                "DSC04002.jpg,Osprey,reject,manual,,",
                "DSC04003.ARW,Crow,reject,auto,,",
                "DSC04003.jpg,Crow,reject,manual,,",
            ]) + "\r\n",
            encoding="utf-8",
        )
        (kdir / "kestrel_scenedata.json").write_text(
            json.dumps({
                "version": "2.0",
                "image_ratings": {
                    "DSC04001.ARW": 2,
                    "DSC04001.jpg": 5,
                    "DSC04002.jpg": 4,
                },
                "scenes": {
                    "1": {"scene_id": "1", "image_filenames": ["DSC04001.ARW", "DSC04001.jpg"]},
                    "2": {"scene_id": "2", "image_filenames": ["DSC04002(1).ARW"]},
                    "3": {"scene_id": "3", "image_filenames": ["DSC04002.jpg"]},
                },
            }),
            encoding="utf-8",
        )

        res = api.read_kestrel_csv(str(tmp_path))
        assert res["success"] is True
        by_name = {r["filename"]: r for r in csv.DictReader(io.StringIO(res["data"]))}
        assert sorted(by_name.keys()) == ["DSC04001.ARW", "DSC04002(1).ARW", "DSC04003.ARW"]

        # Pair 1: JPEG's accept + favorite + best win over ARW's reject
        assert by_name["DSC04001.ARW"]["culled"] == "accept"
        assert by_name["DSC04001.ARW"]["culled_origin"] == "verified"
        assert by_name["DSC04001.ARW"]["favorite"] == "1"
        assert by_name["DSC04001.ARW"]["best"] == "1"

        # Pair 2: ARW's accept wins over JPEG's reject
        assert by_name["DSC04002(1).ARW"]["culled"] == "accept"
        assert by_name["DSC04002(1).ARW"]["culled_origin"] == "manual"

        # Pair 3: Both rejected -> reject with strongest origin (manual)
        assert by_name["DSC04003.ARW"]["culled"] == "reject"
        assert by_name["DSC04003.ARW"]["culled_origin"] == "manual"

        # Scenedata: higher rating (5) carried onto DSC04001.ARW, rating 4 carried onto DSC04002(1).ARW,
        # paired JPEG entries removed from scenes and empty duplicate scene dropped.
        sd_res = api.read_kestrel_scenedata(str(tmp_path))
        assert sd_res["success"] is True
        sd = sd_res["data"]
        assert sd["image_ratings"]["DSC04001.ARW"] == 5
        assert sd["image_ratings"]["DSC04002(1).ARW"] == 4
        assert "DSC04001.jpg" not in sd["image_ratings"]
        assert "DSC04002.jpg" not in sd["image_ratings"]
        assert sd["scenes"]["1"]["image_filenames"] == ["DSC04001.ARW"]
        assert "3" not in sd["scenes"]

        # Writing scenedata back from UI must NOT resurrect hidden paired JPEGs
        w_sd = api.write_kestrel_scenedata(str(tmp_path), sd)
        assert w_sd["success"] is True
        saved_sd = json.loads((kdir / "kestrel_scenedata.json").read_text(encoding="utf-8"))
        assert "3" not in saved_sd["scenes"]
        assert saved_sd["scenes"]["1"]["image_filenames"] == ["DSC04001.ARW"]

    def test_zero_reanalyze_promotion_when_jpeg_analyzed_before_arw_arrives(self, api, tmp_path):
        import json
        import numpy as np
        from kestrel_analyzer.embedding_store import EmbeddingStore, load_embeddings

        # Pair 1: JPEG was accepted + favorited; ARW arrives later -> promote as accept, no re-analysis
        arw1 = _write_arw(tmp_path / "DSC05086(1).ARW", dt_original="2023:04:08 16:21:07")
        _write_jpg(tmp_path / "DSC05086.jpg", dt_original="2023:04:08 16:21:06")
        # Pair 2: JPEG was rejected (not moved), ARW never reviewed -> promote with culled='' (don't reject!)
        arw2 = _write_arw(tmp_path / "DSC05087.ARW", dt_original="2023:04:08 16:22:07")
        _write_jpg(tmp_path / "DSC05087.jpg", dt_original="2023:04:08 16:22:07")

        kdir = tmp_path / ".kestrel"
        kdir.mkdir()
        (kdir / "kestrel_database.csv").write_text(
            "\r\n".join([
                "filename,species,quality,file_size,culled,culled_origin,favorite,best",
                "DSC05086.jpg,Eurasian Eagle-Owl,0.92,1234,accept,manual,1,",
                "DSC05087.jpg,Bald Eagle,0.41,1234,reject,manual,,",
            ]) + "\r\n",
            encoding="utf-8",
        )
        (kdir / "kestrel_scenedata.json").write_text(
            json.dumps({
                "version": "2.0",
                "image_ratings": {"DSC05086.jpg": 5},
                "scenes": {"1": {"scene_id": "1", "image_filenames": ["DSC05086.jpg", "DSC05087.jpg"]}},
            }),
            encoding="utf-8",
        )

        # Folder inspector counts both ARWs as ALREADY processed (zero re-analysis!)
        info = folder_inspector.inspect_folder(str(tmp_path))
        assert info["total"] == 2
        assert info["processed"] == 2

        # Folder diff sees zero missing and zero unanalyzed new files
        diff = folder_diff.compute_folder_diff(str(tmp_path), scan_subfolders=False)
        assert diff["missing"] == []
        assert diff["new"] == []
        assert diff["has_drift"] is False

        # read_kestrel_csv promotes both JPEG rows in-place to the ARWs
        res = api.read_kestrel_csv(str(tmp_path))
        assert res["success"] is True
        by_name = {r["filename"]: r for r in csv.DictReader(io.StringIO(res["data"]))}
        assert sorted(by_name.keys()) == ["DSC05086(1).ARW", "DSC05087.ARW"]
        assert by_name["DSC05086(1).ARW"]["species"] == "Eurasian Eagle-Owl"
        assert by_name["DSC05086(1).ARW"]["file_size"] == str(arw1.stat().st_size)
        assert by_name["DSC05086(1).ARW"]["culled"] == "accept"
        assert by_name["DSC05086(1).ARW"]["culled_origin"] == "manual"
        assert by_name["DSC05086(1).ARW"]["favorite"] == "1"
        # Single-sided reject cleared on promotion (cannot have rejected both yet!)
        assert by_name["DSC05087.ARW"]["file_size"] == str(arw2.stat().st_size)
        assert by_name["DSC05087.ARW"]["culled"] == ""
        assert by_name["DSC05087.ARW"]["culled_origin"] == ""

        # read_kestrel_scenedata promotes ratings & scenes to ARWs
        sd = api.read_kestrel_scenedata(str(tmp_path))["data"]
        assert sd["image_ratings"] == {"DSC05086(1).ARW": 5}
        assert sd["scenes"]["1"]["image_filenames"] == ["DSC05086(1).ARW", "DSC05087.ARW"]

        # EmbeddingStore.rename preserves vectors under promoted ARW filename
        store = EmbeddingStore(str(kdir), model="test-model", dim=4)
        vec = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        store.put("DSC05086.jpg", {0: vec})
        store.rename({"DSC05086.jpg": "DSC05086(1).ARW"})
        keys, mat, _ = load_embeddings(str(kdir), model="test-model", dim=4)
        assert keys == [("DSC05086(1).ARW", 0)]
        assert np.allclose(mat[0], vec, atol=1e-3)

