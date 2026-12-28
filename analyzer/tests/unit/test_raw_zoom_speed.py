"""Unit tests for fast ARW click-and-hold zoom:
  * local HTTP /media/<token> URL serving (prefer_url=True) skipping base64 IPC
  * paired full-resolution JPEG fast path (~4 ms) at ~0 EV with EXIF orientation handling
  * LINEAR full-res demosaic & 4:2:0 JPEG encoding
  * frontend prefetch + pre-decode cache wiring
"""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
from unittest.mock import MagicMock, patch

import numpy as np
from PIL import Image
import pytest
import rawpy

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import api_bridge
import media_server
from kestrel_analyzer.raw_jpeg_pair import clear_metadata_cache


pytestmark = pytest.mark.unit


def _write_arw_header(path: Path, dt: str = "2022:10:29 13:30:45") -> Path:
    """Minimal valid little-endian TIFF/EXIF file (like Sony ARW header)."""
    ifd0_specs = [
        (0x010F, 2, b"SONY\x00"),
        (0x0110, 2, b"ILCE-7M3\x00"),
    ]
    exif_specs = [
        (0x9003, 2, dt.encode("ascii") + b"\x00"),
        (0xA002, 4, struct.pack("<I", 6000)),
        (0xA003, 4, struct.pack("<I", 4000)),
    ]

    def _pack_ifd(specs, start, extra=None):
        all_specs = list(specs)
        if extra is not None:
            all_specs.append((extra[0], 4, struct.pack("<I", extra[1])))
        all_specs.sort(key=lambda x: x[0])
        header_len = 2 + 12 * len(all_specs) + 4
        data_off = start + header_len
        entries, payload = bytearray(), bytearray()
        for tag, type_, raw in all_specs:
            count = len(raw) if type_ == 2 else 1
            if len(raw) <= 4:
                vf = raw.ljust(4, b"\x00")
            else:
                vf = struct.pack("<I", data_off + len(payload))
                payload.extend(raw)
                if len(payload) % 2:
                    payload.append(0)
            entries.extend(struct.pack("<HHI", tag, type_, count) + vf)
        blk = struct.pack("<H", len(all_specs)) + bytes(entries) + struct.pack("<I", 0) + bytes(payload)
        return blk, start + len(blk)

    _, exif_start = _pack_ifd(ifd0_specs, 8, extra=(0x8769, 0))
    ifd0, _ = _pack_ifd(ifd0_specs, 8, extra=(0x8769, exif_start))
    exif_blk, _ = _pack_ifd(exif_specs, exif_start)
    path.write_bytes(b"II" + struct.pack("<HI", 42, 8) + ifd0 + exif_blk)
    return path


def _write_jpg(path: Path, size=(3000, 2000), dt="2022:10:29 13:30:45", orientation=1) -> Path:
    img = Image.new("RGB", size, color=(80, 140, 200))
    exif = Image.Exif()
    exif[0x010F] = "SONY"
    exif[0x0110] = "ILCE-7M3"
    exif[0x0112] = orientation
    exif[0x0132] = dt
    sub = exif.get_ifd(0x8769)
    sub[0x9003] = dt
    img.save(path, format="JPEG", quality=85, exif=exif.tobytes())
    return path


@pytest.fixture(autouse=True)
def _clear_cache():
    clear_metadata_cache()
    yield
    clear_metadata_cache()


class TestReadRawFullOptimizations:
    def test_prefer_url_serves_via_media_server_without_base64(self, tmp_path):
        root = tmp_path / "shoot"
        root.mkdir()
        arw = root / "DSC0001.ARW"
        arw.write_bytes(b"\x00" * 32)

        rgb = np.full((64, 96, 3), 120, dtype=np.uint8)
        ok_raw = MagicMock()
        ok_raw.sizes = MagicMock(width=96, height=64, raw_width=96, raw_height=64, iwidth=96, iheight=64, flip=0)
        ok_raw.postprocess.return_value = rgb
        ok_raw.__enter__.return_value = ok_raw
        ok_raw.__exit__.return_value = False

        api = api_bridge.Api()
        with patch.object(rawpy, "imread", return_value=ok_raw):
            res = api.read_raw_full(arw.name, str(root), prefer_url=True)

        assert res["success"] is True
        assert res["url"].startswith(media_server.ROUTE_PREFIX)
        assert "data" not in res
        assert res["debug"]["served_via"] == "media_url"
        # Demosaic uses fast LINEAR algorithm
        _, call_kwargs = ok_raw.postprocess.call_args
        assert call_kwargs.get("demosaic_algorithm") == rawpy.DemosaicAlgorithm.LINEAR

        # Registered media token resolves to the cached JPEG on disk
        token = res["url"][len(media_server.ROUTE_PREFIX):]
        hit = media_server.lookup(token)
        assert hit is not None
        served_path, mime = hit
        assert mime == "image/jpeg"
        assert os.path.isfile(served_path)

        # Second call hits disk cache without calling rawpy at all
        with patch.object(rawpy, "imread", side_effect=AssertionError("should hit cache")):
            res2 = api.read_raw_full(arw.name, str(root), prefer_url=True)
        assert res2["success"] is True
        assert res2["debug"]["cache_hit"] is True
        assert res2["url"].startswith(media_server.ROUTE_PREFIX)

    def test_paired_full_res_jpeg_fast_path_at_zero_ev(self, tmp_path):
        root = tmp_path / "shoot"
        root.mkdir()
        arw = _write_arw_header(root / "DSC04337.ARW", dt="2022:10:29 13:30:45")
        jpg = _write_jpg(root / "DSC04337.jpg", size=(3000, 2000), dt="2022:10:29 13:30:44")

        api = api_bridge.Api()
        # At 0 EV, rawpy must NOT even be invoked!
        with patch.object(rawpy, "imread", side_effect=AssertionError("paired full-res JPEG should bypass rawpy")):
            res = api.read_raw_full(arw.name, str(root), exp_correction=0.0, prefer_url=True)

        assert res["success"] is True
        assert res["debug"]["paired_jpeg_fast_path"] == "DSC04337.jpg"
        token = res["url"][len(media_server.ROUTE_PREFIX):]
        served_path, _ = media_server.lookup(token)
        assert os.path.realpath(served_path) == os.path.realpath(str(jpg))

        # When EV shift is non-zero (+1.2 EV), must decode RAW instead of paired JPEG
        rgb = np.full((64, 96, 3), 180, dtype=np.uint8)
        ok_raw = MagicMock()
        ok_raw.sizes = MagicMock(width=96, height=64, raw_width=96, raw_height=64, iwidth=96, iheight=64, flip=0)
        ok_raw.postprocess.return_value = rgb
        ok_raw.__enter__.return_value = ok_raw
        ok_raw.__exit__.return_value = False
        with patch.object(rawpy, "imread", return_value=ok_raw):
            res_ev = api.read_raw_full(arw.name, str(root), exp_correction=1.2, prefer_url=True)
        assert res_ev["success"] is True
        assert "paired_jpeg_fast_path" not in res_ev["debug"]
        assert ok_raw.postprocess.called

    def test_paired_jpeg_fast_path_skips_mismatched_metadata_and_small_jpegs(self, tmp_path):
        root = tmp_path / "shoot"
        root.mkdir()
        # Mismatched capture time -> must NOT serve unrelated JPEG
        arw = _write_arw_header(root / "DSC09999.ARW", dt="2022:10:29 08:00:00")
        _write_jpg(root / "DSC09999.jpg", size=(3000, 2000), dt="2022:10:29 19:00:00")

        rgb = np.full((64, 96, 3), 100, dtype=np.uint8)
        ok_raw = MagicMock()
        ok_raw.sizes = MagicMock(width=96, height=64, raw_width=96, raw_height=64, iwidth=96, iheight=64, flip=0)
        ok_raw.postprocess.return_value = rgb
        ok_raw.__enter__.return_value = ok_raw
        ok_raw.__exit__.return_value = False

        api = api_bridge.Api()
        with patch.object(rawpy, "imread", return_value=ok_raw):
            res = api.read_raw_full(arw.name, str(root), exp_correction=0.0, prefer_url=True)
        assert res["success"] is True
        assert "paired_jpeg_fast_path" not in res["debug"]
        assert ok_raw.postprocess.called

    def test_paired_rotated_jpeg_transposes_upright(self, tmp_path):
        root = tmp_path / "shoot"
        root.mkdir()
        arw = _write_arw_header(root / "DSC04338.ARW", dt="2022:10:29 13:30:45")
        _write_jpg(root / "DSC04338.jpg", size=(3000, 2000), dt="2022:10:29 13:30:45", orientation=6)

        api = api_bridge.Api()
        with patch.object(rawpy, "imread", side_effect=AssertionError("should use paired JPEG")):
            res = api.read_raw_full(arw.name, str(root), exp_correction=0.0, prefer_url=True)
        assert res["success"] is True
        assert res["debug"]["jpeg_dimensions"] == {"width": 2000, "height": 3000}


class TestFrontendRawPrefetchWiring:
    def test_js_syntax_and_prefetch_symbols(self):
        analyzer = Path(__file__).resolve().parents[2]
        js_files = [
            analyzer / "js" / "scene-zoom.js",
            analyzer / "js" / "cull-stage.js",
            analyzer / "js" / "cull-mode.js",
            analyzer / "js" / "scene-dialog.js",
        ]
        node = shutil.which("node")
        if node:
            for p in js_files:
                proc = subprocess.run([node, "--check", str(p)], capture_output=True, text=True)
                assert proc.returncode == 0, f"{p.name}: {proc.stderr}"

        sz = (analyzer / "js" / "scene-zoom.js").read_text(encoding="utf-8")
        cs = (analyzer / "js" / "cull-stage.js").read_text(encoding="utf-8")
        sd = (analyzer / "js" / "scene-dialog.js").read_text(encoding="utf-8")
        assert "function scheduleSceneRawPrefetch" in sz
        assert "function getDecodedRawEntry" in sz
        assert "sceneRawPromises" in sz
        assert "scheduleSceneRawPrefetch(" in cs
        assert "getDecodedRawEntry(" in cs
        assert "scheduleSceneRawPrefetch(" in sd
