"""Exhaustive unit, concurrency, determinism, and fault-injection tests for
Apple Silicon pipeline & RAW metering optimizations.

Covers:
1. Fast RAW metering, strided percentile accuracy, and fused uint16->uint8 sRGB LUT.
2. SAM-HQ low-res 2-output decoder reconstruction, SIMD _get_bounding_box parity,
   precomputed SAM/detector inputs, and duplicate-bbox elimination.
3. RAM- and core-aware effective decode worker scaling & env overrides.
4. 2-stage async ANE/GPU pipeline determinism, strict file ordering, disk-visibility
   before callbacks, true stage overlap, pause/resume, mid-run cancellation, resume
   after partial run, session-dead GPU->CPU fallback without races, fault injection
   across every stage (decode, Stage A, Stage B, background SigLIP, async JPEG crop
   writer), consecutive-error stopping, and multi-folder pipeline reuse with zero
   thread leaks.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from kestrel_analyzer.database import load_database
from kestrel_analyzer.exposure_compensation import (
    _get_srgb_lut,
    _metered_srgb_from_u16,
    build_metered_detection_image,
    compute_global_meter_scale,
    compute_stops_numpy_solver,
    linear_to_srgb_u8,
)
from kestrel_analyzer.ml.provider_coordinator import ProviderCoordinator, ProviderState, ResilienceConfig
from kestrel_analyzer.ml.speciesnet_sam_hq import DetectorSAMHQWrapper, OnnxSamPredictor
from kestrel_analyzer import pipeline as pipeline_mod
from kestrel_analyzer.pipeline import AnalysisPipeline, _build_thumbnail_and_jpeg

pytestmark = [
    pytest.mark.unit,
    pytest.mark.filterwarnings("ignore:datetime.datetime.utcnow:DeprecationWarning"),
]


# ============================================================================
# 1. Exposure compensation & fused LUT accuracy / edge cases
# ============================================================================


class TestExposureOptimizations:
    def test_linear_to_srgb_u8_matches_reference_across_full_range_and_edges(self):
        lut = _get_srgb_lut()
        xs = np.linspace(0.0, 1.0, 65536, dtype=np.float32)
        ref = lut[np.clip((xs * 65535.0 + 0.5).astype(np.int32), 0, 65535).astype(np.uint16)]
        got = linear_to_srgb_u8(xs)
        assert got.dtype == np.uint8
        assert np.array_equal(got, ref)

        # Edge values: negative, >1, +/-inf, NaN
        edges = np.array([-10.0, -0.001, 0.0, 0.5, 1.0, 1.5, np.inf, -np.inf, np.nan], dtype=np.float32)
        out = linear_to_srgb_u8(edges)
        assert out.dtype == np.uint8
        assert out[0] == 0 and out[1] == 0 and out[2] == 0
        assert out[4] == 255 and out[5] == 255 and out[6] == 255
        assert out[7] == 0 and out[8] == 0

        # Empty array preserves shape
        empty = np.empty((0, 3), dtype=np.float32)
        out_empty = linear_to_srgb_u8(empty)
        assert out_empty.shape == (0, 3) and out_empty.dtype == np.uint8

    @pytest.mark.parametrize("meter_scale", [0.25, 0.5, 1.0, 1.73, 3.5, 8.0])
    def test_fused_u16_metered_lut_matches_float_pipeline(self, meter_scale):
        rng = np.random.default_rng(1234)
        u16 = rng.integers(0, 65536, size=(128, 128, 3), dtype=np.uint16)
        # Include exact boundary values 0 and 65535
        u16[0, 0, :] = 0
        u16[0, 1, :] = 65535

        ref = linear_to_srgb_u8(np.clip((u16.astype(np.float32) / 65535.0) * meter_scale, 0.0, 1.0))
        got = _metered_srgb_from_u16(u16, meter_scale)
        assert got.dtype == np.uint8 and got.shape == u16.shape
        max_diff = int(np.max(np.abs(got.astype(np.int16) - ref.astype(np.int16))))
        assert max_diff <= 1, f"meter_scale={meter_scale} max_diff={max_diff}"

    @pytest.mark.parametrize("hw", [(64, 64), (1200, 1600), (3500, 4000)])
    def test_global_meter_scale_matches_full_res_on_small_medium_and_large_frames(self, hw):
        h, w = hw
        # Smooth realistic gradient with deterministic texture
        y = np.linspace(0.02, 0.65, h, dtype=np.float32)[:, None]
        x = np.linspace(0.01, 0.35, w, dtype=np.float32)[None, :]
        img = np.stack([y * 0.8 + x * 0.2, y * 0.6 + x * 0.4, y * 0.4 + x * 0.6], axis=-1)

        got_scale, dbg = compute_global_meter_scale(img)
        # Reference unstrided calculation
        lum_ref = 0.2126 * img[..., 0] + 0.7152 * img[..., 1] + 0.0722 * img[..., 2]
        p50, p90, p98 = [float(v) for v in np.percentile(lum_ref, [50, 90, 98])]
        eps = 1e-4
        ref_scale = float(np.clip(min(0.33 / max(p50, eps), 0.72 / max(p90, eps), 0.90 / max(p98, eps)), 0.25, 8.0))

        tol = 1e-6 if h * w <= 1_000_000 else 0.005
        assert abs(got_scale - ref_scale) <= tol, f"hw={hw}: got={got_scale}, ref={ref_scale}"
        assert 0.25 <= dbg["meter_scale"] <= 8.0

    def test_build_metered_detection_image_u16_fast_path_and_fallbacks(self):
        rng = np.random.default_rng(7)
        u16 = rng.integers(1000, 20000, size=(64, 96, 3), dtype=np.uint16)

        class _GoodRaw:
            def postprocess(self, **kw):
                assert kw["output_bps"] == 16 and kw["gamma"] == (1, 1) and kw["no_auto_bright"] is True
                return u16

        m8, scale, dbg, lin = build_metered_detection_image(_GoodRaw())
        assert m8 is not None and m8.dtype == np.uint8 and m8.shape == u16.shape
        assert lin is not None and lin.dtype == np.float32 and lin.shape == u16.shape
        assert 0.25 <= scale <= 8.0 and "error" not in dbg
        assert float(lin.min()) >= 0.0 and float(lin.max()) <= 1.0

        # Camera WB failure falls back to default WB
        calls = []

        class _NoCamWBRaw:
            def postprocess(self, **kw):
                calls.append(kw.get("use_camera_wb", False))
                if kw.get("use_camera_wb"):
                    raise RuntimeError("no camera wb")
                return u16

        m8_fb, _, _, _ = build_metered_detection_image(_NoCamWBRaw())
        assert m8_fb is not None and calls == [True, False]

        # Non-uint16 fallback path
        class _U8Raw:
            def postprocess(self, **_kw):
                return (u16 // 257).astype(np.uint8)

        m8_u8, _, _, lin_u8 = build_metered_detection_image(_U8Raw())
        assert m8_u8 is not None and lin_u8 is not None

        # Total failure returns clean error tuple
        class _BrokenRaw:
            def postprocess(self, **_kw):
                raise ValueError("corrupt raw")

        m8_err, sc_err, dbg_err, lin_err = build_metered_detection_image(_BrokenRaw())
        assert m8_err is None and lin_err is None and sc_err == 1.0 and "corrupt raw" in dbg_err["error"]

    def test_compute_stops_numpy_solver_bounds_and_empty_mask(self):
        lin = np.full((64, 64, 3), 0.12, dtype=np.float32)
        mask = np.zeros((64, 64), dtype=bool)
        assert compute_stops_numpy_solver(lin, mask, 1.0) == 0.0
        mask[10:50, 10:50] = True
        stops = compute_stops_numpy_solver(lin, mask, 1.0, quality="balanced")
        assert np.isfinite(stops) and -2.0 <= stops <= 5.0


# ============================================================================
# 2. SAM-HQ & Detector Wrapper factoring + SIMD bounding-box parity
# ============================================================================


class TestDetectorSAMFactoring:
    @staticmethod
    def _ref_get_bounding_box(mask):
        cols_sum = mask.sum(axis=0, dtype=np.int64)
        rows_sum = mask.sum(axis=1, dtype=np.int64)
        mask_sum = int(cols_sum.sum())
        if mask_sum == 0:
            h, w = mask.shape[:2]
            return 0, w, 0, h
        cx = int(np.dot(cols_sum.astype(np.float64), np.arange(mask.shape[1], dtype=np.float64)) / mask_sum)
        cy = int(np.dot(rows_sum.astype(np.float64), np.arange(mask.shape[0], dtype=np.float64)) / mask_sum)
        center = (cx, cy)

        def frac(c, S):
            x1 = max(0, int(c[0] - S / 2))
            x2 = min(mask.shape[1], int(c[0] + S / 2))
            y1 = max(0, int(c[1] - S / 2))
            y2 = min(mask.shape[0], int(c[1] + S / 2))
            return int(mask[y1:y2, x1:x2].sum()) / mask_sum

        S = DetectorSAMHQWrapper._fsolve(lambda S: frac(center, S) - 0.8, 10, 3000)
        S = int(S * 1 / 0.5)
        x_min = max(0, int(center[0] - S / 2))
        x_max = min(mask.shape[1], int(center[0] + S / 2))
        y_min = max(0, int(center[1] - S / 2))
        y_max = min(mask.shape[0], int(center[1] + S / 2))
        slx, sly = x_max - x_min, y_max - y_min
        center = (int((x_min + x_max) / 2), int((y_min + y_max) / 2))
        s_new = sly if slx > sly else slx
        return (
            int(center[0] - s_new / 2),
            int(center[0] + s_new / 2),
            int(center[1] - s_new / 2),
            int(center[1] + s_new / 2),
        )

    def test_simd_get_bounding_box_is_bit_identical_to_numpy_reference(self):
        w = DetectorSAMHQWrapper.__new__(DetectorSAMHQWrapper)
        cases = []
        # Empty mask
        cases.append(np.zeros((200, 300), dtype=bool))
        # Single pixel near corner
        m1 = np.zeros((200, 300), dtype=bool)
        m1[5, 7] = True
        cases.append(m1)
        # Landscape off-center ellipse
        m2 = np.zeros((600, 900), dtype=bool)
        cv2.ellipse(m2.view(np.uint8), (620, 210), (140, 90), 15, 0, 360, 1, -1)
        cases.append(m2)
        # Portrait multi-blob touching edges
        m3 = np.zeros((900, 600), dtype=bool)
        m3[0:220, 0:180] = True
        m3[700:900, 420:600] = True
        cases.append(m3)

        for idx, m in enumerate(cases):
            assert w._get_bounding_box(m) == self._ref_get_bounding_box(m), f"case {idx} mismatch"

    def test_get_square_crop_with_precomputed_bbox_avoids_duplicate_scan(self):
        w = DetectorSAMHQWrapper.__new__(DetectorSAMHQWrapper)
        img = np.random.default_rng(1).integers(0, 255, size=(400, 600, 3), dtype=np.uint8)
        mask = np.zeros((400, 600), dtype=bool)
        mask[80:280, 150:420] = True

        ref_crop, ref_mask = w.get_square_crop(mask, img, resize=True)
        bbox = w.get_square_crop_box(mask)

        calls = [0]
        orig = w._get_bounding_box

        def counted(m):
            calls[0] += 1
            return orig(m)

        w._get_bounding_box = counted
        got_crop, got_mask = w.get_square_crop(mask, img, resize=True, bbox=bbox)
        assert calls[0] == 0, "get_square_crop recomputed _get_bounding_box despite bbox argument"
        assert np.array_equal(got_crop, ref_crop)
        assert np.array_equal(got_mask, ref_mask)

    @pytest.mark.parametrize("orig_hw", [(400, 600), (600, 400), (500, 500)])
    def test_sam_predictor_low_res_2_output_coreml_decoder_path(self, orig_hw):
        oh, ow = orig_hw
        rh, rw = (683, 1024)
        seen_feeds = []

        class _LowResDec:
            def get_inputs(self):
                return [
                    SimpleNamespace(name="image_embeddings", shape=[1, 256, 64, 64]),
                    SimpleNamespace(name="interm_embeddings", shape=[1, 1, 64, 64, 160]),
                    SimpleNamespace(name="point_coords", shape=[1, 2, 2]),
                    SimpleNamespace(name="point_labels", shape=[1, 2]),
                    SimpleNamespace(name="mask_input", shape=[1, 1, 256, 256]),
                    SimpleNamespace(name="has_mask_input", shape=[1]),
                ]

            def run(self, _out_names, feed):
                seen_feeds.append(dict(feed))
                # Positive square in center of unpadded low-res mask
                lr = np.full((1, 1, 256, 256), -5.0, dtype=np.float32)
                lr[0, 0, 40:120, 60:180] = 5.0
                return [np.array([[0.93]], dtype=np.float32), lr]

        p = OnnxSamPredictor.__new__(OnnxSamPredictor)
        p._dec_session = _LowResDec()
        p._decoder_input_shapes = {i.name: i.shape for i in p._dec_session.get_inputs()}
        p._decoder_requires_padded_im_size = "padded_im_size" in p._decoder_input_shapes
        p._supports_prompt_batching = False
        p._batch_decode_runtime_failed = False
        p._batch_unsupported_logged = False

        mask, iou = p.decode_box(
            np.zeros((1, 256, 64, 64), dtype=np.float32),
            np.zeros((1, 1, 64, 64, 160), dtype=np.float32),
            (50, 50, 300, 300),
            (rh, rw),
            (oh, ow),
        )
        assert "orig_im_size" not in seen_feeds[0]
        assert "padded_im_size" not in seen_feeds[0]
        assert mask.shape == (oh, ow) and mask.dtype == bool
        assert mask.any() and not mask.all()
        assert iou == pytest.approx(0.93, abs=1e-5)

    def test_sam_prepare_input_and_encode_reuse_match_direct_encode(self):
        captured = []

        class _Enc:
            def get_inputs(self):
                return [SimpleNamespace(name="input_image", shape=[1, 3, 683, 1024])]

            def run(self, _out_names, feed):
                captured.append(feed["input_image"].copy())
                return [np.zeros((1, 256, 64, 64), np.float32), np.zeros((1, 1, 64, 64, 160), np.float32)]

        p = OnnxSamPredictor.__new__(OnnxSamPredictor)
        p._enc_session = _Enc()
        img = np.random.default_rng(2).integers(0, 255, size=(400, 600, 3), dtype=np.uint8)

        r1 = p.encode(img)
        prep = p.prepare_input(img)
        r2 = p.encode(img, prepared_input=prep)
        assert np.array_equal(captured[0], captured[1])
        assert r1[2] == r2[2] == (683, 1024)
        assert r1[3] == r2[3] == (400, 600)

    def test_wrapper_new_stub_lazily_creates_locks(self):
        w = DetectorSAMHQWrapper.__new__(DetectorSAMHQWrapper)
        lock_a = w._get_detector_lock()
        lock_b = w._get_aux_lock()
        assert lock_a is w._get_detector_lock()
        assert lock_b is w._get_aux_lock()
        assert lock_a is not lock_b


# ============================================================================
# 3. Decode worker scaling
# ============================================================================


class TestDecodeWorkerScaling:
    def test_prefetch_one_stays_strictly_serial(self, monkeypatch):
        monkeypatch.delenv("KESTREL_DECODE_WORKERS", raising=False)
        monkeypatch.setattr(pipeline_mod.sys, "platform", "darwin")
        monkeypatch.setattr(pipeline_mod.platform, "machine", lambda: "arm64")
        monkeypatch.setattr(pipeline_mod.os, "cpu_count", lambda: 16)
        assert AnalysisPipeline._resolve_effective_decode_workers(1) == 1

    @pytest.mark.parametrize(
        "ram_gb, cpus, expected",
        [
            (8, 8, 4),
            (16, 10, 5),
            (24, 12, 6),
            (64, 16, 6),
        ],
    )
    def test_apple_silicon_ram_and_core_aware_caps(self, monkeypatch, ram_gb, cpus, expected):
        monkeypatch.delenv("KESTREL_DECODE_WORKERS", raising=False)
        monkeypatch.setattr(pipeline_mod.sys, "platform", "darwin")
        monkeypatch.setattr(pipeline_mod.platform, "machine", lambda: "arm64")
        monkeypatch.setattr(pipeline_mod.os, "cpu_count", lambda: cpus)
        page_size = 16384
        phys_pages = int((ram_gb * (1024 ** 3)) // page_size)
        monkeypatch.setattr(
            pipeline_mod.os,
            "sysconf",
            lambda name: page_size if name == "SC_PAGE_SIZE" else phys_pages,
        )
        assert AnalysisPipeline._resolve_effective_decode_workers(3) == expected

    def test_env_override_and_non_arm_macos_passthrough(self, monkeypatch):
        monkeypatch.setenv("KESTREL_DECODE_WORKERS", "6")
        assert AnalysisPipeline._resolve_effective_decode_workers(1) == 6
        monkeypatch.setenv("KESTREL_DECODE_WORKERS", "99")
        assert AnalysisPipeline._resolve_effective_decode_workers(3) == 16
        monkeypatch.setenv("KESTREL_DECODE_WORKERS", "not-an-int")
        monkeypatch.setattr(pipeline_mod.sys, "platform", "linux")
        assert AnalysisPipeline._resolve_effective_decode_workers(3) == 3


# ============================================================================
# 4. 2-Stage async pipeline concurrency, determinism & fault-injection harness
# ============================================================================


def _make_synthetic_folder(tmp_path: Path, specs: list[dict]) -> Path:
    """Create a folder of deterministic synthetic JPEGs (and optional corrupt files)."""
    folder = tmp_path / "photos"
    folder.mkdir(parents=True, exist_ok=True)
    for idx, spec in enumerate(specs):
        p = folder / spec["name"]
        if spec.get("corrupt"):
            p.write_bytes(b"NOT_A_VALID_JPEG_AT_ALL")
            continue
        h, w = spec.get("hw", (240, 320))
        img = np.zeros((h, w, 3), dtype=np.uint8)
        # Distinct deterministic color pattern per photo so crops/hashes are unique
        img[..., 0] = (idx * 37 + 40) % 256
        img[..., 1] = (idx * 73 + 90) % 256
        img[..., 2] = (idx * 19 + 140) % 256
        cv2.circle(img, (w // 2, h // 2), min(h, w) // 5, (255, 220, 40), -1)
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        assert ok
        buf.tofile(str(p))
    return folder


class _MockPipelineHarness:
    """Controllable mock ML stack wired onto a real AnalysisPipeline.

    Exercises the real decode pool, Stage A thread, bounded FIFO queue,
    background SigLIP overlap, async JPEG crop writer pool, DB persistence,
    and ProviderCoordinator resilience with deterministic synthetic results.
    """

    def __init__(
        self,
        dets_by_name: dict[str, list[dict]],
        *,
        detect_delay: float = 0.0,
        segment_delay: float = 0.0,
        quality_delay: float = 0.0,
        siglip_delay: float = 0.0,
        fail_detect_on: dict[str, Exception] | None = None,
        fail_segment_on: dict[str, Exception] | None = None,
        fail_quality_on: set[str] | None = None,
        fail_siglip_frame_on: set[str] | None = None,
        fail_siglip_crop_on: set[str] | None = None,
        fail_detect_once: dict[str, Exception] | None = None,
    ):
        self.dets_by_name = dets_by_name
        self.detect_delay = detect_delay
        self.segment_delay = segment_delay
        self.quality_delay = quality_delay
        self.siglip_delay = siglip_delay
        self.fail_detect_on = dict(fail_detect_on or {})
        self.fail_segment_on = dict(fail_segment_on or {})
        self.fail_quality_on = set(fail_quality_on or set())
        self.fail_siglip_frame_on = set(fail_siglip_frame_on or set())
        self.fail_siglip_crop_on = set(fail_siglip_crop_on or set())
        self.fail_detect_once = dict(fail_detect_once or {})

        self.events_lock = threading.Lock()
        self.timeline: list[tuple[str, str, float]] = []
        self.recreate_calls = 0
        self.active_in_detector = 0
        self.active_in_recreate = 0
        self.race_detected = False

    def _record(self, kind: str, fname: str) -> None:
        with self.events_lock:
            self.timeline.append((kind, fname, time.monotonic()))

    def build_pipeline(self, *, use_gpu: bool = True) -> AnalysisPipeline:
        harness = self
        pipe = AnalysisPipeline(use_gpu=use_gpu, detector_name="mdv5a")

        wrapper = DetectorSAMHQWrapper(
            max_bird_crops=5,
            use_gpu=use_gpu,
            detector_name="mdv5a",
            resilience_cfg=ResilienceConfig(max_attempts_per_image=2),
        )

        class _FakeDetector:
            device = "CoreMLNative(CPU_AND_NE)"

            def preprocess(self, img_pil):
                w, h = img_pil.size
                return (np.zeros((1, 3, 16, 16), dtype=np.float32), w, h)

            def predict(self, filepath, det_input):
                fname = os.path.basename(filepath)
                with harness.events_lock:
                    harness.active_in_detector += 1
                    if harness.active_in_recreate > 0:
                        harness.race_detected = True
                try:
                    harness._record("detect_start", fname)
                    if harness.detect_delay > 0:
                        time.sleep(harness.detect_delay)
                    if fname in harness.fail_detect_once:
                        exc = harness.fail_detect_once.pop(fname)
                        raise exc
                    if fname in harness.fail_detect_on:
                        raise harness.fail_detect_on[fname]
                    dets = list(harness.dets_by_name.get(fname, []))
                    harness._record("detect_end", fname)
                    return {"filepath": filepath, "detections": dets}
                finally:
                    with harness.events_lock:
                        harness.active_in_detector -= 1

        class _FakePredictor:
            device = "CoreMLNative(CPU_AND_GPU)"

            def prepare_input(self, img_np):
                oh, ow = img_np.shape[:2]
                return (np.zeros((1, 3, 16, 16), dtype=np.float32), (16, 16), (oh, ow))

            def encode(self, img_np, *, prepared_input=None):
                oh, ow = img_np.shape[:2]
                return np.zeros((1, 4, 4, 4), np.float32), np.zeros((1, 1), np.float32), (16, 16), (oh, ow)

            def decode_boxes(self, emb, interm, boxes, rhw, ohw):
                oh, ow = ohw
                fname = pipe._current_file
                harness._record("segment_start", fname)
                if harness.segment_delay > 0:
                    time.sleep(harness.segment_delay)
                if fname in harness.fail_segment_on:
                    raise harness.fail_segment_on[fname]
                out = []
                for x1, y1, x2, y2 in boxes:
                    m = np.zeros((oh, ow), dtype=bool)
                    m[max(0, y1):min(oh, y2), max(0, x1):min(ow, x2)] = True
                    out.append((m, 0.95))
                harness._record("segment_end", fname)
                return out

        wrapper.detector = _FakeDetector()
        wrapper.predictor = _FakePredictor()

        orig_recreate = wrapper.recreate_sessions

        def _tracked_recreate(target_use_gpu: bool):
            with wrapper._get_detector_lock():
                with wrapper._get_aux_lock():
                    with harness.events_lock:
                        harness.active_in_recreate += 1
                        harness.recreate_calls += 1
                        if harness.active_in_detector > 0:
                            harness.race_detected = True
                    try:
                        time.sleep(0.01)
                        wrapper.use_gpu = bool(target_use_gpu)
                        wrapper._coord.recreate_all()
                    finally:
                        with harness.events_lock:
                            harness.active_in_recreate -= 1

        wrapper.recreate_sessions = _tracked_recreate
        wrapper._coord.register_recreate_callback(_tracked_recreate)

        class _FakeSpeciesClf:
            providers_used = ["CoreMLNative(CPU_AND_GPU)"]
            regions = ["NA"]
            allowed_count = 10

            def set_regions(self, r):
                self.regions = list(r)

            def embed(self, crop):
                mean_val = float(np.mean(crop)) / 255.0
                v = np.zeros((1, 768), dtype=np.float32)
                v[0, 0] = max(0.1, mean_val)
                v[0, 1] = 1.0 - v[0, 0]
                v /= np.linalg.norm(v)
                return v

            def route(self, emb):
                return {"route": "bird", "bird_prob": 0.99}

            def classify_embedding(self, emb):
                idx = int(round(float(emb[0]) * 10)) % 3
                names = ["Northern Cardinal", "Blue Jay", "American Robin"]
                fams = ["Cardinalidae", "Corvidae", "Turdidae"]
                return {
                    "top_species_labels": [names[idx]],
                    "top_species_scores": [0.91],
                    "top_family_labels": [fams[idx]],
                    "top_family_scores": [0.95],
                }

        class _FakeQualityClf:
            providers_used = ["CoreMLNative(CPU_AND_GPU)"]

            def classify(self, crop, mask):
                fname = pipe._current_file
                if harness.quality_delay > 0:
                    time.sleep(harness.quality_delay)
                if fname in harness.fail_quality_on:
                    raise RuntimeError(f"quality boom on {fname}")
                return round(float(np.mean(crop)) / 255.0 * 0.8 + 0.1, 6)

        class _FakeSiglip:
            providers_used = ["CPUExecutionProvider"]

            def embed(self, img):
                fname = pipe._current_file
                if harness.siglip_delay > 0:
                    time.sleep(harness.siglip_delay)
                is_frame = img.shape[0] != 1024 or img.shape[1] != 1024
                if is_frame and fname in harness.fail_siglip_frame_on:
                    raise RuntimeError(f"siglip frame boom on {fname}")
                if not is_frame and fname in harness.fail_siglip_crop_on:
                    raise RuntimeError(f"siglip crop boom on {fname}")
                v = np.zeros((1, 768), dtype=np.float32)
                v[0, 0] = float(np.mean(img)) / 255.0 + 0.05
                v[0, 2] = 0.5
                v /= np.linalg.norm(v)
                return v

        class _FakeGate:
            def animal_score(self, emb):
                return 0.95

            def keep_score(self, score, thresh):
                return True

        pipe.sn_sam = wrapper
        pipe.species_clf = _FakeSpeciesClf()
        pipe.quality_clf = _FakeQualityClf()
        pipe.siglip_img = _FakeSiglip()
        pipe.animal_gate = _FakeGate()
        pipe.load_models = lambda status_cb=None, max_bird_crops=5: None
        return pipe


def _active_kestrel_threads() -> list[str]:
    return [
        t.name
        for t in threading.enumerate()
        if t.is_alive() and (t.name.startswith("kestrel-stage-a") or t.name.startswith("kestrel-io"))
    ]


class TestAsyncPipelineConcurrency:
    def _default_specs_and_dets(self, n: int = 10):
        specs = []
        dets = {}
        for i in range(n):
            name = f"IMG_{i:04d}.jpg"
            # Mix landscape, portrait, 0-bird, 1-bird, and 3-bird frames
            hw = (320, 240) if i == 5 else (240, 320)
            specs.append({"name": name, "hw": hw})
            if i % 4 == 0:
                dets[name] = []  # 0 detections
            elif i % 4 == 2:
                dets[name] = [
                    {"label": "animal", "conf": 0.95, "bbox": [0.05, 0.05, 0.35, 0.40]},
                    {"label": "animal", "conf": 0.85, "bbox": [0.55, 0.10, 0.35, 0.40]},
                    {"label": "animal", "conf": 0.72, "bbox": [0.25, 0.55, 0.35, 0.35]},
                ]
            else:
                dets[name] = [{"label": "animal", "conf": 0.90, "bbox": [0.20, 0.20, 0.50, 0.50]}]
        return specs, dets

    def test_async_matches_sequential_row_for_row_and_enforces_disk_visibility(
        self, tmp_path, monkeypatch
    ):
        specs, dets = self._default_specs_and_dets(10)
        f_seq = _make_synthetic_folder(tmp_path / "seq", specs)
        f_async = _make_synthetic_folder(tmp_path / "async", specs)

        # Deterministic synthetic capture timestamps: burst on 0..2, gap on 3, burst on 4..9
        base_dt = datetime(2026, 6, 1, 10, 0, 0)
        ts_map = {}
        for idx, s in enumerate(specs):
            offset = idx * 0.5 if idx < 3 else (300 + idx * 0.5)
            for root in (f_seq, f_async):
                ts_map[str(root / s["name"])] = base_dt + timedelta(seconds=offset)
        monkeypatch.setattr(pipeline_mod, "get_capture_time", lambda p: ts_map[str(p)])

        # 1. Sequential run (baseline)
        monkeypatch.setenv("KESTREL_PIPELINE_ASYNC", "0")
        monkeypatch.setenv("KESTREL_DECODE_WORKERS", "1")
        p_seq = _MockPipelineHarness(dets).build_pipeline(use_gpu=True)
        p_seq.process_folder(str(f_seq), parallel_prefetch=1, scene_time_threshold=1.0)

        # 2. Async 2-stage + parallel decode + async JPEG writer run with disk-visibility assertions!
        monkeypatch.setenv("KESTREL_PIPELINE_ASYNC", "1")
        monkeypatch.setenv("KESTREL_DECODE_WORKERS", "4")
        thumb_checks = []
        image_checks = []

        def on_thumb(data):
            exp = f_async / data["export_path"]
            assert exp.is_file() and exp.stat().st_size > 0, f"export missing at thumbnail_cb: {exp}"
            decoded = cv2.imread(str(exp))
            assert decoded is not None and decoded.size > 0
            thumb_checks.append(data["filename"])

        def on_img(entry):
            crops = json.loads(entry["crops_json"])
            assert len(crops) >= 1
            for c in crops:
                cp = f_async / c["crop_path"]
                assert cp.is_file() and cp.stat().st_size > 0, f"crop missing at image_cb: {cp}"
                decoded = cv2.imread(str(cp))
                assert decoded is not None and decoded.size > 0
            image_checks.append(entry["filename"])

        h_async = _MockPipelineHarness(
            dets, detect_delay=0.015, segment_delay=0.015, quality_delay=0.01, siglip_delay=0.01
        )
        p_async = h_async.build_pipeline(use_gpu=True)
        p_async.process_folder(
            str(f_async),
            parallel_prefetch=3,
            scene_time_threshold=1.0,
            callbacks={"on_thumbnail": on_thumb, "on_image": on_img},
        )

        assert _active_kestrel_threads() == []
        expected_order = [s["name"] for s in specs]
        assert thumb_checks == expected_order
        assert image_checks == expected_order

        db_seq, _ = load_database(str(f_seq / ".kestrel"), "pipeline")
        db_async, _ = load_database(str(f_async / ".kestrel"), "pipeline")
        assert list(db_seq["filename"]) == expected_order
        assert list(db_async["filename"]) == expected_order
        for col in ("scene_count", "similar", "orientation", "species", "family", "primary_crop_index", "capture_time"):
            assert list(db_seq[col]) == list(db_async[col]), f"column mismatch: {col}"
        np.testing.assert_allclose(
            db_seq["quality"].astype(float).values,
            db_async["quality"].astype(float).values,
            atol=1e-6,
        )
        # Verify crops_json structure matches identically
        for i in range(len(db_seq)):
            assert json.loads(db_seq["crops_json"].iloc[i]) == json.loads(db_async["crops_json"].iloc[i])

        # Verify Stage A actually overlapped ahead of Stage B!
        det_starts = {fn: t for k, fn, t in h_async.timeline if k == "detect_start"}
        seg_ends = {fn: t for k, fn, t in h_async.timeline if k == "segment_end"}
        overlaps = [
            (f"IMG_{i:04d}.jpg", f"IMG_{i+1:04d}.jpg")
            for i in range(len(specs) - 1)
            if f"IMG_{i:04d}.jpg" in seg_ends
            and f"IMG_{i+1:04d}.jpg" in det_starts
            and det_starts[f"IMG_{i+1:04d}.jpg"] < seg_ends[f"IMG_{i:04d}.jpg"]
        ]
        assert len(overlaps) >= 1, f"Expected Stage A(N+1) to overlap Stage B(N), timeline={h_async.timeline}"

    def test_mid_run_cancel_and_clean_resume(self, tmp_path, monkeypatch):
        specs, dets = self._default_specs_and_dets(8)
        folder = _make_synthetic_folder(tmp_path, specs)
        monkeypatch.setattr(pipeline_mod, "get_capture_time", lambda _p: None)
        monkeypatch.setenv("KESTREL_PIPELINE_ASYNC", "1")
        monkeypatch.setenv("KESTREL_DECODE_WORKERS", "4")

        cancel_ev = threading.Event()
        seen = []

        def on_img(entry):
            seen.append(entry["filename"])
            if len(seen) >= 3:
                cancel_ev.set()

        p1 = _MockPipelineHarness(dets, detect_delay=0.01, segment_delay=0.01).build_pipeline(use_gpu=True)
        p1.process_folder(
            str(folder),
            cancel_event=cancel_ev,
            parallel_prefetch=3,
            callbacks={"on_image": on_img},
        )
        assert _active_kestrel_threads() == []
        assert len(seen) == 3

        db_partial, _ = load_database(str(folder / ".kestrel"), "pipeline")
        assert len(db_partial) == 3

        # Resume on the exact same folder -> finishes remaining 5 images cleanly
        p2 = _MockPipelineHarness(dets).build_pipeline(use_gpu=True)
        p2.process_folder(str(folder), parallel_prefetch=3)
        assert _active_kestrel_threads() == []

        db_final, _ = load_database(str(folder / ".kestrel"), "pipeline")
        assert list(db_final["filename"]) == [s["name"] for s in specs]
        assert not (db_final["species"] == "Error").any()

    def test_pause_resume_and_cancel_while_paused_no_deadlock(self, tmp_path, monkeypatch):
        specs, dets = self._default_specs_and_dets(6)
        folder = _make_synthetic_folder(tmp_path / "pr", specs)
        monkeypatch.setattr(pipeline_mod, "get_capture_time", lambda _p: None)
        monkeypatch.setenv("KESTREL_PIPELINE_ASYNC", "1")
        monkeypatch.setenv("KESTREL_DECODE_WORKERS", "4")

        # 1. Pause after image 2, let Stage A fill its bounded queue, then resume
        pause_ev = threading.Event()
        pause_ev.set()

        def on_img(entry):
            if entry["filename"] == "IMG_0001.jpg":
                pause_ev.clear()
                threading.Timer(0.25, pause_ev.set).start()

        p = _MockPipelineHarness(dets, detect_delay=0.01).build_pipeline(use_gpu=True)
        p.process_folder(str(folder), pause_event=pause_ev, parallel_prefetch=3, callbacks={"on_image": on_img})
        assert _active_kestrel_threads() == []
        db, _ = load_database(str(folder / ".kestrel"), "pipeline")
        assert len(db) == 6

        # 2. Cancel while paused — must unblock quickly without deadlock
        folder2 = _make_synthetic_folder(tmp_path / "cp", specs)
        pause_ev2 = threading.Event()
        pause_ev2.set()
        cancel_ev2 = threading.Event()

        def on_img2(entry):
            if entry["filename"] == "IMG_0001.jpg":
                pause_ev2.clear()
                threading.Timer(0.15, cancel_ev2.set).start()

        t0 = time.monotonic()
        p2 = _MockPipelineHarness(dets, detect_delay=0.01).build_pipeline(use_gpu=True)
        p2.process_folder(
            str(folder2),
            pause_event=pause_ev2,
            cancel_event=cancel_ev2,
            parallel_prefetch=3,
            callbacks={"on_image": on_img2},
        )
        elapsed = time.monotonic() - t0
        assert elapsed < 3.0, f"Cancel while paused hung ({elapsed:.2f}s)"
        assert _active_kestrel_threads() == []

    def test_fault_injection_decode_stage_a_stage_b_siglip_and_writer(self, tmp_path, monkeypatch):
        specs = [
            {"name": "IMG_0000.jpg"},
            {"name": "IMG_0001.jpg", "corrupt": True},   # decode failure
            {"name": "IMG_0002.jpg"},                    # Stage A non-session error
            {"name": "IMG_0003.jpg"},                    # Stage B quality error
            {"name": "IMG_0004.jpg"},                    # SigLIP frame + crop error (best-effort -> succeeds!)
            {"name": "IMG_0005.jpg"},                    # Async JPEG crop writer error
            {"name": "IMG_0006.jpg"},                    # Clean recovery frame
        ]
        dets = {s["name"]: [{"label": "animal", "conf": 0.9, "bbox": [0.2, 0.2, 0.5, 0.5]}] for s in specs}
        folder = _make_synthetic_folder(tmp_path, specs)
        monkeypatch.setattr(pipeline_mod, "get_capture_time", lambda _p: None)
        # Skip the 2s sleep on per-image error so tests stay fast
        monkeypatch.setattr(pipeline_mod.time, "sleep", lambda _s: None)
        monkeypatch.setenv("KESTREL_PIPELINE_ASYNC", "1")
        monkeypatch.setenv("KESTREL_DECODE_WORKERS", "4")

        real_write_rgb = pipeline_mod._write_jpeg_rgb

        def flaky_write_rgb(path, rgb, params):
            if "IMG_0005_crop_0" in path:
                raise OSError("simulated disk full during async crop write")
            return real_write_rgb(path, rgb, params)

        monkeypatch.setattr(pipeline_mod, "_write_jpeg_rgb", flaky_write_rgb)

        h = _MockPipelineHarness(
            dets,
            fail_detect_on={"IMG_0002.jpg": ValueError("bad tensor")},
            fail_quality_on={"IMG_0003.jpg"},
            fail_siglip_frame_on={"IMG_0004.jpg"},
            fail_siglip_crop_on={"IMG_0004.jpg"},
        )
        p = h.build_pipeline(use_gpu=True)
        p.process_folder(str(folder), parallel_prefetch=3)
        assert _active_kestrel_threads() == []

        db, _ = load_database(str(folder / ".kestrel"), "pipeline")
        assert list(db["filename"]) == [s["name"] for s in specs]
        by_name = dict(zip(db["filename"], db["species"]))
        assert by_name["IMG_0000.jpg"] != "Error"
        assert by_name["IMG_0001.jpg"] == "Error"
        assert by_name["IMG_0002.jpg"] == "Error"
        assert by_name["IMG_0003.jpg"] == "Error"
        # SigLIP is best-effort: image 4 must succeed despite SigLIP errors!
        assert by_name["IMG_0004.jpg"] != "Error"
        # Crop writer error must record an Error row (not a valid row with missing JPEG)
        assert by_name["IMG_0005.jpg"] == "Error"
        assert by_name["IMG_0006.jpg"] != "Error"

    def test_stage_a_session_dead_demotes_to_cpu_without_races_or_error_rows(self, tmp_path, monkeypatch):
        specs, dets = self._default_specs_and_dets(6)
        folder = _make_synthetic_folder(tmp_path, specs)
        monkeypatch.setattr(pipeline_mod, "get_capture_time", lambda _p: None)
        monkeypatch.setenv("KESTREL_PIPELINE_ASYNC", "1")
        monkeypatch.setenv("KESTREL_DECODE_WORKERS", "4")

        # Inject a CoreML session-dead error ONCE on image 2 inside Stage A detector!
        h = _MockPipelineHarness(
            dets,
            detect_delay=0.015,
            segment_delay=0.01,
            fail_detect_once={"IMG_0002.jpg": RuntimeError("CoreML prediction failed (detector): device reset")},
        )
        p = h.build_pipeline(use_gpu=True)
        p.process_folder(str(folder), parallel_prefetch=3)

        assert _active_kestrel_threads() == []
        assert h.race_detected is False, "Race detected between Stage A detector and recreate_sessions!"
        assert h.recreate_calls >= 1
        assert p.sn_sam.coord.state == ProviderState.CPU

        db, _ = load_database(str(folder / ".kestrel"), "pipeline")
        assert list(db["filename"]) == [s["name"] for s in specs]
        assert not (db["species"] == "Error").any(), "Session-dead recovery should have retried cleanly on CPU"

    def test_max_consecutive_errors_stops_cleanly_and_joins_workers(self, tmp_path, monkeypatch):
        specs = [{"name": f"IMG_{i:04d}.jpg"} for i in range(6)]
        dets = {s["name"]: [{"label": "animal", "conf": 0.9, "bbox": [0.2, 0.2, 0.5, 0.5]}] for s in specs}
        folder = _make_synthetic_folder(tmp_path, specs)
        monkeypatch.setattr(pipeline_mod, "get_capture_time", lambda _p: None)
        monkeypatch.setattr(pipeline_mod.time, "sleep", lambda _s: None)
        monkeypatch.setenv("KESTREL_PIPELINE_ASYNC", "1")
        monkeypatch.setenv("KESTREL_DECODE_WORKERS", "4")

        h = _MockPipelineHarness(dets, fail_quality_on={s["name"] for s in specs})
        p = h.build_pipeline(use_gpu=True)
        p.process_folder(str(folder), parallel_prefetch=3, max_consecutive_errors=2)

        assert _active_kestrel_threads() == []
        assert p.error_stop is not None and p.error_stop["consecutive"] == 2
        db, _ = load_database(str(folder / ".kestrel"), "pipeline")
        assert len(db) == 2

    def test_repeated_multi_folder_reuse_no_state_or_thread_leak(self, tmp_path, monkeypatch):
        monkeypatch.setattr(pipeline_mod, "get_capture_time", lambda _p: None)
        monkeypatch.setenv("KESTREL_PIPELINE_ASYNC", "1")
        monkeypatch.setenv("KESTREL_DECODE_WORKERS", "4")

        specs, dets = self._default_specs_and_dets(4)
        p = _MockPipelineHarness(dets).build_pipeline(use_gpu=True)
        for run_idx in range(3):
            folder = _make_synthetic_folder(tmp_path / f"run_{run_idx}", specs)
            p.process_folder(str(folder), parallel_prefetch=3)
            assert _active_kestrel_threads() == []
            assert getattr(p, "_decode_thumb_max_width", None) is None
            assert getattr(p, "_decode_prepare_detector", False) is False
            db, _ = load_database(str(folder / ".kestrel"), "pipeline")
            assert len(db) == 4
            assert not (db["species"] == "Error").any()

    def test_thumbnail_helper_raw_linear_and_u8_paths(self):
        img = np.full((600, 900, 3), 120, dtype=np.uint8)
        lin = np.full((600, 900, 3), 0.25, dtype=np.float32)
        params = [int(cv2.IMWRITE_JPEG_QUALITY), 80]

        sm_u8, buf_u8 = _build_thumbnail_and_jpeg(img, None, 400, params)
        assert sm_u8.shape[1] == 400 and sm_u8.dtype == np.uint8 and buf_u8 is not None and len(buf_u8) > 100

        sm_lin, buf_lin = _build_thumbnail_and_jpeg(img, lin, 400, params)
        assert sm_lin.shape[1] == 400 and sm_lin.dtype == np.uint8 and buf_lin is not None and len(buf_lin) > 100


# ============================================================================
# 5. Multifunction batching, 1024-px compact masks, adaptive CU, DB throttling
# ============================================================================


class TestMultifunctionBatchingAndCompactMasks:
    @pytest.mark.parametrize(
        "n, supported, expected",
        [
            (0, (1, 2, 4), []),
            (1, (1, 2, 4), [(1, 1)]),
            (2, (1, 2, 4), [(2, 2)]),
            (3, (1, 2, 4), [(3, 4)]),
            (4, (1, 2, 4), [(4, 4)]),
            (5, (1, 2, 4), [(4, 4), (1, 1)]),
            (6, (1, 2, 4), [(4, 4), (2, 2)]),
            (7, (1, 2, 4), [(4, 4), (3, 4)]),
            (8, (1, 2, 4), [(4, 4), (4, 4)]),
            (9, (1, 2, 4), [(4, 4), (4, 4), (1, 1)]),
            (10, (1, 2, 4), [(4, 4), (4, 4), (2, 2)]),
            (3, (1,), [(1, 1), (1, 1), (1, 1)]),
            (2, (1, 4), [(1, 1), (1, 1)]),
            (3, (1, 4), [(3, 4)]),
        ],
    )
    def test_choose_sam_batch_chunks(self, n, supported, expected):
        from kestrel_analyzer.ml.speciesnet_sam_hq import _choose_sam_batch_chunks

        assert _choose_sam_batch_chunks(n, supported) == expected

    @pytest.mark.parametrize(
        "orig_hw, expected_hw",
        [
            ((4000, 6000), (683, 1024)),
            ((6000, 4000), (1024, 683)),
            ((4000, 4000), (1024, 1024)),
            ((3000, 4000), (768, 1024)),
            ((400, 600), (400, 600)),
            ((1024, 683), (1024, 683)),
        ],
    )
    def test_compact_mask_hw_preserves_aspect_ratio(self, orig_hw, expected_hw):
        from kestrel_analyzer.ml.speciesnet_sam_hq import _compact_mask_hw

        assert _compact_mask_hw(orig_hw) == expected_hw

    @pytest.mark.parametrize("n_boxes, expected_batches", [(1, [1]), (2, [2]), (3, [4]), (4, [4]), (5, [4, 1]), (7, [4, 4])])
    @pytest.mark.parametrize("compact_masks", [False, True])
    def test_sam_decode_boxes_multifunction_batching_and_padding_slice(
        self, n_boxes, expected_batches, compact_masks
    ):
        from kestrel_analyzer.ml.speciesnet_sam_hq import _compact_mask_hw

        orig_hw = (2000, 3000)
        resized_hw = (683, 1024)
        seen_batches = []

        class _MultiFuncDec:
            supported_batch_sizes = (1, 2, 4)

            def get_inputs(self):
                return [
                    SimpleNamespace(name="image_embeddings", shape=[1, 256, 64, 64]),
                    SimpleNamespace(name="interm_embeddings", shape=[1, 1, 64, 64, 160]),
                    SimpleNamespace(name="point_coords", shape=[1, 2, 2]),
                    SimpleNamespace(name="point_labels", shape=[1, 2]),
                    SimpleNamespace(name="mask_input", shape=[1, 1, 256, 256]),
                    SimpleNamespace(name="has_mask_input", shape=[1]),
                ]

            def run(self, _out, feed):
                pts = feed["point_coords"]
                b = int(pts.shape[0])
                seen_batches.append(b)
                assert feed["point_labels"].shape == (b, 2)
                assert feed["mask_input"].shape == (b, 1, 256, 256)
                assert feed["has_mask_input"].shape == (b,)
                ious = np.zeros((b, 1), dtype=np.float32)
                lrs = np.full((b, 1, 256, 256), -5.0, dtype=np.float32)
                for i in range(b):
                    cx = int(np.clip(pts[i, 0, 0] / 4.0, 20, 200))
                    cy = int(np.clip(pts[i, 0, 1] / 4.0, 20, 140))
                    lrs[i, 0, cy : cy + 25, cx : cx + 25] = 5.0
                    ious[i, 0] = round(0.8 + 0.01 * (pts[i, 0, 0] / 100.0), 4)
                return [ious, lrs]

        p = OnnxSamPredictor.__new__(OnnxSamPredictor)
        p._dec_session = _MultiFuncDec()
        p._decoder_input_shapes = {i.name: i.shape for i in p._dec_session.get_inputs()}
        p._decoder_requires_padded_im_size = False
        p._supports_prompt_batching = False
        p._batch_decode_runtime_failed = False
        p._batch_unsupported_logged = False

        boxes = [(100 + i * 250, 200 + i * 100, 400 + i * 250, 500 + i * 100) for i in range(n_boxes)]
        results = p.decode_boxes(
            np.zeros((1, 256, 64, 64), np.float32),
            np.zeros((1, 1, 64, 64, 160), np.float32),
            boxes,
            resized_hw,
            orig_hw,
            compact_masks=compact_masks,
        )
        assert seen_batches == expected_batches
        assert len(results) == n_boxes
        expected_shape = _compact_mask_hw(orig_hw) if compact_masks else orig_hw
        for (m, iou), box in zip(results, boxes):
            assert m.shape == expected_shape and m.dtype == bool
            assert m.any() and not m.all()
            # Compare against single-box decode_box
            m_single, iou_single = p.decode_box(
                np.zeros((1, 256, 64, 64), np.float32),
                np.zeros((1, 1, 64, 64, 160), np.float32),
                box,
                resized_hw,
                orig_hw,
                compact_masks=compact_masks,
            )
            assert np.array_equal(m, m_single)
            assert iou == pytest.approx(iou_single, abs=1e-6)

    @pytest.mark.parametrize(
        "orig_hw, ellipse_center, ellipse_axes",
        [
            ((4000, 6000), (3400, 1700), (520, 360)),   # landscape 3:2
            ((6000, 4000), (1850, 3200), (380, 540)),   # portrait 2:3
            ((4000, 4000), (2200, 1900), (450, 400)),   # square 1:1
            ((4000, 6000), (350, 300), (260, 220)),     # corner-clipped landscape
            ((6000, 4000), (3650, 5500), (260, 280)),   # corner-clipped portrait
        ],
    )
    def test_compact_mask_crop_box_crop_and_exposure_match_full_res(
        self, orig_hw, ellipse_center, ellipse_axes
    ):
        from kestrel_analyzer.ml.speciesnet_sam_hq import _compact_mask_hw

        oh, ow = orig_hw
        mh, mw = _compact_mask_hw(orig_hw)
        w = DetectorSAMHQWrapper.__new__(DetectorSAMHQWrapper)

        full_mask = np.zeros((oh, ow), dtype=np.uint8)
        cv2.ellipse(full_mask, ellipse_center, ellipse_axes, 20, 0, 360, 1, -1)
        full_mask_b = full_mask.astype(bool)
        compact_mask_b = (
            cv2.resize(full_mask, (mw, mh), interpolation=cv2.INTER_LINEAR) > 0
        )

        box_full = w.get_square_crop_box(full_mask_b)
        box_compact = w.get_square_crop_box(compact_mask_b, orig_hw=orig_hw)

        # Compact bbox must match full-res bbox within ~1% of image dimension (usually <15 px on 6000 px)
        tol = max(16, int(0.008 * max(oh, ow)))
        for k in ("x_min", "x_max", "y_min", "y_max"):
            assert abs(box_compact[k] - box_full[k]) <= tol, (
                f"orig_hw={orig_hw} {k}: compact={box_compact[k]} vs full={box_full[k]}"
            )
        assert box_compact["width"] == box_compact["height"]
        assert 0.0 <= box_compact["x_min_norm"] < box_compact["x_max_norm"] <= 1.0
        assert 0.0 <= box_compact["y_min_norm"] < box_compact["y_max_norm"] <= 1.0

        # get_square_crop works with both resize=True and resize=False
        img = np.full((oh, ow, 3), 128, dtype=np.uint8)
        c1024, m1024 = w.get_square_crop(compact_mask_b, img, resize=True, bbox=box_compact)
        assert c1024.shape == (1024, 1024, 3) and m1024.shape == (1024, 1024)
        assert (m1024 > 0).any()
        craw, mraw = w.get_square_crop(compact_mask_b, img, resize=False, bbox=box_compact)
        assert craw.shape[:2] == mraw.shape[:2]

        # Exposure solver parity between full-res and compact mask on a synthetic linear gradient
        y_grad = np.linspace(0.05, 0.28, oh, dtype=np.float32)[:, None]
        x_grad = np.linspace(0.04, 0.22, ow, dtype=np.float32)[None, :]
        noauto_linear = np.stack([y_grad + x_grad * 0.5, y_grad * 0.8 + x_grad * 0.4, y_grad * 0.6 + x_grad * 0.3], axis=-1)
        stops_full = compute_stops_numpy_solver(noauto_linear, full_mask_b, 1.0, quality="balanced")
        stops_compact = compute_stops_numpy_solver(noauto_linear, compact_mask_b, 1.0, quality="balanced")
        assert abs(stops_compact - stops_full) <= 0.05, (
            f"orig_hw={orig_hw}: stops_compact={stops_compact:.4f} vs stops_full={stops_full:.4f}"
        )

    def test_bioclip_embed_batches_only_on_metal_gpu_multifunction(self):
        from kestrel_analyzer.ml.bioclip_species import BioClipSpeciesClassifier

        def _make_clf(providers, supported_bs):
            seen_batches = []

            class _FakeSess:
                supported_batch_sizes = supported_bs

                def __init__(self):
                    self._provs = list(providers)

                def get_providers(self):
                    return list(self._provs)

                def run(self, _out, feed):
                    x = feed["image"]
                    b = int(x.shape[0])
                    seen_batches.append(b)
                    # Deterministic per-item embedding that is independent of batch size
                    out = np.zeros((b, 8), dtype=np.float32)
                    for i in range(b):
                        out[i, 0] = float(x[i].mean()) + 2.0
                        out[i, 1] = float(x[i].std()) + 1.0
                    return [out]

            clf = BioClipSpeciesClassifier.__new__(BioClipSpeciesClassifier)
            clf.session = _FakeSess()
            clf.providers_used = list(providers)
            clf._input_name = "image"
            clf.text_emb = np.zeros((2, 8), dtype=np.float32)
            return clf, seen_batches

        crops = [
            np.full((64, 64, 3), fill_value=30 + i * 25, dtype=np.uint8)
            for i in range(7)
        ]

        # 1. Metal GPU multifunction: greedy exact static chunks (no padding!) -> [4, 2, 1]
        clf_gpu, gpu_batches = _make_clf(["CoreMLNative(CPU_AND_GPU)"], (1, 2, 4))
        emb_7 = clf_gpu.embed(crops)
        assert gpu_batches == [4, 2, 1]
        assert emb_7.shape == (7, 8)
        # N=3 -> [2, 1] (NOT padded to 4, because B=2+B=1 < B=4 on BioCLIP GPU)
        gpu_batches.clear()
        emb_3 = clf_gpu.embed(crops[:3])
        assert gpu_batches == [2, 1]
        np.testing.assert_allclose(emb_3, emb_7[:3], atol=1e-6)

        # 2. Live provider demotion to CPU automatically returns to B=1
        clf_gpu.session._provs = ["CPUExecutionProvider"]
        gpu_batches.clear()
        emb_demoted = clf_gpu.embed(crops[:3])
        assert gpu_batches == [1, 1, 1]
        np.testing.assert_allclose(emb_demoted, emb_3, atol=1e-6)

        # 3. ANE (mdv1000-cedar) stays B=1 even when model has (1, 2, 4)
        clf_ane, ane_batches = _make_clf(["CoreMLNative(CPU_AND_NE)"], (1, 2, 4))
        emb_ane = clf_ane.embed(crops[:4])
        assert ane_batches == [1, 1, 1, 1]
        np.testing.assert_allclose(emb_ane, emb_7[:4], atol=1e-6)

        # 4. CPU int8 ONNX stays B=1
        clf_cpu, cpu_batches = _make_clf(["CPUExecutionProvider"], (1,))
        emb_cpu = clf_cpu.embed(crops[:4])
        assert cpu_batches == [1, 1, 1, 1]
        np.testing.assert_allclose(emb_cpu, emb_7[:4], atol=1e-6)

        # 5. KESTREL_BIOCLIP_BATCH=0 disables batching even on Metal GPU
        old_env = os.environ.get("KESTREL_BIOCLIP_BATCH")
        try:
            os.environ["KESTREL_BIOCLIP_BATCH"] = "0"
            clf_gpu2, gpu2_batches = _make_clf(["CoreMLNative(CPU_AND_GPU)"], (1, 2, 4))
            emb_disabled = clf_gpu2.embed(crops[:4])
            assert gpu2_batches == [1, 1, 1, 1]
            np.testing.assert_allclose(emb_disabled, emb_7[:4], atol=1e-6)
        finally:
            if old_env is None:
                os.environ.pop("KESTREL_BIOCLIP_BATCH", None)
            else:
                os.environ["KESTREL_BIOCLIP_BATCH"] = old_env

    def test_adaptive_bioclip_compute_unit_override_in_resilient_session(self, tmp_path, monkeypatch):
        from kestrel_analyzer.ml import coreml_backend, provider_coordinator as pc_mod
        from kestrel_analyzer.ml.resilient_session import ResilientOnnxSession

        monkeypatch.setattr(pc_mod, "gpu_providers", lambda: ["CoreMLExecutionProvider"])
        captured = []

        class _StubCoreMLSess:
            def __init__(self, cu):
                self.mlpackage_path = tmp_path / "bioclip2.mlmodelc"
                self._cu = cu

            def get_providers(self):
                return [f"CoreMLNative({self._cu})"]

        def fake_try_build(path, kind="", compute_unit_override=None):
            captured.append((kind, compute_unit_override))
            _, cu_name = coreml_backend._resolve_compute_unit(kind, compute_unit_override=compute_unit_override)
            return _StubCoreMLSess(cu_name)

        monkeypatch.setattr(coreml_backend, "try_build_session", fake_try_build)
        monkeypatch.delenv("KESTREL_COREML_CU_BIRD_SPECIES", raising=False)

        dummy_onnx = tmp_path / "bioclip2_image_int8.onnx"
        dummy_onnx.write_bytes(b"")

        # mdv5a -> no override -> CPU_AND_GPU
        coord_v5 = ProviderCoordinator(user_gpu_enabled=True, detector_name="mdv5a")
        s_v5 = ResilientOnnxSession("bird_species", dummy_onnx, coord_v5)
        assert captured[-1] == ("bird_species", None)
        assert s_v5.get_providers() == ["CoreMLNative(CPU_AND_GPU)"]

        # mdv1000-cedar -> CPU_AND_NE override for bird_species
        coord_cedar = ProviderCoordinator(user_gpu_enabled=True, detector_name="mdv1000-cedar")
        s_cedar = ResilientOnnxSession("bird_species", dummy_onnx, coord_cedar)
        assert captured[-1] == ("bird_species", "CPU_AND_NE")
        assert s_cedar.get_providers() == ["CoreMLNative(CPU_AND_NE)"]

        # Non-bird_species (e.g. sam_enc) under mdv1000-cedar stays default (None -> CPU_AND_GPU)
        s_sam = ResilientOnnxSession("sam_enc", dummy_onnx, coord_cedar)
        assert captured[-1] == ("sam_enc", None)
        assert s_sam.get_providers() == ["CoreMLNative(CPU_AND_GPU)"]

        # Explicit user env var overrides mdv1000-cedar adaptive placement
        monkeypatch.setenv("KESTREL_COREML_CU_BIRD_SPECIES", "CPU_AND_GPU")
        s_env = ResilientOnnxSession("bird_species", dummy_onnx, coord_cedar)
        assert s_env.get_providers() == ["CoreMLNative(CPU_AND_GPU)"]


class TestThrottledDatabasePersistence:
    @staticmethod
    def _make_n_specs(n: int):
        specs = [{"name": f"IMG_{i:04d}.jpg"} for i in range(n)]
        dets = {
            s["name"]: [{"label": "animal", "conf": 0.9, "bbox": [0.2, 0.2, 0.5, 0.5]}]
            for s in specs
        }
        return specs, dets

    def test_large_folder_throttles_saves_after_first_10_and_persists_all_rows(
        self, tmp_path, monkeypatch
    ):
        specs, dets = self._make_n_specs(25)
        folder = _make_synthetic_folder(tmp_path, specs)
        monkeypatch.setattr(pipeline_mod, "get_capture_time", lambda _p: None)
        monkeypatch.setenv("KESTREL_PIPELINE_ASYNC", "0")
        monkeypatch.setenv("KESTREL_DECODE_WORKERS", "1")
        monkeypatch.setenv("KESTREL_DB_SAVE_INTERVAL_SEC", "60.0")

        save_row_counts = []
        real_save = pipeline_mod.save_database

        def spy_save(df, path, *a, **k):
            save_row_counts.append(len(df))
            return real_save(df, path, *a, **k)

        monkeypatch.setattr(pipeline_mod, "save_database", spy_save)

        p = _MockPipelineHarness(dets).build_pipeline(use_gpu=True)
        p.process_folder(str(folder), parallel_prefetch=1)

        # Images 1..10 save immediately (10 soft saves); images 11..25 batch until final strict save (1 save)
        assert len(save_row_counts) == 11, f"Expected 11 saves (10 immediate + 1 final), got {save_row_counts}"
        assert save_row_counts[:10] == list(range(1, 11))
        assert save_row_counts[-1] == 25

        db, _ = load_database(str(folder / ".kestrel"), "pipeline")
        assert list(db["filename"]) == [s["name"] for s in specs]

    def test_pause_cancel_and_error_always_flush_buffered_rows_to_disk(
        self, tmp_path, monkeypatch
    ):
        real_sleep = time.sleep
        monkeypatch.setattr(pipeline_mod, "get_capture_time", lambda _p: None)
        monkeypatch.setattr(pipeline_mod.time, "sleep", lambda _s: None)
        monkeypatch.setenv("KESTREL_PIPELINE_ASYNC", "0")
        monkeypatch.setenv("KESTREL_DECODE_WORKERS", "1")
        monkeypatch.setenv("KESTREL_DB_SAVE_INTERVAL_SEC", "60.0")

        # 1. Pause after image 14 (rows 11..14 are buffered) -> MUST flush to disk while paused!
        specs, dets = self._make_n_specs(18)
        folder_p = _make_synthetic_folder(tmp_path / "pause_flush", specs)
        pause_ev = threading.Event()
        pause_ev.set()
        disk_count_while_paused = []

        def on_img_pause(entry):
            if entry["filename"] == "IMG_0013.jpg":  # 14th image (idx=14)
                pause_ev.clear()

                def _check_and_resume():
                    real_sleep(0.15)
                    db_mid, _ = load_database(str(folder_p / ".kestrel"), "pipeline")
                    disk_count_while_paused.append(len(db_mid))
                    pause_ev.set()

                threading.Thread(target=_check_and_resume, daemon=True).start()

        p1 = _MockPipelineHarness(dets).build_pipeline(use_gpu=True)
        p1.process_folder(
            str(folder_p),
            pause_event=pause_ev,
            parallel_prefetch=1,
            callbacks={"on_image": on_img_pause},
        )
        assert disk_count_while_paused == [14], (
            f"Buffered rows 11..14 were not flushed on pause: {disk_count_while_paused}"
        )
        db_p, _ = load_database(str(folder_p / ".kestrel"), "pipeline")
        assert len(db_p) == 18

        # 2. Cancel after image 15 (rows 11..15 buffered) -> MUST flush all 15 rows before returning!
        folder_c = _make_synthetic_folder(tmp_path / "cancel_flush", specs)
        cancel_ev = threading.Event()

        def on_img_cancel(entry):
            if entry["filename"] == "IMG_0014.jpg":  # 15th image
                cancel_ev.set()

        p2 = _MockPipelineHarness(dets).build_pipeline(use_gpu=True)
        p2.process_folder(
            str(folder_c),
            cancel_event=cancel_ev,
            parallel_prefetch=1,
            callbacks={"on_image": on_img_cancel},
        )
        db_c, _ = load_database(str(folder_c / ".kestrel"), "pipeline")
        assert len(db_c) == 15
        assert list(db_c["filename"]) == [s["name"] for s in specs[:15]]

        # 3. Error on image 14 (rows 11..13 buffered) -> flushes rows 11..13 + Error row 14 together!
        folder_e = _make_synthetic_folder(tmp_path / "error_flush", specs[:16])
        p3 = _MockPipelineHarness(dets, fail_quality_on={"IMG_0013.jpg"}).build_pipeline(use_gpu=True)
        p3.process_folder(str(folder_e), parallel_prefetch=1)
        db_e, _ = load_database(str(folder_e / ".kestrel"), "pipeline")
        assert len(db_e) == 16
        assert db_e.loc[db_e["filename"] == "IMG_0013.jpg", "species"].iloc[0] == "Error"
        assert (db_e.loc[db_e["filename"] != "IMG_0013.jpg", "species"] != "Error").all()

    def test_zero_interval_env_restores_every_image_save(self, tmp_path, monkeypatch):
        specs, dets = self._make_n_specs(14)
        folder = _make_synthetic_folder(tmp_path, specs)
        monkeypatch.setattr(pipeline_mod, "get_capture_time", lambda _p: None)
        monkeypatch.setenv("KESTREL_PIPELINE_ASYNC", "0")
        monkeypatch.setenv("KESTREL_DECODE_WORKERS", "1")
        monkeypatch.setenv("KESTREL_DB_SAVE_INTERVAL_SEC", "0")

        saves = [0]
        real_save = pipeline_mod.save_database

        def spy_save(df, path, *a, **k):
            saves[0] += 1
            return real_save(df, path, *a, **k)

        monkeypatch.setattr(pipeline_mod, "save_database", spy_save)
        p = _MockPipelineHarness(dets).build_pipeline(use_gpu=True)
        p.process_folder(str(folder), parallel_prefetch=1)
        # 14 per-image saves + 1 post-analysis strict save
        assert saves[0] == 15
