"""Real-hardware Apple Silicon CoreML integration, GIL-release, concurrency,
and end-to-end sequential-vs-async parity tests.

Skipped automatically on non-Apple-Silicon hosts or when converted ``.mlpackage``
models are absent so upstream CI on Windows/Linux remains unaffected.
"""

from __future__ import annotations

import json
import os
import platform
import resource
import shutil
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from kestrel_analyzer.config import (
    BIOCLIP_IMAGE_MODEL_PATH,
    DEFAULT_DETECTOR_NAME,
    DETECTOR_ONNX_PATHS,
    KESTREL_DIR_NAME,
    MODELS_DIR,
    SAM_DEC_ONNX_PATH,
    SAM_ENC_ONNX_PATH,
    SIGLIP_MODELS_DIR,
)
from kestrel_analyzer.database import load_database
from kestrel_analyzer.ml import coreml_backend, quality
from kestrel_analyzer.ml.speciesnet_sam_hq import DetectorSAMHQWrapper, OnnxSamPredictor
from kestrel_analyzer.ml.provider_coordinator import ProviderCoordinator
from kestrel_analyzer.pipeline import AnalysisPipeline

_IS_APPLE_SILICON = sys.platform == "darwin" and platform.machine().lower() == "arm64"
_COREML_DIR = Path(MODELS_DIR) / "coreml"
_REQUIRED_PKGS = [
    _COREML_DIR / f"{name}.mlpackage"
    for name in ("mdv5a", "mdv1000-cedar", "sam_enc", "sam_dec", "bioclip2", "quality_v5")
]
_REQUIRED_ONNX = [
    DETECTOR_ONNX_PATHS["mdv5a"],
    DETECTOR_ONNX_PATHS["mdv1000-cedar"],
    Path(SAM_ENC_ONNX_PATH),
    Path(SAM_DEC_ONNX_PATH),
    Path(BIOCLIP_IMAGE_MODEL_PATH),
    Path(quality.MODEL_PATH),
    SIGLIP_MODELS_DIR / "siglip2_b16_image_int8.onnx",
    SIGLIP_MODELS_DIR / "siglip2_b16_image.data",
]

pytestmark = [
    pytest.mark.integration,
    pytest.mark.filterwarnings("ignore:datetime.datetime.utcnow:DeprecationWarning"),
    pytest.mark.skipif(
        not _IS_APPLE_SILICON or not coreml_backend.is_available(),
        reason="Native CoreML.framework requires Apple Silicon macOS",
    ),
    pytest.mark.skipif(
        not all(p.exists() for p in _REQUIRED_PKGS + _REQUIRED_ONNX),
        reason="Pre-converted CoreML .mlpackage or ONNX models missing",
    ),
]


class TestCoreMLNativeRuntime:
    def test_all_converted_models_load_infer_cache_and_close(self, tmp_path, monkeypatch):
        cache_dir = tmp_path / "cm_cache"
        monkeypatch.setenv("KESTREL_COREML_CACHE_DIR", str(cache_dir))

        specs = [
            ("detector", DETECTOR_ONNX_PATHS["mdv5a"]),
            ("detector", DETECTOR_ONNX_PATHS["mdv1000-cedar"]),
            ("sam_enc", Path(SAM_ENC_ONNX_PATH)),
            ("sam_dec", Path(SAM_DEC_ONNX_PATH)),
            ("bird_species", Path(BIOCLIP_IMAGE_MODEL_PATH)),
            ("quality_v5", Path(quality.MODEL_PATH)),
        ]
        rng = np.random.default_rng(123)
        precompiled_used = 0
        for kind, onnx_path in specs:
            s = coreml_backend.try_build_session(onnx_path, kind=kind)
            assert s is not None, f"CoreML session missing for {kind}"
            assert s.get_providers()[0].startswith("CoreMLNative(")
            if s.mlpackage_path.suffix == ".mlmodelc":
                precompiled_used += 1
            feed = {
                inp.name: rng.random(inp.shape, dtype=np.float32)
                for inp in s.get_inputs()
            }
            outs = s.run(None, feed)
            assert len(outs) == len(s.get_outputs())
            for o in outs:
                assert o.dtype == np.float32 and np.isfinite(o).all()
            s.close()
            s.close()  # idempotent
            with pytest.raises(RuntimeError, match="closed"):
                s.run(None, feed)

        # Explicitly verify .mlpackage -> compiled cache compilation path as well
        pkg_sess = coreml_backend.CoreMLSession(_COREML_DIR / "quality_v5.mlpackage", kind="quality_v5")
        try:
            assert pkg_sess.get_providers() == ["CoreMLNative(CPU_AND_GPU)"]
        finally:
            pkg_sess.close()
        cached = list(cache_dir.glob("*.mlmodelc"))
        assert len(cached) >= 1
        if all((_COREML_DIR / f"{n}.mlmodelc").is_dir() for n in ("mdv5a", "mdv1000-cedar", "sam_enc", "sam_dec", "bioclip2", "quality_v5")):
            assert precompiled_used == len(specs)

    def test_coreml_session_releases_python_gil_during_inference(self):
        s = coreml_backend.try_build_session(DETECTOR_ONNX_PATHS["mdv5a"], kind="detector")
        assert s is not None
        try:
            x = np.ascontiguousarray(np.random.rand(1, 3, 1280, 1280), dtype=np.float32)
            s.run(None, {"images": x})  # warmup

            ticks = []
            stop = threading.Event()

            def ticker():
                while not stop.is_set():
                    ticks.append(time.perf_counter())
                    time.sleep(0.002)

            th = threading.Thread(target=ticker)
            th.start()
            time.sleep(0.02)
            t0 = time.perf_counter()
            s.run(None, {"images": x})
            t1 = time.perf_counter()
            time.sleep(0.02)
            stop.set()
            th.join()

            inside = [t for t in ticks if t0 + 0.005 < t < t1 - 0.005]
            assert len(inside) >= 5, f"Expected GIL release during CoreML predict, got only {len(inside)} ticks"
        finally:
            s.close()

    def test_true_ane_and_metal_gpu_concurrent_execution(self):
        s_md = coreml_backend.try_build_session(DETECTOR_ONNX_PATHS["mdv5a"], kind="detector")
        s_sam = coreml_backend.try_build_session(Path(SAM_ENC_ONNX_PATH), kind="sam_enc")
        s_bio = coreml_backend.try_build_session(Path(BIOCLIP_IMAGE_MODEL_PATH), kind="bird_species")
        s_q = coreml_backend.try_build_session(Path(quality.MODEL_PATH), kind="quality_v5")
        assert all(s is not None for s in (s_md, s_sam, s_bio, s_q))
        try:
            x_md = np.ascontiguousarray(np.random.rand(1, 3, 1280, 1280), dtype=np.float32)
            x_sam = np.ascontiguousarray(np.random.rand(1, 3, 683, 1024) * 255.0, dtype=np.float32)
            x_bio = np.ascontiguousarray(np.random.rand(1, 3, 224, 224), dtype=np.float32)
            q_in = s_q.get_inputs()[0].name
            x_q = np.ascontiguousarray(np.random.rand(1, 4, 1024, 1024), dtype=np.float32)

            # Warmup
            for _ in range(2):
                s_md.run(None, {"images": x_md})
                s_sam.run(None, {"input_image": x_sam})
                s_bio.run(None, {"image": x_bio})
                s_q.run(None, {q_in: x_q})

            n = 6
            t0 = time.perf_counter()
            for _ in range(n):
                s_md.run(None, {"images": x_md})
                s_sam.run(None, {"input_image": x_sam})
                s_bio.run(None, {"image": x_bio})
                s_q.run(None, {q_in: x_q})
            t_seq = time.perf_counter() - t0

            errs = []

            def run_ane():
                try:
                    for _ in range(n):
                        s_md.run(None, {"images": x_md})
                except Exception as exc:
                    errs.append(exc)

            t0 = time.perf_counter()
            th = threading.Thread(target=run_ane)
            th.start()
            for _ in range(n):
                s_sam.run(None, {"input_image": x_sam})
                s_bio.run(None, {"image": x_bio})
                s_q.run(None, {q_in: x_q})
            th.join()
            t_par = time.perf_counter() - t0

            assert errs == []
            assert t_par < t_seq * 0.85, f"Expected ANE||GPU speedup, got par={t_par:.3f}s vs seq={t_seq:.3f}s"
        finally:
            for s in (s_md, s_sam, s_bio, s_q):
                s.close()

    def test_sam_dec_coreml_vs_ort_cpu_mask_parity_on_real_fixture(self, set_d_path):
        if not set_d_path.exists():
            pytest.skip("set_d JPEG fixture absent")
        jpgs = sorted(set_d_path.glob("*.JPG"))
        if not jpgs:
            pytest.skip("No JPG fixtures in set_d")

        w_gpu = DetectorSAMHQWrapper(use_gpu=True, detector_name="mdv5a")
        w_gpu.ensure_loaded()
        coord_cpu = ProviderCoordinator(user_gpu_enabled=False)
        pred_cpu = OnnxSamPredictor(Path(SAM_ENC_ONNX_PATH), Path(SAM_DEC_ONNX_PATH), coord_cpu)

        checked = 0
        for p in jpgs[:3]:
            img = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
            dets = w_gpu.detect_animals(img, str(p), threshold=0.15)
            if not dets:
                continue
            h, w = img.shape[:2]
            emb, interm, rhw, ohw = w_gpu.predictor.encode(img)
            for d in dets[:2]:
                bx = d["bbox"]
                box = (
                    int(bx[0] * w),
                    int(bx[1] * h),
                    int((bx[0] + bx[2]) * w),
                    int((bx[1] + bx[3]) * h),
                )
                m_gpu, iou_gpu = w_gpu.predictor.decode_box(emb, interm, box, rhw, ohw)
                m_cpu, iou_cpu = pred_cpu.decode_box(emb, interm, box, rhw, ohw)
                overlap = float(np.logical_and(m_gpu, m_cpu).sum()) / max(
                    1, int(np.logical_or(m_gpu, m_cpu).sum())
                )
                assert overlap >= 0.995, f"{p.name}: mask IoU {overlap:.5f} < 0.995"
                assert abs(iou_gpu - iou_cpu) < 0.01
                checked += 1
        assert checked >= 1

    def test_autorelease_pool_soak_has_bounded_memory(self):
        s_q = coreml_backend.try_build_session(Path(quality.MODEL_PATH), kind="quality_v5")
        assert s_q is not None
        try:
            q_in = s_q.get_inputs()[0].name
            x = np.ascontiguousarray(np.random.rand(1, 4, 1024, 1024), dtype=np.float32)
            for _ in range(5):
                s_q.run(None, {q_in: x})
            rss_before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            for _ in range(30):
                outs = s_q.run(None, {q_in: x})
                assert outs[0].dtype == np.float32
            rss_after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            # On macOS ru_maxrss is in bytes; 30 runs of 16 MB tensors must not leak hundreds of MB.
            growth_mb = (rss_after - rss_before) / (1024.0 * 1024.0)
            assert growth_mb < 150.0, f"Unexpected RSS growth during CoreML soak: {growth_mb:.1f} MB"
        finally:
            s_q.close()

    def test_multifunction_sam_dec_and_bioclip2_batch_parity(self):
        rng = np.random.default_rng(42)

        # 1. BioCLIP 2 multifunction b1 / b2 / b4 on Metal GPU
        s_bio = coreml_backend.try_build_session(
            Path(BIOCLIP_IMAGE_MODEL_PATH), kind="bird_species", compute_unit_override="CPU_AND_GPU"
        )
        assert s_bio is not None
        try:
            assert s_bio.supported_batch_sizes == (1, 2, 4)
            x4 = rng.standard_normal((4, 3, 224, 224)).astype(np.float32)
            singles = np.concatenate(
                [s_bio.run(None, {"image": x4[i : i + 1]})[0] for i in range(4)], axis=0
            )
            singles /= np.maximum(np.linalg.norm(singles, axis=1, keepdims=True), 1e-12)

            b2_a = s_bio.run(None, {"image": x4[0:2]})[0]
            b2_b = s_bio.run(None, {"image": x4[2:4]})[0]
            b2 = np.concatenate([b2_a, b2_b], axis=0)
            b2 /= np.maximum(np.linalg.norm(b2, axis=1, keepdims=True), 1e-12)
            cos_b2 = float(np.min(np.sum(singles * b2, axis=1)))
            assert cos_b2 >= 0.9995, f"BioCLIP B=2 cosine {cos_b2:.6f} < 0.9995"

            b4 = s_bio.run(None, {"image": x4})[0]
            b4 /= np.maximum(np.linalg.norm(b4, axis=1, keepdims=True), 1e-12)
            cos_b4 = float(np.min(np.sum(singles * b4, axis=1)))
            assert cos_b4 >= 0.9995, f"BioCLIP B=4 cosine {cos_b4:.6f} < 0.9995"
        finally:
            s_bio.close()

        # 2. SAM-HQ decoder multifunction b1 / b2 / b4 on Metal GPU
        s_dec = coreml_backend.try_build_session(Path(SAM_DEC_ONNX_PATH), kind="sam_dec")
        assert s_dec is not None
        try:
            assert s_dec.supported_batch_sizes == (1, 2, 4)
            img_emb = rng.standard_normal((1, 256, 64, 64)).astype(np.float32) * 0.1
            interm = rng.standard_normal((1, 1, 64, 64, 160)).astype(np.float32) * 0.1
            pts4 = np.array(
                [
                    [[100, 100], [400, 350]],
                    [[500, 150], [850, 450]],
                    [[200, 300], [600, 620]],
                    [[50, 50], [950, 650]],
                ],
                dtype=np.float32,
            )
            lbl4 = np.tile(np.array([[2.0, 3.0]], dtype=np.float32), (4, 1))

            ref_ious, ref_lrs = [], []
            for i in range(4):
                iou_i, lr_i = s_dec.run(
                    None,
                    {
                        "image_embeddings": img_emb,
                        "interm_embeddings": interm,
                        "point_coords": pts4[i : i + 1],
                        "point_labels": lbl4[i : i + 1],
                        "mask_input": np.zeros((1, 1, 256, 256), dtype=np.float32),
                        "has_mask_input": np.zeros((1,), dtype=np.float32),
                    },
                )
                ref_ious.append(float(iou_i[0, 0]))
                ref_lrs.append(lr_i[0, 0])

            iou4, lr4 = s_dec.run(
                None,
                {
                    "image_embeddings": img_emb,
                    "interm_embeddings": interm,
                    "point_coords": pts4,
                    "point_labels": lbl4,
                    "mask_input": np.zeros((4, 1, 256, 256), dtype=np.float32),
                    "has_mask_input": np.zeros((4,), dtype=np.float32),
                },
            )
            for i in range(4):
                assert abs(float(iou4[i, 0]) - ref_ious[i]) < 0.005
                m_ref = ref_lrs[i] > 0.0
                m_bat = lr4[i, 0] > 0.0
                inter = int(np.logical_and(m_ref, m_bat).sum())
                union = int(np.logical_or(m_ref, m_bat).sum())
                if union > 0:
                    assert inter / union >= 0.995
        finally:
            s_dec.close()

    def test_adaptive_bioclip_compute_unit_by_detector(self, monkeypatch):
        monkeypatch.delenv("KESTREL_COREML_CU_BIRD_SPECIES", raising=False)

        p_v5 = AnalysisPipeline(use_gpu=True, detector_name="mdv5a")
        p_v5.load_models()
        assert p_v5.species_clf.providers_used == ["CoreMLNative(CPU_AND_GPU)"]

        p_cedar = AnalysisPipeline(use_gpu=True, detector_name="mdv1000-cedar")
        p_cedar.load_models()
        assert p_cedar.species_clf.providers_used == ["CoreMLNative(CPU_AND_NE)"]

        monkeypatch.setenv("KESTREL_COREML_CU_BIRD_SPECIES", "CPU_AND_GPU")
        p_override = AnalysisPipeline(use_gpu=True, detector_name="mdv1000-cedar")
        p_override.load_models()
        assert p_override.species_clf.providers_used == ["CoreMLNative(CPU_AND_GPU)"]

    def test_compact_mask_vs_full_res_crop_parity_on_real_fixture(self, set_d_path):
        if not set_d_path.exists():
            pytest.skip("set_d JPEG fixture absent")
        jpgs = sorted(set_d_path.glob("*.JPG"))
        if not jpgs:
            pytest.skip("No JPG fixtures in set_d")

        w = DetectorSAMHQWrapper(use_gpu=True, detector_name="mdv5a")
        w.ensure_loaded()
        checked = 0
        for p in jpgs[:3]:
            img = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
            oh, ow = img.shape[:2]
            dets = w.detect_animals(img, str(p), threshold=0.15)
            if not dets:
                continue
            m_full, boxes_full, _, _ = w.segment_animals(img, dets, compact_masks=False)
            m_cmp, boxes_cmp, _, _ = w.segment_animals(img, dets, compact_masks=True)
            assert len(m_full) == len(m_cmp) == len(boxes_full) == len(boxes_cmp)
            for i in range(len(m_full)):
                assert max(m_cmp[i].shape) <= 1024
                bf = w.get_square_crop_box(m_full[i])
                bc = w.get_square_crop_box(m_cmp[i], orig_hw=(oh, ow))
                tol = max(16, int(0.01 * max(oh, ow)))
                for k in ("x_min", "x_max", "y_min", "y_max"):
                    assert abs(bc[k] - bf[k]) <= tol, f"{p.name} det {i} {k}: {bc[k]} vs {bf[k]}"
                checked += 1
        assert checked >= 1


class TestCoreMLPipelineRealFixtureParity:
    def test_real_fixtures_sequential_vs_async_exact_parity_and_callbacks(
        self, tmp_path, set_d_path, monkeypatch
    ):
        if not set_d_path.exists():
            pytest.skip("set_d JPEG fixture absent")
        jpgs = sorted(set_d_path.glob("*.JPG"))
        if len(jpgs) < 2:
            pytest.skip("Need at least 2 JPG fixtures")

        work_seq = tmp_path / "seq"
        work_async = tmp_path / "async"
        work_seq.mkdir()
        work_async.mkdir()
        for f in jpgs:
            shutil.copy2(f, work_seq / f.name)
            shutil.copy2(f, work_async / f.name)

        pipe = AnalysisPipeline(use_gpu=True, detector_name=DEFAULT_DETECTOR_NAME)

        # Sequential baseline
        monkeypatch.setenv("KESTREL_PIPELINE_ASYNC", "0")
        monkeypatch.setenv("KESTREL_DECODE_WORKERS", "1")
        pipe.process_folder(str(work_seq), parallel_prefetch=1, detection_threshold=0.20)

        # Full async optimized run with live disk-visibility assertions
        monkeypatch.setenv("KESTREL_PIPELINE_ASYNC", "1")
        monkeypatch.delenv("KESTREL_DECODE_WORKERS", raising=False)
        cb_files = []

        def on_thumb(d):
            exp = work_async / d["export_path"]
            assert exp.is_file() and exp.stat().st_size > 0

        def on_img(e):
            for c in json.loads(e["crops_json"]):
                cp = work_async / c["crop_path"]
                assert cp.is_file() and cp.stat().st_size > 0
            cb_files.append(e["filename"])

        pipe.process_folder(
            str(work_async),
            parallel_prefetch=3,
            detection_threshold=0.20,
            callbacks={"on_thumbnail": on_thumb, "on_image": on_img},
        )

        db_seq, _ = load_database(str(work_seq / KESTREL_DIR_NAME), "pipeline")
        db_async, _ = load_database(str(work_async / KESTREL_DIR_NAME), "pipeline")
        assert cb_files == list(db_seq["filename"])
        assert list(db_seq["filename"]) == list(db_async["filename"])
        for col in ("scene_count", "similar", "species", "family", "primary_crop_index"):
            assert list(db_seq[col]) == list(db_async[col]), f"column mismatch: {col}"
        np.testing.assert_allclose(
            db_seq["quality"].astype(float).values,
            db_async["quality"].astype(float).values,
            atol=1e-4,
        )
