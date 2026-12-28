"""Unit tests for kestrel_analyzer.ml.coreml_backend."""

from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from kestrel_analyzer.ml import coreml_backend

pytestmark = pytest.mark.unit


def test_find_mlpackage_resolves_all_aliases(tmp_path, monkeypatch):
    cm_dir = tmp_path / "coreml"
    cm_dir.mkdir()
    for name in (
        "mdv5a.mlpackage",
        "mdv1000-cedar.mlpackage",
        "bioclip2.mlpackage",
        "siglip2.mlpackage",
        "sam_enc.mlpackage",
        "sam_dec.mlpackage",
        "quality_v5.mlpackage",
    ):
        (cm_dir / name).mkdir()
    monkeypatch.setenv("KESTREL_COREML_DIR", str(cm_dir))

    assert coreml_backend.find_mlpackage(tmp_path / "speciesnet/mdv5a.onnx", "detector") == cm_dir / "mdv5a.mlpackage"
    assert coreml_backend.find_mlpackage(tmp_path / "speciesnet/mdv1000-cedar.onnx", "detector") == cm_dir / "mdv1000-cedar.mlpackage"
    assert coreml_backend.find_mlpackage(tmp_path / "bioclip/bioclip2_image_int8.onnx", "bird_species") == cm_dir / "bioclip2.mlpackage"
    assert coreml_backend.find_mlpackage(tmp_path / "bioclip/bioclip2_image_wdq16.onnx", "bird_species") == cm_dir / "bioclip2.mlpackage"
    assert coreml_backend.find_mlpackage(tmp_path / "siglip/siglip2_b16_image_int8.onnx", "siglip_image") == cm_dir / "siglip2.mlpackage"
    assert coreml_backend.find_mlpackage(tmp_path / "speciesnet/sam_hq_vit_tiny_encoder.onnx", "sam_enc") == cm_dir / "sam_enc.mlpackage"
    assert coreml_backend.find_mlpackage(tmp_path / "speciesnet/sam_hq_vit_tiny_decoder.onnx", "sam_dec") == cm_dir / "sam_dec.mlpackage"
    assert coreml_backend.find_mlpackage(tmp_path / "quality/model.onnx", "quality_v5") == cm_dir / "quality_v5.mlpackage"


def test_find_mlpackage_accepts_precompiled_mlmodelc(tmp_path, monkeypatch):
    cm_dir = tmp_path / "coreml"
    cm_dir.mkdir()
    (cm_dir / "sam_dec.mlmodelc").mkdir()
    monkeypatch.setenv("KESTREL_COREML_DIR", str(cm_dir))

    found = coreml_backend.find_mlpackage(tmp_path / "sam_hq_vit_tiny_decoder.onnx", "sam_dec")
    assert found == cm_dir / "sam_dec.mlmodelc"


def test_siglip_default_on_and_env_disable(tmp_path, monkeypatch):
    cm_dir = tmp_path / "coreml"
    cm_dir.mkdir()
    (cm_dir / "siglip2.mlpackage").mkdir()
    monkeypatch.setenv("KESTREL_COREML_DIR", str(cm_dir))
    monkeypatch.setattr(coreml_backend, "is_available", lambda: True)
    monkeypatch.delenv("KESTREL_COREML_SIGLIP", raising=False)

    assert coreml_backend.siglip_enabled() is True
    assert coreml_backend.find_mlpackage(tmp_path / "siglip2_b16_image_wdq.onnx", kind="siglip_image") == cm_dir / "siglip2.mlpackage"

    monkeypatch.setenv("KESTREL_COREML_SIGLIP", "0")
    assert coreml_backend.siglip_enabled() is False
    assert coreml_backend.try_build_session(tmp_path / "siglip2_b16_image_wdq.onnx", kind="siglip_image") is None


def test_try_build_session_returns_none_when_unavailable_or_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(coreml_backend, "is_available", lambda: False)
    assert coreml_backend.try_build_session(tmp_path / "mdv5a.onnx", kind="detector") is None

    monkeypatch.setattr(coreml_backend, "is_available", lambda: True)
    monkeypatch.setenv("KESTREL_COREML_DIR", str(tmp_path))
    monkeypatch.setattr(coreml_backend, "find_mlpackage", lambda *_a, **_k: None)
    assert coreml_backend.try_build_session(tmp_path / "nonexistent.onnx", kind="detector") is None


@pytest.mark.parametrize("val", ["0", "false", "FALSE", "no", "off"])
def test_disable_env_flag_variants(monkeypatch, val):
    monkeypatch.setenv("KESTREL_COREML_NATIVE", val)
    assert coreml_backend.is_enabled() is False
    assert coreml_backend.is_available() is False


def test_non_apple_silicon_platform_disabled(monkeypatch):
    monkeypatch.delenv("KESTREL_COREML_NATIVE", raising=False)
    monkeypatch.setattr(coreml_backend.sys, "platform", "linux")
    assert coreml_backend.is_enabled() is False

    monkeypatch.setattr(coreml_backend.sys, "platform", "darwin")
    monkeypatch.setattr(coreml_backend.platform, "machine", lambda: "x86_64")
    assert coreml_backend.is_enabled() is False


def test_preferred_compute_unit_stage_disjointness_and_overrides(monkeypatch):
    # Stage A (detector) owns ANE; Stage B (sam_enc, sam_dec, bird_species, quality_v5) owns GPU.
    assert coreml_backend.PREFERRED_COMPUTE_UNIT["detector"] == "CPU_AND_NE"
    for stage_b_kind in ("sam_enc", "sam_dec", "bird_species", "quality_v5"):
        assert coreml_backend.PREFERRED_COMPUTE_UNIT[stage_b_kind] == "CPU_AND_GPU"

    cu_enum, cu_name = coreml_backend._resolve_compute_unit("detector")
    assert (cu_enum, cu_name) == (3, "CPU_AND_NE")

    monkeypatch.setenv("KESTREL_COREML_CU_BIRD_SPECIES", "CPU_AND_NE")
    assert coreml_backend._resolve_compute_unit("bird_species") == (3, "CPU_AND_NE")

    monkeypatch.setenv("KESTREL_COREML_CU_BIRD_SPECIES", "INVALID_UNIT")
    assert coreml_backend._resolve_compute_unit("bird_species") == (2, "ALL")


def test_parse_mil_io_order_single_and_multi_output(tmp_path):
    mil = tmp_path / "model.mil"
    mil.write_text(
        """program(1.3)
{
    func main<ios18>(tensor<fp32, [1, 3, 683, 1024]> input_image, tensor<fp32, [1, 2]> point_labels) {
        tensor<fp16, [1, 256, 64, 64]> var_6100 = identity(x = input_image);
        tensor<fp16, [1, 1, 64, 64, 160]> var_6105 = identity(x = point_labels);
    } -> (var_6100, var_6105);
}
""",
        encoding="utf-8",
    )
    ins, outs = coreml_backend._parse_mil_io_order(tmp_path)
    assert ins == ["input_image", "point_labels"]
    assert outs == ["var_6100", "var_6105"]

    # Missing file degrades cleanly to empty lists
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    assert coreml_backend._parse_mil_io_order(empty_dir) == ([], [])


def test_package_fingerprint_changes_with_weights(tmp_path):
    pkg = tmp_path / "demo.mlpackage"
    weights = pkg / "Data" / "com.apple.CoreML" / "weights"
    weights.mkdir(parents=True)
    (pkg / "Manifest.json").write_text('{"v": 1}', encoding="utf-8")
    (weights / "weight.bin").write_bytes(b"\x00" * 16)

    fp1 = coreml_backend._package_fingerprint(pkg)
    fp2 = coreml_backend._package_fingerprint(pkg)
    assert fp1 == fp2 and len(fp1) == 16

    (weights / "weight.bin").write_bytes(b"\x00" * 32)
    fp3 = coreml_backend._package_fingerprint(pkg)
    assert fp3 != fp1


def test_find_mlpackage_prefers_mlmodelc_over_mlpackage_in_same_dir(tmp_path, monkeypatch):
    cm_dir = tmp_path / "coreml"
    cm_dir.mkdir()
    (cm_dir / "bioclip2.mlpackage").mkdir()
    (cm_dir / "bioclip2.mlmodelc").mkdir()
    monkeypatch.setenv("KESTREL_COREML_DIR", str(cm_dir))

    found = coreml_backend.find_mlpackage(tmp_path / "bioclip2_image_int8.onnx", "bird_species")
    assert found == cm_dir / "bioclip2.mlmodelc"


def test_compute_unit_override_precedence(monkeypatch):
    monkeypatch.delenv("KESTREL_COREML_CU_BIRD_SPECIES", raising=False)
    # Default for bird_species is CPU_AND_GPU
    assert coreml_backend._resolve_compute_unit("bird_species") == (1, "CPU_AND_GPU")
    # Explicit arg override wins over default
    assert coreml_backend._resolve_compute_unit("bird_species", compute_unit_override="CPU_AND_NE") == (
        3,
        "CPU_AND_NE",
    )
    # Explicit env override wins over arg override
    monkeypatch.setenv("KESTREL_COREML_CU_BIRD_SPECIES", "CPU_ONLY")
    assert coreml_backend._resolve_compute_unit("bird_species", compute_unit_override="CPU_AND_NE") == (
        0,
        "CPU_ONLY",
    )


def test_parse_mil_functions_and_detect_batch_functions_multifunction(tmp_path):
    mil = tmp_path / "model.mil"
    mil.write_text(
        """program(1.3)
{
    func b1<ios18>(tensor<fp32, [1, 3, 224, 224]> image) {
        tensor<fp16, [1, 768]> emb = identity(x = image);
    } -> (emb);
    func b2<ios18>(tensor<fp32, [2, 3, 224, 224]> image) {
        tensor<fp16, [2, 768]> emb = identity(x = image);
    } -> (emb);
    func b4<ios18>(tensor<fp32, [4, 3, 224, 224]> image) {
        tensor<fp16, [4, 768]> emb = identity(x = image);
    } -> (emb);
}
""",
        encoding="utf-8",
    )
    funcs = coreml_backend._parse_mil_functions(tmp_path)
    assert set(funcs.keys()) == {"b1", "b2", "b4"}
    assert funcs["b1"] == (["image"], ["emb"])
    assert funcs["b4"] == (["image"], ["emb"])
    assert coreml_backend._detect_batch_functions(funcs) == {1: "b1", 2: "b2", 4: "b4"}
    # Primary IO order falls back to b1 when there is no "main"
    assert coreml_backend._parse_mil_io_order(tmp_path) == (["image"], ["emb"])


def test_coreml_session_precompiled_failure_falls_back_to_sibling_mlpackage(tmp_path, monkeypatch):
    bad_modelc = tmp_path / "demo.mlmodelc"
    bad_modelc.mkdir()
    good_pkg = tmp_path / "demo.mlpackage"
    good_pkg.mkdir()
    compiled_from_pkg = tmp_path / "recompiled.mlmodelc"
    compiled_from_pkg.mkdir()

    fake_bridge = object()
    monkeypatch.setattr(coreml_backend, "_get_bridge", lambda: fake_bridge)

    compile_calls = []

    def fake_compile(_bridge, p):
        compile_calls.append(p)
        if p == bad_modelc:
            return bad_modelc, False
        return compiled_from_pkg, False

    init_calls = []

    def fake_init_from_compiled(self, cdir):
        init_calls.append(cdir)
        if cdir == bad_modelc:
            raise RuntimeError("incompatible macOS precompiled mlmodelc")
        self._model_ptr = 1001
        self._inputs = []
        self._outputs = []
        self._output_names = []
        self._batched_input_name = None

    monkeypatch.setattr(coreml_backend, "_compile_or_get_cached", fake_compile)
    monkeypatch.setattr(coreml_backend.CoreMLSession, "_init_from_compiled", fake_init_from_compiled)
    monkeypatch.setattr(coreml_backend.CoreMLSession, "close", lambda self: None)

    sess = coreml_backend.CoreMLSession(bad_modelc, kind="bird_species")
    assert compile_calls == [bad_modelc.resolve(), good_pkg.resolve()]
    assert init_calls == [bad_modelc.resolve(), compiled_from_pkg]
    assert sess.mlpackage_path == good_pkg.resolve()
    assert sess._compiled_dir == compiled_from_pkg


def test_coreml_session_lazy_batch_model_load_and_close_releases_all(tmp_path, monkeypatch):
    loaded_funcs = []
    released_ptrs = []

    class _FakeBridge:
        def pool_push(self):
            return 1

        def pool_drain(self, _p):
            pass

        def send(self, obj, sel, *_args):
            if sel == "release":
                released_ptrs.append(obj)
            return 0

    sess = coreml_backend.CoreMLSession.__new__(coreml_backend.CoreMLSession)
    sess._bridge = _FakeBridge()
    sess._compiled_dir = tmp_path
    sess.mlpackage_path = tmp_path
    sess.kind = "bird_species"
    sess._cu_name = "CPU_AND_GPU"
    sess._cu_enum = 1
    sess._model_ptr = 101
    sess._batch_funcs = {1: "b1", 2: "b2", 4: "b4"}
    sess._batch_model_ptrs = {1: 101}
    sess._temp_compiled_dir = None

    next_ptr = [200]

    def fake_load(_cdir, function_name=None):
        loaded_funcs.append(function_name)
        next_ptr[0] += 1
        return next_ptr[0]

    monkeypatch.setattr(sess, "_load_mlmodel_ptr", fake_load)

    assert sess.supported_batch_sizes == (1, 2, 4)
    assert sess._get_model_ptr_for_batch(1) == 101
    p2 = sess._get_model_ptr_for_batch(2)
    assert p2 == sess._get_model_ptr_for_batch(2)  # cached
    p4 = sess._get_model_ptr_for_batch(4)
    assert loaded_funcs == ["b2", "b4"]
    assert p2 != p4 and p2 != 101

    sess.close()
    assert set(released_ptrs) == {101, p2, p4}
    assert sess._model_ptr == 0
    assert sess._batch_model_ptrs == {}
