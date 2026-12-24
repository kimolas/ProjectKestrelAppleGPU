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


def test_siglip_opt_in_default_off_and_env_enable(tmp_path, monkeypatch):
    cm_dir = tmp_path / "coreml"
    cm_dir.mkdir()
    (cm_dir / "siglip2.mlpackage").mkdir()
    monkeypatch.setenv("KESTREL_COREML_DIR", str(cm_dir))
    monkeypatch.setattr(coreml_backend, "is_available", lambda: True)
    monkeypatch.delenv("KESTREL_COREML_SIGLIP", raising=False)

    assert coreml_backend.siglip_enabled() is False
    assert coreml_backend.try_build_session(tmp_path / "siglip2_b16_image_int8.onnx", kind="siglip_image") is None

    monkeypatch.setenv("KESTREL_COREML_SIGLIP", "1")
    assert coreml_backend.siglip_enabled() is True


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
