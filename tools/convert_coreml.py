#!/usr/bin/env python3
"""Convert Project Kestrel's ONNX models into native CoreML MLProgram (.mlpackage) bundles.

Usage:
    python tools/convert_coreml.py \
        --models-dir "/Applications/Project Kestrel.app/Contents/Resources/models" \
        --out-dir analyzer/models/coreml

Requires: coremltools, torch (2.7.x), onnx, onnx2torch, numpy.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import onnx
from onnx import TensorProto, numpy_helper
import torch
import torch.nn as nn
import torch.nn.functional as F
from onnx2torch import convert as onnx2torch_convert
from onnx2torch.node_converters import registry as o2t_reg
from onnx2torch.onnx_graph import OnnxGraph
from onnx2torch.onnx_node import OnnxNode
from onnx2torch.utils.common import OperationConverterResult, onnx_mapping_from_node
import coremltools as ct
from coremltools.converters.mil.frontend.torch.ops import _get_inputs
from coremltools.converters.mil.frontend.torch.torch_op_registry import register_torch_op


class _OnnxOneHot(nn.Module):
    """ONNX OneHot op converter for SAM-HQ decoder prompt encoding."""

    def __init__(self, axis: int = -1) -> None:
        super().__init__()
        self.axis = axis

    def forward(self, indices, depth, values):
        d = int(depth.item()) if isinstance(depth, torch.Tensor) else int(depth)
        idx = indices.long()
        idx = torch.where(idx < 0, idx + d, idx)
        valid = (idx >= 0) & (idx < d)
        clamped = torch.clamp(idx, 0, d - 1)
        oh = F.one_hot(clamped, num_classes=d).to(values.dtype)
        oh = oh * valid.unsqueeze(-1).to(values.dtype)
        out = values[0] + oh * (values[1] - values[0])
        axis = self.axis if self.axis >= 0 else out.ndim + self.axis
        if axis != out.ndim - 1:
            perm = list(range(out.ndim - 1))
            perm.insert(axis, out.ndim - 1)
            out = out.permute(*perm)
        return out


def _patch_converters() -> None:
    from coremltools.converters.mil import Builder as mb

    @register_torch_op
    def resolve_conj(context, node):
        context.add(_get_inputs(context, node, expected=1)[0], node.name)

    @register_torch_op
    def resolve_neg(context, node):
        context.add(_get_inputs(context, node, expected=1)[0], node.name)

    @register_torch_op
    def greater_equal(context, node):
        inputs = _get_inputs(context, node, expected=2)
        context.add(mb.greater_equal(x=inputs[0], y=inputs[1], name=node.name))

    onehot_desc = o2t_reg.OperationDescription(domain="", operation_type="OneHot", version=11)
    if onehot_desc not in o2t_reg._CONVERTER_REGISTRY:
        @o2t_reg.add_converter(operation_type="OneHot", version=11)
        def _convert_onehot(node: OnnxNode, graph: OnnxGraph) -> OperationConverterResult:
            axis = int(node.attributes.get("axis", -1))
            return OperationConverterResult(
                torch_module=_OnnxOneHot(axis=axis),
                onnx_mapping=onnx_mapping_from_node(node),
            )

    # Alias every onnx2torch op from its highest supported opset up to 21
    by_op = {}
    for desc, fn in list(o2t_reg._CONVERTER_REGISTRY.items()):
        if desc.domain == "":
            cur = by_op.get(desc.operation_type)
            if cur is None or desc.version > cur[0]:
                by_op[desc.operation_type] = (desc.version, fn)
    for op_type, (max_v, fn) in by_op.items():
        for v in range(max_v + 1, 22):
            dst = o2t_reg.OperationDescription(domain="", operation_type=op_type, version=v)
            if dst not in o2t_reg._CONVERTER_REGISTRY:
                o2t_reg._CONVERTER_REGISTRY[dst] = fn


def _prep_standard_onnx(path: Path) -> onnx.ModelProto:
    m = onnx.load(str(path), load_external_data=True)
    inits = {t.name: numpy_helper.to_array(t) for t in m.graph.initializer}
    # Also collect Constant node outputs so opset-18 Reduce* axes inputs can be folded to attributes
    for n in m.graph.node:
        if n.op_type == "Constant" and n.output:
            for a in n.attribute:
                if a.name == "value":
                    inits[n.output[0]] = numpy_helper.to_array(a.t)

    for n in m.graph.node:
        if n.op_type == "Reshape":
            for a in list(n.attribute):
                if a.name == "allowzero":
                    n.attribute.remove(a)
        elif n.op_type in ("ReduceMean", "ReduceMax", "ReduceMin") and len(n.input) == 2:
            axes_name = n.input[1]
            if axes_name in inits:
                axes_vals = [int(x) for x in np.atleast_1d(inits[axes_name]).tolist()]
                # Remove second input and attach opset-13 style 'axes' attribute
                del n.input[1]
                for a in list(n.attribute):
                    if a.name in ("axes", "noop_with_empty_axes"):
                        n.attribute.remove(a)
                n.attribute.append(onnx.helper.make_attribute("axes", axes_vals))
    return m


def _fold_wdq16_to_fp32(path: Path) -> onnx.ModelProto:
    m = onnx.load(str(path), load_external_data=True)
    inits = {t.name: numpy_helper.to_array(t) for t in m.graph.initializer}
    new_nodes = []
    for n in m.graph.node:
        if n.op_type == "DequantizeLinear" and n.input[0] in inits and n.input[1] in inits:
            x = inits[n.input[0]].astype(np.float32)
            s = inits[n.input[1]].astype(np.float32)
            zp = inits[n.input[2]].astype(np.float32) if len(n.input) > 2 and n.input[2] in inits else 0.0
            axis = 1
            for a in n.attribute:
                if a.name == "axis":
                    axis = a.i
            if s.ndim == 1 and x.ndim > 1:
                sh = [1] * x.ndim
                sh[axis] = -1
                s = s.reshape(sh)
                if isinstance(zp, np.ndarray) and zp.ndim == 1:
                    zp = zp.reshape(sh)
            inits[n.output[0]] = ((x - zp) * s).astype(np.float32)
        elif n.op_type == "Cast":
            for a in n.attribute:
                if a.name == "to" and a.i == TensorProto.FLOAT16:
                    a.i = TensorProto.FLOAT
            new_nodes.append(n)
        else:
            new_nodes.append(n)

    used_inputs = set()
    for n in new_nodes:
        used_inputs.update(n.input)
    del m.graph.node[:]
    m.graph.node.extend(new_nodes)
    del m.graph.initializer[:]
    for name, arr in inits.items():
        if name not in used_inputs:
            continue
        if arr.dtype == np.float16:
            arr = arr.astype(np.float32)
        m.graph.initializer.append(numpy_helper.from_array(arr, name=name))
    del m.graph.value_info[:]
    return m


MODEL_SPECS = {
    "mdv1000-cedar": ("speciesnet/mdv1000-cedar.onnx", "images", (1, 3, 640, 640), False),
    "mdv5a": ("speciesnet/mdv5a.onnx", "images", (1, 3, 1280, 1280), False),
    "sam_enc": ("speciesnet/sam_hq_vit_tiny_encoder.onnx", "input_image", (1, 3, 683, 1024), False),
    "sam_dec": ("speciesnet/sam_hq_vit_tiny_decoder.onnx", None, None, False),
    "quality_v5": ("quality/model.onnx", "input", (1, 4, 1024, 1024), False),
    "bioclip2": ("bioclip/bioclip2_image_wdq16.onnx", "image", (1, 3, 224, 224), True),
    "siglip2": ("siglip/siglip2_b16_image_wdq16.onnx", "image", (1, 3, 224, 224), True),
}


def _make_static_batch_bioclip(src: Path, batch_size: int) -> onnx.ModelProto:
    """Fold wdq16 BioCLIP 2 ONNX to FP32 and specialize static batch=1 shapes to ``batch_size``."""
    m = _fold_wdq16_to_fp32(src)
    if batch_size != 1:
        shape_map = {
            (1, 1024, -1): (batch_size, 1024, 256),
            (257, 1, 3072): (257, batch_size, 3072),
            (1, 257, 1, 3, 1024): (1, 257, batch_size, 3, 1024),
            (257, 1, 16, 64): (257, batch_size, 16, 64),
            (257, 1024): (257 * batch_size, 1024),
            (257, 1, 1024): (257, batch_size, 1024),
            (1, 257, 4096): (batch_size, 257, 4096),
            (1, 257, 1024): (batch_size, 257, 1024),
        }
        for idx, t in enumerate(list(m.graph.initializer)):
            if t.name == "/Expand_output_0__h":
                arr = numpy_helper.to_array(t)
                tiled = np.tile(arr, (batch_size, 1, 1))
                m.graph.initializer[idx].CopyFrom(numpy_helper.from_array(tiled, name=t.name))
            elif t.data_type in (TensorProto.INT64, TensorProto.INT32):
                arr = numpy_helper.to_array(t)
                if arr.ndim == 1:
                    tup = tuple(int(x) for x in arr.tolist())
                    if tup in shape_map:
                        new_arr = np.array(shape_map[tup], dtype=arr.dtype)
                        m.graph.initializer[idx].CopyFrom(numpy_helper.from_array(new_arr, name=t.name))
    for n in m.graph.node:
        if n.op_type == "Reshape":
            for a in list(n.attribute):
                if a.name == "allowzero":
                    n.attribute.remove(a)
    m.graph.input[0].type.tensor_type.shape.dim[0].dim_value = batch_size
    m.graph.output[0].type.tensor_type.shape.dim[0].dim_value = batch_size
    return m


def _save_multifunction_batches(batch_pkgs: dict[int, Path], dst: Path) -> None:
    """Combine per-batch static MLPackages into one weight-shared multifunction MLPackage."""
    desc = ct.utils.MultiFunctionDescriptor()
    for b, pkg_path in sorted(batch_pkgs.items()):
        desc.add_function(str(pkg_path), src_function_name="main", target_function_name=f"b{b}")
    desc.default_function_name = "b1"
    if dst.exists():
        shutil.rmtree(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    ct.utils.save_multifunction(desc, str(dst))


def _convert_bioclip_multifunction(src: Path, dst: Path, batch_sizes=(1, 2, 4)) -> None:
    """Convert BioCLIP 2 into a single weight-shared multifunction MLPackage (b1, b2, b4).

    Using static per-batch functions preserves full Metal GPU kernel fusion for B=1
    (38 ms vs 59 ms with EnumeratedShapes) while enabling faster batched GPU runs
    for multi-bird frames (B=2, B=4) with zero weight duplication.
    """
    work_dir = Path(tempfile.mkdtemp(prefix="kestrel_bioclip_mf_"))
    try:
        batch_pkgs: dict[int, Path] = {}
        for b in batch_sizes:
            onnx_b = _make_static_batch_bioclip(src, b)
            pt_model = onnx2torch_convert(onnx_b).eval()
            with torch.no_grad():
                traced = torch.jit.trace(pt_model, torch.zeros((b, 3, 224, 224), dtype=torch.float32))
            mlmodel = ct.convert(
                traced,
                inputs=[ct.TensorType(name="image", shape=(b, 3, 224, 224), dtype=np.float32)],
                convert_to="mlprogram",
                compute_precision=ct.precision.FLOAT16,
                compute_units=ct.ComputeUnit.ALL,
                minimum_deployment_target=ct.target.macOS15,
            )
            p = work_dir / f"bioclip2_b{b}.mlpackage"
            mlmodel.save(str(p))
            batch_pkgs[b] = p
        _save_multifunction_batches(batch_pkgs, dst)
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def _convert_sam_dec(src: Path, dst: Path, batch_sizes=(1, 2, 4)) -> None:
    """Convert SAM-HQ decoder subgraph (iou_predictions, low_res_masks) as a
    weight-shared multifunction MLPackage supporting B ∈ {1, 2, 4} prompt boxes.

    Drops the dynamic orig_im_size Resize node (mask unpad/resize runs in OpenCV
    at 1024-px or full resolution) so the transformer decoder executes on Apple
    Metal GPU in ~7.5 ms (B=1), ~10 ms (B=2), or ~15 ms (B=4 = 3.75 ms/box).
    """
    with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as tf:
        tmp_onnx = Path(tf.name)
    try:
        onnx.utils.extract_model(
            str(src),
            str(tmp_onnx),
            input_names=[
                "image_embeddings",
                "interm_embeddings",
                "point_coords",
                "point_labels",
                "mask_input",
                "has_mask_input",
            ],
            output_names=["iou_predictions", "low_res_masks"],
        )
        sub = _prep_standard_onnx(tmp_onnx)
    finally:
        tmp_onnx.unlink(missing_ok=True)

    pt_model = onnx2torch_convert(sub).eval()
    work_dir = Path(tempfile.mkdtemp(prefix="kestrel_samdec_mf_"))
    try:
        batch_pkgs: dict[int, Path] = {}
        emb = torch.randn(1, 256, 64, 64, dtype=torch.float32)
        interm = torch.randn(1, 1, 64, 64, 160, dtype=torch.float32)
        for b in batch_sizes:
            example_inputs = (
                emb,
                interm,
                torch.tensor([[[100.0 + i * 20.0, 100.0], [400.0, 400.0]] for i in range(b)], dtype=torch.float32),
                torch.tensor([[2.0, 3.0]] * b, dtype=torch.float32),
                torch.zeros(b, 1, 256, 256, dtype=torch.float32),
                torch.zeros(b, dtype=torch.float32),
            )
            with torch.no_grad():
                traced = torch.jit.trace(pt_model, example_inputs)

            mlmodel = ct.convert(
                traced,
                source="pytorch",
                convert_to="mlprogram",
                compute_precision=ct.precision.FLOAT16,
                compute_units=ct.ComputeUnit.CPU_AND_GPU,
                minimum_deployment_target=ct.target.macOS15,
                inputs=[
                    ct.TensorType(name="image_embeddings", shape=(1, 256, 64, 64), dtype=np.float32),
                    ct.TensorType(name="interm_embeddings", shape=(1, 1, 64, 64, 160), dtype=np.float32),
                    ct.TensorType(name="point_coords", shape=(b, 2, 2), dtype=np.float32),
                    ct.TensorType(name="point_labels", shape=(b, 2), dtype=np.float32),
                    ct.TensorType(name="mask_input", shape=(b, 1, 256, 256), dtype=np.float32),
                    ct.TensorType(name="has_mask_input", shape=(b,), dtype=np.float32),
                ],
            )
            p = work_dir / f"sam_dec_b{b}.mlpackage"
            mlmodel.save(str(p))
            batch_pkgs[b] = p
        _save_multifunction_batches(batch_pkgs, dst)
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def compile_mlpackage(mlpkg: Path, out_dir: Path, force: bool = False) -> Path:
    """Pre-compile ``.mlpackage`` into ``.mlmodelc`` for instant cold-launch loading."""
    target = out_dir / f"{mlpkg.stem}.mlmodelc"
    if target.is_dir() and (target / "coremldata.bin").is_file() and not force:
        print(f"[skip]    compile {mlpkg.name}: {target.name} already exists")
        return target
    t0 = time.perf_counter()
    if target.exists():
        shutil.rmtree(target)
    out_dir.mkdir(parents=True, exist_ok=True)
    # Prefer CoreML.framework compileModelAtURL (works without full Xcode installed).
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "analyzer"))
    from kestrel_analyzer.ml import coreml_backend
    import ctypes

    bridge = coreml_backend._get_bridge()
    if bridge is None:
        subprocess.run(["xcrun", "coremlcompiler", "compile", str(mlpkg), str(out_dir)], check=True)
    else:
        pool = bridge.pool_push()
        try:
            err = ctypes.c_void_p(0)
            compiled_url = bridge.send(
                bridge.cls("MLModel"),
                "compileModelAtURL:error:",
                (ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)),
                ctypes.c_void_p,
                bridge.nsurl_file(mlpkg),
                ctypes.byref(err),
            )
            if not compiled_url:
                raise RuntimeError(f"compileModelAtURL failed for {mlpkg.name}: {bridge.error_desc(err)}")
            temp_c = Path(bridge.py_str(bridge.send(compiled_url, "path")))
        finally:
            bridge.pool_drain(pool)
        try:
            shutil.copytree(temp_c, target)
        finally:
            shutil.rmtree(temp_c, ignore_errors=True)
    print(f"[compile] {mlpkg.name} -> {target.name} in {time.perf_counter() - t0:.1f}s", flush=True)
    return target


def convert_one(name: str, models_dir: Path, out_dir: Path, force: bool = False) -> bool:
    rel, in_name, shape, is_wdq = MODEL_SPECS[name]
    src = models_dir / rel
    dst = out_dir / f"{name}.mlpackage"
    if not src.is_file():
        print(f"[skip] {name}: source ONNX not found at {src}")
        return False
    if dst.exists() and not force:
        print(f"[skip] {name}: already exists at {dst} (use --force to overwrite)")
        return True

    t0 = time.perf_counter()
    if name == "sam_dec":
        print(f"[convert] {name} ({src.name}, multifunction b1/b2/b4 low-res subgraph) -> {dst} ...", flush=True)
        _convert_sam_dec(src, dst)
        print(f"[done]    {name} saved in {time.perf_counter() - t0:.1f}s", flush=True)
        return True

    if name == "bioclip2":
        print(f"[convert] {name} ({src.name}, multifunction b1/b2/b4 static ViT) -> {dst} ...", flush=True)
        _convert_bioclip_multifunction(src, dst)
        print(f"[done]    {name} saved in {time.perf_counter() - t0:.1f}s", flush=True)
        return True

    print(f"[convert] {name} ({src.name}, shape={shape}) -> {dst} ...", flush=True)
    onnx_model = _fold_wdq16_to_fp32(src) if is_wdq else _prep_standard_onnx(src)
    pt_model = onnx2torch_convert(onnx_model).eval()
    x_pt = torch.zeros(shape, dtype=torch.float32)
    with torch.no_grad():
        traced = torch.jit.trace(pt_model, x_pt)

    mlmodel = ct.convert(
        traced,
        inputs=[ct.TensorType(name=in_name, shape=shape, dtype=np.float32)],
        convert_to="mlprogram",
        compute_precision=ct.precision.FLOAT16,
        compute_units=ct.ComputeUnit.ALL,
        minimum_deployment_target=ct.target.macOS15,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    mlmodel.save(str(dst))
    print(f"[done]    {name} saved in {time.perf_counter() - t0:.1f}s", flush=True)
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models-dir", type=Path, default=Path("analyzer/models"))
    ap.add_argument("--out-dir", type=Path, default=Path("analyzer/models/coreml"))
    ap.add_argument("--only", nargs="*", choices=list(MODEL_SPECS.keys()), help="Subset of models to convert")
    ap.add_argument("--force", action="store_true", help="Overwrite existing .mlpackage / .mlmodelc bundles")
    ap.add_argument("--compile", action="store_true", help="Also pre-compile .mlpackage -> .mlmodelc")
    args = ap.parse_args()

    _patch_converters()
    targets = args.only or list(MODEL_SPECS.keys())
    ok = 0
    for name in targets:
        if convert_one(name, args.models_dir, args.out_dir, force=args.force):
            ok += 1
            if args.compile:
                mlpkg = args.out_dir / f"{name}.mlpackage"
                if mlpkg.is_dir():
                    compile_mlpackage(mlpkg, args.out_dir, force=args.force)
    print(f"\nConverted {ok}/{len(targets)} models into {args.out_dir}")
    return 0 if ok > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
