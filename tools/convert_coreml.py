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


def _convert_sam_dec(src: Path, dst: Path) -> None:
    """Convert SAM-HQ decoder subgraph (iou_predictions, low_res_masks) for single-box prompts.

    Drops the dynamic orig_im_size Resize node (which runs on CPU in OpenCV at 1.0000 IoU
    parity in ~6 ms) so the transformer decoder executes on Apple Metal GPU in ~15 ms.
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
    example_inputs = (
        torch.randn(1, 256, 64, 64, dtype=torch.float32),
        torch.randn(1, 1, 64, 64, 160, dtype=torch.float32),
        torch.tensor([[[100.0, 100.0], [400.0, 400.0]]], dtype=torch.float32),
        torch.tensor([[2.0, 3.0]], dtype=torch.float32),
        torch.zeros(1, 1, 256, 256, dtype=torch.float32),
        torch.zeros(1, dtype=torch.float32),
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
            ct.TensorType(name="point_coords", shape=(1, 2, 2), dtype=np.float32),
            ct.TensorType(name="point_labels", shape=(1, 2), dtype=np.float32),
            ct.TensorType(name="mask_input", shape=(1, 1, 256, 256), dtype=np.float32),
            ct.TensorType(name="has_mask_input", shape=(1,), dtype=np.float32),
        ],
    )
    dst.parent.mkdir(parents=True, exist_ok=True)
    mlmodel.save(str(dst))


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
        print(f"[convert] {name} ({src.name}, low-res single-box subgraph) -> {dst} ...", flush=True)
        _convert_sam_dec(src, dst)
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
    ap.add_argument("--force", action="store_true", help="Overwrite existing .mlpackage bundles")
    args = ap.parse_args()

    _patch_converters()
    targets = args.only or list(MODEL_SPECS.keys())
    ok = 0
    for name in targets:
        if convert_one(name, args.models_dir, args.out_dir, force=args.force):
            ok += 1
    print(f"\nConverted {ok}/{len(targets)} models into {args.out_dir}")
    return 0 if ok > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
