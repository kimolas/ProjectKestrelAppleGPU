"""Native Apple CoreML (MLProgram) drop-in session backend for Apple Silicon.

Replaces ONNX Runtime's fragmented ``CoreMLExecutionProvider`` (which splits
SAM-HQ into ~80 partitions and cannot run BioCLIP 2's int8/wdq16 graphs) with
single-partition FP16 CoreML ``.mlpackage`` / pre-compiled ``.mlmodelc`` models
executed directly on the Apple Neural Engine (ANE) and Metal GPU via macOS's
native ``CoreML.framework``.

Calling ``CoreML.framework`` directly through ``ctypes`` (instead of going
through ``coremltools``'s pybind11 proxy) has four major advantages:

1. **Releases the Python GIL during inference.** ``coremltools``'s
   ``libcoremlpython`` holds the GIL for the entire ``predict()`` call (~70 ms),
   stalling parallel RAW decode threads and preventing concurrent ANE + GPU
   execution. ``ctypes`` releases the GIL around every native call, unlocking
   true ~2x simultaneous ANE + Metal GPU + multi-core CPU overlap.
2. **Supports CoreML 15 multifunction weight-shared batching** (``b1`` / ``b2`` /
   ``b4`` via ``MLModelConfiguration.setFunctionName:``) so multi-bird frames
   run batched static Metal GPU kernels with zero weight duplication and zero
   ``B=1`` latency regression.
3. **Instant cold-start via pre-compiled ``.mlmodelc`` bundles** (with automatic
   fallback to compiling a sibling ``.mlpackage`` into
   ``~/Library/Caches/ProjectKestrel/coreml_compiled`` if a pre-compiled bundle
   is rejected across a future macOS upgrade).
4. **Zero runtime dependency on ``coremltools`` / ``sympy`` / ``networkx``** on
   Apple Silicon (``coremltools`` is only required offline for model conversion).

Exposes the exact subset of ``onnxruntime.InferenceSession`` used by
``ResilientOnnxSession`` and the Kestrel wrappers:
  - ``run(output_names, input_feed, run_options=None)``
  - ``get_inputs()`` / ``get_outputs()``
  - ``get_providers()``
  - ``supported_batch_sizes`` (tuple of static batch sizes, e.g. ``(1, 2, 4)``)

Environment controls:
  - ``KESTREL_COREML_NATIVE=0``       disable native CoreML completely
  - ``KESTREL_COREML_DIR=/path``      override ``.mlpackage``/``.mlmodelc`` dir
  - ``KESTREL_COREML_CACHE_DIR=/dir`` override compiled ``.mlmodelc`` cache dir
  - ``KESTREL_COREML_SIGLIP=0``       keep SigLIP 2 on ONNX CPU (default CoreML ANE)
  - ``KESTREL_COREML_CU_<KIND>=...``  override ComputeUnit (``CPU_AND_NE``,
                                      ``CPU_AND_GPU``, ``ALL``, ``CPU_ONLY``)
"""

from __future__ import annotations

import atexit
import ctypes
import hashlib
import os
import platform
import re
import shutil
import sys
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

# Empirically measured optimal ComputeUnit per model kind on Apple Silicon (M4 Pro)
# for 2-stage concurrent pipelining:
# - Stage A ("detector": mdv5a / mdv1000-cedar) owns the Apple Neural Engine (CPU_AND_NE).
# - Stage B ("sam_enc", "sam_dec", "bird_species", "quality_v5") runs on the Metal GPU
#   (CPU_AND_GPU) when mdv5a occupies ANE; when mdv1000-cedar (~8 ms ANE) is selected,
#   ResilientOnnxSession overrides bird_species to CPU_AND_NE (30 ms vs 38 ms GPU).
# - SigLIP 2 ("siglip_image", cos=0.99989 vs siglip2_b16_image_wdq.onnx) uses ANE (4 ms).
PREFERRED_COMPUTE_UNIT: Dict[str, str] = {
    "detector": "CPU_AND_NE",
    "bird_species": "CPU_AND_GPU",
    "siglip_image": "CPU_AND_NE",
    "quality_v5": "CPU_AND_GPU",
    "sam_enc": "CPU_AND_GPU",
    "sam_dec": "CPU_AND_GPU",
}

# MLComputeUnits enum values in macOS CoreML.framework:
#   MLComputeUnitsCPUOnly = 0
#   MLComputeUnitsCPUAndGPU = 1
#   MLComputeUnitsAll = 2
#   MLComputeUnitsCPUAndNeuralEngine = 3
_COMPUTE_UNIT_ENUM: Dict[str, int] = {
    "CPU_ONLY": 0,
    "CPU_AND_GPU": 1,
    "ALL": 2,
    "CPU_AND_NE": 3,
}

# MLMultiArrayDataType enum values in macOS CoreML.framework:
_ML_DTYPE_FLOAT16 = 65552   # 0x10000 | 16
_ML_DTYPE_FLOAT32 = 65568   # 0x10000 | 32
_ML_DTYPE_FLOAT64 = 65600   # 0x10000 | 64
_ML_DTYPE_INT32 = 131104    # 0x20000 | 32

_ML_DTYPE_TO_NUMPY: Dict[int, Any] = {
    _ML_DTYPE_FLOAT16: np.float16,
    _ML_DTYPE_FLOAT32: np.float32,
    _ML_DTYPE_FLOAT64: np.float64,
    _ML_DTYPE_INT32: np.int32,
}

# Friendly alias stems so a single .mlpackage / .mlmodelc name works regardless of
# whether the ONNX path is *_int8.onnx, *_wdq16.onnx, or the full filename stem.
_STEM_ALIASES: Dict[str, Sequence[str]] = {
    "bioclip2_image_int8": ("bioclip2", "bioclip2_image_int8"),
    "bioclip2_image_wdq16": ("bioclip2", "bioclip2_image_wdq16"),
    "siglip2_b16_image_int8": ("siglip2", "siglip2_b16_image_int8"),
    "siglip2_b16_image_wdq": ("siglip2", "siglip2_b16_image_wdq"),
    "siglip2_b16_image_wdq16": ("siglip2", "siglip2_b16_image_wdq16"),
    "sam_hq_vit_tiny_encoder": ("sam_enc", "sam_hq_vit_tiny_encoder"),
    "sam_hq_vit_tiny_decoder": ("sam_dec", "sam_hq_vit_tiny_decoder"),
    "model": ("quality_v5", "model"),
}

# Input tensor whose dim 0 carries the prompt/crop batch dimension for multifunction models.
_BATCHED_INPUT_HINTS: Dict[str, str] = {
    "sam_dec": "point_coords",
    "bird_species": "image",
}


@dataclass(frozen=True)
class _TensorMeta:
    name: str
    shape: List[int]
    type: str = "tensor(float)"


# ---------------------------------------------------------------------------
# Direct macOS Objective-C / CoreML.framework bridge (GIL-free via ctypes)
# ---------------------------------------------------------------------------

class _ObjCBridge:
    """Minimal, thread-safe ctypes bridge to macOS CoreML.framework (ARM64)."""

    def __init__(self) -> None:
        self._libobjc = ctypes.CDLL("/usr/lib/libobjc.A.dylib")
        ctypes.CDLL("/System/Library/Frameworks/Foundation.framework/Foundation")
        ctypes.CDLL("/System/Library/Frameworks/CoreML.framework/CoreML")

        self._libobjc.objc_getClass.argtypes = [ctypes.c_char_p]
        self._libobjc.objc_getClass.restype = ctypes.c_void_p
        self._libobjc.sel_registerName.argtypes = [ctypes.c_char_p]
        self._libobjc.sel_registerName.restype = ctypes.c_void_p

        self._msg_send_addr = ctypes.cast(self._libobjc.objc_msgSend, ctypes.c_void_p).value
        self._cls_cache: Dict[bytes, int] = {}
        self._sel_cache: Dict[bytes, int] = {}
        self._fn_cache: Dict[Tuple[Tuple[Any, ...], Any], Any] = {}
        self._lock = threading.Lock()

        # Verify CoreML MLModel class is actually present.
        if not self.cls("MLModel"):
            raise RuntimeError("CoreML.framework loaded but MLModel class is unavailable")

    def cls(self, name: str) -> int:
        key = name.encode("ascii")
        ptr = self._cls_cache.get(key)
        if ptr is None:
            ptr = self._libobjc.objc_getClass(key)
            if not ptr:
                raise RuntimeError(f"Objective-C class not found: {name}")
            self._cls_cache[key] = ptr
        return ptr

    def sel(self, name: str) -> int:
        key = name.encode("ascii")
        ptr = self._sel_cache.get(key)
        if ptr is None:
            ptr = self._libobjc.sel_registerName(key)
            self._sel_cache[key] = ptr
        return ptr

    def send(
        self,
        obj: int,
        selector: str,
        argtypes: Tuple[Any, ...] = (),
        restype: Any = ctypes.c_void_p,
        *args: Any,
    ) -> Any:
        key = (argtypes, restype)
        fn = self._fn_cache.get(key)
        if fn is None:
            with self._lock:
                fn = self._fn_cache.get(key)
                if fn is None:
                    fn = ctypes.CFUNCTYPE(restype, ctypes.c_void_p, ctypes.c_void_p, *argtypes)(
                        self._msg_send_addr
                    )
                    self._fn_cache[key] = fn
        return fn(obj, self.sel(selector), *args)

    def pool_push(self) -> int:
        raw = self.send(self.cls("NSAutoreleasePool"), "alloc")
        return self.send(raw, "init")

    def pool_drain(self, pool: int) -> None:
        if pool:
            self.send(pool, "drain", (), None)

    def nsstr(self, s: str) -> int:
        return self.send(
            self.cls("NSString"),
            "stringWithUTF8String:",
            (ctypes.c_char_p,),
            ctypes.c_void_p,
            s.encode("utf-8"),
        )

    def py_str(self, ns_str: int) -> str:
        if not ns_str:
            return ""
        raw = self.send(ns_str, "UTF8String", (), ctypes.c_char_p)
        return raw.decode("utf-8", errors="replace") if raw else ""

    def error_desc(self, err_ptr: ctypes.c_void_p) -> str:
        if not err_ptr or not err_ptr.value:
            return "unknown CoreML error"
        desc = self.send(err_ptr.value, "localizedDescription")
        return self.py_str(desc) or "unknown CoreML error"

    def nsnum_int(self, n: int) -> int:
        return self.send(
            self.cls("NSNumber"),
            "numberWithLongLong:",
            (ctypes.c_longlong,),
            ctypes.c_void_p,
            int(n),
        )

    def py_int(self, ns_num: int) -> int:
        return int(self.send(ns_num, "longLongValue", (), ctypes.c_longlong))

    def nsurl_file(self, path: Path | str) -> int:
        return self.send(
            self.cls("NSURL"),
            "fileURLWithPath:",
            (ctypes.c_void_p,),
            ctypes.c_void_p,
            self.nsstr(str(path)),
        )

    def nsarray(self, items: Sequence[int]) -> int:
        arr = self.send(
            self.cls("NSMutableArray"),
            "arrayWithCapacity:",
            (ctypes.c_ulong,),
            ctypes.c_void_p,
            len(items),
        )
        for it in items:
            self.send(arr, "addObject:", (ctypes.c_void_p,), None, it)
        return arr

    def py_int_list(self, ns_arr: int) -> List[int]:
        if not ns_arr:
            return []
        count = int(self.send(ns_arr, "count", (), ctypes.c_ulong))
        return [
            self.py_int(self.send(ns_arr, "objectAtIndex:", (ctypes.c_ulong,), ctypes.c_void_p, i))
            for i in range(count)
        ]

    def dict_keys(self, ns_dict: int) -> List[str]:
        if not ns_dict:
            return []
        keys_arr = self.send(ns_dict, "allKeys")
        count = int(self.send(keys_arr, "count", (), ctypes.c_ulong))
        return [
            self.py_str(self.send(keys_arr, "objectAtIndex:", (ctypes.c_ulong,), ctypes.c_void_p, i))
            for i in range(count)
        ]

    def read_multiarray_f32(self, ma: int) -> np.ndarray:
        shape = tuple(self.py_int_list(self.send(ma, "shape")))
        strides_elem = tuple(self.py_int_list(self.send(ma, "strides")))
        dtype_code = int(self.send(ma, "dataType", (), ctypes.c_long))
        np_dt = _ML_DTYPE_TO_NUMPY.get(dtype_code)
        if np_dt is None:
            raise RuntimeError(f"Unsupported CoreML MLMultiArray dataType code: {dtype_code}")
        if 0 in shape:
            return np.empty(shape, dtype=np.float32)
        ptr = self.send(ma, "dataPointer", (), ctypes.c_void_p)
        if not ptr:
            raise RuntimeError("CoreML MLMultiArray returned null dataPointer")
        itemsize = np.dtype(np_dt).itemsize
        if shape:
            max_elem_offset = sum((dim - 1) * st for dim, st in zip(shape, strides_elem))
        else:
            max_elem_offset = 0
        total_bytes = (max_elem_offset + 1) * itemsize
        raw = np.ctypeslib.as_array((ctypes.c_uint8 * total_bytes).from_address(ptr))
        view = np.lib.stride_tricks.as_strided(
            raw.view(np_dt),
            shape=shape,
            strides=tuple(st * itemsize for st in strides_elem),
        )
        # Always copy out as contiguous float32 BEFORE draining NSAutoreleasePool.
        return np.array(view, dtype=np.float32, copy=True, order="C")


_BRIDGE_LOCK = threading.Lock()
_BRIDGE: Optional[_ObjCBridge] = None
_BRIDGE_INIT_DONE = False
_BRIDGE_INIT_ERROR: Optional[str] = None
_COMPILE_LOCK = threading.Lock()
_TEMP_COMPILED_DIRS: List[Path] = []


def _cleanup_temp_compiled() -> None:
    for d in list(_TEMP_COMPILED_DIRS):
        try:
            shutil.rmtree(d, ignore_errors=True)
        except Exception:
            pass
    _TEMP_COMPILED_DIRS.clear()


atexit.register(_cleanup_temp_compiled)


def _get_bridge() -> Optional[_ObjCBridge]:
    global _BRIDGE, _BRIDGE_INIT_DONE, _BRIDGE_INIT_ERROR
    if _BRIDGE_INIT_DONE:
        return _BRIDGE
    with _BRIDGE_LOCK:
        if _BRIDGE_INIT_DONE:
            return _BRIDGE
        try:
            _BRIDGE = _ObjCBridge()
            _BRIDGE_INIT_ERROR = None
        except Exception as exc:
            _BRIDGE = None
            _BRIDGE_INIT_ERROR = f"{type(exc).__name__}: {exc}"
            try:
                from ..logging_utils import debug
                debug(f"[coreml_backend] CoreML.framework unavailable: {_BRIDGE_INIT_ERROR}")
            except Exception:
                pass
        _BRIDGE_INIT_DONE = True
        return _BRIDGE


def is_enabled() -> bool:
    """True on Apple Silicon macOS unless disabled via KESTREL_COREML_NATIVE=0."""
    if sys.platform != "darwin" or platform.machine().lower() != "arm64":
        return False
    env = os.environ.get("KESTREL_COREML_NATIVE", "1").strip().lower()
    return env not in {"0", "false", "no", "off"}


def siglip_enabled() -> bool:
    """True by default on Apple Silicon (cos=0.99989 vs siglip2_b16_image_wdq.onnx);
    set ``KESTREL_COREML_SIGLIP=0`` to force ONNX CPU."""
    env = os.environ.get("KESTREL_COREML_SIGLIP", "1").strip().lower()
    return env not in {"0", "false", "no", "off"}


def is_available() -> bool:
    if not is_enabled():
        return False
    return _get_bridge() is not None


def find_mlpackage(onnx_path: Path | str, kind: str = "") -> Optional[Path]:
    """Locate a pre-compiled ``.mlmodelc`` or ``.mlpackage`` matching ``onnx_path`` / ``kind``.

    Prefers ``.mlmodelc`` over ``.mlpackage`` when both exist in the same
    directory so pre-compiled bundles skip compilation on first launch.
    """
    p = Path(onnx_path)
    stem = p.stem
    candidate_stems = list(_STEM_ALIASES.get(stem, (stem,)))
    if kind and kind not in candidate_stems:
        candidate_stems.append(kind)

    search_dirs: List[Path] = []
    env_dir = os.environ.get("KESTREL_COREML_DIR", "").strip()
    if env_dir:
        search_dirs.append(Path(env_dir))
    # 1. Sibling of the .onnx file
    search_dirs.append(p.parent)
    # 2. <models_root>/coreml/ (e.g. models/speciesnet/mdv5a.onnx -> models/coreml/mdv5a.mlmodelc)
    search_dirs.append(p.parent.parent / "coreml")
    # 3. Repo/app models/coreml/ fallback
    try:
        from ..config import MODELS_DIR
        search_dirs.append(Path(MODELS_DIR) / "coreml")
    except Exception:
        pass

    seen = set()
    for d in search_dirs:
        if d in seen:
            continue
        seen.add(d)
        if not d.is_dir():
            continue
        for s in candidate_stems:
            for ext in (".mlmodelc", ".mlpackage"):
                cand = d / f"{s}{ext}"
                if cand.is_dir():
                    return cand
    return None


def _resolve_compute_unit(
    kind: str,
    compute_unit_override: Optional[str] = None,
) -> Tuple[int, str]:
    """Resolve ``(MLComputeUnits enum, name)``.

    Precedence: explicit ``KESTREL_COREML_CU_<KIND>`` env var >
    ``compute_unit_override`` > ``PREFERRED_COMPUTE_UNIT[kind]`` > ``"ALL"``.
    """
    env_override = os.environ.get(f"KESTREL_COREML_CU_{kind.upper()}", "").strip().upper()
    arg_override = str(compute_unit_override or "").strip().upper()
    name = env_override or arg_override or PREFERRED_COMPUTE_UNIT.get(kind, "ALL")
    if name not in _COMPUTE_UNIT_ENUM:
        name = "ALL"
    return _COMPUTE_UNIT_ENUM[name], name


def _package_fingerprint(mlpkg: Path) -> str:
    """Stable hash of package identity + manifest/weights metadata + macOS version."""
    h = hashlib.sha256()
    h.update(str(mlpkg.resolve()).encode("utf-8"))
    h.update(platform.mac_ver()[0].encode("utf-8"))
    for rel in (
        "Manifest.json",
        "Data/com.apple.CoreML/model.mlmodel",
        "Data/com.apple.CoreML/weights/weight.bin",
    ):
        f = mlpkg / rel
        try:
            st = f.stat()
            h.update(f"{rel}:{st.st_size}:{st.st_mtime_ns}".encode("ascii"))
        except OSError:
            pass
    return h.hexdigest()[:16]


def _default_cache_dir() -> Path:
    override = os.environ.get("KESTREL_COREML_CACHE_DIR", "").strip()
    if override:
        return Path(override)
    return Path.home() / "Library" / "Caches" / "ProjectKestrel" / "coreml_compiled"


def _compile_or_get_cached(bridge: _ObjCBridge, mlpkg: Path) -> Tuple[Path, bool]:
    """Return ``(compiled_mlmodelc_path, is_ephemeral_temp)``."""
    if mlpkg.suffix == ".mlmodelc":
        return mlpkg, False

    cache_dir = _default_cache_dir()
    cache_target = cache_dir / f"{mlpkg.stem}_{_package_fingerprint(mlpkg)}.mlmodelc"
    if (cache_target / "coremldata.bin").is_file():
        return cache_target, False

    with _COMPILE_LOCK:
        if (cache_target / "coremldata.bin").is_file():
            return cache_target, False

        pool = bridge.pool_push()
        try:
            err = ctypes.c_void_p(0)
            url = bridge.nsurl_file(mlpkg)
            compiled_url = bridge.send(
                bridge.cls("MLModel"),
                "compileModelAtURL:error:",
                (ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)),
                ctypes.c_void_p,
                url,
                ctypes.byref(err),
            )
            if not compiled_url:
                raise RuntimeError(
                    f"CoreML compileModelAtURL failed for {mlpkg.name}: {bridge.error_desc(err)}"
                )
            temp_compiled = Path(bridge.py_str(bridge.send(compiled_url, "path")))
        finally:
            bridge.pool_drain(pool)

        # Try moving/copying into persistent cache dir atomically so repeat launches are instant.
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
            staging = Path(tempfile.mkdtemp(prefix=f".{mlpkg.stem}_", suffix=".tmp", dir=str(cache_dir)))
            staged_modelc = staging / "model.mlmodelc"
            shutil.copytree(temp_compiled, staged_modelc)
            try:
                os.replace(staged_modelc, cache_target)
            except OSError:
                # Another process may have populated cache_target concurrently.
                if not (cache_target / "coremldata.bin").is_file():
                    raise
            finally:
                shutil.rmtree(staging, ignore_errors=True)
                shutil.rmtree(temp_compiled, ignore_errors=True)
            return cache_target, False
        except Exception:
            # Cache dir unwritable (e.g. sandbox): use the compiled temp dir and clean up on exit.
            _TEMP_COMPILED_DIRS.append(temp_compiled)
            return temp_compiled, True


def _parse_mil_functions(compiled_dir: Path) -> Dict[str, Tuple[List[str], List[str]]]:
    """Parse canonical ``(input_names, output_names)`` per MIL function in ``model.mil``."""
    mil_path = compiled_dir / "model.mil"
    if not mil_path.is_file():
        return {}
    try:
        text = mil_path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return {}

    headers = list(re.finditer(r"func\s+([A-Za-z_][A-Za-z0-9_]*)<[^>]+>\s*\(([^)]*)\)", text))
    if not headers:
        return {}

    funcs: Dict[str, Tuple[List[str], List[str]]] = {}
    for idx, match in enumerate(headers):
        fname = match.group(1)
        args_blob = match.group(2)
        in_names: List[str] = []
        for part in args_blob.split(","):
            m_name = re.search(r">\s*([A-Za-z_][A-Za-z0-9_]*)\s*$", part.strip())
            if m_name:
                in_names.append(m_name.group(1))

        body_start = match.end()
        body_end = headers[idx + 1].start() if idx + 1 < len(headers) else len(text)
        body = text[body_start:body_end]
        ret_matches = re.findall(r"\}\s*->\s*\(([^)]+)\)\s*;", body)
        out_names: List[str] = []
        if ret_matches:
            for tok in ret_matches[-1].split(","):
                name = tok.strip()
                if name:
                    out_names.append(name)
        funcs[fname] = (in_names, out_names)
    return funcs


def _parse_mil_io_order(compiled_dir: Path) -> Tuple[List[str], List[str]]:
    """Extract canonical (input_names, output_names) order for the primary MIL function."""
    funcs = _parse_mil_functions(compiled_dir)
    if not funcs:
        return [], []
    for preferred in ("main", "b1"):
        if preferred in funcs:
            return funcs[preferred]
    return next(iter(funcs.values()))


def _detect_batch_functions(funcs: Dict[str, Tuple[List[str], List[str]]]) -> Dict[int, str]:
    """Map integer batch sizes to multifunction names like ``b1``, ``b2``, ``b4``."""
    batch_funcs: Dict[int, str] = {}
    for fname in funcs:
        m = re.fullmatch(r"b(\d+)", fname)
        if m:
            b = int(m.group(1))
            if b >= 1:
                batch_funcs[b] = fname
    return batch_funcs


def _read_description_tensors(
    bridge: _ObjCBridge,
    desc_dict: int,
    preferred_order: Sequence[str],
) -> List[_TensorMeta]:
    keys = bridge.dict_keys(desc_dict)
    ordered: List[str] = []
    seen = set()
    for name in preferred_order:
        if name in keys and name not in seen:
            ordered.append(name)
            seen.add(name)
    for name in sorted(keys):
        if name not in seen:
            ordered.append(name)
            seen.add(name)

    metas: List[_TensorMeta] = []
    for name in ordered:
        feat = bridge.send(desc_dict, "objectForKey:", (ctypes.c_void_p,), ctypes.c_void_p, bridge.nsstr(name))
        shape: List[int] = []
        if feat:
            constraint = bridge.send(feat, "multiArrayConstraint")
            if constraint:
                shape = bridge.py_int_list(bridge.send(constraint, "shape"))
        metas.append(_TensorMeta(name=name, shape=shape))
    return metas


class CoreMLSession:
    """Drop-in ``ort.InferenceSession`` adapter backed directly by macOS ``CoreML.framework``.

    Releases the Python GIL during ``run()`` so parallel decode workers and other
    CoreML sessions on distinct compute units (e.g., ANE + Metal GPU) execute
    concurrently in hardware. Supports weight-shared multifunction batch sizes
    (``b1`` / ``b2`` / ``b4``) when present in the compiled bundle.
    """

    def __init__(
        self,
        mlpackage_path: Path | str,
        kind: str = "",
        *,
        compute_unit_override: Optional[str] = None,
    ) -> None:
        bridge = _get_bridge()
        if bridge is None:
            raise RuntimeError(
                f"CoreML.framework is unavailable on this platform ({_BRIDGE_INIT_ERROR or 'unsupported'})"
            )
        self._bridge = bridge
        self.mlpackage_path = Path(mlpackage_path).resolve()
        self.kind = kind
        cu_enum, cu_name = _resolve_compute_unit(kind, compute_unit_override=compute_unit_override)
        self._cu_name = cu_name
        self._cu_enum = cu_enum
        self._run_lock = threading.Lock()
        self._model_ptr: int = 0
        self._batch_model_ptrs: Dict[int, int] = {}
        self._batch_funcs: Dict[int, str] = {}
        self._mil_funcs: Dict[str, Tuple[List[str], List[str]]] = {}
        self._temp_compiled_dir: Optional[Path] = None

        compiled_dir, is_temp = _compile_or_get_cached(bridge, self.mlpackage_path)
        if is_temp:
            self._temp_compiled_dir = compiled_dir
        self._compiled_dir = compiled_dir

        try:
            self._init_from_compiled(compiled_dir)
        except Exception as load_exc:
            # If a pre-compiled .mlmodelc failed to load (e.g., after a major macOS
            # upgrade), fall back automatically to compiling a sibling .mlpackage.
            if self.mlpackage_path.suffix == ".mlmodelc":
                sibling_pkg = self.mlpackage_path.with_suffix(".mlpackage")
                if sibling_pkg.is_dir():
                    try:
                        from ..logging_utils import debug
                        debug(
                            f"[coreml_backend] precompiled {self.mlpackage_path.name} failed to load "
                            f"({load_exc}); recompiling sibling {sibling_pkg.name}"
                        )
                    except Exception:
                        pass
                    self.mlpackage_path = sibling_pkg
                    compiled_dir, is_temp = _compile_or_get_cached(bridge, sibling_pkg)
                    if is_temp:
                        self._temp_compiled_dir = compiled_dir
                    self._compiled_dir = compiled_dir
                    self._init_from_compiled(compiled_dir)
                    return
            raise

    def _load_mlmodel_ptr(self, compiled_dir: Path, function_name: Optional[str] = None) -> int:
        bridge = self._bridge
        pool = bridge.pool_push()
        cfg = 0
        try:
            err = ctypes.c_void_p(0)
            cfg = bridge.send(bridge.send(bridge.cls("MLModelConfiguration"), "alloc"), "init")
            bridge.send(cfg, "setComputeUnits:", (ctypes.c_long,), None, self._cu_enum)
            if function_name:
                bridge.send(cfg, "setFunctionName:", (ctypes.c_void_p,), None, bridge.nsstr(function_name))
            url = bridge.nsurl_file(compiled_dir)
            model_ptr = bridge.send(
                bridge.cls("MLModel"),
                "modelWithContentsOfURL:configuration:error:",
                (ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)),
                ctypes.c_void_p,
                url,
                cfg,
                ctypes.byref(err),
            )
            if not model_ptr:
                fn_label = f" (func={function_name})" if function_name else ""
                raise RuntimeError(
                    f"CoreML model load failed for {self.mlpackage_path.name}{fn_label}: "
                    f"{bridge.error_desc(err)}"
                )
            # Retain model_ptr so it outlives the local NSAutoreleasePool.
            bridge.send(model_ptr, "retain")
            return int(model_ptr)
        finally:
            if cfg:
                bridge.send(cfg, "release", (), None)
            bridge.pool_drain(pool)

    def _init_from_compiled(self, compiled_dir: Path) -> None:
        bridge = self._bridge
        self._mil_funcs = _parse_mil_functions(compiled_dir)
        self._batch_funcs = _detect_batch_functions(self._mil_funcs)
        default_func = self._batch_funcs.get(1) if 1 in self._batch_funcs else None

        model_ptr = self._load_mlmodel_ptr(compiled_dir, function_name=default_func)
        self._model_ptr = model_ptr
        if default_func is not None:
            self._batch_model_ptrs[1] = model_ptr

        pool = bridge.pool_push()
        try:
            model_desc = bridge.send(self._model_ptr, "modelDescription")
            in_dict = bridge.send(model_desc, "inputDescriptionsByName")
            out_dict = bridge.send(model_desc, "outputDescriptionsByName")
            if default_func and default_func in self._mil_funcs:
                mil_in, mil_out = self._mil_funcs[default_func]
            else:
                mil_in, mil_out = _parse_mil_io_order(compiled_dir)
            self._inputs = _read_description_tensors(bridge, in_dict, mil_in)
            self._outputs = _read_description_tensors(bridge, out_dict, mil_out)
            self._output_names = [o.name for o in self._outputs]
        finally:
            bridge.pool_drain(pool)

        hint = _BATCHED_INPUT_HINTS.get(self.kind)
        input_names = [i.name for i in self._inputs]
        if hint and hint in input_names:
            self._batched_input_name: Optional[str] = hint
        elif input_names:
            self._batched_input_name = input_names[0]
        else:
            self._batched_input_name = None

    @property
    def supported_batch_sizes(self) -> Tuple[int, ...]:
        """Static batch sizes compiled into this CoreML model (e.g. ``(1, 2, 4)``)."""
        if self._batch_funcs:
            return tuple(sorted(self._batch_funcs.keys()))
        return (1,)

    def _get_model_ptr_for_batch(self, batch_size: int) -> int:
        if batch_size == 1 or batch_size not in self._batch_funcs:
            return self._model_ptr
        ptr = self._batch_model_ptrs.get(batch_size)
        if ptr:
            return ptr
        ptr = self._load_mlmodel_ptr(self._compiled_dir, function_name=self._batch_funcs[batch_size])
        self._batch_model_ptrs[batch_size] = ptr
        return ptr

    def close(self) -> None:
        bridge = getattr(self, "_bridge", None)
        ptrs: List[int] = []
        primary = getattr(self, "_model_ptr", 0)
        if primary:
            self._model_ptr = 0
            ptrs.append(primary)
        batch_ptrs = getattr(self, "_batch_model_ptrs", None)
        if batch_ptrs:
            for p in list(batch_ptrs.values()):
                if p and p not in ptrs:
                    ptrs.append(p)
            batch_ptrs.clear()
        if ptrs and bridge is not None:
            pool = bridge.pool_push()
            try:
                for p in ptrs:
                    try:
                        bridge.send(p, "release", (), None)
                    except Exception:
                        pass
            finally:
                bridge.pool_drain(pool)
        tmp = getattr(self, "_temp_compiled_dir", None)
        if tmp is not None:
            self._temp_compiled_dir = None
            shutil.rmtree(tmp, ignore_errors=True)

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def get_providers(self) -> List[str]:
        return [f"CoreMLNative({self._cu_name})"]

    def get_inputs(self) -> List[_TensorMeta]:
        return list(self._inputs)

    def get_outputs(self) -> List[_TensorMeta]:
        return list(self._outputs)

    def run(
        self,
        output_names: Optional[Sequence[str]],
        input_feed: Dict[str, Any],
        run_options: Any = None,
    ) -> List[np.ndarray]:
        del run_options  # CoreML.framework does not use ORT RunOptions.
        with self._run_lock:
            if not self._model_ptr:
                raise RuntimeError(f"CoreML session ({self.kind}) has been closed")

            # Dispatch to matching static multifunction batch (b1/b2/b4) when available.
            batch_size = 1
            b_in = self._batched_input_name
            if b_in and b_in in input_feed and len(self._batch_funcs) > 1:
                val = input_feed[b_in]
                if hasattr(val, "shape") and len(val.shape) >= 1:
                    b = int(val.shape[0])
                    if b in self._batch_funcs:
                        batch_size = b
            model_ptr = self._get_model_ptr_for_batch(batch_size)

            bridge = self._bridge
            pool = bridge.pool_push()
            fp = 0
            # Keep contiguous float32 numpy backing arrays alive through predictionFromFeatures:error:
            keep_alive: List[np.ndarray] = []
            try:
                err = ctypes.c_void_p(0)
                ns_dict = bridge.send(
                    bridge.cls("NSMutableDictionary"),
                    "dictionaryWithCapacity:",
                    (ctypes.c_ulong,),
                    ctypes.c_void_p,
                    len(input_feed),
                )
                for key, val in input_feed.items():
                    arr = np.ascontiguousarray(val, dtype=np.float32)
                    keep_alive.append(arr)
                    ns_shape = bridge.nsarray([bridge.nsnum_int(d) for d in arr.shape])
                    ns_strides = bridge.nsarray([bridge.nsnum_int(s // 4) for s in arr.strides])
                    ma_alloc = bridge.send(bridge.cls("MLMultiArray"), "alloc")
                    ma = bridge.send(
                        ma_alloc,
                        "initWithDataPointer:shape:dataType:strides:deallocator:error:",
                        (
                            ctypes.c_void_p,
                            ctypes.c_void_p,
                            ctypes.c_long,
                            ctypes.c_void_p,
                            ctypes.c_void_p,
                            ctypes.POINTER(ctypes.c_void_p),
                        ),
                        ctypes.c_void_p,
                        arr.ctypes.data,
                        ns_shape,
                        _ML_DTYPE_FLOAT32,
                        ns_strides,
                        None,
                        ctypes.byref(err),
                    )
                    if not ma:
                        raise RuntimeError(
                            f"CoreML input MLMultiArray creation failed ({self.kind}, {key}): "
                            f"{bridge.error_desc(err)}"
                        )
                    try:
                        fv = bridge.send(
                            bridge.cls("MLFeatureValue"),
                            "featureValueWithMultiArray:",
                            (ctypes.c_void_p,),
                            ctypes.c_void_p,
                            ma,
                        )
                        bridge.send(
                            ns_dict,
                            "setObject:forKey:",
                            (ctypes.c_void_p, ctypes.c_void_p),
                            None,
                            fv,
                            bridge.nsstr(key),
                        )
                    finally:
                        bridge.send(ma, "release", (), None)

                fp_alloc = bridge.send(bridge.cls("MLDictionaryFeatureProvider"), "alloc")
                fp = bridge.send(
                    fp_alloc,
                    "initWithDictionary:error:",
                    (ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)),
                    ctypes.c_void_p,
                    ns_dict,
                    ctypes.byref(err),
                )
                if not fp:
                    raise RuntimeError(
                        f"CoreML feature provider init failed ({self.kind}): {bridge.error_desc(err)}"
                    )

                # Native ctypes call: releases the Python GIL for the entire ANE/GPU execution.
                out_fp = bridge.send(
                    model_ptr,
                    "predictionFromFeatures:error:",
                    (ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)),
                    ctypes.c_void_p,
                    fp,
                    ctypes.byref(err),
                )
                if not out_fp:
                    raise RuntimeError(
                        f"CoreML prediction failed ({self.kind}): {bridge.error_desc(err)}"
                    )

                names = list(output_names) if output_names else self._output_names
                results: List[np.ndarray] = []
                for name in names:
                    out_fv = bridge.send(
                        out_fp,
                        "featureValueForName:",
                        (ctypes.c_void_p,),
                        ctypes.c_void_p,
                        bridge.nsstr(name),
                    )
                    if not out_fv:
                        raise RuntimeError(
                            f"CoreML output feature missing ({self.kind}): {name!r}"
                        )
                    out_ma = bridge.send(out_fv, "multiArrayValue")
                    if not out_ma:
                        raise RuntimeError(
                            f"CoreML output feature is not MLMultiArray ({self.kind}): {name!r}"
                        )
                    results.append(bridge.read_multiarray_f32(out_ma))
                return results
            finally:
                keep_alive.clear()
                if fp:
                    bridge.send(fp, "release", (), None)
                bridge.pool_drain(pool)


def try_build_session(
    onnx_path: Path | str,
    kind: str = "",
    *,
    compute_unit_override: Optional[str] = None,
) -> Optional[CoreMLSession]:
    """Return a ``CoreMLSession`` for ``(onnx_path, kind)`` if enabled and available, else ``None``."""
    if not is_available():
        return None
    if kind == "siglip_image" and not siglip_enabled():
        return None
    mlpkg = find_mlpackage(onnx_path, kind=kind)
    if mlpkg is None:
        return None
    return CoreMLSession(mlpkg, kind=kind, compute_unit_override=compute_unit_override)


__all__ = [
    "CoreMLSession",
    "PREFERRED_COMPUTE_UNIT",
    "find_mlpackage",
    "is_available",
    "is_enabled",
    "siglip_enabled",
    "try_build_session",
]
