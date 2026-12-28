"""Metadata-aware RAW+JPEG pairing.

Cameras (and photo-library exports such as Google Takeout + local RAW archives)
often place a RAW file (e.g. ``DSC04337.ARW``) and its companion JPEG
(``DSC04337.jpg``, or a copy-disambiguated name such as ``DSC05086(1).ARW`` +
``DSC05086.jpg``) in the same date folder.

This module is the single source of truth for deciding whether a RAW and a JPEG
in the same directory represent the same capture:

* **Discovery / analysis / display** use it to combine matching pairs so only
  the RAW is analyzed and displayed, while keeping unrelated same-stem JPEGs
  (e.g. camera counter wrap or a different shot) independent instead of
  silently dropping them.
* **Downstream actions** (reject move, undo reject, favorites copy/move, XMP
  metadata write/embed) use it so whatever happens to the RAW automatically
  applies to its paired JPEG by default — and never sweeps up an unrelated
  same-stem JPEG whose metadata disagrees.

Reading metadata is header-only (no full RAW decode via LibRaw/rawpy), only
runs when a folder actually has overlapping RAW+JPEG stem candidates, and is
cached by ``(path, mtime_ns, size)``.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime
import os
import re
import struct
import threading
from pathlib import Path
from typing import Iterable

from . import raw_exif

# ---------------------------------------------------------------------------
# Constants & tolerances
# ---------------------------------------------------------------------------

# Capture-time agreement window for in-camera RAW+JPEG pairs and cloud/Takeout
# previews (Sony ARW vs Google Photos preview frequently rounds by 1 second).
DEFAULT_TIME_TOLERANCE_SECONDS = 5.0

# Allow an exact integer-hour timezone offset (1h..14h, within 5s of the hour)
# ONLY when corroborated by matching camera model and additional metadata.
_MAX_TZ_OFFSET_HOURS = 14

# Orientation-invariant aspect ratio tolerance (8%). Easily covers RAW active
# sensor border vs JPEG crop (e.g. 6024x4024 vs 6000x4000 is ~0.2%), while
# rejecting heavily cropped edits (1:1 vs 3:2 is 33%, 16:9 vs 4:3 is 25%).
_ASPECT_RATIO_TOLERANCE = 0.08

# Ignore tiny embedded preview/thumbnail dimensions in TIFF IFD0.
_MIN_FULL_DIMENSION = 400

# Bounded stat-keyed metadata cache so repeated folder inspections / CSV loads
# / batch rejects do zero redundant disk I/O.
_META_CACHE_MAX = 4096
_meta_cache_lock = threading.Lock()
_meta_cache: OrderedDict[tuple[str, int, int], "ImagePairMeta"] = OrderedDict()

# Copy-disambiguation suffixes added by Google Takeout / macOS / Finder when a
# file was downloaded or copied beside an existing name, e.g. ``DSC05086(1)``,
# ``DSC05086 (1)``, ``DSC05086 1``. Intentionally narrow (1-2 digits) so real
# frame numbers are never stripped.
_COPY_SUFFIX_RE = re.compile(r"(?:\s*\(\d{1,2}\)|\s+\d{1,2})$")

# TIFF EXIF tag numbers read by our lightweight header parser.
_TAG_IMAGE_WIDTH = 0x0100
_TAG_IMAGE_LENGTH = 0x0101
_TAG_MAKE = 0x010F
_TAG_MODEL = 0x0110
_TAG_DATETIME = 0x0132
_TAG_SUB_IFDS = 0x014A
_TAG_EXPOSURE_TIME = 0x829A
_TAG_FNUMBER = 0x829D
_TAG_EXIF_IFD = 0x8769
_TAG_ISO = 0x8827
_TAG_DATETIME_ORIGINAL = 0x9003
_TAG_DATETIME_DIGITIZED = 0x9004
_TAG_FOCAL_LENGTH = 0x920A
_TAG_EXIF_IMAGE_WIDTH = 0xA002
_TAG_EXIF_IMAGE_HEIGHT = 0xA003

_TIFF_TYPE_SIZES = {
    1: 1,   # BYTE
    2: 1,   # ASCII
    3: 2,   # SHORT
    4: 4,   # LONG
    5: 8,   # RATIONAL
    7: 1,   # UNDEFINED
    9: 4,   # SLONG
    10: 8,  # SRATIONAL
}


@dataclass(frozen=True)
class ImagePairMeta:
    """Lightweight header-only EXIF summary used to verify RAW+JPEG pairs."""

    capture_time: datetime | None = None
    make: str = ""
    model: str = ""
    width: int | None = None
    height: int | None = None
    exposure_time: float | None = None
    f_number: float | None = None
    iso: int | None = None
    focal_length: float | None = None

    @property
    def has_any_exif(self) -> bool:
        return bool(
            self.capture_time is not None
            or self.make
            or self.model
            or self.exposure_time is not None
            or self.f_number is not None
            or self.iso is not None
            or self.focal_length is not None
        )


# ---------------------------------------------------------------------------
# Stem helpers
# ---------------------------------------------------------------------------

def exact_stem(filename: str) -> str:
    """Lowercased basename without its final extension."""
    return os.path.splitext(filename)[0].lower()


def normalized_copy_stem(filename: str) -> str:
    """Lowercased stem with a trailing copy-disambiguation suffix removed.

    Examples:
      * ``DSC05086(1).ARW`` -> ``dsc05086``
      * ``DSC05086 (2).jpg`` -> ``dsc05086``
      * ``DSC05086 1.jpg`` -> ``dsc05086``
      * ``DSC05086.ARW`` -> ``dsc05086``
    """
    stem = exact_stem(filename)
    stripped = _COPY_SUFFIX_RE.sub("", stem).strip()
    return stripped or stem


# ---------------------------------------------------------------------------
# Value coercion helpers
# ---------------------------------------------------------------------------

def _to_float(val) -> float | None:
    if val is None:
        return None
    if isinstance(val, (int, float)):
        f = float(val)
        return f if f > 0 else None
    if isinstance(val, tuple) and len(val) == 2:
        try:
            num, den = float(val[0]), float(val[1])
            return (num / den) if den != 0 and (num / den) > 0 else None
        except (TypeError, ValueError, ZeroDivisionError):
            return None
    # PIL IFDRational / exifread Ratio
    if hasattr(val, "numerator") and hasattr(val, "denominator"):
        try:
            den = float(val.denominator)
            if den == 0:
                return None
            f = float(val.numerator) / den
            return f if f > 0 else None
        except (TypeError, ValueError, ZeroDivisionError):
            return None
    if hasattr(val, "num") and hasattr(val, "den"):
        try:
            den = float(val.den)
            if den == 0:
                return None
            f = float(val.num) / den
            return f if f > 0 else None
        except (TypeError, ValueError, ZeroDivisionError):
            return None
    s = str(val).strip()
    if not s:
        return None
    if "/" in s:
        parts = s.split("/", 1)
        try:
            den = float(parts[1])
            if den == 0:
                return None
            f = float(parts[0]) / den
            return f if f > 0 else None
        except (TypeError, ValueError, ZeroDivisionError):
            return None
    try:
        f = float(s)
        return f if f > 0 else None
    except (TypeError, ValueError):
        return None


def _to_int(val) -> int | None:
    if val is None:
        return None
    if isinstance(val, (list, tuple)) and val:
        val = val[0]
    if isinstance(val, bool):
        return None
    if isinstance(val, int):
        return val if val > 0 else None
    f = _to_float(val)
    if f is None:
        return None
    n = int(round(f))
    return n if n > 0 else None


def _clean_str(val) -> str:
    if val is None:
        return ""
    if isinstance(val, bytes):
        val = val.decode("ascii", errors="ignore")
    return " ".join(str(val).replace("\x00", " ").strip().split())


def _try_parse_dt(val) -> datetime | None:
    s = _clean_str(val)
    if not s:
        return None
    try:
        return raw_exif._parse_datetime(s)
    except ValueError:
        return None


# ---------------------------------------------------------------------------
# Fast header-only metadata extraction
# ---------------------------------------------------------------------------

def _read_pillow_pair_meta(filepath: Path) -> ImagePairMeta:
    """Read header-only metadata from JPEG/PNG/TIFF via Pillow."""
    try:
        from PIL import Image
    except ImportError:
        return ImagePairMeta()

    try:
        with Image.open(filepath) as img:
            w, h = img.size
            width = int(w) if w and w > 0 else None
            height = int(h) if h and h > 0 else None

            exif = None
            try:
                exif = img.getexif()
            except Exception:
                exif = None

            if not exif:
                return ImagePairMeta(width=width, height=height)

            make = _clean_str(exif.get(_TAG_MAKE))
            model = _clean_str(exif.get(_TAG_MODEL))

            sub = {}
            try:
                sub = exif.get_ifd(_TAG_EXIF_IFD) or {}
            except Exception:
                sub = {}

            dt = (
                _try_parse_dt(sub.get(_TAG_DATETIME_ORIGINAL))
                or _try_parse_dt(sub.get(_TAG_DATETIME_DIGITIZED))
                or _try_parse_dt(exif.get(_TAG_DATETIME_ORIGINAL))
                or _try_parse_dt(exif.get(_TAG_DATETIME))
            )

            exposure_time = _to_float(sub.get(_TAG_EXPOSURE_TIME) or exif.get(_TAG_EXPOSURE_TIME))
            f_number = _to_float(sub.get(_TAG_FNUMBER) or exif.get(_TAG_FNUMBER))
            iso = _to_int(sub.get(_TAG_ISO) or exif.get(_TAG_ISO))
            focal_length = _to_float(sub.get(_TAG_FOCAL_LENGTH) or exif.get(_TAG_FOCAL_LENGTH))

            return ImagePairMeta(
                capture_time=dt,
                make=make,
                model=model,
                width=width,
                height=height,
                exposure_time=exposure_time,
                f_number=f_number,
                iso=iso,
                focal_length=focal_length,
            )
    except Exception:
        return ImagePairMeta()


def _tiff_read_value(f, endian: str, type_: int, count: int, raw_value: bytes, tiff_start: int):
    """Read a scalar / ASCII / rational value from a TIFF IFD entry."""
    unit = _TIFF_TYPE_SIZES.get(type_)
    if not unit or count <= 0 or count > 1024:
        return None
    total = unit * count
    if total <= 4:
        data = raw_value[:total]
    else:
        offset = tiff_start + struct.unpack(endian + "I", raw_value)[0]
        pos = f.tell()
        try:
            f.seek(offset)
            data = f.read(total)
        except OSError:
            return None
        finally:
            f.seek(pos)
        if len(data) < total:
            return None

    if type_ == 2:  # ASCII
        return data.decode("ascii", errors="ignore")
    if type_ == 3:  # SHORT
        return struct.unpack(endian + "H", data[:2])[0]
    if type_ == 4:  # LONG
        return struct.unpack(endian + "I", data[:4])[0]
    if type_ == 5 and len(data) >= 8:  # RATIONAL
        num, den = struct.unpack(endian + "II", data[:8])
        return (num, den) if den != 0 else None
    if type_ == 9:  # SLONG
        return struct.unpack(endian + "i", data[:4])[0]
    if type_ == 10 and len(data) >= 8:  # SRATIONAL
        num, den = struct.unpack(endian + "ii", data[:8])
        return (num, den) if den != 0 else None
    return None


def _tiff_walk_pair_meta(f, endian: str, offset: int, tiff_start: int, out: dict, depth: int = 0) -> None:
    if depth > 4 or offset <= 0:
        return
    try:
        f.seek(offset)
        raw_n = f.read(2)
        if len(raw_n) < 2:
            return
        num_entries = struct.unpack(endian + "H", raw_n)[0]
    except (OSError, struct.error):
        return
    if num_entries > 256:
        return

    exif_ifd_offset = None
    sub_ifd_offsets: list[int] = []
    ifd_w: int | None = None
    ifd_h: int | None = None

    for _ in range(num_entries):
        entry = f.read(12)
        if len(entry) < 12:
            break
        tag, type_, count = struct.unpack(endian + "HHI", entry[:8])
        raw_val = entry[8:12]

        if tag == _TAG_EXIF_IFD:
            exif_ifd_offset = tiff_start + struct.unpack(endian + "I", raw_val)[0]
        elif tag == _TAG_SUB_IFDS and type_ in (4, 13) and 1 <= count <= 8:
            if count == 1:
                sub_ifd_offsets.append(tiff_start + struct.unpack(endian + "I", raw_val)[0])
            else:
                ptr = tiff_start + struct.unpack(endian + "I", raw_val)[0]
                pos = f.tell()
                try:
                    f.seek(ptr)
                    buf = f.read(4 * count)
                    if len(buf) == 4 * count:
                        for sub_off in struct.unpack(endian + ("I" * count), buf):
                            sub_ifd_offsets.append(tiff_start + sub_off)
                except (OSError, struct.error):
                    pass
                finally:
                    f.seek(pos)
        elif tag == _TAG_MAKE and not out.get("make"):
            v = _tiff_read_value(f, endian, type_, count, raw_val, tiff_start)
            if v:
                out["make"] = _clean_str(v)
        elif tag == _TAG_MODEL and not out.get("model"):
            v = _tiff_read_value(f, endian, type_, count, raw_val, tiff_start)
            if v:
                out["model"] = _clean_str(v)
        elif tag == _TAG_DATETIME_ORIGINAL and not out.get("dt_orig"):
            v = _tiff_read_value(f, endian, type_, count, raw_val, tiff_start)
            dt = _try_parse_dt(v)
            if dt:
                out["dt_orig"] = dt
        elif tag == _TAG_DATETIME_DIGITIZED and not out.get("dt_dig"):
            v = _tiff_read_value(f, endian, type_, count, raw_val, tiff_start)
            dt = _try_parse_dt(v)
            if dt:
                out["dt_dig"] = dt
        elif tag == _TAG_DATETIME and not out.get("dt_fallback"):
            v = _tiff_read_value(f, endian, type_, count, raw_val, tiff_start)
            dt = _try_parse_dt(v)
            if dt:
                out["dt_fallback"] = dt
        elif tag == _TAG_EXPOSURE_TIME and out.get("exposure_time") is None:
            v = _tiff_read_value(f, endian, type_, count, raw_val, tiff_start)
            fv = _to_float(v)
            if fv is not None:
                out["exposure_time"] = fv
        elif tag == _TAG_FNUMBER and out.get("f_number") is None:
            v = _tiff_read_value(f, endian, type_, count, raw_val, tiff_start)
            fv = _to_float(v)
            if fv is not None:
                out["f_number"] = fv
        elif tag == _TAG_ISO and out.get("iso") is None:
            v = _tiff_read_value(f, endian, type_, count, raw_val, tiff_start)
            iv = _to_int(v)
            if iv is not None:
                out["iso"] = iv
        elif tag == _TAG_FOCAL_LENGTH and out.get("focal_length") is None:
            v = _tiff_read_value(f, endian, type_, count, raw_val, tiff_start)
            fv = _to_float(v)
            if fv is not None:
                out["focal_length"] = fv
        elif tag == _TAG_EXIF_IMAGE_WIDTH:
            v = _tiff_read_value(f, endian, type_, count, raw_val, tiff_start)
            iv = _to_int(v)
            if iv and iv >= _MIN_FULL_DIMENSION:
                out["exif_w"] = iv
        elif tag == _TAG_EXIF_IMAGE_HEIGHT:
            v = _tiff_read_value(f, endian, type_, count, raw_val, tiff_start)
            iv = _to_int(v)
            if iv and iv >= _MIN_FULL_DIMENSION:
                out["exif_h"] = iv
        elif tag == _TAG_IMAGE_WIDTH:
            v = _tiff_read_value(f, endian, type_, count, raw_val, tiff_start)
            ifd_w = _to_int(v)
        elif tag == _TAG_IMAGE_LENGTH:
            v = _tiff_read_value(f, endian, type_, count, raw_val, tiff_start)
            ifd_h = _to_int(v)

    if ifd_w and ifd_h and max(ifd_w, ifd_h) >= _MIN_FULL_DIMENSION:
        prev_area = (out.get("max_w") or 0) * (out.get("max_h") or 0)
        if ifd_w * ifd_h > prev_area:
            out["max_w"] = ifd_w
            out["max_h"] = ifd_h

    if exif_ifd_offset:
        _tiff_walk_pair_meta(f, endian, exif_ifd_offset, tiff_start, out, depth + 1)

    # Walk SubIFDs only if we still need full sensor dimensions (common in ARW/DNG).
    if not (out.get("exif_w") and out.get("exif_h")) and not (out.get("max_w") and out.get("max_h")):
        for sub_off in sub_ifd_offsets[:4]:
            _tiff_walk_pair_meta(f, endian, sub_off, tiff_start, out, depth + 1)


def _read_tiff_pair_meta(f) -> dict:
    out: dict = {}
    tiff_start = f.tell()
    endian_bytes = f.read(2)
    if endian_bytes == b"II":
        endian = "<"
    elif endian_bytes == b"MM":
        endian = ">"
    else:
        return out
    raw_hdr = f.read(6)
    if len(raw_hdr) < 6:
        return out
    magic, ifd_offset = struct.unpack(endian + "HI", raw_hdr)
    if magic not in (42, 0x4F52, 0x5552):
        return out
    _tiff_walk_pair_meta(f, endian, tiff_start + ifd_offset, tiff_start, out)
    return out


def _read_exifread_pair_meta(f) -> dict:
    out: dict = {}
    try:
        import exifread
    except ImportError:
        return out
    try:
        f.seek(0)
        tags = exifread.process_file(f, details=False)
    except Exception:
        return out
    if not tags:
        return out
    out["make"] = _clean_str(tags.get("Image Make"))
    out["model"] = _clean_str(tags.get("Image Model"))
    out["dt_orig"] = (
        _try_parse_dt(tags.get("EXIF DateTimeOriginal"))
        or _try_parse_dt(tags.get("EXIF DateTimeDigitized"))
        or _try_parse_dt(tags.get("Image DateTime"))
    )
    out["exposure_time"] = _to_float(tags.get("EXIF ExposureTime"))
    out["f_number"] = _to_float(tags.get("EXIF FNumber"))
    out["iso"] = _to_int(tags.get("EXIF ISOSpeedRatings"))
    out["focal_length"] = _to_float(tags.get("EXIF FocalLength"))
    ew = _to_int(tags.get("EXIF ExifImageWidth"))
    eh = _to_int(tags.get("EXIF ExifImageLength"))
    if ew and eh and max(ew, eh) >= _MIN_FULL_DIMENSION:
        out["exif_w"] = ew
        out["exif_h"] = eh
    return out


def _read_raw_pair_meta(filepath: Path) -> ImagePairMeta:
    """Read header-only metadata from a RAW file without decoding pixels."""
    out: dict = {}
    try:
        with open(filepath, "rb") as f:
            head = f.read(16)
            f.seek(0)
            if len(head) >= 4 and head[:2] in (b"II", b"MM"):
                out = _read_tiff_pair_meta(f)
            if not out:
                out = _read_exifread_pair_meta(f)
    except OSError:
        return ImagePairMeta()

    dt = out.get("dt_orig") or out.get("dt_dig") or out.get("dt_fallback")
    if dt is None:
        try:
            dt = raw_exif.get_capture_time(filepath)
        except Exception:
            dt = None

    width = out.get("exif_w") or out.get("max_w")
    height = out.get("exif_h") or out.get("max_h")

    return ImagePairMeta(
        capture_time=dt,
        make=out.get("make") or "",
        model=out.get("model") or "",
        width=width,
        height=height,
        exposure_time=out.get("exposure_time"),
        f_number=out.get("f_number"),
        iso=out.get("iso"),
        focal_length=out.get("focal_length"),
    )


def read_pair_metadata(filepath: str | Path) -> ImagePairMeta:
    """Read and cache header-only EXIF metadata for RAW/JPEG pair matching."""
    path = Path(filepath)
    try:
        st = os.stat(path)
    except OSError:
        return ImagePairMeta()

    cache_key = (str(path), st.st_mtime_ns, st.st_size)
    with _meta_cache_lock:
        cached = _meta_cache.get(cache_key)
        if cached is not None:
            _meta_cache.move_to_end(cache_key)
            return cached

    ext = path.suffix.lower()
    if ext in raw_exif.PILLOW_EXTENSIONS:
        meta = _read_pillow_pair_meta(path)
    else:
        meta = _read_raw_pair_meta(path)

    with _meta_cache_lock:
        _meta_cache[cache_key] = meta
        _meta_cache.move_to_end(cache_key)
        while len(_meta_cache) > _META_CACHE_MAX:
            _meta_cache.popitem(last=False)

    return meta


def clear_metadata_cache() -> None:
    """Clear the header metadata cache (primarily for unit tests)."""
    with _meta_cache_lock:
        _meta_cache.clear()


# ---------------------------------------------------------------------------
# Metadata compatibility predicate
# ---------------------------------------------------------------------------

def _normalize_make(s: str) -> str:
    s = _clean_str(s).lower()
    for suffix in (" corporation", " corp.", " corp", " inc.", " inc", " co., ltd.", " co., ltd", " ltd.", " ltd"):
        if s.endswith(suffix):
            s = s[:-len(suffix)].strip()
    return s


def _makes_compatible(a: str, b: str) -> bool:
    na, nb = _normalize_make(a), _normalize_make(b)
    if not na or not nb:
        return True
    return na == nb or na in nb or nb in na


def _models_compatible(raw_make: str, raw_model: str, jpg_make: str, jpg_model: str) -> bool:
    ma = _clean_str(raw_model).lower()
    mb = _clean_str(jpg_model).lower()
    if not ma or not mb:
        return True
    # Strip leading camera make prefix (e.g. "canon eos r5" vs "eos r5").
    for mk in (_normalize_make(raw_make), _normalize_make(jpg_make)):
        if mk:
            if ma.startswith(mk + " "):
                ma = ma[len(mk):].strip()
            if mb.startswith(mk + " "):
                mb = mb[len(mk):].strip()
    return ma == mb or ma in mb or mb in ma


def _exposure_agreement_count(raw_meta: ImagePairMeta, jpg_meta: ImagePairMeta) -> tuple[bool, int]:
    """Compare all exposure fields present on BOTH files.

    Returns ``(ok, matched_count)``. Missing fields on either side are ignored
    because cloud/preview JPEGs often omit exposure EXIF while keeping Make,
    Model, DateTimeOriginal, and dimensions.
    """
    matched = 0

    if raw_meta.exposure_time is not None and jpg_meta.exposure_time is not None:
        a, b = raw_meta.exposure_time, jpg_meta.exposure_time
        ratio = max(a, b) / max(min(a, b), 1e-9)
        if ratio > 1.25 and abs(a - b) > 0.002:
            return False, matched
        matched += 1

    if raw_meta.f_number is not None and jpg_meta.f_number is not None:
        a, b = raw_meta.f_number, jpg_meta.f_number
        if abs(a - b) > max(0.35, 0.12 * max(a, b)):
            return False, matched
        matched += 1

    if raw_meta.iso is not None and jpg_meta.iso is not None:
        a, b = raw_meta.iso, jpg_meta.iso
        ratio = max(a, b) / max(min(a, b), 1)
        if ratio > 1.15:
            return False, matched
        matched += 1

    if raw_meta.focal_length is not None and jpg_meta.focal_length is not None:
        a, b = raw_meta.focal_length, jpg_meta.focal_length
        if abs(a - b) > max(2.0, 0.06 * max(a, b)):
            return False, matched
        matched += 1

    return True, matched


def _aspect_ratios_compatible(raw_meta: ImagePairMeta, jpg_meta: ImagePairMeta) -> tuple[bool, bool]:
    """Return ``(ok, both_present)`` for orientation-invariant aspect ratios."""
    if (
        raw_meta.width is None
        or raw_meta.height is None
        or jpg_meta.width is None
        or jpg_meta.height is None
        or max(raw_meta.width, raw_meta.height) < _MIN_FULL_DIMENSION
        or max(jpg_meta.width, jpg_meta.height) < _MIN_FULL_DIMENSION
    ):
        return True, False
    ar_raw = max(raw_meta.width, raw_meta.height) / min(raw_meta.width, raw_meta.height)
    ar_jpg = max(jpg_meta.width, jpg_meta.height) / min(jpg_meta.width, jpg_meta.height)
    diff = abs(ar_raw - ar_jpg) / max(ar_raw, ar_jpg)
    return diff <= _ASPECT_RATIO_TOLERANCE, True


def are_metadata_compatible(
    raw_meta: ImagePairMeta,
    jpg_meta: ImagePairMeta,
    *,
    time_tolerance_seconds: float = DEFAULT_TIME_TOLERANCE_SECONDS,
    require_confirmation: bool = False,
) -> bool:
    """Return True if ``raw_meta`` and ``jpg_meta`` match up to reason.

    * Camera make/model, orientation-invariant aspect ratio, and any exposure
      tags present on both files must agree within reasonable rounding
      tolerances.
    * Capture timestamps (when present on both) must agree within
      ``time_tolerance_seconds`` (default 5 s), OR be an exact integer-hour
      timezone offset (1–14 h, ±5 s) corroborated by matching camera model plus
      at least two matching exposure fields (or matching dimensions + one
      exposure field).
    * When ``require_confirmation`` is False (exact-stem pairs), missing EXIF
      tags on one or both files do not reject the pair (preserving behaviour
      for stripped JPEGs and synthetic files).
    * When ``require_confirmation`` is True (copy-suffix pairs like
      ``DSC05086(1).ARW`` + ``DSC05086.jpg``), BOTH files must have capture
      timestamps that match within the rules above.
    """
    if not _makes_compatible(raw_meta.make, jpg_meta.make):
        return False
    if not _models_compatible(raw_meta.make, raw_meta.model, jpg_meta.make, jpg_meta.model):
        return False

    aspect_ok, both_dims = _aspect_ratios_compatible(raw_meta, jpg_meta)
    if not aspect_ok:
        return False

    exp_ok, exp_matched = _exposure_agreement_count(raw_meta, jpg_meta)
    if not exp_ok:
        return False

    dt_raw = raw_meta.capture_time
    dt_jpg = jpg_meta.capture_time
    if dt_raw is not None and dt_jpg is not None:
        delta = abs((dt_raw - dt_jpg).total_seconds())
        if delta <= time_tolerance_seconds:
            return True
        # Check exact integer-hour timezone shift with strong corroboration.
        nearest_hours = round(delta / 3600.0)
        if (
            1 <= nearest_hours <= _MAX_TZ_OFFSET_HOURS
            and abs(delta - nearest_hours * 3600.0) <= time_tolerance_seconds
            and raw_meta.model
            and jpg_meta.model
            and (exp_matched >= 2 or (both_dims and exp_matched >= 1))
        ):
            return True
        return False

    if require_confirmation:
        return False

    return True


def _time_distance_seconds(raw_meta: ImagePairMeta, jpg_meta: ImagePairMeta) -> float:
    if raw_meta.capture_time is not None and jpg_meta.capture_time is not None:
        return abs((raw_meta.capture_time - jpg_meta.capture_time).total_seconds())
    return float("inf")


# ---------------------------------------------------------------------------
# Folder-level and per-file pairing resolvers
# ---------------------------------------------------------------------------

def resolve_raw_jpeg_pairs(
    names: Iterable[str],
    folder: str | Path | None = None,
    *,
    raw_extensions: Iterable[str] | None = None,
    jpeg_extensions: Iterable[str] | None = None,
) -> tuple[dict[str, list[str]], dict[str, str]]:
    """Pair companion JPEGs with their RAW originals inside one folder.

    Returns ``(raw_to_jpegs, jpeg_to_raw)``:
      * ``raw_to_jpegs``: maps each RAW filename to its paired JPEG filenames
        (sorted). Every RAW in ``names`` appears as a key (with ``[]`` when it
        has no paired JPEG).
      * ``jpeg_to_raw``: maps each paired JPEG filename to its owning RAW
        filename. Unpaired / orphan / metadata-mismatched JPEGs are omitted.

    Fast path: if a folder has no RAW files, no JPEG files, or no overlapping
    normalized stems, **zero** files are opened.
    """
    from .config import JPEG_EXTENSIONS, RAW_EXTENSIONS, is_supported_image_file

    raw_exts = raw_extensions if raw_extensions is not None else RAW_EXTENSIONS
    jpg_exts = jpeg_extensions if jpeg_extensions is not None else JPEG_EXTENSIONS

    raw_names: list[str] = []
    jpeg_names: list[str] = []
    for name in names:
        if is_supported_image_file(name, raw_exts):
            raw_names.append(name)
        elif is_supported_image_file(name, jpg_exts):
            jpeg_names.append(name)

    raw_to_jpegs: dict[str, list[str]] = {r: [] for r in raw_names}
    jpeg_to_raw: dict[str, str] = {}

    if not raw_names or not jpeg_names:
        return raw_to_jpegs, jpeg_to_raw

    # Index RAWs by exact stem and by copy-suffix-normalized stem.
    raws_by_exact: dict[str, list[str]] = {}
    raws_by_norm: dict[str, list[str]] = {}
    for r in raw_names:
        raws_by_exact.setdefault(exact_stem(r), []).append(r)
        raws_by_norm.setdefault(normalized_copy_stem(r), []).append(r)

    folder_path = Path(folder) if folder else None
    meta_local: dict[str, ImagePairMeta] = {}

    def _get_meta(fname: str) -> ImagePairMeta:
        m = meta_local.get(fname)
        if m is None:
            m = read_pair_metadata(folder_path / fname) if folder_path is not None else ImagePairMeta()
            meta_local[fname] = m
        return m

    def _pick_best_raw(jpg: str, candidates: list[str], *, require_confirmation: bool) -> str | None:
        jpg_stem_exact = os.path.splitext(jpg)[0]
        if folder_path is None:
            if require_confirmation:
                return None
            # Prefer exact-case stem match when multiple case variants exist.
            for r in candidates:
                if os.path.splitext(r)[0] == jpg_stem_exact:
                    return r
            return candidates[0]

        jpg_meta = _get_meta(jpg)
        compatible: list[tuple[int, float, str]] = []
        for r in candidates:
            raw_meta = _get_meta(r)
            if not are_metadata_compatible(
                raw_meta, jpg_meta, require_confirmation=require_confirmation
            ):
                continue
            # Prefer exact case-sensitive stem, then smallest capture-time delta.
            case_rank = 0 if os.path.splitext(r)[0] == jpg_stem_exact else 1
            dt_rank = _time_distance_seconds(raw_meta, jpg_meta)
            compatible.append((case_rank, dt_rank, r))

        if not compatible:
            return None
        compatible.sort(key=lambda t: (t[0], t[1], t[2].lower()))
        return compatible[0][2]

    # Pass 1: exact stem matches (case-insensitive).
    remaining_jpegs: list[str] = []
    for j in jpeg_names:
        cands = raws_by_exact.get(exact_stem(j))
        if not cands:
            remaining_jpegs.append(j)
            continue
        owner = _pick_best_raw(j, cands, require_confirmation=False)
        if owner is not None:
            raw_to_jpegs[owner].append(j)
            jpeg_to_raw[j] = owner
        else:
            remaining_jpegs.append(j)

    # Pass 2: copy-suffix normalized matches (e.g. DSC05086(1).ARW <-> DSC05086.jpg).
    # Requires on-disk folder and positive EXIF confirmation so unrelated files
    # with numeric suffixes are never merged.
    if folder_path is not None and remaining_jpegs:
        for j in remaining_jpegs:
            cands = raws_by_norm.get(normalized_copy_stem(j))
            if not cands:
                continue
            # Skip any candidate already tested and rejected in pass 1 (same exact stem).
            j_exact = exact_stem(j)
            cands = [r for r in cands if exact_stem(r) != j_exact]
            if not cands:
                continue
            owner = _pick_best_raw(j, cands, require_confirmation=True)
            if owner is not None:
                raw_to_jpegs[owner].append(j)
                jpeg_to_raw[j] = owner

    for jlist in raw_to_jpegs.values():
        jlist.sort()

    return raw_to_jpegs, jpeg_to_raw


def find_paired_jpegs_for_raw(
    folder: str | Path | None,
    raw_filename: str,
    entries: Iterable[str],
    *,
    raw_extensions: Iterable[str] | None = None,
    jpeg_extensions: Iterable[str] | None = None,
) -> list[str]:
    """Return the paired companion JPEG filenames for ``raw_filename`` in ``entries``.

    Shares the exact same matching & metadata-compatibility logic as
    :func:`resolve_raw_jpeg_pairs` so analysis, display, reject, restore,
    favorites copy/move, and XMP writing can never disagree about which JPEG
    belongs to which RAW.
    """
    from .config import RAW_EXTENSIONS, is_supported_image_file

    raw_exts = raw_extensions if raw_extensions is not None else RAW_EXTENSIONS
    if not is_supported_image_file(raw_filename, raw_exts):
        return []

    target_norm = normalized_copy_stem(raw_filename)
    # Narrow the candidate list to the same normalized stem family so a large
    # folder only touches the 1-3 relevant entries.
    subset: list[str] = []
    seen_target = False
    for name in entries:
        if normalized_copy_stem(name) == target_norm:
            subset.append(name)
            if name == raw_filename:
                seen_target = True
    if not seen_target:
        subset.append(raw_filename)

    raw_to_jpegs, _ = resolve_raw_jpeg_pairs(
        subset,
        folder=folder,
        raw_extensions=raw_exts,
        jpeg_extensions=jpeg_extensions,
    )
    return raw_to_jpegs.get(raw_filename, [])


# ---------------------------------------------------------------------------
# User-tag / cull-decision merging for previously analyzed RAW+JPEG pairs
# ---------------------------------------------------------------------------

_CULL_ORIGIN_RANK = {
    "": 0,
    "auto": 1,
    "verified": 2,
    "manual": 3,
}


def _norm_cell_str(val) -> str:
    if val is None:
        return ""
    if isinstance(val, float) and val != val:  # NaN
        return ""
    s = str(val).strip()
    return "" if s.lower() == "nan" else s


def _is_truthy_flag(val) -> bool:
    s = _norm_cell_str(val).lower()
    return s in ("1", "1.0", "true", "yes")


def _parse_numeric_rating(val) -> float | None:
    if isinstance(val, dict):
        val = val.get("rating")
    s = _norm_cell_str(val)
    if not s:
        return None
    try:
        r = float(s)
        return r if r > 0 else None
    except ValueError:
        return None


def merge_cull_decision(
    raw_culled,
    raw_origin,
    jpg_culled,
    jpg_origin,
) -> tuple[str, str]:
    """Combine cull status for a paired RAW + JPEG with an auto-keep rule.

    * If **either** the RAW or the JPEG was accepted (``culled == 'accept'``),
      the merged photo is kept (``'accept'``), using the highest-confidence
      origin among the accepting side(s) (``manual`` > ``verified`` > ``auto``).
    * It is marked ``'reject'`` **only** if **both** sides were rejected
      (using the strongest rejecting origin).
    * If one side was rejected and the other was unreviewed (``''``), returns
      ``('', '')`` so a pair is never auto-rejected unless both were rejected.
    """
    rc = _norm_cell_str(raw_culled).lower()
    ro = _norm_cell_str(raw_origin).lower()
    jc = _norm_cell_str(jpg_culled).lower()
    jo = _norm_cell_str(jpg_origin).lower()

    accept_origins = []
    if rc == "accept":
        accept_origins.append(ro)
    if jc == "accept":
        accept_origins.append(jo)
    if accept_origins:
        best_origin = max(accept_origins, key=lambda o: _CULL_ORIGIN_RANK.get(o, 0))
        return "accept", best_origin

    if rc == "reject" and jc == "reject":
        best_origin = max((ro, jo), key=lambda o: _CULL_ORIGIN_RANK.get(o, 0))
        return "reject", best_origin

    if rc == "reject" or jc == "reject":
        return "", ""

    # Preserve non-standard non-empty status if present on either side.
    if rc:
        return rc, ro
    if jc:
        return jc, jo
    return "", ""


def merge_paired_user_fields(raw_fields: dict, jpg_fields: dict) -> dict:
    """Merge user-editable CSV fields from a paired RAW and JPEG.

    * ``culled`` / ``culled_origin``: auto-keep if either side is ``accept``.
    * ``favorite`` / ``best``: kept (``'1'``) if set on either side (``best``
      also implies ``favorite``).
    * ``rating`` (legacy CSV column, when present): takes the higher rating.
    """
    out = dict(raw_fields)

    culled, origin = merge_cull_decision(
        raw_fields.get("culled", ""),
        raw_fields.get("culled_origin", ""),
        jpg_fields.get("culled", ""),
        jpg_fields.get("culled_origin", ""),
    )
    if "culled" in raw_fields or "culled" in jpg_fields or culled:
        out["culled"] = culled
    if "culled_origin" in raw_fields or "culled_origin" in jpg_fields or origin:
        out["culled_origin"] = origin

    fav = _is_truthy_flag(raw_fields.get("favorite")) or _is_truthy_flag(jpg_fields.get("favorite"))
    best = _is_truthy_flag(raw_fields.get("best")) or _is_truthy_flag(jpg_fields.get("best"))
    if best:
        fav = True
    if "favorite" in raw_fields or "favorite" in jpg_fields or fav:
        out["favorite"] = "1" if fav else ""
    if "best" in raw_fields or "best" in jpg_fields or best:
        out["best"] = "1" if best else ""

    if "rating" in raw_fields or "rating" in jpg_fields:
        rr = _parse_numeric_rating(raw_fields.get("rating"))
        jr = _parse_numeric_rating(jpg_fields.get("rating"))
        if rr is not None and jr is not None:
            best_r = max(rr, jr)
            out["rating"] = str(int(best_r)) if best_r.is_integer() else str(best_r)
        elif jr is not None:
            out["rating"] = str(int(jr)) if jr.is_integer() else str(jr)
        elif rr is not None:
            out["rating"] = str(int(rr)) if rr.is_integer() else str(rr)
        else:
            out["rating"] = ""

    return out


_USER_TAG_COLUMNS = ("culled", "culled_origin", "favorite", "best", "rating")


def merge_paired_dataframe_rows(
    df,
    jpeg_to_raw: dict[str, str],
    *,
    only_when_raw_present: bool = False,
    promote_unpaired_raws: bool = True,
    raw_sizes: dict[str, int] | None = None,
):
    """Merge paired JPEG rows into their owning RAW rows (without re-analysis).

    * When **both** the RAW row and the paired JPEG row exist in ``df``:
      merges user tags (``culled`` / ``culled_origin`` with auto-keep if either
      accepted and reject only if both rejected; union of ``favorite``/``best``;
      higher ``rating``) onto the RAW row and drops the duplicate JPEG row.
    * When only the paired JPEG row exists in ``df`` and ``promote_unpaired_raws``
      is True (and ``only_when_raw_present`` is False): **promotes** the JPEG
      row in-place to ``raw_fn`` (keeping all existing species/quality/crop/
      export analysis results so the RAW never needs to be re-analyzed!),
      updates ``file_size`` when ``raw_sizes`` is provided, and applies the
      same merge rule against an unreviewed RAW (keeps ``accept``/favorites,
      never auto-rejects).

    Returns ``(merged_df, promoted_map)`` where ``promoted_map`` maps each
    promoted ``jpeg_fn -> raw_fn`` (for rekeying embedding stores / scenedata).
    """
    if df.empty or "filename" not in df.columns or not jpeg_to_raw:
        return df, {}

    out = df.copy()
    fn_series = out["filename"].astype(str)
    idx_by_name: dict[str, list] = {}
    for row_idx, fn in zip(out.index, fn_series.values):
        idx_by_name.setdefault(fn, []).append(row_idx)

    present_user_cols = [c for c in _USER_TAG_COLUMNS if c in out.columns]
    # Ensure string/object dtype on user tag columns before assigning strings so
    # pandas doesn't choke on float64 all-NaN columns.
    for c in present_user_cols:
        if out[c].dtype != object:
            out[c] = out[c].astype(object)

    has_size_col = "file_size" in out.columns
    size_is_str = has_size_col and out["file_size"].dtype == object

    drop_indices = set()
    promoted_map: dict[str, str] = {}
    promoted_raw_idx: dict[str, object] = {}

    def _extract_user_dict(row_idx) -> dict:
        return {c: _norm_cell_str(out.at[row_idx, c]) for c in present_user_cols}

    for jpg_fn, raw_fn in jpeg_to_raw.items():
        jpg_rows = idx_by_name.get(jpg_fn)
        if not jpg_rows:
            continue
        raw_rows = idx_by_name.get(raw_fn)
        if only_when_raw_present and not raw_rows:
            continue

        # Fold all JPEG rows (usually 1) into a single user-field dict.
        jpg_merged: dict = {}
        for j_idx in jpg_rows:
            jpg_merged = (
                merge_paired_user_fields(jpg_merged, _extract_user_dict(j_idx))
                if jpg_merged
                else _extract_user_dict(j_idx)
            )

        if raw_rows:
            for j_idx in jpg_rows:
                drop_indices.add(j_idx)
            for r_idx in raw_rows:
                raw_fields = _extract_user_dict(r_idx)
                combined = merge_paired_user_fields(raw_fields, jpg_merged)
                for col, val in combined.items():
                    if col in out.columns:
                        out.at[r_idx, col] = val
        elif promote_unpaired_raws:
            # Promote the first JPEG row in place to represent the RAW so the
            # RAW reuses the existing ML analysis without re-analyzing.
            target_idx = promoted_raw_idx.get(raw_fn)
            if target_idx is None:
                target_idx = jpg_rows[0]
                promoted_raw_idx[raw_fn] = target_idx
                out.at[target_idx, "filename"] = raw_fn
                if has_size_col and raw_sizes is not None and raw_fn in raw_sizes:
                    sz = raw_sizes[raw_fn]
                    if sz is not None and sz >= 0:
                        out.at[target_idx, "file_size"] = str(sz) if size_is_str else sz
                # Merge against an unreviewed RAW: keeps accept/favorites,
                # clears single-sided reject (cannot have rejected both yet).
                combined = merge_paired_user_fields({}, jpg_merged)
                for col, val in combined.items():
                    if col in out.columns:
                        out.at[target_idx, col] = val
                for extra_idx in jpg_rows[1:]:
                    drop_indices.add(extra_idx)
                promoted_map[jpg_fn] = raw_fn
            else:
                # Another JPEG for the same RAW was already promoted; merge into it.
                cur_fields = _extract_user_dict(target_idx)
                combined = merge_paired_user_fields(cur_fields, jpg_merged)
                for col, val in combined.items():
                    if col in out.columns:
                        out.at[target_idx, col] = val
                for j_idx in jpg_rows:
                    drop_indices.add(j_idx)
        else:
            for j_idx in jpg_rows:
                drop_indices.add(j_idx)

    if drop_indices:
        out = out.loc[~out.index.isin(drop_indices)].copy()

    return out, promoted_map


def merge_paired_scenedata(
    scenedata: dict,
    jpeg_to_raw: dict[str, str],
    active_raws: set[str] | None = None,
) -> dict:
    """Merge paired JPEG ratings and scene membership into their owning RAWs.

    Mutates and returns ``scenedata``:
      * ``image_ratings``: if both RAW and paired JPEG have a star rating,
        keeps the higher rating on the RAW and removes the JPEG key.
      * ``scenes``: drops paired JPEG filenames from scenes (promoting the
        JPEG slot to the RAW if the RAW isn't already in any scene), and drops
        scenes left empty only by removing duplicate paired JPEGs.
    """
    if not isinstance(scenedata, dict) or not jpeg_to_raw:
        return scenedata

    effective = {
        j: r for j, r in jpeg_to_raw.items()
        if active_raws is None or r in active_raws
    }
    if not effective:
        return scenedata

    ratings = scenedata.get("image_ratings")
    if isinstance(ratings, dict):
        for jpg_fn, raw_fn in effective.items():
            if jpg_fn not in ratings:
                continue
            j_val = ratings.pop(jpg_fn)
            if raw_fn not in ratings:
                ratings[raw_fn] = j_val
            else:
                r_val = ratings[raw_fn]
                rr = _parse_numeric_rating(r_val)
                jr = _parse_numeric_rating(j_val)
                if jr is not None and (rr is None or jr > rr):
                    ratings[raw_fn] = j_val

    scenes = scenedata.get("scenes")
    if isinstance(scenes, dict):
        raws_in_scenes: set[str] = set()
        for sc in scenes.values():
            if isinstance(sc, dict):
                for fn in sc.get("image_filenames") or []:
                    raws_in_scenes.add(str(fn))

        empty_scene_ids: list[str] = []
        for sid, sc in scenes.items():
            if not isinstance(sc, dict):
                continue
            fns = sc.get("image_filenames")
            if not isinstance(fns, list) or not fns:
                continue
            changed = False
            new_fns: list[str] = []
            seen_in_scene: set[str] = set()
            for fn in fns:
                fn_s = str(fn)
                owner = effective.get(fn_s)
                if owner is not None:
                    changed = True
                    if owner not in raws_in_scenes and owner not in seen_in_scene:
                        new_fns.append(owner)
                        seen_in_scene.add(owner)
                        raws_in_scenes.add(owner)
                else:
                    if fn_s not in seen_in_scene:
                        new_fns.append(fn_s)
                        seen_in_scene.add(fn_s)
            if changed:
                sc["image_filenames"] = new_fns
                if not new_fns:
                    empty_scene_ids.append(sid)

        for sid in empty_scene_ids:
            scenes.pop(sid, None)

    return scenedata

