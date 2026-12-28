"""Re-group an already-analyzed folder into scenes without re-running analysis.

The pipeline decides scene boundaries as it walks the folder, and the values it
based each decision on are written to ``kestrel_database.csv`` alongside the
result: ``capture_time``, ``orientation`` and the raw AKAZE / colour similarity
scores. That means the boundaries can be recomputed from the database alone —
no image decode, no GPU, and no dependence on where the analysis ran. A folder
analyzed in the cloud regroups exactly like a folder analyzed locally.

The rule order here mirrors ``AnalysisPipeline.process_folder`` exactly, so
regrouping with the settings a folder was analyzed with is a no-op:

  1. Orientation changed (both known, and different)   -> break
  2. Capture gap longer than ``split_after_seconds``   -> break
  3. Capture gap within ``group_within_seconds``       -> same scene
  4. A stored similarity score exists                  -> compare to the cut
  5. No stored score                                   -> same scene

Step 5 is the one place regrouping is weaker than a fresh analysis, and it is
worth understanding. The pipeline skips AKAZE whenever the burst rule (step 3)
already decided the pair, and writes ``-1`` sentinels for that row. Those pairs
therefore have no appearance score to re-threshold. Treating them as "same
scene" keeps the grouping the analysis produced: regrouping never invents a
split it has no evidence for. :func:`count_scored_pairs` exists so the UI can
say how many pairs the similarity control actually reaches.
"""

from __future__ import annotations

import copy
import json
import os
from datetime import datetime
from typing import Any, Iterable, Sequence

# Cuts the pipeline hard-codes in ``compute_image_similarity_akaze``. A
# similarity control of 0.5 reproduces them, so "as analyzed" sits at the
# middle of the range.
DEFAULT_FEATURE_CUT = 0.05
DEFAULT_COLOR_CUT = 0.82

# Top of each scale at control = 1.0. The feature ceiling is set from the
# observed spread of stored scores: pairs the pipeline called different land
# at 0.00-0.02, pairs it called the same run 0.11-0.61, so 0.60 is "only
# near-duplicates stay together" without being unreachable. Colour similarity
# is a normalized 0-1 score, so its ceiling is simply 1.0.
MAX_FEATURE_CUT = 0.60
MAX_COLOR_CUT = 1.0

# SigLIP 2 full-frame cosine similarity scale (from siglip2-b16-frame store).
# Empirically, same-subject / burst frames land around 0.85-0.99 while genuine
# scene changes drop to 0.45-0.75. Mapping 0.5 -> 0.80 puts the balanced sweet
# spot in the middle of the slider while keeping 0.0 = never split on appearance
# and 1.0 = near-duplicates only (0.98).
MIN_EMBEDDING_CUT = 0.50
DEFAULT_EMBEDDING_CUT = 0.80
MAX_EMBEDDING_CUT = 0.98

# Break reasons, returned per image so the preview can explain each boundary.
REASON_FIRST = "first"
REASON_ORIENTATION = "orientation"
REASON_TIME_GAP = "time-gap"
REASON_APPEARANCE = "appearance"
REASON_CONTINUES = ""


def map_embedding_threshold(control: float) -> float:
    """Map a 0-1 UI control onto a SigLIP 2 full-frame cosine similarity cut.

        0.00 -> 0.00   never split on appearance
        0.01 -> ~0.51  very forgiving
        0.50 -> 0.80   balanced default
        1.00 -> 0.98   only near-duplicates stay together
    """
    try:
        t = float(control)
    except (TypeError, ValueError):
        t = 0.5
    if t != t:  # NaN
        t = 0.5
    t = max(0.0, min(1.0, t))
    if t <= 0.0:
        return 0.0
    if t <= 0.5:
        scale = t / 0.5
        return MIN_EMBEDDING_CUT + scale * (DEFAULT_EMBEDDING_CUT - MIN_EMBEDDING_CUT)
    scale = (t - 0.5) / 0.5
    return DEFAULT_EMBEDDING_CUT + scale * (MAX_EMBEDDING_CUT - DEFAULT_EMBEDDING_CUT)


def map_similarity_threshold(control: float) -> tuple[float, float]:
    """Map a 0-1 UI control onto the two similarity cuts the pipeline uses.

    The control is piecewise-linear with the pipeline's own cuts pinned at
    0.5, so the midpoint means "group exactly the way the analysis did":

        0.0  -> 0.00 / 0.00   never split on appearance
        0.5  -> 0.05 / 0.82   as analyzed
        1.0  -> 0.60 / 1.00   only near-duplicates stay together

    Higher control = images must look more alike to stay in one scene = more
    scenes, which is the direction the label in the dialog promises.
    """
    try:
        t = float(control)
    except (TypeError, ValueError):
        t = 0.5
    if t != t:  # NaN
        t = 0.5
    t = max(0.0, min(1.0, t))

    if t <= 0.5:
        scale = t / 0.5
        return DEFAULT_FEATURE_CUT * scale, DEFAULT_COLOR_CUT * scale
    scale = (t - 0.5) / 0.5
    feature = DEFAULT_FEATURE_CUT + scale * (MAX_FEATURE_CUT - DEFAULT_FEATURE_CUT)
    color = DEFAULT_COLOR_CUT + scale * (MAX_COLOR_CUT - DEFAULT_COLOR_CUT)
    return feature, color


def _as_float(value: Any, default: float = -1.0) -> float:
    try:
        f = float(value)
    except (TypeError, ValueError):
        return default
    if f != f:  # NaN
        return default
    return f


def parse_capture_time(value: Any) -> datetime | None:
    """Parse a ``capture_time`` cell. Returns None for blank/unparseable."""
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.lower() in ("nan", "none"):
        return None
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        pass
    for fmt in ("%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y:%m:%d %H:%M:%S"):
        try:
            return datetime.strptime(text, fmt)
        except ValueError:
            continue
    return None


def capture_gap_seconds(prev: Any, cur: Any) -> float | None:
    """Absolute gap in seconds between two ``capture_time`` cells, or None."""
    a = parse_capture_time(prev)
    b = parse_capture_time(cur)
    if a is None or b is None:
        return None
    # Mixed naive/aware timestamps cannot be subtracted; a folder shot on one
    # camera never mixes them, but a repaired or hand-edited CSV might.
    if (a.tzinfo is None) != (b.tzinfo is None):
        return None
    return abs((b - a).total_seconds())


def stored_similarity(row: Any) -> tuple[str, float] | None:
    """Return ``(kind, score)`` for a row's stored similarity, or None.

    ``kind`` is ``'feature'`` or ``'color'``, matching the two paths in
    ``compute_image_similarity_akaze``. The paths are told apart by
    ``color_confidence``: the feature path writes colour fields as a flat 0,
    and the colour fallback always writes a confidence of at least 0.25.
    ``-1`` in every field is the pipeline's "not computed" sentinel (a burst
    merge, the first image of a folder, or a decode error).
    """
    if row is None:
        return None
    get = row.get if hasattr(row, "get") else (lambda k, d=None: getattr(row, k, d))

    color_conf = _as_float(get("color_confidence"))
    color_sim = _as_float(get("color_similarity"))
    if color_conf > 0 and color_sim >= 0:
        return ("color", color_sim)

    feature_sim = _as_float(get("feature_similarity"))
    feature_conf = _as_float(get("feature_confidence"))
    if feature_sim >= 0 and feature_conf >= 0:
        return ("feature", feature_sim)

    return None


def stored_embedding_similarity(row: Any) -> float | None:
    """Return the precomputed SigLIP 2 frame cosine similarity for ``row``, or None."""
    if row is None:
        return None
    get = row.get if hasattr(row, "get") else (lambda k, d=None: getattr(row, k, d))
    raw = get("embedding_similarity", None)
    if raw is None or raw == "":
        return None
    val = _as_float(raw, default=-2.0)
    if val < -1.0 or val > 1.0 + 1e-4:
        return None
    return max(-1.0, min(1.0, val))


def load_frame_similarities(kestrel_dir: str, ordered_items: Sequence[Any]) -> dict[str, float]:
    """Compute adjacent full-frame SigLIP 2 cosine similarities for ``ordered_items``.

    Returns ``{filename: cosine_similarity}`` for every item whose own frame
    embedding and predecessor's frame embedding exist in ``siglip2-b16-frame``.
    Runs purely on stored float16 embeddings (<1 ms for a typical folder).
    """
    if not kestrel_dir or len(ordered_items) < 2:
        return {}
    try:
        import numpy as np
        from .ml import siglip

        keys, mat, _hdr = siglip.load_store(kestrel_dir, siglip.FRAME_SLOT)
        if not keys or mat is None or len(mat) == 0:
            return {}
        mat32 = np.asarray(mat, dtype=np.float32)
        norms = np.linalg.norm(mat32, axis=1, keepdims=True)
        mat32 = mat32 / np.maximum(norms, 1e-8)
        vec_by_name = {str(fn): mat32[i] for i, (fn, _crop_idx) in enumerate(keys)}
    except Exception:
        return {}

    out: dict[str, float] = {}
    prev_name = None
    for row in ordered_items:
        get = row.get if hasattr(row, "get") else (lambda k, d=None: getattr(row, k, d))
        name = str(get("filename", "") or "")
        if prev_name is not None and name and prev_name in vec_by_name and name in vec_by_name:
            cos = float(np.dot(vec_by_name[prev_name], vec_by_name[name]))
            if cos == cos:  # not NaN
                out[name] = max(-1.0, min(1.0, cos))
        prev_name = name
    return out


def count_embedding_pairs(items: Sequence[Any]) -> int:
    """Count adjacent pairs in ``items`` carrying a valid ``embedding_similarity``."""
    count = 0
    for row in list(items)[1:]:
        if stored_embedding_similarity(row) is not None:
            count += 1
    return count


def _orientation(value: Any) -> str:
    text = str(value or "").strip().lower()
    return text if text in ("landscape", "portrait") else "unknown"


def count_scored_pairs(items: Sequence[Any]) -> tuple[int, int]:
    """Return ``(scored, unscored)`` over the adjacent pairs in ``items``.

    The first image has no predecessor and is excluded from both counts, so
    ``scored + unscored == max(0, len(items) - 1)``.
    """
    scored = 0
    unscored = 0
    for row in list(items)[1:]:
        if stored_similarity(row) is None:
            unscored += 1
        else:
            scored += 1
    return scored, unscored


def sort_items(items: Iterable[Any]) -> list[Any]:
    """Order rows the way the pipeline walked them: by filename.

    Capture time would be the more natural key for the time rules, but the
    pipeline's adjacency — and therefore every stored similarity score, which
    was computed against the *alphabetical* predecessor — is filename order.
    Regrouping on any other order would compare scores to the wrong neighbour.
    """
    def key(row: Any) -> str:
        get = row.get if hasattr(row, "get") else (lambda k, d=None: getattr(row, k, d))
        return str(get("filename", "") or "")
    return sorted(items, key=key)


def _normalize_similarity_source(source: Any) -> str:
    text = str(source or "auto").strip().lower()
    return text if text in ("auto", "embedding", "akaze") else "auto"


def compute_groups(
    items: Sequence[Any],
    *,
    group_within_seconds: float = 1.0,
    split_after_seconds: float = 0.0,
    similarity_threshold: float = 0.5,
    split_on_orientation: bool = True,
    similarity_source: str = "auto",
) -> list[dict]:
    """Assign a scene number to each row, in the given (filename) order.

    Returns one dict per input row: ``{'filename', 'scene', 'reason', 'gap'}``.
    ``scene`` counts from 1. ``reason`` is why this row *started* a new scene
    (one of the ``REASON_*`` constants) or ``''`` when it continues the
    previous one. ``gap`` is the capture gap to the predecessor in seconds, or
    None when either timestamp is unreadable.

    ``split_after_seconds`` of 0 disables the long-gap break, matching the
    pipeline's ``scene_break_gap_seconds`` default.
    ``split_on_orientation`` controls whether landscape/portrait flips force a
    scene break (default True for legacy callers; UI defaults to False).
    ``similarity_source`` selects ``'auto'`` (prefer SigLIP 2 frame embeddings
    when present, fall back to AKAZE/color), ``'embedding'``, or ``'akaze'``.
    """
    try:
        group_within = max(0.0, float(group_within_seconds))
    except (TypeError, ValueError):
        group_within = 1.0
    try:
        split_after = max(0.0, float(split_after_seconds))
    except (TypeError, ValueError):
        split_after = 0.0
    if split_after != split_after:  # NaN
        split_after = 0.0
    feature_cut, color_cut = map_similarity_threshold(similarity_threshold)
    embedding_cut = map_embedding_threshold(similarity_threshold)
    source = _normalize_similarity_source(similarity_source)

    out: list[dict] = []
    scene = 0
    prev = None
    for row in items:
        get = row.get if hasattr(row, "get") else (lambda k, d=None: getattr(row, k, d))
        filename = str(get("filename", "") or "")

        if prev is None:
            scene = 1
            out.append({"filename": filename, "scene": scene,
                        "reason": REASON_FIRST, "gap": None})
            prev = row
            continue

        prev_get = prev.get if hasattr(prev, "get") else (lambda k, d=None: getattr(prev, k, d))
        gap = capture_gap_seconds(prev_get("capture_time"), get("capture_time"))

        prev_o = _orientation(prev_get("orientation"))
        cur_o = _orientation(get("orientation"))
        orientation_changed = (
            bool(split_on_orientation)
            and prev_o != "unknown"
            and cur_o != "unknown"
            and prev_o != cur_o
        )

        reason = REASON_CONTINUES
        detail: dict | None = None
        if orientation_changed:
            reason = REASON_ORIENTATION
            detail = {"kind": "orientation", "from": prev_o, "to": cur_o}
        elif split_after > 0 and gap is not None and gap > split_after:
            reason = REASON_TIME_GAP
            detail = {"kind": "time", "value": gap, "threshold": split_after}
        elif gap is not None and gap <= group_within:
            reason = REASON_CONTINUES
        else:
            emb_score = stored_embedding_similarity(row) if source in ("auto", "embedding") else None
            if emb_score is not None:
                if embedding_cut > 0.0 and emb_score < embedding_cut:
                    reason = REASON_APPEARANCE
                    detail = {"kind": "embedding", "value": emb_score, "threshold": embedding_cut}
            elif source != "embedding":
                scored = stored_similarity(row)
                if scored is not None:
                    kind, score = scored
                    cut = color_cut if kind == "color" else feature_cut
                    if score < cut:
                        reason = REASON_APPEARANCE
                        detail = {"kind": kind, "value": score, "threshold": cut}
            # No stored score: keep them together (see module docstring).

        if reason:
            scene += 1
        entry = {"filename": filename, "scene": scene, "reason": reason, "gap": gap}
        if detail is not None:
            # What triggered the break and by how much, so the preview can say
            # "time gap 4m 12s > 2m threshold" instead of just "long pause".
            entry["detail"] = detail
        out.append(entry)
        prev = row

    return out


def summarize(items: Sequence[Any], assignment: Sequence[dict]) -> list[dict]:
    """Collapse a per-image assignment into one entry per resulting scene.

    Each entry carries the scene number, its size, the reason it began, and
    the first/last filename and capture time, which is everything the preview
    needs to render a row without shipping every filename back to the UI.
    """
    by_scene: dict[int, dict] = {}
    order: list[int] = []
    for index, (row, a) in enumerate(zip(items, assignment)):
        get = row.get if hasattr(row, "get") else (lambda k, d=None: getattr(row, k, d))
        scene = int(a["scene"])
        entry = by_scene.get(scene)
        if entry is None:
            entry = {
                "scene": scene,
                "size": 0,
                "reason": a.get("reason") or REASON_CONTINUES,
                "first_filename": a.get("filename") or "",
                "last_filename": a.get("filename") or "",
                "start_time": str(get("capture_time", "") or ""),
                "end_time": str(get("capture_time", "") or ""),
                # Inclusive [first, last] index runs into the filename-sorted
                # list, so the UI can find a scene's photos without the server
                # shipping every filename on each preview.
                "ranges": [],
            }
            if a.get("detail"):
                entry["detail"] = a["detail"]
            by_scene[scene] = entry
            order.append(scene)
        entry["size"] += 1
        runs = entry["ranges"]
        if runs and runs[-1][1] == index - 1:
            runs[-1][1] = index
        else:
            runs.append([index, index])
        entry["last_filename"] = a.get("filename") or entry["last_filename"]
        ct = str(get("capture_time", "") or "")
        if ct:
            entry["end_time"] = ct
            if not entry["start_time"]:
                entry["start_time"] = ct
    return [by_scene[s] for s in order]


def current_assignment(items: Sequence[Any]) -> list[dict]:
    """Per-image scene numbers for the grouping a folder already has.

    Scenes are numbered in the order their first image appears, so the stored
    ``scene_count`` values need not be contiguous or sorted.
    """
    assignment = []
    seen: dict[str, int] = {}
    next_scene = 0
    for row in items:
        get = row.get if hasattr(row, "get") else (lambda k, d=None: getattr(row, k, d))
        raw = str(get("scene_count", "") or "").strip()
        if raw not in seen:
            next_scene += 1
            seen[raw] = next_scene
        assignment.append({
            "filename": str(get("filename", "") or ""),
            "scene": seen[raw],
            "reason": REASON_CONTINUES,
            "gap": None,
        })
    return assignment


def summarize_current(items: Sequence[Any]) -> list[dict]:
    """Summarize the grouping a folder already has, from its ``scene_count``.

    Used for the "current" side of the preview.
    """
    return summarize(items, current_assignment(items))


CHANGE_SAME = "same"
CHANGE_MERGED = "merged"
CHANGE_SPLIT = "split"


def classify_changes(
    current: Sequence[dict],
    proposed: Sequence[dict],
    current_assignment_: Sequence[dict],
    proposed_assignment: Sequence[dict],
) -> None:
    """Tag every scene on both sides with how it differs from the other side.

    Sets ``change`` (``same`` / ``merged`` / ``split``) and ``change_count``
    (how many scenes on the other side it overlaps) on each summary entry:

      * identical membership                      -> ``same``
      * a proposed scene drawing on 2+ current    -> ``merged``
      * a current scene spread over 2+ proposed   -> ``split``
      * the one-sided leftovers follow from those: a proposed scene that is a
        strict part of one current scene is ``split``; a current scene wholly
        absorbed into a larger proposed scene is ``merged``.
    """
    cur_of = [int(a["scene"]) for a in current_assignment_]
    new_of = [int(a["scene"]) for a in proposed_assignment]

    overlap_cur: dict[int, dict[int, int]] = {}   # current scene -> {proposed: n}
    overlap_new: dict[int, dict[int, int]] = {}   # proposed scene -> {current: n}
    for c, p in zip(cur_of, new_of):
        overlap_cur.setdefault(c, {})
        overlap_cur[c][p] = overlap_cur[c].get(p, 0) + 1
        overlap_new.setdefault(p, {})
        overlap_new[p][c] = overlap_new[p].get(c, 0) + 1

    cur_size = {s["scene"]: s["size"] for s in current}
    new_size = {s["scene"]: s["size"] for s in proposed}

    for entry in proposed:
        others = overlap_new.get(entry["scene"], {})
        entry["change_count"] = len(others)
        if len(others) >= 2:
            entry["change"] = CHANGE_MERGED
        elif len(others) == 1 and cur_size.get(next(iter(others))) == entry["size"]:
            entry["change"] = CHANGE_SAME
        else:
            entry["change"] = CHANGE_SPLIT

    for entry in current:
        others = overlap_cur.get(entry["scene"], {})
        entry["change_count"] = len(others)
        if len(others) >= 2:
            entry["change"] = CHANGE_SPLIT
        elif len(others) == 1 and new_size.get(next(iter(others))) == entry["size"]:
            entry["change"] = CHANGE_SAME
        else:
            entry["change"] = CHANGE_MERGED


def plan_regroup(
    items: Sequence[Any],
    *,
    group_within_seconds: float = 1.0,
    split_after_seconds: float = 0.0,
    similarity_threshold: float = 0.5,
    split_on_orientation: bool = True,
    similarity_source: str = "auto",
) -> dict:
    """Full preview payload: current grouping, proposed grouping, and stats."""
    ordered = sort_items(items)
    source = _normalize_similarity_source(similarity_source)
    assignment = compute_groups(
        ordered,
        group_within_seconds=group_within_seconds,
        split_after_seconds=split_after_seconds,
        similarity_threshold=similarity_threshold,
        split_on_orientation=split_on_orientation,
        similarity_source=source,
    )
    proposed = summarize(ordered, assignment)
    cur_assignment = current_assignment(ordered)
    current = summarize(ordered, cur_assignment)
    classify_changes(current, proposed, cur_assignment, assignment)
    scored, unscored = count_scored_pairs(ordered)
    emb_pairs = count_embedding_pairs(ordered)
    feature_cut, color_cut = map_similarity_threshold(similarity_threshold)
    embedding_cut = map_embedding_threshold(similarity_threshold)
    effective_source = "embedding" if (source == "embedding" or (source == "auto" and emb_pairs > 0)) else "akaze"

    reason_counts: dict[str, int] = {}
    for a in assignment:
        r = a.get("reason") or REASON_CONTINUES
        if r and r != REASON_FIRST:
            reason_counts[r] = reason_counts.get(r, 0) + 1

    sizes = [s["size"] for s in proposed] or [0]
    current_sizes = [s["size"] for s in current] or [0]
    return {
        "image_count": len(ordered),
        "current": current,
        "proposed": proposed,
        "assignment": [{"filename": a["filename"], "scene": a["scene"]} for a in assignment],
        "stats": {
            "current_scene_count": len(current),
            "proposed_scene_count": len(proposed),
            "largest_current_scene": max(current_sizes),
            "largest_proposed_scene": max(sizes),
            "scored_pairs": scored,
            "unscored_pairs": unscored,
            "embedding_pairs": emb_pairs,
            "effective_similarity_source": effective_source,
            "breaks_by_reason": reason_counts,
            "unchanged_scenes": sum(1 for s in proposed if s["change"] == CHANGE_SAME),
            "merged_scenes": sum(1 for s in proposed if s["change"] == CHANGE_MERGED),
            "split_scenes": sum(1 for s in proposed if s["change"] == CHANGE_SPLIT),
            "feature_cut": round(feature_cut, 4),
            "color_cut": round(color_cut, 4),
            "embedding_cut": round(embedding_cut, 4),
        },
    }


def migrate_scenedata_dict(
    scenedata: dict | None,
    old_scene_by_filename: dict[str, str],
    new_scene_by_filename: dict[str, str],
) -> tuple[dict, dict]:
    """Migrate ``kestrel_scenedata.json`` scenes across a regroup.

    Mirrors ``_regroupMigrateScenedata`` in ``js/scene-regroup.js``:
      - Exact membership match or strict subset of one old scene inherits its
        entry (updated scene_id and image_filenames).
      - A new scene drawing from 2+ old scenes starts fresh (status='pending',
        unfinalized) so conflicting scene labels are never mixed silently.
    """
    sd = copy.deepcopy(scenedata) if isinstance(scenedata, dict) else {}
    old_scenes = sd.get("scenes") if isinstance(sd.get("scenes"), dict) else {}

    new_groups: dict[str, list[str]] = {}
    for fn, new_sc in new_scene_by_filename.items():
        new_groups.setdefault(str(new_sc), []).append(fn)

    inherited = 0
    reset = 0
    migrated: dict[str, dict] = {}
    for new_sc, filenames in new_groups.items():
        contributors: dict[str, int] = {}
        for fn in filenames:
            src = old_scene_by_filename.get(fn)
            if src is not None:
                contributors[str(src)] = contributors.get(str(src), 0) + 1

        entry = None
        if len(contributors) == 1:
            src_sc = next(iter(contributors))
            source = old_scenes.get(src_sc)
            if isinstance(source, dict):
                entry = copy.deepcopy(source)
                entry["scene_id"] = str(new_sc)
                entry["image_filenames"] = list(filenames)
                inherited += 1

        if entry is None:
            entry = {
                "scene_id": str(new_sc),
                "image_filenames": list(filenames),
                "name": "",
                "status": "pending",
                "user_tags": {"species": [], "families": [], "finalized": False},
            }
            if len(contributors) > 1:
                reset += 1
        migrated[str(new_sc)] = entry

    sd["scenes"] = migrated
    return sd, {"inherited": inherited, "reset": reset}


def _load_folder_regroup_items(kestrel_dir: str) -> list[dict]:
    """Read a folder's CSV rows for regrouping and attach SigLIP 2 similarities."""
    from .config import DATABASE_NAME
    from .database import read_database_csv

    db_path = os.path.join(kestrel_dir, DATABASE_NAME)
    if not os.path.isfile(db_path):
        return []
    df = read_database_csv(db_path)
    if df is None or df.empty:
        return []
    items: list[dict] = []
    for rec in df.to_dict("records"):
        fn = str(rec.get("filename", "") or "").strip()
        if not fn:
            continue
        items.append({
            "filename": fn,
            "capture_time": rec.get("capture_time", ""),
            "orientation": rec.get("orientation", ""),
            "feature_similarity": rec.get("feature_similarity", -1),
            "feature_confidence": rec.get("feature_confidence", -1),
            "color_similarity": rec.get("color_similarity", -1),
            "color_confidence": rec.get("color_confidence", -1),
            "scene_count": rec.get("scene_count", ""),
        })
    ordered = sort_items(items)
    emb_sims = load_frame_similarities(kestrel_dir, ordered)
    for it in ordered:
        if it["filename"] in emb_sims:
            it["embedding_similarity"] = emb_sims[it["filename"]]
    return ordered


def preview_folder_regroup_on_disk(
    kestrel_dir: str,
    *,
    group_within_seconds: float = 1.0,
    split_after_seconds: float = 0.0,
    similarity_threshold: float = 0.5,
    split_on_orientation: bool = False,
    similarity_source: str = "auto",
) -> dict:
    """Preview regrouping one analyzed folder directly from disk."""
    items = _load_folder_regroup_items(kestrel_dir)
    if not items:
        return {
            "image_count": 0,
            "current_scene_count": 0,
            "proposed_scene_count": 0,
            "changed": False,
            "photos_moved": 0,
            "embedding_pairs": 0,
            "effective_similarity_source": "akaze",
        }
    plan = plan_regroup(
        items,
        group_within_seconds=group_within_seconds,
        split_after_seconds=split_after_seconds,
        similarity_threshold=similarity_threshold,
        split_on_orientation=split_on_orientation,
        similarity_source=similarity_source,
    )
    stats = plan["stats"]
    changed = any(s.get("change") != CHANGE_SAME for s in plan.get("proposed") or [])
    old_map = {str(it["filename"]): str(it.get("scene_count", "")).strip() for it in items}
    photos_moved = sum(
        1 for a in plan["assignment"] if old_map.get(a["filename"], "") != str(a["scene"])
    )
    return {
        "image_count": plan["image_count"],
        "current_scene_count": stats["current_scene_count"],
        "proposed_scene_count": stats["proposed_scene_count"],
        "changed": changed,
        "photos_moved": photos_moved,
        "embedding_pairs": stats["embedding_pairs"],
        "effective_similarity_source": stats["effective_similarity_source"],
    }


def apply_folder_regroup_on_disk(
    kestrel_dir: str,
    *,
    group_within_seconds: float = 1.0,
    split_after_seconds: float = 0.0,
    similarity_threshold: float = 0.5,
    split_on_orientation: bool = False,
    similarity_source: str = "auto",
) -> dict:
    """Apply scene regrouping to an analyzed folder on disk atomically.

    Updates ``kestrel_database.csv`` (``scene_count``), migrates
    ``kestrel_scenedata.json``, and clears stale per-scene ``confirmed`` /
    ``cuts`` in ``cull_session.json`` if present (keeping pass history and
    every photo's accept/reject/rating/favorite intact).
    """
    from .atomic_io import write_json_atomic
    from .config import DATABASE_NAME, SCENEDATA_FILENAME
    from .database import read_database_csv, save_database

    db_path = os.path.join(kestrel_dir, DATABASE_NAME)
    items = _load_folder_regroup_items(kestrel_dir)
    if not items:
        return {
            "image_count": 0,
            "current_scene_count": 0,
            "proposed_scene_count": 0,
            "changed": False,
            "photos_moved": 0,
            "scenes_reset": 0,
        }
    plan = plan_regroup(
        items,
        group_within_seconds=group_within_seconds,
        split_after_seconds=split_after_seconds,
        similarity_threshold=similarity_threshold,
        split_on_orientation=split_on_orientation,
        similarity_source=similarity_source,
    )
    stats = plan["stats"]
    changed = any(s.get("change") != CHANGE_SAME for s in plan.get("proposed") or [])
    if not changed:
        return {
            "image_count": plan["image_count"],
            "current_scene_count": stats["current_scene_count"],
            "proposed_scene_count": stats["proposed_scene_count"],
            "changed": False,
            "photos_moved": 0,
            "scenes_reset": 0,
        }

    df = read_database_csv(db_path)
    new_scene_by_fn = {str(a["filename"]): str(a["scene"]) for a in plan["assignment"]}
    old_scene_by_fn = {
        str(fn): str(sc).strip()
        for fn, sc in zip(df["filename"].astype(str), df["scene_count"])
    }
    photos_moved = 0
    new_col = []
    for fn, old_sc in zip(df["filename"].astype(str), df["scene_count"]):
        target = new_scene_by_fn.get(fn, str(old_sc).strip())
        if str(old_sc).strip() != target:
            photos_moved += 1
        new_col.append(target)
    df["scene_count"] = new_col
    if "scene_name" in df.columns:
        df["scene_name"] = ""
    save_database(df, db_path)

    # Migrate kestrel_scenedata.json
    sd_path = os.path.join(kestrel_dir, SCENEDATA_FILENAME)
    old_sd = {}
    if os.path.isfile(sd_path):
        try:
            with open(sd_path, "r", encoding="utf-8") as f:
                old_sd = json.load(f)
        except Exception:
            old_sd = {}
    new_sd, mig = migrate_scenedata_dict(old_sd, old_scene_by_fn, new_scene_by_fn)
    write_json_atomic(sd_path, new_sd, indent=2)

    # Clear stale scene-ID confirmations/cuts in active cull_session.json (keep passes)
    cs_path = os.path.join(kestrel_dir, "cull_session.json")
    if os.path.isfile(cs_path):
        try:
            with open(cs_path, "r", encoding="utf-8") as f:
                cs = json.load(f)
            if isinstance(cs, dict) and (cs.get("confirmed") or cs.get("cuts")):
                cs["confirmed"] = []
                cs["cuts"] = {}
                write_json_atomic(cs_path, cs, indent=2)
        except Exception:
            pass

    return {
        "image_count": plan["image_count"],
        "current_scene_count": stats["current_scene_count"],
        "proposed_scene_count": stats["proposed_scene_count"],
        "changed": True,
        "photos_moved": photos_moved,
        "scenes_reset": mig["reset"],
    }
