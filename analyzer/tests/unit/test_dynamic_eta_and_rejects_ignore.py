"""Unit tests for dynamic ETAs (folder + queue), recency-weighted rates,
perf_samples protection, and auto-ignoring _KESTREL_Rejects folders."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

_ANALYZER = Path(__file__).resolve().parents[2]
if str(_ANALYZER) not in sys.path:
    sys.path.insert(0, str(_ANALYZER))

import queue_manager as qm  # noqa: E402
from api_bridge import Api  # noqa: E402
from settings_bridge import SettingsBridgeMixin  # noqa: E402

EST_JS = str(_ANALYZER / "js" / "analyze-estimate.js")
NODE = shutil.which("node")

pytestmark = [pytest.mark.unit]

_NODE_HARNESS = r"""
const vm = require('vm'), fs = require('fs');
const ctx = vm.createContext({ window: {} });
vm.runInContext(fs.readFileSync(process.argv[1], 'utf8'), ctx);
const E = ctx.window.KestrelAnalyzeEstimate;
const calls = JSON.parse(process.argv[2]);
const out = calls.map(([fn, args]) => {
  if (fn === 'computeQueueEta') {
    const [rawOpts] = args;
    const map = new Map(Object.entries(rawOpts.sessions || {}));
    return E.computeQueueEta({
      items: rawOpts.items,
      secsPerImage: rawOpts.secsPerImage,
      lookupSession: p => map.get(String(p || '').replace(/\\/g, '/').replace(/\/+$/, '')),
    });
  }
  return E[fn](...args);
});
process.stdout.write(JSON.stringify(out));
"""


def _run_est(*calls):
    assert NODE is not None
    res = subprocess.run(
        [NODE, "-e", _NODE_HARNESS, EST_JS, json.dumps(calls)],
        capture_output=True, text=True, check=True, encoding="utf-8",
    )
    return json.loads(res.stdout)


# ── _ThroughputTracker ──────────────────────────────────────────────────────

def test_throughput_tracker_excludes_model_load_anchor():
    tr = qm._ThroughputTracker(window_sec=30.0, max_entries=60, min_keep=5)
    # First image arrives after 25s of model load — should only set anchor
    tr.record_tick(25.0, 1)
    assert tr.secs_per_image() is None
    # Next 3 images finish at 0.20s each
    tr.record_tick(25.2, 1)
    assert tr.secs_per_image() is None  # min_images=2
    tr.record_tick(25.4, 1)
    assert tr.secs_per_image() == pytest.approx(0.20, rel=1e-3)
    tr.record_tick(25.6, 1)
    assert tr.secs_per_image() == pytest.approx(0.20, rel=1e-3)


def test_throughput_tracker_carries_across_folder_transitions():
    tr = qm._ThroughputTracker(window_sec=30.0, max_entries=60, min_keep=5)
    tr.record_tick(10.0, 1)
    tr.record_tick(10.2, 1)
    tr.record_tick(10.4, 1)
    assert tr.secs_per_image() == pytest.approx(0.20, rel=1e-3)

    # Transition to folder #2 with a 12s inter-folder gap (scene writing + scan)
    tr.start_folder()
    # Live rate from folder #1 is still available immediately!
    assert tr.secs_per_image() == pytest.approx(0.20, rel=1e-3)
    # First image of folder #2 anchors cleanly without adding the 12s gap
    tr.record_tick(22.4, 1)
    assert tr.secs_per_image() == pytest.approx(0.20, rel=1e-3)
    # Second image of folder #2 adds a real 0.10s interval (recency-weighted between 0.10 and 0.20)
    tr.record_tick(22.5, 1)
    got = tr.secs_per_image()
    assert got is not None and 0.10 < got < 0.20


def test_throughput_tracker_adapts_dynamically_over_sliding_window():
    tr = qm._ThroughputTracker(window_sec=10.0, max_entries=20, min_keep=5)
    t = 0.0
    tr.record_tick(t, 1)
    # 10 slow images at 2.0s/img
    for _ in range(10):
        t += 2.0
        tr.record_tick(t, 1)
    assert tr.secs_per_image() == pytest.approx(2.0, rel=1e-3)

    # Then 15 fast images at 0.2s/img (exceeding 10s window from slow ticks)
    for _ in range(15):
        t += 0.2
        tr.record_tick(t, 1)
    # Old slow ticks rolled off; rate reflects the new 0.2s/img speed
    assert tr.secs_per_image() < 0.5


def test_throughput_tracker_ignores_bogus_intervals():
    tr = qm._ThroughputTracker()
    tr.record_tick(10.0, 1)
    tr.record_tick(10.0, 1)       # zero dt -> ignored
    tr.record_tick(200.0, 1)      # 190s/img > 120s -> ignored
    tr.record_tick(200.5, 1)
    tr.record_tick(201.0, 1)
    assert tr.secs_per_image() == pytest.approx(0.5, rel=1e-3)


# ── Recency-weighted rate parity (Python & JS) ──────────────────────────────

@pytest.mark.skipif(NODE is None, reason="node not installed")
def test_recency_weighted_rate_adapts_and_matches_between_python_and_js():
    # 15 old slow pre-optimization runs (4.0 s/img) followed by 6 fast Apple Silicon runs (0.2 s/img)
    samples = [{"imgs": 100, "secs": 400.0} for _ in range(15)] + [
        {"imgs": 100, "secs": 20.0} for _ in range(6)
    ]
    py_rate = qm._recency_weighted_rate(samples)
    (js_res,) = _run_est(["localRate", [samples, True]])

    assert py_rate is not None
    assert js_res["source"] == "local"
    assert js_res["sampledImgs"] == 2100
    assert js_res["rate"] == pytest.approx(py_rate, rel=1e-6)
    # Flat unweighted average would be (6000+120)/2100 = 2.91 s/img;
    # recency-weighted rate should be much closer to the recent 0.2 s/img speed.
    flat_avg = (15 * 400.0 + 6 * 20.0) / 2100.0
    assert py_rate < flat_avg * 0.6


# ── computeQueueEta (JS) ────────────────────────────────────────────────────

@pytest.mark.skipif(NODE is None, reason="node not installed")
def test_compute_queue_eta_returns_both_folder_and_complete_queue_eta():
    items = [
        {"path": "/photos/2023-09-23", "status": "done", "total": 31, "processed": 31},
        {"path": "/photos/2023-09-24/", "status": "running", "total": 727, "processed": 127},
        {"path": "/photos/2023-09-25/", "status": "pending", "total": 0, "processed": 0},
        {"path": "/photos/2023-09-26", "status": "pending", "total": 0, "processed": 0, "delete_kestrel_on_start": True},
    ]
    sessions = {
        "/photos/2023-09-24": {"initialProcessed": 0, "totalImages": 727, "toAnalyze": 727},
        "/photos/2023-09-25": {"initialProcessed": 50, "totalImages": 500, "toAnalyze": 450},
        # Fully analyzed folder being re-analyzed (delete_kestrel_on_start=True -> full 400)
        "/photos/2023-09-26": {"initialProcessed": 400, "totalImages": 400, "toAnalyze": 0},
    }
    (eta,) = _run_est(["computeQueueEta", [{"items": items, "sessions": sessions, "secsPerImage": 0.2}]])

    assert eta["hasMultipleFolders"] is True
    assert eta["folderRemainingImages"] == 600
    assert eta["folderEtaSecs"] == pytest.approx(120.0)
    assert eta["pendingFolders"] == 2
    assert eta["pendingRemainingImages"] == 850  # 450 + 400
    assert eta["pendingUnknownFolders"] == 0
    assert eta["totalRemainingImages"] == 1450
    assert eta["queueEtaSecs"] == pytest.approx(290.0)
    assert eta["imagesPerSec"] == pytest.approx(5.0)


@pytest.mark.skipif(NODE is None, reason="node not installed")
def test_compute_queue_eta_tracks_unknown_pending_without_guessing_200():
    items = [
        {"path": "/photos/a", "status": "running", "total": 100, "processed": 20},
        {"path": "/photos/b", "status": "pending", "total": 0, "processed": 0},
    ]
    (eta,) = _run_est(["computeQueueEta", [{"items": items, "sessions": {}, "secsPerImage": 0.5}]])
    assert eta["folderRemainingImages"] == 80
    assert eta["pendingRemainingImages"] == 0
    assert eta["pendingUnknownFolders"] == 1
    assert eta["queueEtaSecs"] == pytest.approx(40.0)


@pytest.mark.skipif(NODE is None, reason="node not installed")
def test_compute_queue_eta_single_folder_mode():
    items = [{"path": "/photos/only", "status": "running", "total": 500, "processed": 100}]
    (eta,) = _run_est(["computeQueueEta", [{"items": items, "sessions": {}, "secsPerImage": 0.25}]])
    assert eta["hasMultipleFolders"] is False
    assert eta["folderEtaSecs"] == pytest.approx(100.0)
    assert eta["queueEtaSecs"] == pytest.approx(100.0)


# ── settings_bridge.py protection for perf_samples ──────────────────────────

def test_save_settings_data_preserves_backend_perf_samples(monkeypatch):
    stored = {
        "perf_samples_gpu": [{"imgs": 500, "secs": 75.0, "ts": "2026-12-26T10:00:00Z"}],
        "perf_samples_cpu": [{"imgs": 120, "secs": 600.0, "ts": "2026-12-26T10:00:00Z"}],
        "theme": "dark",
    }

    monkeypatch.setattr("settings_bridge.load_persisted_settings", lambda: dict(stored))
    saved_capture = {}

    def _fake_save(d):
        saved_capture.clear()
        saved_capture.update(d)

    monkeypatch.setattr("settings_bridge.save_persisted_settings", _fake_save)

    bridge = SettingsBridgeMixin()
    # Frontend sends a stale whole-settings object with empty perf_samples
    res = bridge.save_settings_data({
        "perf_samples_gpu": [],
        "perf_samples_cpu": [],
        "theme": "light",
    })
    assert res["success"] is True
    assert saved_capture["theme"] == "light"
    assert saved_capture["perf_samples_gpu"] == stored["perf_samples_gpu"]
    assert saved_capture["perf_samples_cpu"] == stored["perf_samples_cpu"]


# ── QueueManager pause-aware clock & status fields ──────────────────────────

def test_queue_manager_status_exposes_live_and_fallback_rates(monkeypatch):
    mgr = qm.QueueManager()
    # Freeze monotonic clock to test pause exclusion deterministically
    clock = [100.0]
    monkeypatch.setattr(qm._time_mod, "monotonic", lambda: clock[0])

    t0 = mgr._active_now()
    clock[0] = 105.0
    assert mgr._active_now() - t0 == pytest.approx(5.0)

    mgr.pause()
    clock[0] = 165.0  # 60s elapsed while paused
    assert mgr._active_now() - t0 == pytest.approx(5.0)

    mgr.resume()
    clock[0] = 170.0  # 5 more active seconds
    assert mgr._active_now() - t0 == pytest.approx(10.0)

    mgr._throughput.record_tick(10.0, 1)
    mgr._throughput.record_tick(10.2, 1)
    mgr._throughput.record_tick(10.4, 1)
    mgr._fallback_secs_per_image = 0.5

    st = mgr.get_status()
    assert st["live_secs_per_image"] == pytest.approx(0.2, rel=1e-3)
    assert st["live_images_per_sec"] == pytest.approx(5.0, rel=1e-2)
    assert st["fallback_secs_per_image"] == pytest.approx(0.5, rel=1e-3)


# ── _KESTREL_Rejects auto-ignore ────────────────────────────────────────────

def test_list_subfolders_ignores_kestrel_rejects_case_insensitive(tmp_path, monkeypatch):
    import api_bridge

    (tmp_path / "2023-09-24").mkdir()
    (tmp_path / "2023-09-24" / "_KESTREL_Rejects").mkdir()
    (tmp_path / "_KESTREL_REJECTS").mkdir()
    (tmp_path / "2023-09-25").mkdir()

    monkeypatch.setattr(api_bridge, "_ALLOWED_ROOT", str(tmp_path))
    api = Api()
    res = api.list_subfolders(str(tmp_path), max_depth=3)

    assert res["success"] is True
    top_names = [n["name"] for n in res["tree"]]
    assert top_names == ["2023-09-24", "2023-09-25"]
    sep24 = res["tree"][0]
    assert sep24["children"] == []


def test_analyze_dialog_and_queue_js_syntax_and_rejects_guard():
    # Syntax-check all modified JS files with node --check
    if NODE:
        for rel in ("js/analyze-estimate.js", "js/analyze-dialog.js", "js/queue.js"):
            subprocess.run([NODE, "--check", str(_ANALYZER / rel)], check=True)
    adlg = (_ANALYZER / "js" / "analyze-dialog.js").read_text(encoding="utf-8")
    assert "_kestrel_rejects" in adlg
    qjs = (_ANALYZER / "js" / "queue.js").read_text(encoding="utf-8")
    assert "Folder {folder} · Total {total}" in qjs
    assert "computeQueueEta" in qjs
