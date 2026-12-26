"""Unit tests for persistent analysis queue across app quit and relaunch."""
from __future__ import annotations

import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

_ANALYZER = Path(__file__).resolve().parents[2]
if str(_ANALYZER) not in sys.path:
    sys.path.insert(0, str(_ANALYZER))

import api_bridge  # noqa: E402
import queue_manager as qm  # noqa: E402
import settings_utils  # noqa: E402
from settings_bridge import SettingsBridgeMixin  # noqa: E402

NODE = shutil.which("node")

pytestmark = [pytest.mark.unit]


# ── Sanitization & settings_bridge protection ───────────────────────────────

def test_sanitize_queue_resume_state_roundtrip_and_bounds():
    raw = {
        "items": [
            {"path": "/photos/2023-09-23", "delete_kestrel_on_start": False, "skip_if_already_done": True, "species_regions": ["US-DE"]},
            {"path": "/photos/2023-09-23", "delete_kestrel_on_start": True},  # duplicate skipped
            {"path": "/photos/2023-09-24", "delete_kestrel_on_start": True, "skip_if_already_done": False},
            {"path": ""},  # invalid skipped
        ],
        "use_gpu": True,
        "wildlife_enabled": False,
        "species_detection_enabled": True,
        "detector_name": "mdv1000-cedar",
        "detection_threshold": 0.22,
        "scene_time_threshold": 2.5,
        "scene_break_gap_seconds": 30.0,
        "mask_threshold": 0.4,
        "max_bird_crops": 99,      # clamped to 20
        "parallel_prefetch": 99,   # clamped to 5
        "retry_errored": True,
        "was_paused": True,
        "saved_at_utc": "2026-12-26T15:00:00Z",
    }
    clean = settings_utils._sanitize_settings_payload({"queue_resume_state": raw})
    got = clean["queue_resume_state"]
    assert len(got["items"]) == 2
    assert got["items"][0] == {
        "path": "/photos/2023-09-23",
        "delete_kestrel_on_start": False,
        "skip_if_already_done": True,
        "species_regions": ["US-DE"],
    }
    assert got["items"][1] == {
        "path": "/photos/2023-09-24",
        "delete_kestrel_on_start": True,
        "skip_if_already_done": False,
    }
    assert got["wildlife_enabled"] is False
    assert got["detector_name"] == "mdv1000-cedar"
    assert got["max_bird_crops"] == 20
    assert got["parallel_prefetch"] == 5
    assert got["retry_errored"] is True
    assert got["was_paused"] is True

    # Empty / malformed input is omitted
    assert "queue_resume_state" not in settings_utils._sanitize_settings_payload({"queue_resume_state": {"items": []}})
    assert "queue_resume_state" not in settings_utils._sanitize_settings_payload({"queue_resume_state": "bad"})


def test_save_settings_data_does_not_overwrite_queue_resume_state(monkeypatch):
    stored = {
        "queue_resume_state": {
            "items": [{"path": "/photos/2023-09-24", "delete_kestrel_on_start": False, "skip_if_already_done": False}],
            "use_gpu": True,
            "was_paused": False,
        },
        "theme": "dark",
    }
    monkeypatch.setattr("settings_bridge.load_persisted_settings", lambda: dict(stored))
    saved = {}
    monkeypatch.setattr("settings_bridge.save_persisted_settings", lambda d: (saved.clear(), saved.update(d)))

    res = SettingsBridgeMixin().save_settings_data({"queue_resume_state": None, "theme": "light"})
    assert res["success"] is True
    assert saved["theme"] == "light"
    assert saved["queue_resume_state"] == stored["queue_resume_state"]


# ── QueueManager persistence across exit, cancel, and completion ────────────

def _make_stub_settings(monkeypatch):
    store = {}

    def _load():
        return dict(store)

    def _save(d):
        store.clear()
        store.update(d)

    monkeypatch.setattr(qm, "load_persisted_settings", _load)
    monkeypatch.setattr(qm, "save_persisted_settings", _save)
    monkeypatch.setattr(qm, "_telemetry", None)
    monkeypatch.setattr(qm, "_collect_photo_stats", lambda _p: None)
    monkeypatch.setattr(qm, "_count_folder_scenes", lambda _p: 1)
    monkeypatch.setattr(qm, "_PIPELINE_AVAILABLE", True)
    return store


def test_shutdown_for_exit_preserves_running_and_pending_folders(tmp_path, monkeypatch):
    store = _make_stub_settings(monkeypatch)
    d1 = tmp_path / "2023-09-23"
    d2 = tmp_path / "2023-09-24"
    d3 = tmp_path / "2023-09-25"
    for d in (d1, d2, d3):
        d.mkdir()
    (d1 / ".kestrel").mkdir()

    entered_d1 = threading.Event()

    class FakePipeline:
        def __init__(self, use_gpu=True, detector_name="mdv5a"):
            self.use_gpu = use_gpu
            self.detector_name = detector_name
            self.gpu_lost = None
            self.error_stop = None

        def process_folder(self, folder_path, pause_event=None, cancel_event=None, callbacks=None, **kw):
            if callbacks and callbacks.get("on_progress"):
                callbacks["on_progress"](0, 100)
                callbacks["on_progress"](1, 100)
            entered_d1.set()
            # Block until app quit signals cancel_event
            assert cancel_event.wait(timeout=5.0)

    monkeypatch.setattr(qm, "_get_pipeline_class", lambda: FakePipeline)

    mgr = qm.QueueManager()
    res = mgr.enqueue(
        [str(d1), str(d2), str(d3)],
        use_gpu=True,
        wildlife_enabled=False,
        retry_errored=True,
        per_item_options={
            str(d1): {"delete_kestrel_on_start": True, "skip_if_already_done": False},
            str(d2): {"delete_kestrel_on_start": True, "skip_if_already_done": False, "species_regions": ["NA"]},
            str(d3): {"delete_kestrel_on_start": False, "skip_if_already_done": True},
        },
    )
    assert res["success"] is True
    assert entered_d1.wait(timeout=5.0)

    # Simulate quitting the app mid-folder
    exit_res = mgr.shutdown_for_exit()
    assert exit_res["success"] is True
    assert exit_res["saved_count"] == 3
    assert mgr.join_worker(timeout=5.0) is True

    # Persisted queue must survive worker exit and preserve exact order & flags
    saved = store.get("queue_resume_state")
    assert saved is not None
    assert [it["path"] for it in saved["items"]] == [str(d1), str(d2), str(d3)]
    # d1 was already wiped before starting -> must NOT re-wipe on resume!
    assert saved["items"][0]["delete_kestrel_on_start"] is False
    # d2 has not started yet -> keeps its pending delete_kestrel_on_start=True and species_regions!
    assert saved["items"][1]["delete_kestrel_on_start"] is True
    assert saved["items"][1]["species_regions"] == ["NA"]
    assert saved["items"][2]["skip_if_already_done"] is True
    assert saved["wildlife_enabled"] is False
    assert saved["retry_errored"] is True
    assert saved["was_paused"] is False


def test_explicit_cancel_clears_persisted_queue(tmp_path, monkeypatch):
    store = _make_stub_settings(monkeypatch)
    d1 = tmp_path / "day1"
    d2 = tmp_path / "day2"
    d1.mkdir()
    d2.mkdir()
    entered = threading.Event()

    class FakePipeline:
        def __init__(self, **kw):
            self.gpu_lost = None
            self.error_stop = None

        def process_folder(self, folder_path, cancel_event=None, **kw):
            entered.set()
            cancel_event.wait(timeout=5.0)

    monkeypatch.setattr(qm, "_get_pipeline_class", lambda: FakePipeline)

    mgr = qm.QueueManager()
    mgr.enqueue([str(d1), str(d2)])
    assert entered.wait(timeout=5.0)
    assert "queue_resume_state" in store

    mgr.cancel()
    assert mgr.join_worker(timeout=5.0) is True
    assert "queue_resume_state" not in store


def test_natural_completion_clears_persisted_queue(tmp_path, monkeypatch):
    store = _make_stub_settings(monkeypatch)
    d1 = tmp_path / "day1"
    d1.mkdir()

    class FastPipeline:
        def __init__(self, **kw):
            self.gpu_lost = None
            self.error_stop = None

        def process_folder(self, folder_path, callbacks=None, **kw):
            if callbacks and callbacks.get("on_progress"):
                callbacks["on_progress"](0, 5)
                callbacks["on_progress"](5, 5)

    monkeypatch.setattr(qm, "_get_pipeline_class", lambda: FastPipeline)

    mgr = qm.QueueManager()
    mgr.enqueue([str(d1)])
    assert mgr.join_worker(timeout=5.0) is True
    assert "queue_resume_state" not in store


def test_enqueue_start_paused_waits_until_resume(tmp_path, monkeypatch):
    _make_stub_settings(monkeypatch)
    d1 = tmp_path / "day1"
    d1.mkdir()
    started = threading.Event()

    class FastPipeline:
        def __init__(self, **kw):
            self.gpu_lost = None
            self.error_stop = None

        def process_folder(self, folder_path, **kw):
            started.set()

    monkeypatch.setattr(qm, "_get_pipeline_class", lambda: FastPipeline)

    mgr = qm.QueueManager()
    mgr.enqueue([str(d1)], start_paused=True)
    time.sleep(0.25)
    assert mgr.is_paused is True
    assert not started.is_set()

    mgr.resume()
    assert started.wait(timeout=5.0)
    assert mgr.join_worker(timeout=5.0) is True


# ── Api.resume_persisted_queue ──────────────────────────────────────────────

def test_api_resume_persisted_queue_resumes_valid_and_skips_missing(tmp_path, monkeypatch):
    d1 = tmp_path / "2023-09-23"
    d2 = tmp_path / "2023-09-24"
    gone = tmp_path / "deleted_folder"
    d1.mkdir()
    d2.mkdir()

    saved_state = {
        "queue_resume_state": {
            "items": [
                {"path": str(gone), "delete_kestrel_on_start": False, "skip_if_already_done": False},
                {"path": str(d1), "delete_kestrel_on_start": False, "skip_if_already_done": False},
                {"path": str(d2), "delete_kestrel_on_start": True, "skip_if_already_done": False},
            ],
            "use_gpu": True,
            "wildlife_enabled": True,
            "species_detection_enabled": False,
            "detector_name": "mdv5a",
            "retry_errored": True,
            "was_paused": False,
        }
    }

    monkeypatch.setattr(api_bridge, "_ALLOWED_ROOT", str(tmp_path))
    monkeypatch.setattr(api_bridge, "load_persisted_settings", lambda: dict(saved_state))
    monkeypatch.setattr(api_bridge, "save_persisted_settings", lambda d: None)
    monkeypatch.setattr(api_bridge.diagnostics_bridge, "is_running", lambda: False)

    enqueued_calls = []

    class StubQueueMgr:
        def get_status(self):
            return {"running": False, "paused": False, "items": []}

        def enqueue(self, paths, **kw):
            enqueued_calls.append((list(paths), dict(kw)))
            return {"success": True, "added": len(paths)}

    monkeypatch.setattr(api_bridge, "_queue_manager", StubQueueMgr())

    api = api_bridge.Api()
    res = api.resume_persisted_queue()
    assert res["success"] is True
    assert res["resumed"] is True
    assert res["count"] == 2
    assert res["paused"] is False
    assert res["skipped_paths"] == [str(gone)]
    assert len(enqueued_calls) == 1
    paths, kw = enqueued_calls[0]
    assert len(paths) == 2
    assert kw["species_detection_enabled"] is False
    assert kw["retry_errored"] is True
    assert kw["start_paused"] is False
    assert kw["per_item_options"][paths[0]]["delete_kestrel_on_start"] is False
    assert kw["per_item_options"][paths[1]]["delete_kestrel_on_start"] is True

    # Second call is idempotent no-op
    res2 = api.resume_persisted_queue()
    assert res2["resumed"] is False
    assert len(enqueued_calls) == 1


def test_csv_init_js_syntax_and_resume_wiring():
    csv_init = _ANALYZER / "js" / "csv-init.js"
    if NODE:
        subprocess.run([NODE, "--check", str(csv_init)], check=True)
    src = csv_init.read_text(encoding="utf-8")
    assert "resume_persisted_queue" in src
    viz = (_ANALYZER / "visualizer.py").read_text(encoding="utf-8")
    assert "shutdown_for_exit()" in viz
