"""Unit tests for native OS idle-sleep prevention during active analysis."""
from __future__ import annotations

import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

_ANALYZER = Path(__file__).resolve().parents[2]
if str(_ANALYZER) not in sys.path:
    sys.path.insert(0, str(_ANALYZER))

import queue_manager as qm  # noqa: E402

pytestmark = [pytest.mark.unit]


def test_sleep_inhibitor_macos_acquire_release_and_idempotency():
    released_cf = []
    created_calls = []
    released_ids = []

    class FakeCF:
        def CFStringCreateWithCString(self, alloc, cstr, enc):
            return id(cstr) + len(created_calls) + 1

        def CFRelease(self, ref):
            released_cf.append(ref)

    class FakeIOKit:
        def IOPMAssertionCreateWithName(self, atype, level, aname, aid_ptr):
            created_calls.append((atype, level, aname))
            aid_ptr._obj.value = 4242
            return 0

        def IOPMAssertionRelease(self, aid):
            released_ids.append(int(aid.value))
            return 0

    inh = qm._SleepInhibitor(platform="darwin")
    inh._mac_cf = FakeCF()
    inh._mac_iokit = FakeIOKit()

    assert inh.active is False
    assert inh.acquire() is True
    assert inh.active is True
    assert len(created_calls) == 1
    assert len(released_cf) == 2  # both CFStrings freed immediately

    # Second acquire is a no-op
    assert inh.acquire() is True
    assert len(created_calls) == 1

    inh.release()
    assert inh.active is False
    assert released_ids == [4242]

    # Second release is a no-op
    inh.release()
    assert released_ids == [4242]


def test_sleep_inhibitor_failsafe_when_iokit_returns_error():
    class FakeCF:
        def CFStringCreateWithCString(self, alloc, cstr, enc):
            return 123

        def CFRelease(self, ref):
            pass

    class FailingIOKit:
        def IOPMAssertionCreateWithName(self, atype, level, aname, aid_ptr):
            return -536870199  # kIOReturnNotPermitted

        def IOPMAssertionRelease(self, aid):
            return 0

    inh = qm._SleepInhibitor(platform="darwin")
    inh._mac_cf = FakeCF()
    inh._mac_iokit = FailingIOKit()

    assert inh.acquire() is False
    assert inh.active is False
    inh.release()  # must not raise


def test_queue_manager_keeps_awake_while_running_and_releases_on_pause_and_finish(tmp_path, monkeypatch):
    store = {}
    monkeypatch.setattr(qm, "load_persisted_settings", lambda: dict(store))
    monkeypatch.setattr(qm, "save_persisted_settings", lambda d: (store.clear(), store.update(d)))
    monkeypatch.setattr(qm, "_telemetry", None)
    monkeypatch.setattr(qm, "_collect_photo_stats", lambda _p: None)
    monkeypatch.setattr(qm, "_count_folder_scenes", lambda _p: 1)
    monkeypatch.setattr(qm, "_PIPELINE_AVAILABLE", True)

    d1 = tmp_path / "day1"
    d1.mkdir()

    entered = threading.Event()
    proceed = threading.Event()

    class StubPipeline:
        def __init__(self, **kw):
            self.gpu_lost = None
            self.error_stop = None

        def process_folder(self, folder_path, pause_event=None, cancel_event=None, **kw):
            entered.set()
            assert proceed.wait(timeout=5.0)

    monkeypatch.setattr(qm, "_get_pipeline_class", lambda: StubPipeline)

    events = []

    class SpyInhibitor:
        def __init__(self):
            self._active = False

        @property
        def active(self):
            return self._active

        def acquire(self):
            if not self._active:
                self._active = True
                events.append("acquire")
            return True

        def release(self):
            if self._active:
                self._active = False
                events.append("release")

    mgr = qm.QueueManager()
    mgr._sleep_inhibitor = SpyInhibitor()

    mgr.enqueue([str(d1)])
    assert entered.wait(timeout=5.0)
    assert mgr.get_status()["keeping_awake"] is True
    assert events == ["acquire"]

    # Pausing releases the sleep assertion immediately
    mgr.pause()
    assert mgr.get_status()["keeping_awake"] is False
    assert events == ["acquire", "release"]

    # Resuming re-acquires it
    mgr.resume()
    assert mgr.get_status()["keeping_awake"] is True
    assert events == ["acquire", "release", "acquire"]

    # Finishing releases it automatically
    proceed.set()
    assert mgr.join_worker(timeout=5.0) is True
    assert mgr.get_status()["keeping_awake"] is False
    assert events == ["acquire", "release", "acquire", "release"]


def test_queue_manager_start_paused_does_not_keep_awake_until_resumed(tmp_path, monkeypatch):
    store = {}
    monkeypatch.setattr(qm, "load_persisted_settings", lambda: dict(store))
    monkeypatch.setattr(qm, "save_persisted_settings", lambda d: (store.clear(), store.update(d)))
    monkeypatch.setattr(qm, "_telemetry", None)
    monkeypatch.setattr(qm, "_collect_photo_stats", lambda _p: None)
    monkeypatch.setattr(qm, "_count_folder_scenes", lambda _p: 1)
    monkeypatch.setattr(qm, "_PIPELINE_AVAILABLE", True)

    d1 = tmp_path / "day1"
    d1.mkdir()
    done_ev = threading.Event()

    class FastPipeline:
        def __init__(self, **kw):
            self.gpu_lost = None
            self.error_stop = None

        def process_folder(self, folder_path, **kw):
            done_ev.set()

    monkeypatch.setattr(qm, "_get_pipeline_class", lambda: FastPipeline)

    class SpyInhibitor:
        def __init__(self):
            self.active = False
            self.acquires = 0

        def acquire(self):
            self.active = True
            self.acquires += 1
            return True

        def release(self):
            self.active = False

    mgr = qm.QueueManager()
    spy = SpyInhibitor()
    mgr._sleep_inhibitor = spy

    mgr.enqueue([str(d1)], start_paused=True)
    time.sleep(0.2)
    assert spy.active is False
    assert spy.acquires == 0

    mgr.resume()
    assert done_ev.wait(timeout=5.0)
    assert mgr.join_worker(timeout=5.0) is True
    assert spy.acquires >= 1
    assert spy.active is False
