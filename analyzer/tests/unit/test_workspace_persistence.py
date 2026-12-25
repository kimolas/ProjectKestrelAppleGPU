"""End-to-end JS unit tests for workspace folder persistence & startup restore.

Executes the real ``js/folder-tree.js`` and ``js/settings.js`` scripts in a
Node ``vm`` sandbox across simulated quit/relaunch cycles to verify:
  - Multi-root folder persistence and automatic restoration on relaunch
  - Exact preservation of checked subset (including explicit Select None)
  - Exact preservation of expanded tree branches and collapsed scene groups
  - Graceful handling of missing/unplugged folders without clobbering saved roots
  - Single-root removal and full Clear persistence
  - Tutorial sample-folder loading (``persist: false``) not clobbering user workspace
  - Immediate flush of debounced workspace changes (blur/quit path)
  - Server settings hydration re-applying persisted browse view controls
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

ANALYZER_DIR = Path(__file__).resolve().parents[2]
FOLDER_TREE_JS = str(ANALYZER_DIR / "js" / "folder-tree.js")
SETTINGS_JS = str(ANALYZER_DIR / "js" / "settings.js")
NODE = shutil.which("node")

pytestmark = [pytest.mark.unit, pytest.mark.skipif(NODE is None, reason="node not installed")]


_NODE_HARNESS = r"""
const vm = require('vm');
const fs = require('fs');

const folderTreeSrc = fs.readFileSync(process.argv[1], 'utf8');
const settingsSrc = fs.readFileSync(process.argv[2], 'utf8');
const scenario = process.argv[3];

function makeFakeElement(id) {
  const classes = new Set();
  const listeners = new Map();
  const attrs = new Map();
  return {
    id: id || '',
    value: '',
    checked: false,
    disabled: false,
    textContent: '',
    innerHTML: '',
    title: '',
    style: {},
    dataset: {},
    children: [],
    parentNode: null,
    className: '',
    classList: {
      add: (...cs) => cs.forEach(c => classes.add(c)),
      remove: (...cs) => cs.forEach(c => classes.delete(c)),
      toggle: (c, force) => {
        if (force === undefined) {
          if (classes.has(c)) classes.delete(c); else classes.add(c);
        } else if (force) classes.add(c); else classes.delete(c);
      },
      contains: (c) => classes.has(c),
    },
    setAttribute: (k, v) => attrs.set(k, String(v)),
    removeAttribute: (k) => attrs.delete(k),
    getAttribute: (k) => attrs.get(k) ?? null,
    appendChild: function(child) { child.parentNode = this; this.children.push(child); return child; },
    insertBefore: function(child) { child.parentNode = this; this.children.unshift(child); return child; },
    addEventListener: (ev, fn) => {
      if (!listeners.has(ev)) listeners.set(ev, []);
      listeners.get(ev).push(fn);
    },
    removeEventListener: () => {},
    querySelector: () => null,
    querySelectorAll: () => [],
    getBoundingClientRect: () => ({ width: 320, right: 320, bottom: 100 }),
    remove: () => {},
  };
}

function createSession({ backendStore, treesByRoot, missingRoots = new Set() }) {
  const lsMap = new Map();
  const els = new Map();
  for (const id of [
    'folderTree', 'folderTreeWrap', 'treeClear', 'treeCheckAll', 'treeCheckNone',
    'folderRecentsRow', 'folderTreeEmptyHint', 'sortBy', 'groupByFolder', 'groupByTime',
    'onlyFavoriteScenes', 'tfbFavOnlyMark', 'showBirdThumbs', 'includeSecondarySpecies',
    'filterSceneReviewState', 'reviewStateSeg', 'zoomSlider', 'settingsDlg',
    'openSettings', 'settingsSave', 'settingsCancel', 'sidebarResizer',
  ]) {
    els.set(id, makeFakeElement(id));
  }
  const headerEl = makeFakeElement('header');
  const segButtons = ['all', 'reviewed', 'unreviewed'].map(v => {
    const b = makeFakeElement();
    b.dataset.value = v;
    return b;
  });
  els.get('reviewStateSeg').querySelectorAll = () => segButtons;

  const loadedBatches = [];
  const toasts = [];
  const statuses = [];
  const saveCalls = [];
  let appliedZoom = 1.0;

  const ctx = vm.createContext({
    console,
    setTimeout,
    clearTimeout,
    Promise,
    Set,
    Map,
    Array,
    Object,
    String,
    Number,
    Math,
    JSON,
    T: Object.assign(
      (s, vars) => {
        if (!vars) return s;
        return s.replace(/\{(\w+)\}/g, (_, k) => (k in vars ? String(vars[k]) : `{${k}}`));
      },
      {
        n: (n, one, many) => (n === 1 ? one : many).replace(/\{n\}/g, String(n)),
      }
    ),
    KestrelIcon: {
      el: () => makeFakeElement(),
      set: () => {},
    },
    localStorage: {
      getItem: (k) => (lsMap.has(k) ? lsMap.get(k) : null),
      setItem: (k, v) => lsMap.set(k, String(v)),
      removeItem: (k) => lsMap.delete(k),
    },
    document: {
      body: makeFakeElement('body'),
      getElementById: (id) => els.get(id) || null,
      querySelector: (sel) => (sel === 'header' ? headerEl : null),
      querySelectorAll: () => [],
      createElement: () => makeFakeElement(),
      addEventListener: () => {},
    },
    window: {
      innerWidth: 1440,
      innerHeight: 900,
      KestrelKeys: { reload: () => {} },
      KestrelGridDensity: { apply: () => {} },
      pywebview: {
        api: {
          get_settings: async () => ({ success: true, settings: JSON.parse(JSON.stringify(backendStore)) }),
          save_settings_data: async (patch) => {
            saveCalls.push(JSON.parse(JSON.stringify(patch)));
            Object.assign(backendStore, JSON.parse(JSON.stringify(patch)));
            return { success: true };
          },
          is_frozen_app: async () => ({ frozen: false }),
          list_subfolders: async (root, _depth) => {
            if (missingRoots.has(root) || !(root in treesByRoot)) {
              return { success: false, error: 'Root path is not a directory', tree: [] };
            }
            return JSON.parse(JSON.stringify(treesByRoot[root]));
          },
        },
      },
    },
    hasPywebviewApi: true,
    _loadFoldersVersion: 0,
    collapsedFolders: new Set(),
    _inProgressFolderPaths: new Set(),
    _upgradeInProgressPaths: new Set(),
    _tempKestrelPaths: new Set(),
    SCENE_PREVIEW_SPLIT_KEY: 'scene_preview_split_ratio',
    uiZoom: 1.0,
    applyZoom: () => { appliedZoom = ctx.uiZoom; },
    _applyScenePreviewSplit: () => {},
    _clampScenePreviewSplitRatio: (v) => v || 0.68,
    _updateSaveRevertVisibility: () => {},
    _updateAutoRefreshTimers: () => {},
    _isPathChecked: (p) => vm.runInContext('checkedFolderPaths', ctx).has(p),
    _snapshotCheckedFolderPathMap: () => new Map(),
    getPlatformInfo: async () => 'macos',
    setStatus: (m) => statuses.push(m),
    showToast: (m) => toasts.push(m),
    loadMultipleFolders: async (paths) => { loadedBatches.push(paths.slice()); },
    debouncedAutoLoad: () => {},
    updateSelectToggleVisibility: () => {},
    updateEmptyHintCopy: () => {},
    renderFolderRecentsChips: () => {},
    _setSettingsDirty: () => {},
    applySettings: async () => {},
  });

  vm.runInContext(settingsSrc, ctx);
  vm.runInContext(folderTreeSrc, ctx);

  const get = (expr) => vm.runInContext(expr, ctx);

  return {
    ctx,
    get,
    els,
    headerEl,
    segButtons,
    loadedBatches,
    toasts,
    statuses,
    saveCalls,
    getAppliedZoom: () => appliedZoom,
  };
}

const TREES = {
  '/photos/trip_a': {
    success: true,
    root_has_kestrel: false,
    tree: [
      { name: 'day1', path: '/photos/trip_a/day1', has_kestrel: true, children: [] },
      { name: 'day2', path: '/photos/trip_a/day2', has_kestrel: true, children: [] },
    ],
  },
  '/photos/trip_b': {
    success: true,
    root_has_kestrel: true,
    tree: [],
  },
  '/app/sample_sets': {
    success: true,
    root_has_kestrel: false,
    tree: [
      { name: '1_mojave', path: '/app/sample_sets/1_mojave', has_kestrel: true, children: [] },
    ],
  },
};

(async () => {
  if (scenario === 'roundtrip_and_subset') {
    const store = {};
    // Session 1: user adds 2 roots, unchecks day2, collapses trip_b group
    const s1 = createSession({ backendStore: store, treesByRoot: TREES });
    await s1.ctx.addFolderRoot('/photos/trip_a');
    await s1.ctx.addFolderRoot('/photos/trip_b');
    // Uncheck day2 so only day1 + trip_b stay checked
    s1.get('checkedFolderPaths').delete('/photos/trip_a/day2');
    s1.ctx.collapsedFolders.add('/photos/trip_b');
    s1.ctx.persistWorkspaceState({ immediate: true });

    // Session 2 (relaunch): empty memory/localStorage, hydrates from backend store
    const s2 = createSession({ backendStore: store, treesByRoot: TREES });
    await s2.ctx.hydrateSettingsFromServer();
    const ok = await s2.ctx.restoreSavedWorkspace();
    process.stdout.write(JSON.stringify({
      ok,
      roots: s2.get('folderTreeRootOrder'),
      checked: Array.from(s2.get('checkedFolderPaths')).sort(),
      expanded: Array.from(s2.get('treeExpandedPaths')).sort(),
      collapsed: Array.from(s2.ctx.collapsedFolders).sort(),
      loadedBatches: s2.loadedBatches.map(b => b.slice().sort()),
      saveCallsDuringRestore: s2.saveCalls.length,
    }));
  } else if (scenario === 'explicit_select_none') {
    const store = {
      workspace_roots: ['/photos/trip_a', '/photos/trip_b'],
      workspace_checked: [],
      workspace_expanded: ['/photos/trip_a'],
      workspace_collapsed_groups: [],
    };
    const s2 = createSession({ backendStore: store, treesByRoot: TREES });
    await s2.ctx.hydrateSettingsFromServer();
    const ok = await s2.ctx.restoreSavedWorkspace();
    process.stdout.write(JSON.stringify({
      ok,
      roots: s2.get('folderTreeRootOrder'),
      checked: Array.from(s2.get('checkedFolderPaths')),
      loadedBatches: s2.loadedBatches,
    }));
  } else if (scenario === 'missing_drive_not_clobbered') {
    const store = {
      workspace_roots: ['/photos/trip_a', '/volumes/unplugged_ssd', '/photos/trip_b'],
      workspace_checked: ['/photos/trip_a/day1', '/volumes/unplugged_ssd', '/photos/trip_b'],
      workspace_expanded: ['/photos/trip_a'],
      workspace_collapsed_groups: [],
    };
    const s2 = createSession({
      backendStore: store,
      treesByRoot: TREES,
      missingRoots: new Set(['/volumes/unplugged_ssd']),
    });
    await s2.ctx.hydrateSettingsFromServer();
    const ok = await s2.ctx.restoreSavedWorkspace();
    process.stdout.write(JSON.stringify({
      ok,
      restoredRoots: s2.get('folderTreeRootOrder'),
      restoredChecked: Array.from(s2.get('checkedFolderPaths')).sort(),
      persistedRootsAfterRestore: store.workspace_roots,
      toasts: s2.toasts,
      saveCallsDuringRestore: s2.saveCalls.length,
    }));
  } else if (scenario === 'remove_single_and_clear') {
    const store = {};
    const s1 = createSession({ backendStore: store, treesByRoot: TREES });
    await s1.ctx.addFolderRoot('/photos/trip_a');
    await s1.ctx.addFolderRoot('/photos/trip_b');
    s1.ctx.removeFolderRoot('/photos/trip_a');
    const afterRemove = JSON.parse(JSON.stringify(store));
    s1.ctx.clearAllFolderRoots();
    const afterClear = JSON.parse(JSON.stringify(store));
    process.stdout.write(JSON.stringify({ afterRemove, afterClear }));
  } else if (scenario === 'tutorial_no_clobber') {
    const store = {
      workspace_roots: ['/photos/trip_a'],
      workspace_checked: ['/photos/trip_a/day1'],
    };
    const s1 = createSession({ backendStore: store, treesByRoot: TREES });
    await s1.ctx.scanFolderTree('/app/sample_sets', { persist: false });
    process.stdout.write(JSON.stringify({
      inMemoryRoots: s1.get('folderTreeRootOrder'),
      persistedRoots: store.workspace_roots,
      saveCalls: s1.saveCalls.length,
    }));
  } else if (scenario === 'debounced_flush') {
    const store = {};
    const s1 = createSession({ backendStore: store, treesByRoot: TREES });
    await s1.ctx.addFolderRoot('/photos/trip_a');
    const beforeCalls = s1.saveCalls.length;
    s1.get('checkedFolderPaths').delete('/photos/trip_a/day2');
    s1.ctx.persistWorkspaceState(); // debounced (not sent yet)
    const afterDebounceCall = s1.saveCalls.length;
    s1.ctx.flushWorkspaceState();   // immediate flush
    const afterFlushCall = s1.saveCalls.length;
    process.stdout.write(JSON.stringify({
      beforeCalls,
      afterDebounceCall,
      afterFlushCall,
      checked: store.workspace_checked,
    }));
  } else if (scenario === 'hydrate_view_controls') {
    const store = {
      sortBy: 'quality',
      groupByFolder: false,
      groupByTime: false,
      onlyFavoriteScenes: true,
      showBirdThumbs: true,
      includeSecondarySpecies: true,
      sceneReviewFilter: 'unreviewed',
      uiZoom: 1.2,
      sidebarWidth: 410,
    };
    const s = createSession({ backendStore: store, treesByRoot: TREES });
    await s.ctx.hydrateSettingsFromServer();
    process.stdout.write(JSON.stringify({
      sortBy: s.els.get('sortBy').value,
      groupByFolder: s.els.get('groupByFolder').checked,
      groupByTime: s.els.get('groupByTime').checked,
      onlyFavoriteScenes: s.els.get('onlyFavoriteScenes').checked,
      favMarkHidden: s.els.get('tfbFavOnlyMark').classList.contains('hidden'),
      showBirdThumbs: s.els.get('showBirdThumbs').checked,
      includeSecondarySpecies: s.els.get('includeSecondarySpecies').checked,
      sceneReviewFilter: s.els.get('filterSceneReviewState').value,
      activeSeg: s.segButtons.filter(b => b.classList.contains('on')).map(b => b.dataset.value),
      uiZoom: s.getAppliedZoom(),
      zoomSlider: s.els.get('zoomSlider').value,
      sidebarWidth: s.headerEl.style.width,
    }));
  }
})().catch(err => {
  console.error(err);
  process.exit(1);
});
"""


def _run_scenario(name: str) -> dict:
    proc = subprocess.run(
        [NODE, "-e", _NODE_HARNESS, FOLDER_TREE_JS, SETTINGS_JS, name],
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert proc.returncode == 0, f"node scenario {name!r} failed:\n{proc.stderr}"
    return json.loads(proc.stdout)


def test_workspace_roundtrip_restores_roots_checked_subset_expanded_and_collapsed():
    res = _run_scenario("roundtrip_and_subset")
    assert res["ok"] is True
    assert res["roots"] == ["/photos/trip_a", "/photos/trip_b"]
    assert res["checked"] == ["/photos/trip_a/day1", "/photos/trip_b"]
    assert res["expanded"] == ["/photos/trip_a", "/photos/trip_b"]
    assert res["collapsed"] == ["/photos/trip_b"]
    assert res["loadedBatches"] == [["/photos/trip_a/day1", "/photos/trip_b"]]
    assert res["saveCallsDuringRestore"] == 0


def test_workspace_restore_honors_explicit_select_none():
    res = _run_scenario("explicit_select_none")
    assert res["ok"] is True
    assert res["roots"] == ["/photos/trip_a", "/photos/trip_b"]
    assert res["checked"] == []
    assert res["loadedBatches"] == []


def test_missing_unplugged_folder_skipped_without_clobbering_saved_workspace():
    res = _run_scenario("missing_drive_not_clobbered")
    assert res["ok"] is True
    assert res["restoredRoots"] == ["/photos/trip_a", "/photos/trip_b"]
    assert res["restoredChecked"] == ["/photos/trip_a/day1", "/photos/trip_b"]
    # Unplugged SSD remains in settings.json so plugging it back in restores it next time
    assert res["persistedRootsAfterRestore"] == [
        "/photos/trip_a",
        "/volumes/unplugged_ssd",
        "/photos/trip_b",
    ]
    assert res["saveCallsDuringRestore"] == 0
    assert len(res["toasts"]) == 1
    assert "1 previously open folder" in res["toasts"][0]


def test_remove_single_root_and_clear_all_persist():
    res = _run_scenario("remove_single_and_clear")
    assert res["afterRemove"]["workspace_roots"] == ["/photos/trip_b"]
    assert res["afterRemove"]["workspace_checked"] == ["/photos/trip_b"]
    assert res["afterClear"]["workspace_roots"] == []
    assert res["afterClear"]["workspace_checked"] == []
    assert res["afterClear"]["workspace_expanded"] == []
    assert res["afterClear"]["workspace_collapsed_groups"] == []


def test_tutorial_sample_scan_does_not_clobber_user_workspace():
    res = _run_scenario("tutorial_no_clobber")
    assert res["inMemoryRoots"] == ["/app/sample_sets"]
    assert res["persistedRoots"] == ["/photos/trip_a"]
    assert res["saveCalls"] == 0


def test_debounced_workspace_save_flushes_immediately_on_quit():
    res = _run_scenario("debounced_flush")
    assert res["afterDebounceCall"] == res["beforeCalls"]
    assert res["afterFlushCall"] == res["beforeCalls"] + 1
    assert res["checked"] == ["/photos/trip_a/day1"]


def test_hydrate_settings_reapplies_persisted_browse_view_controls():
    res = _run_scenario("hydrate_view_controls")
    assert res["sortBy"] == "quality"
    assert res["groupByFolder"] is False
    assert res["groupByTime"] is False
    assert res["onlyFavoriteScenes"] is True
    assert res["favMarkHidden"] is False
    assert res["showBirdThumbs"] is True
    assert res["includeSecondarySpecies"] is True
    assert res["sceneReviewFilter"] == "unreviewed"
    assert res["activeSeg"] == ["unreviewed"]
    assert res["uiZoom"] == pytest.approx(1.2)
    assert res["zoomSlider"] == "120"
    assert res["sidebarWidth"] == "410px"
