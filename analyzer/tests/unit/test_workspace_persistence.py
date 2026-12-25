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
MULTI_FOLDER_JS = str(ANALYZER_DIR / "js" / "multi-folder.js")
SCENE_GRID_PARTS_JS = str(ANALYZER_DIR / "js" / "scene-grid-parts.js")
CSV_INIT_JS = str(ANALYZER_DIR / "js" / "csv-init.js")
SCENE_DIALOG_JS = str(ANALYZER_DIR / "js" / "scene-dialog.js")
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
    console: { log() {}, warn() {}, error() {} },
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


# ---------------------------------------------------------------------------
# Gap 1: scene-dialog.js blur / visibilitychange / pagehide / beforeunload flush
# ---------------------------------------------------------------------------

_FLUSH_HARNESS = r"""
const vm = require('vm');
const fs = require('fs');

const sceneDlgSrc = fs.readFileSync(process.argv[1], 'utf8');
const mode = process.argv[2];

const startIdx = sceneDlgSrc.indexOf('// Warn user on unsaved changes');
const endIdx = sceneDlgSrc.indexOf('// Cleanup local caches');
if (startIdx < 0 || endIdx < 0) throw new Error('Could not locate flush block in scene-dialog.js');
const snippet = sceneDlgSrc.slice(startIdx, endIdx);

const winListeners = new Map();
const docListeners = new Map();

let resolvePendingSave = null;
let saveCalls = 0;
let workspaceFlushCalls = 0;

const ctx = vm.createContext({
  console,
  Promise,
  T: (s) => s,
  dirty: true,
  _autoSaveEnabled: mode !== 'manual_save',
  window: {
    __queueRunning: false,
    addEventListener: (ev, fn) => {
      if (!winListeners.has(ev)) winListeners.set(ev, []);
      winListeners.get(ev).push(fn);
    },
  },
  document: {
    visibilityState: 'visible',
    addEventListener: (ev, fn) => {
      if (!docListeners.has(ev)) docListeners.set(ev, []);
      docListeners.get(ev).push(fn);
    },
  },
  flushWorkspaceState: () => { workspaceFlushCalls++; },
  saveCsv: () => {
    saveCalls++;
    return new Promise((resolve) => {
      resolvePendingSave = () => {
        ctx.dirty = false;
        resolve();
      };
    });
  },
});

vm.runInContext(snippet, ctx);

const fireWin = (ev, payload = {}) => {
  for (const fn of (winListeners.get(ev) || [])) fn(payload);
};
const fireDoc = (ev, payload = {}) => {
  for (const fn of (docListeners.get(ev) || [])) fn(payload);
};

(async () => {
  if (mode === 'autosave_reentrancy_and_visibility') {
    // 1. blur flushes workspace AND starts saveCsv
    fireWin('blur');
    const afterBlur = { saveCalls, workspaceFlushCalls };

    // 2. pagehide while first saveCsv is still in flight: flushes workspace again,
    //    but MUST NOT start a duplicate concurrent saveCsv!
    fireWin('pagehide');
    const afterPagehide = { saveCalls, workspaceFlushCalls };

    // Finish first saveCsv
    resolvePendingSave();
    await new Promise(r => setImmediate(r));

    // 3. New edit makes dirty=true; visibilitychange -> 'visible' must NOT flush
    ctx.dirty = true;
    ctx.document.visibilityState = 'visible';
    fireDoc('visibilitychange');
    const afterVisible = { saveCalls, workspaceFlushCalls };

    // 4. visibilitychange -> 'hidden' MUST flush both workspace & CSV
    ctx.document.visibilityState = 'hidden';
    fireDoc('visibilitychange');
    const afterHidden = { saveCalls, workspaceFlushCalls };
    resolvePendingSave();
    await new Promise(r => setImmediate(r));

    process.stdout.write(JSON.stringify({ afterBlur, afterPagehide, afterVisible, afterHidden }));
  } else if (mode === 'manual_save') {
    // auto_save_enabled = false: blur/hide/beforeunload MUST flush workspace,
    // MUST NOT auto-save CSV, and beforeunload MUST still warn about dirty edits.
    fireWin('blur');
    ctx.document.visibilityState = 'hidden';
    fireDoc('visibilitychange');
    let prevented = false;
    const ev = { preventDefault: () => { prevented = true; }, returnValue: '' };
    fireWin('beforeunload', ev);
    process.stdout.write(JSON.stringify({
      saveCalls,
      workspaceFlushCalls,
      prevented,
      hasReturnValue: Boolean(ev.returnValue),
    }));
  }
})().catch(err => {
  console.error(err);
  process.exit(1);
});
"""


def _run_flush_scenario(mode: str) -> dict:
    proc = subprocess.run(
        [NODE, "-e", _FLUSH_HARNESS, SCENE_DIALOG_JS, mode],
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert proc.returncode == 0, f"flush scenario {mode!r} failed:\n{proc.stderr}"
    return json.loads(proc.stdout)


def test_blur_pagehide_and_visibility_flush_with_reentrancy_guard():
    res = _run_flush_scenario("autosave_reentrancy_and_visibility")
    assert res["afterBlur"] == {"saveCalls": 1, "workspaceFlushCalls": 1}
    # Second flush while save is in flight must not double-save CSV
    assert res["afterPagehide"] == {"saveCalls": 1, "workspaceFlushCalls": 2}
    # Becoming visible must not trigger flush
    assert res["afterVisible"] == {"saveCalls": 1, "workspaceFlushCalls": 2}
    # Becoming hidden flushes new dirty edits
    assert res["afterHidden"] == {"saveCalls": 2, "workspaceFlushCalls": 3}


def test_manual_save_mode_flushes_workspace_but_never_autosaves_csv_on_blur_or_quit():
    res = _run_flush_scenario("manual_save")
    assert res["saveCalls"] == 0
    assert res["workspaceFlushCalls"] == 3
    assert res["prevented"] is True
    assert res["hasReturnValue"] is True


# ---------------------------------------------------------------------------
# Gap 2: Real DOM event wiring across folder-tree, multi-folder, scene-grid-parts, csv-init
# ---------------------------------------------------------------------------

_DOM_WIRING_HARNESS = r"""
const vm = require('vm');
const fs = require('fs');

const [folderTreePath, settingsPath, multiFolderPath, sceneGridPartsPath, csvInitPath, scenario] = process.argv.slice(1);

function makeEl(tag = 'div', id = '') {
  const classes = new Set();
  const listeners = new Map();
  const attrs = new Map();
  const el = {
    tagName: tag.toUpperCase(),
    id,
    type: '',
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
    get className() { return Array.from(classes).join(' '); },
    set className(s) {
      classes.clear();
      String(s || '').split(/\s+/).filter(Boolean).forEach(c => classes.add(c));
    },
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
    appendChild(child) { child.parentNode = this; this.children.push(child); return child; },
    insertBefore(child) { child.parentNode = this; this.children.unshift(child); return child; },
    addEventListener(ev, fn) {
      if (!listeners.has(ev)) listeners.set(ev, []);
      listeners.get(ev).push(fn);
    },
    removeEventListener() {},
    dispatch(ev, payload = {}) {
      const event = Object.assign({
        target: this,
        stopPropagation() {},
        preventDefault() {},
      }, payload);
      for (const fn of (listeners.get(ev) || [])) fn(event);
    },
    querySelector(sel) {
      return this.querySelectorAll(sel)[0] || null;
    },
    querySelectorAll(sel) {
      const out = [];
      const match = (n) => {
        if (sel.startsWith('.')) return n.classList.contains(sel.slice(1));
        if (sel.startsWith('#')) return n.id === sel.slice(1);
        return false;
      };
      const walk = (n) => {
        for (const c of n.children) {
          if (match(c)) out.push(c);
          walk(c);
        }
      };
      walk(this);
      return out;
    },
    getBoundingClientRect: () => ({ width: 320, right: 320, bottom: 100 }),
    remove() {
      if (this.parentNode) {
        const idx = this.parentNode.children.indexOf(this);
        if (idx >= 0) this.parentNode.children.splice(idx, 1);
        this.parentNode = null;
      }
    },
  };
  return el;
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
};

function makeDomEnv(backendStore, { getSettingsQueue = null } = {}) {
  const lsMap = new Map();
  const byId = new Map();
  const body = makeEl('body', 'body');
  const headerEl = makeEl('header', '');
  const mainEl = makeEl('main', '');
  const idList = [
    'folderTree', 'folderTreeWrap', 'treeClear', 'treeCheckAll', 'treeCheckNone',
    'folderRecentsRow', 'folderTreeEmptyHint', 'sortBy', 'groupByFolder', 'groupByTime',
    'onlyFavoriteScenes', 'tfbFavOnlyMark', 'showBirdThumbs', 'includeSecondarySpecies',
    'filterSceneReviewState', 'reviewStateSeg', 'zoomSlider', 'zoomIn', 'zoomOut',
    'settingsDlg', 'openSettings', 'settingsSave', 'settingsCancel', 'sidebarResizer',
    'pickFolder', 'saveCsv', 'search', 'speciesConf', 'revertCsv', 'sceneGrid',
    'scrollPositionIndicator', 'selectMergeBtn', 'selectReviewBtn', 'selectRejectBtn',
    'selectClearBtn', 'loadProgressRow', 'loadProgressLabel', 'loadProgressFill',
    'openMerge', 'mainZoom',
  ];
  for (const id of idList) {
    const e = makeEl('div', id);
    byId.set(id, e);
    body.appendChild(e);
  }
  byId.get('sortBy').value = 'captureTime';
  byId.get('groupByFolder').checked = true;
  byId.get('groupByTime').checked = true;
  byId.get('filterSceneReviewState').value = 'all';
  for (const v of ['all', 'reviewed', 'unreviewed']) {
    const b = makeEl('button');
    b.dataset.value = v;
    byId.get('reviewStateSeg').appendChild(b);
  }

  const saveCalls = [];
  const loadedFolders = [];
  let autoLoadCalls = 0;
  let renderScenesCalls = 0;
  let getSettingsCallIdx = 0;

  const ctx = vm.createContext({
    console: { log() {}, warn() {}, error() {} },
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
    Event: function(type) { this.type = type; },
    debounce: (fn) => (...args) => fn(...args),
    sleep: async () => {},
    escapeHtml: (s) => String(s ?? ''),
    T: Object.assign(
      (s, vars) => (!vars ? s : s.replace(/\{(\w+)\}/g, (_, k) => (k in vars ? String(vars[k]) : `{${k}}`))),
      { n: (n, one, many) => (n === 1 ? one : many).replace(/\{n\}/g, String(n)) }
    ),
    KestrelIcon: Object.assign(() => '<i/>', { el: () => makeEl('span'), set: () => {} }),
    localStorage: {
      getItem: (k) => (lsMap.has(k) ? lsMap.get(k) : null),
      setItem: (k, v) => lsMap.set(k, String(v)),
      removeItem: (k) => lsMap.delete(k),
    },
    document: {
      body,
      getElementById: (id) => {
        if (byId.has(id)) return byId.get(id);
        return body.querySelector('#' + id);
      },
      querySelector: (sel) => {
        if (sel === 'header') return headerEl;
        if (sel === 'main') return mainEl;
        if (sel.startsWith('#')) return byId.get(sel.slice(1)) || null;
        return null;
      },
      querySelectorAll: (sel) => body.querySelectorAll(sel),
      createElement: (tag) => makeEl(tag),
      addEventListener: () => {},
    },
    window: {
      innerWidth: 1440,
      innerHeight: 900,
      KestrelKeys: { reload: () => {} },
      KestrelGridDensity: { apply: () => {} },
      KestrelFolderNotes: { loadFor: async () => {} },
      pywebview: {
        api: {
          get_settings: async () => {
            const idx = getSettingsCallIdx++;
            if (getSettingsQueue && idx < getSettingsQueue.length) {
              return getSettingsQueue[idx];
            }
            return { success: true, settings: JSON.parse(JSON.stringify(backendStore)) };
          },
          save_settings_data: async (patch) => {
            saveCalls.push(JSON.parse(JSON.stringify(patch)));
            Object.assign(backendStore, JSON.parse(JSON.stringify(patch)));
            return { success: true };
          },
          is_frozen_app: async () => ({ frozen: false }),
          inspect_folders: async () => ({ success: true, results: {}, missing_paths: [], invalid_paths: [] }),
          open_file_explorer: () => {},
          list_subfolders: async (root) => {
            if (!(root in TREES)) return { success: false, error: 'missing', tree: [] };
            return JSON.parse(JSON.stringify(TREES[root]));
          },
          read_kestrel_csv: async (p) => {
            loadedFolders.push(p);
            return { success: true, root: p, data: 'filename,scene_count,species,quality\r\nIMG_1.jpg,1,Robin,0.8\r\n' };
          },
          read_kestrel_scenedata: async () => ({ success: false }),
          apply_normalization: async () => ({ success: false }),
        },
      },
    },
    el: (sel) => (sel.startsWith('#') ? byId.get(sel.slice(1)) || null : null),
    hasPywebviewApi: true,
    waitForPywebview: async () => true,
    loadVersionBadge: () => {},
    initPerchAuth: () => {},
    apiGetQueueStatus: async () => ({ items: [], upgrades: [], running: false }),
    maybeHandleStartupRecovery: async () => {},
    kdebug: () => {},
    rows: [],
    header: [],
    scenes: [],
    rootPath: '',
    dirty: false,
    _cleanSnapshot: null,
    _scenedata: {},
    _loadFoldersVersion: 0,
    collapsedFolders: new Set(),
    selectedSceneIds: new Set(),
    _lastSelectedIdx: -1,
    _inProgressFolderPaths: new Set(),
    _upgradeInProgressPaths: new Set(),
    _tempKestrelPaths: new Set(),
    _sceneActiveCropIndexByImage: new Map(),
    blobUrlCache: new Map(),
    sceneGrid: byId.get('sceneGrid'),
    SCENE_PREVIEW_SPLIT_KEY: 'scene_preview_split_ratio',
    uiZoom: 1.0,
    applyZoom: () => {},
    _applyScenePreviewSplit: () => {},
    _clampScenePreviewSplitRatio: (v) => v || 0.68,
    _updateSaveRevertVisibility: () => {},
    _updateAutoRefreshTimers: () => {},
    _cleanupUncheckedFolderCaches: async () => {},
    _isPathChecked: (p) => vm.runInContext('checkedFolderPaths', ctx).has(p),
    _snapshotCheckedFolderPathMap: () => new Map(),
    invalidateFolderPipelineStatus: () => {},
    invalidatePerchLinkCache: () => {},
    loadFolderSettingsFor: async () => {},
    ensureSceneNameColumn: () => {},
    ensureRatingColumns: () => {},
    _clearDirtyRoots: () => {},
    _setDirtyUi: () => {},
    takeSnapshot: () => {},
    refreshRawWarnBanner: () => {},
    hideRawWarnBanner: () => {},
    refreshRepairState: () => {},
    getPlatformInfo: async () => 'macos',
    setStatus: () => {},
    showToast: () => {},
    renderScenes: () => { renderScenesCalls++; },
    saveCsv: async () => {},
    parseCsvText: () => ({ data: [{ filename: 'IMG_1.jpg', scene_count: '1', species: 'Robin', quality: '0.8' }], meta: { fields: ['filename', 'scene_count', 'species', 'quality'] } }),
    executeSelectionMerge: () => {},
    executeSelectionReview: () => {},
    executeSelectionRejectUndecided: () => {},
    _clearGridFocus: () => {},
    _setSettingsDirty: () => {},
    applySettings: async () => {},
    debouncedAutoLoad: () => { autoLoadCalls++; },
  });

  return {
    ctx,
    byId,
    body,
    saveCalls,
    loadedFolders,
    getAutoLoadCalls: () => autoLoadCalls,
    getRenderScenesCalls: () => renderScenesCalls,
  };
}

(async () => {
  if (scenario === 'tree_dom_events_and_context_menu') {
    const store = {};
    const env = makeDomEnv(store);
    vm.runInContext(fs.readFileSync(settingsPath, 'utf8'), env.ctx);
    vm.runInContext(fs.readFileSync(folderTreePath, 'utf8'), env.ctx);

    await env.ctx.addFolderRoot('/photos/trip_a');
    await env.ctx.addFolderRoot('/photos/trip_b');

    // 1. Uncheck day2 via its REAL rendered checkbox DOM change event
    const rows = env.byId.get('folderTree').querySelectorAll('.tree-node-row');
    const day2Row = rows.find(r => r.dataset.path === '/photos/trip_a/day2');
    const day2Cb = day2Row.querySelector('.tree-cb');
    day2Cb.checked = false;
    day2Cb.dispatch('change');
    env.ctx.flushWorkspaceState();
    const afterCheckbox = store.workspace_checked.slice().sort();

    // 2. Collapse trip_a via its REAL arrow click event
    const tripARow = rows.find(r => r.dataset.path === '/photos/trip_a');
    const arrow = tripARow.querySelector('.tree-arrow');
    arrow.dispatch('click');
    env.ctx.flushWorkspaceState();
    const expandedAfterArrow = store.workspace_expanded.slice().sort();

    // 3. Right-click trip_a root -> click "Remove folder from sidebar"
    tripARow.dispatch('contextmenu', { clientX: 50, clientY: 50 });
    const menu = env.body.querySelector('#_kestrelCtxMenu');
    const removeItem = menu.children.find(c => c.textContent.includes('Remove folder from sidebar'));
    removeItem.dispatch('click');
    const afterRemoveA = {
      roots: store.workspace_roots.slice(),
      checked: store.workspace_checked.slice(),
      autoLoads: env.getAutoLoadCalls(),
    };

    // 4. Right-click remaining root trip_b -> remove it -> grid clears cleanly
    const rows2 = env.byId.get('folderTree').querySelectorAll('.tree-node-row');
    const tripBRow = rows2.find(r => r.dataset.path === '/photos/trip_b');
    tripBRow.dispatch('contextmenu', { clientX: 50, clientY: 80 });
    const menu2 = env.body.querySelector('#_kestrelCtxMenu');
    const removeItem2 = menu2.children.find(c => c.textContent.includes('Remove folder from sidebar'));
    removeItem2.dispatch('click');
    const afterRemoveB = {
      roots: store.workspace_roots.slice(),
      checked: store.workspace_checked.slice(),
      renderScenesCalls: env.getRenderScenesCalls(),
    };

    process.stdout.write(JSON.stringify({ afterCheckbox, expandedAfterArrow, afterRemoveA, afterRemoveB }));
  } else if (scenario === 'multi_folder_actions') {
    const store = {};
    const env = makeDomEnv(store);
    vm.runInContext(fs.readFileSync(settingsPath, 'utf8'), env.ctx);
    vm.runInContext(fs.readFileSync(folderTreePath, 'utf8'), env.ctx);
    vm.runInContext(fs.readFileSync(multiFolderPath, 'utf8'), env.ctx);

    await env.ctx.addFolderRoot('/photos/trip_a');
    await env.ctx.loadFolderIntoBrowser('/photos/trip_b');
    const afterLoadInto = {
      roots: store.workspace_roots.slice(),
      checked: store.workspace_checked.slice().sort(),
    };

    env.ctx.checkNoneTreeFolders();
    const afterCheckNone = store.workspace_checked.slice();

    env.ctx.checkAllTreeFolders();
    const afterCheckAll = store.workspace_checked.slice().sort();

    await env.ctx.loadOnlyFolder('/photos/trip_a/day1');
    const afterLoadOnly = store.workspace_checked.slice();

    // Changing #sortBy sends a partial save_settings_data({ sortBy }) and keeps workspace_roots intact
    env.saveCalls.length = 0;
    env.byId.get('sortBy').value = 'quality';
    env.byId.get('sortBy').dispatch('change');
    const sortPatch = env.saveCalls[0];

    process.stdout.write(JSON.stringify({
      afterLoadInto,
      afterCheckNone,
      afterCheckAll,
      afterLoadOnly,
      sortPatch,
      rootsStillIntact: store.workspace_roots,
    }));
  } else if (scenario === 'scene_grid_group_collapse') {
    const store = {};
    const env = makeDomEnv(store);
    let persistCalls = 0;
    env.ctx.persistWorkspaceState = () => { persistCalls++; };
    env.ctx.folderBaseName = (p) => String(p).split('/').pop();
    env.ctx.folderPipelineStatus = async () => null;
    env.ctx.folderPerchLink = async () => null;
    env.ctx._pipelineVersionLabel = () => '';
    env.ctx._isUpgradable = () => false;
    env.ctx._buildFolderActionsMenu = () => makeEl('div');
    env.ctx._openFolderActionsMenu = null;
    env.ctx._openFolderActionsTrigger = null;
    env.ctx._closeFolderActionsMenu = () => {};
    env.ctx.upgradeFolderToCurrent = () => {};
    env.ctx.openCullMode = () => {};
    env.ctx._perchOpenDialog = () => {};
    env.ctx.openRepairDialog = () => {};
    env.ctx.KestrelRepair = null;
    env.ctx.syncFolderUpgradeButtons = () => {};
    env.ctx.CURRENT_PIPELINE_MAJOR = 4;
    vm.runInContext(fs.readFileSync(sceneGridPartsPath, 'utf8'), env.ctx);

    const { groupEl } = env.ctx.window.SceneGridParts.buildFolderGroup(
      { folderPath: '/photos/trip_a', scenes: [] },
      '/photos/trip_a'
    );
    const hdr = groupEl.querySelector('.folder-group-header');
    hdr.dispatch('click');
    const afterFirstClick = {
      collapsed: env.ctx.collapsedFolders.has('/photos/trip_a'),
      persistCalls,
    };
    hdr.dispatch('click');
    const afterSecondClick = {
      collapsed: env.ctx.collapsedFolders.has('/photos/trip_a'),
      persistCalls,
    };
    process.stdout.write(JSON.stringify({ afterFirstClick, afterSecondClick }));
  } else if (scenario === 'csv_init_view_controls_and_retry_restore') {
    const store = {
      workspace_roots: ['/photos/trip_b'],
      workspace_checked: ['/photos/trip_b'],
      workspace_expanded: ['/photos/trip_b'],
      workspace_collapsed_groups: [],
    };
    // Simulate first get_settings returning empty transiently, second returning real store!
    const env = makeDomEnv(store, {
      getSettingsQueue: [
        { success: true, settings: {} },
        { success: true, settings: JSON.parse(JSON.stringify(store)) },
      ],
    });
    // Speed up the 1500ms cold-start retry timer so the test runs in milliseconds
    env.ctx.setTimeout = (fn, _ms) => setTimeout(fn, 5);
    vm.runInContext(fs.readFileSync(settingsPath, 'utf8'), env.ctx);
    vm.runInContext(fs.readFileSync(folderTreePath, 'utf8'), env.ctx);
    vm.runInContext(fs.readFileSync(multiFolderPath, 'utf8'), env.ctx);
    vm.runInContext(fs.readFileSync(csvInitPath, 'utf8'), env.ctx);

    // Let startup + cold-start retry finish
    await new Promise(r => setTimeout(r, 80));
    const restoredRoots = vm.runInContext('folderTreeRootOrder', env.ctx).slice();

    // Now flip every view control and confirm each pushes to save_settings_data
    env.saveCalls.length = 0;
    env.byId.get('groupByFolder').checked = false;
    env.byId.get('groupByFolder').dispatch('change');
    env.byId.get('groupByTime').checked = false;
    env.byId.get('groupByTime').dispatch('change');
    env.byId.get('onlyFavoriteScenes').checked = true;
    env.byId.get('onlyFavoriteScenes').dispatch('change');
    env.byId.get('showBirdThumbs').checked = true;
    env.byId.get('showBirdThumbs').dispatch('change');
    env.byId.get('includeSecondarySpecies').checked = true;
    env.byId.get('includeSecondarySpecies').dispatch('change');
    env.byId.get('filterSceneReviewState').value = 'unreviewed';
    env.byId.get('filterSceneReviewState').dispatch('change');
    env.byId.get('zoomIn').dispatch('click');

    process.stdout.write(JSON.stringify({
      restoredRoots,
      loadedFolders: env.loadedFolders,
      savedKeys: env.saveCalls.flatMap(p => Object.keys(p)),
      finalStore: {
        groupByFolder: store.groupByFolder,
        groupByTime: store.groupByTime,
        onlyFavoriteScenes: store.onlyFavoriteScenes,
        showBirdThumbs: store.showBirdThumbs,
        includeSecondarySpecies: store.includeSecondarySpecies,
        sceneReviewFilter: store.sceneReviewFilter,
        onlyManualRatedScenes: store.onlyManualRatedScenes,
        uiZoom: store.uiZoom,
        workspace_roots: store.workspace_roots,
      },
    }));
  }
})().catch(err => {
  console.error(err);
  process.exit(1);
});
"""


def _run_dom_scenario(scenario: str) -> dict:
    proc = subprocess.run(
        [
            NODE, "-e", _DOM_WIRING_HARNESS,
            FOLDER_TREE_JS, SETTINGS_JS, MULTI_FOLDER_JS, SCENE_GRID_PARTS_JS, CSV_INIT_JS,
            scenario,
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert proc.returncode == 0, f"DOM scenario {scenario!r} failed:\n{proc.stderr}"
    return json.loads(proc.stdout)


def test_tree_dom_checkbox_arrow_and_right_click_remove_root():
    res = _run_dom_scenario("tree_dom_events_and_context_menu")
    assert res["afterCheckbox"] == ["/photos/trip_a/day1", "/photos/trip_b"]
    assert res["expandedAfterArrow"] == ["/photos/trip_b"]
    assert res["afterRemoveA"]["roots"] == ["/photos/trip_b"]
    assert res["afterRemoveA"]["checked"] == ["/photos/trip_b"]
    assert res["afterRemoveA"]["autoLoads"] >= 1
    assert res["afterRemoveB"]["roots"] == []
    assert res["afterRemoveB"]["checked"] == []
    assert res["afterRemoveB"]["renderScenesCalls"] >= 1


def test_multi_folder_actions_and_sort_partial_patch():
    res = _run_dom_scenario("multi_folder_actions")
    assert res["afterLoadInto"]["roots"] == ["/photos/trip_a", "/photos/trip_b"]
    assert res["afterLoadInto"]["checked"] == ["/photos/trip_a/day1", "/photos/trip_a/day2", "/photos/trip_b"]
    assert res["afterCheckNone"] == []
    assert res["afterCheckAll"] == ["/photos/trip_a/day1", "/photos/trip_a/day2", "/photos/trip_b"]
    assert res["afterLoadOnly"] == ["/photos/trip_a/day1"]
    assert res["sortPatch"] == {"sortBy": "quality"}
    assert res["rootsStillIntact"] == ["/photos/trip_a", "/photos/trip_b"]


def test_scene_grid_folder_group_header_click_persists_collapse_state():
    res = _run_dom_scenario("scene_grid_group_collapse")
    assert res["afterFirstClick"] == {"collapsed": True, "persistCalls": 1}
    assert res["afterSecondClick"] == {"collapsed": False, "persistCalls": 2}


def test_csv_init_view_controls_save_to_backend_and_cold_start_retry_restores_workspace():
    res = _run_dom_scenario("csv_init_view_controls_and_retry_restore")
    assert res["restoredRoots"] == ["/photos/trip_b"]
    assert res["loadedFolders"] == ["/photos/trip_b"]
    for key in (
        "groupByFolder", "groupByTime", "onlyFavoriteScenes", "showBirdThumbs",
        "includeSecondarySpecies", "sceneReviewFilter", "onlyManualRatedScenes", "uiZoom",
    ):
        assert key in res["savedKeys"], f"{key} was not pushed to save_settings_data"
    assert res["finalStore"] == {
        "groupByFolder": False,
        "groupByTime": False,
        "onlyFavoriteScenes": True,
        "showBirdThumbs": True,
        "includeSecondarySpecies": True,
        "sceneReviewFilter": "unreviewed",
        "onlyManualRatedScenes": False,
        "uiZoom": 1.1,
        "workspace_roots": ["/photos/trip_b"],
    }


# ---------------------------------------------------------------------------
# Gap 3: Full Python bridge on-disk settings.json restart round-trip
# ---------------------------------------------------------------------------

def test_api_bridge_partial_settings_merge_and_disk_restart_roundtrip(tmp_path, monkeypatch):
    import sys

    sys.path.insert(0, str(ANALYZER_DIR))
    import api_bridge
    import settings_utils

    monkeypatch.setattr(settings_utils, "_get_user_data_dir", lambda: str(tmp_path))

    # Session 1: persist workspace + user preferences + impact counter to real settings.json
    api1 = api_bridge.Api()
    assert api1.save_settings_data({
        "editor": "lightroom",
        "kestrel_impact_total_files": 42,
        "workspace_roots": ["/photos/2025", "/photos/2026"],
        "workspace_checked": ["/photos/2025/day1", "/photos/2026"],
        "workspace_expanded": ["/photos/2025"],
        "workspace_collapsed_groups": ["/photos/2026"],
    })["success"] is True

    # Simulate partial view-setting saves (mergeSetting) — must NOT wipe workspace keys!
    assert api1.save_settings_data({"sortBy": "quality"})["success"] is True
    assert api1.save_settings_data({"sceneReviewFilter": "unreviewed", "uiZoom": 1.15})["success"] is True

    # Simulate partial workspace update — must NOT wipe view settings or editor!
    assert api1.save_settings_data({
        "workspace_roots": ["/photos/2025", "/photos/2026"],
        "workspace_checked": ["/photos/2025/day1"],
        "workspace_expanded": ["/photos/2025"],
        "workspace_collapsed_groups": [],
    })["success"] is True

    settings_file = tmp_path / "settings.json"
    assert settings_file.is_file()

    # Session 2: brand new Api instance reading from disk
    api2 = api_bridge.Api()
    loaded = api2.get_settings()
    assert loaded["success"] is True
    s = loaded["settings"]
    assert s["editor"] == "lightroom"
    assert s["kestrel_impact_total_files"] == 42
    assert s["sortBy"] == "quality"
    assert s["sceneReviewFilter"] == "unreviewed"
    assert s["uiZoom"] == pytest.approx(1.15)
    assert s["workspace_roots"] == ["/photos/2025", "/photos/2026"]
    assert s["workspace_checked"] == ["/photos/2025/day1"]
    assert s["workspace_expanded"] == ["/photos/2025"]
    assert s["workspace_collapsed_groups"] == []

    # Explicit clear persists empty lists across another restart
    assert api2.save_settings_data({
        "workspace_roots": [],
        "workspace_checked": [],
        "workspace_expanded": [],
        "workspace_collapsed_groups": [],
    })["success"] is True

    api3 = api_bridge.Api()
    s3 = api3.get_settings()["settings"]
    assert s3["workspace_roots"] == []
    assert s3["workspace_checked"] == []
    assert s3["sortBy"] == "quality"
    assert s3["editor"] == "lightroom"
