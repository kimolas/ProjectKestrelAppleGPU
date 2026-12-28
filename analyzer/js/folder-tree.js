    // ── Folder Tree ──────────────────────────────────────────────────────────────
    // Multi-root state: the sidebar tree can host N independent root
    // folders side by side. The user adds roots via "Add Folders…" and
    // each root scans its own subtree. Scene/data aggregation downstream is
    // already multi-root via __rootPath / __folderSlot row tagging.
    let folderTreeRootNodes = new Map();   // Map<rootPath, syntheticRootNode>
    let folderTreeRootOrder = [];          // insertion order — render order
    let treeExpandedPaths = new Set();
    let treeActivePath = null;             // visual highlight only (last clicked)
    let checkedFolderPaths = new Set();    // folders checked for multi-load
    let _checkedFolderPathSnapshot = new Map(); // normalized path -> original path
    let queuedFolderPaths = new Set();     // folders queued for analysis (dialog selection)
    let _treeFlatOrder = [];               // flat ordered list of visible tree paths for range-select
    let _isFrozenApp = false;              // whether running as frozen (PyInstaller) build
    let _appPlatform = 'windows';          // 'windows' | 'macos' | 'linux'
    let _restoringWorkspace = false;       // true while startup restore is populating the tree
    let _workspaceRestored = false;        // true once startup restore has run
    let _workspacePersistTimer = null;     // debounce timer for workspace settings saves
    let _workspacePersistDirty = false;    // true when a debounced workspace save is pending

    // ── Multi-root accessors ─────────────────────────────────────────────────────
    function _hasAnyRoots() {
      return folderTreeRootOrder.length > 0;
    }
    function _getAllRoots() {
      return folderTreeRootOrder.map(p => folderTreeRootNodes.get(p)).filter(Boolean);
    }
    function _getFirstRoot() {
      return _hasAnyRoots() ? folderTreeRootNodes.get(folderTreeRootOrder[0]) : null;
    }
    // Find a node by path across ALL loaded roots. Returns the matching node or null.
    function findNodeInAnyRoot(targetPath) {
      for (const root of _getAllRoots()) {
        const found = _findNodeInSubtree(root, targetPath);
        if (found) return found;
      }
      return null;
    }
    function _findNodeInSubtree(node, targetPath) {
      if (!node) return null;
      if (node.path === targetPath) return node;
      if (node.children) {
        for (const c of node.children) {
          const f = _findNodeInSubtree(c, targetPath);
          if (f) return f;
        }
      }
      return null;
    }
    // Return the root node that contains (or equals) `path`, or null.
    function _findRootContaining(targetPath) {
      const norm = p => (p || '').replace(/\\/g, '/').replace(/\/+$/, '');
      const t = norm(targetPath);
      for (const root of _getAllRoots()) {
        const r = norm(root.path);
        if (t === r || t.startsWith(r + '/')) return root;
      }
      return null;
    }

    // Normalize a path for dedup/lookup (forward slashes, no trailing slash).
    function _normRoot(p) {
      return (p || '').replace(/\\/g, '/').replace(/\/+$/, '');
    }

    // Walk a node's subtree: auto-expand any folder that contains analyzed
    // descendants (so the user sees the analyzed work without clicking) and
    // auto-check any folder that itself has .kestrel data.
    //
    // The expand condition uses `descendantHas` (NOT `subtreeHas`) because
    // expanding an analyzed leaf to show its unanalyzed subdirs (e.g. a
    // `_KESTREL_Rejects` or `darktable_exported` folder) is pure noise. We
    // only expand when there's something useful below to reveal.
    function _autoExpandAndCheckAnalyzedDescendants(node) {
      if (!node) return;
      function walk(n) {
        if (!n) return false;
        const selfHasKestrel = !!n.has_kestrel;
        let descendantHas = false;
        if (n.children) {
          for (const c of n.children) {
            if (walk(c)) descendantHas = true;
          }
        }
        if (descendantHas && n.children && n.children.length > 0) {
          treeExpandedPaths.add(n.path);
        }
        if (selfHasKestrel) {
          checkedFolderPaths.add(n.path);
        }
        return selfHasKestrel || descendantHas;
      }
      walk(node);
    }

    // Add a folder root to the tree. Additive: existing roots stay. If the
    // root is already loaded, briefly flash its row (caller can show feedback)
    // and return {added: false, alreadyLoaded: true}. On successful scan,
    // auto-expands + auto-checks analyzed descendants, re-renders, and returns
    // {added: true, rootHasKestrel: bool, node: syntheticNode}.
    //
    // ``opts``:
    //   - ``persist`` (default true): persist workspace state after adding.
    //   - ``skipRender`` (default false): defer tree/recents DOM render to caller
    //     (used during batch startup restoration to avoid N redundant repaints).
    //   - ``skipAutoCheck`` (default false): do not auto-check analyzed descendants
    //     (used when startup restoration will apply an explicit checked set).
    async function addFolderRoot(rootPath, opts = {}) {
      if (!hasPywebviewApi || !window.pywebview?.api?.list_subfolders) return { added: false, error: 'no-bridge' };
      if (!rootPath) return { added: false, error: 'no-path' };

      const persist = opts.persist !== false;
      const skipRender = !!opts.skipRender;
      const skipAutoCheck = !!opts.skipAutoCheck;

      const norm = _normRoot(rootPath);
      // Dedup #1: exact match against existing roots.
      if (folderTreeRootNodes.has(norm)) {
        return { added: false, alreadyLoaded: true, reason: 'duplicate', node: folderTreeRootNodes.get(norm) };
      }
      // Dedup #2: the picked path is a SUBDIRECTORY of an already-loaded root.
      // Reject — the user can already see/check it under the existing root.
      for (const existing of folderTreeRootOrder) {
        if (norm.startsWith(existing + '/')) {
          if (!skipRender) setStatus(T('Already in tree under {value}', { value: existing.split('/').pop() }));
          return { added: false, alreadyLoaded: true, reason: 'subdir-of', containingRoot: existing };
        }
      }
      // Dedup #3: the picked path is an ANCESTOR of one or more already-loaded
      // roots. Remove those child roots first — the new ancestor will contain
      // them, and everything gets re-loaded from the ancestor's scan anyway.
      const childRootsToReplace = folderTreeRootOrder.filter(existing => existing.startsWith(norm + '/'));
      for (const child of childRootsToReplace) {
        removeFolderRoot(child, { persist: false, skipRender: true });
      }

      // Fetch frozen status / platform once (legacy behavior)
      if (!_isFrozenApp && window.pywebview?.api?.is_frozen_app) {
        try {
          const fr = await window.pywebview.api.is_frozen_app();
          _isFrozenApp = !!(fr && fr.frozen);
        } catch (e) { /* ignore */ }
      }
      if (_appPlatform === 'windows') {
        try {
          _appPlatform = await getPlatformInfo();
        } catch (e) { /* ignore */ }
      }

      const depth = getSetting('treeScanDepth', 3);
      if (!skipRender) setStatus(T('Scanning folder tree…'));
      try {
        const result = await window.pywebview.api.list_subfolders(norm, depth);
        if (!result.success) {
          console.warn('[tree] list_subfolders failed:', result.error);
          return { added: false, error: result.error || 'scan-failed', reason: result.reason || null };
        }
        const rootHasKestrel = !!result.root_has_kestrel;
        const rootName = norm.split('/').filter(Boolean).pop() || norm;
        const node = {
          name: rootName,
          path: norm,
          has_kestrel: rootHasKestrel,
          pipeline_major: result.root_pipeline_major ?? null,
          pipeline_version: result.root_pipeline_version || '',
          upgraded: !!result.root_upgraded,
          children: result.tree || [],
        };
        folderTreeRootNodes.set(norm, node);
        folderTreeRootOrder.push(norm);
        // Auto-expand this root + walk for analyzed descendants
        treeExpandedPaths.add(norm);
        if (!skipAutoCheck) {
          _autoExpandAndCheckAnalyzedDescendants(node);
        }
        if (!skipRender) {
          renderFolderTree();
          if (typeof updateSelectToggleVisibility === 'function') updateSelectToggleVisibility();
          if (typeof updateEmptyHintCopy === 'function') updateEmptyHintCopy();
          // Re-render recents so the chip for this just-loaded folder disappears
          // (loaded roots are filtered out of the chip row).
          if (typeof renderFolderRecentsChips === 'function') renderFolderRecentsChips();
        }
        // Drop the empty-state class once at least one root exists
        const treeWrap = document.getElementById('folderTreeWrap');
        if (treeWrap) {
          treeWrap.classList.remove('folder-tree-empty');
          treeWrap.querySelectorAll('button[disabled]').forEach(b => b.removeAttribute('disabled'));
        }
        if (persist) persistWorkspaceState({ immediate: true });
        return { added: true, rootHasKestrel, node };
      } catch (e) {
        console.error('[tree] addFolderRoot error:', e);
        return { added: false, error: String(e) };
      }
    }

    // Remove a single root from the tree (also drops any checked/expanded paths
    // under that root). Returns true if removed, false if it wasn't loaded.
    function removeFolderRoot(rootPath, opts = {}) {
      const persist = opts.persist !== false;
      const skipRender = !!opts.skipRender;
      const norm = _normRoot(rootPath);
      if (!folderTreeRootNodes.has(norm)) return false;
      folderTreeRootNodes.delete(norm);
      folderTreeRootOrder = folderTreeRootOrder.filter(p => p !== norm);
      // Drop checks/expansions/collapsed-groups whose paths fall under this root
      const prefix = norm + '/';
      for (const p of Array.from(checkedFolderPaths)) {
        if (_normRoot(p) === norm || _normRoot(p).startsWith(prefix)) checkedFolderPaths.delete(p);
      }
      for (const p of Array.from(treeExpandedPaths)) {
        if (_normRoot(p) === norm || _normRoot(p).startsWith(prefix)) treeExpandedPaths.delete(p);
      }
      if (typeof collapsedFolders !== 'undefined' && collapsedFolders) {
        for (const p of Array.from(collapsedFolders)) {
          if (_normRoot(p) === norm || _normRoot(p).startsWith(prefix)) collapsedFolders.delete(p);
        }
      }
      if (treeActivePath && (_normRoot(treeActivePath) === norm || _normRoot(treeActivePath).startsWith(prefix))) {
        treeActivePath = null;
      }
      if (!skipRender) {
        renderFolderTree();
        if (typeof updateSelectToggleVisibility === 'function') updateSelectToggleVisibility();
        if (typeof updateEmptyHintCopy === 'function') updateEmptyHintCopy();
        // A removed root re-becomes a candidate for the recents chip row.
        if (typeof renderFolderRecentsChips === 'function') renderFolderRecentsChips();
        if (folderTreeRootOrder.length === 0) {
          const treeWrap = document.getElementById('folderTreeWrap');
          if (treeWrap) treeWrap.classList.add('folder-tree-empty');
          const clearBtn = document.getElementById('treeClear');
          if (clearBtn) clearBtn.setAttribute('disabled', 'disabled');
        }
      }
      if (persist) persistWorkspaceState({ immediate: true });
      return true;
    }

    // Unload every root and reset tree state. Returns the tree to its empty
    // visual state (welcome panel + recents chips visible). Also bumps
    // _loadFoldersVersion so any in-flight loadMultipleFolders call hits its
    // version check at the next await and aborts — otherwise scenes from a
    // mid-flight read_csv would still appear AFTER the user clicked Clear.
    function clearAllFolderRoots(opts = {}) {
      const persist = opts.persist !== false;
      try { ++_loadFoldersVersion; } catch (e) { /* ignore */ }
      folderTreeRootNodes.clear();
      folderTreeRootOrder = [];
      checkedFolderPaths.clear();
      _checkedFolderPathSnapshot.clear();
      treeExpandedPaths.clear();
      if (typeof collapsedFolders !== 'undefined' && collapsedFolders) collapsedFolders.clear();
      treeActivePath = null;
      renderFolderTree();
      if (typeof updateSelectToggleVisibility === 'function') updateSelectToggleVisibility();
      if (typeof updateEmptyHintCopy === 'function') updateEmptyHintCopy();
      // Recents come back into view once their folders are no longer loaded.
      if (typeof renderFolderRecentsChips === 'function') renderFolderRecentsChips();
      const treeWrap = document.getElementById('folderTreeWrap');
      if (treeWrap) treeWrap.classList.add('folder-tree-empty');
      const clearBtn = document.getElementById('treeClear');
      if (clearBtn) clearBtn.setAttribute('disabled', 'disabled');
      if (persist) persistWorkspaceState({ immediate: true });
    }

    // Alias for addFolderRoot: adds a root rather than replacing the tree. A
    // caller that wants "replace tree" calls clearAllFolderRoots() first.
    async function scanFolderTree(rootPath, opts = {}) {
      const res = await addFolderRoot(rootPath, opts);
      return !!res.added;
    }

    // ── Workspace persistence (survives quit & relaunch) ─────────────────────────
    function _collectWorkspaceSnapshot() {
      const roots = Array.isArray(folderTreeRootOrder) ? folderTreeRootOrder.slice() : [];
      const checked = Array.from(checkedFolderPaths || []);
      const expanded = Array.from(treeExpandedPaths || []);
      const collapsed = (typeof collapsedFolders !== 'undefined' && collapsedFolders)
        ? Array.from(collapsedFolders)
        : [];
      return {
        workspace_roots: roots,
        workspace_checked: checked,
        workspace_expanded: expanded,
        workspace_collapsed_groups: collapsed,
      };
    }

    function _sendWorkspaceSnapshotToBackend(snap) {
      _workspacePersistDirty = false;
      if (hasPywebviewApi && window.pywebview?.api?.save_settings_data) {
        try {
          const p = window.pywebview.api.save_settings_data(snap);
          if (p && typeof p.catch === 'function') p.catch(() => { });
        } catch (_) { }
      }
    }

    /** Save current open folders, checked selection, tree expansion, and collapsed
     *  folder groups to localStorage (immediately) and settings.json (immediately
     *  or debounced 150 ms). No-op while startup restoration is running. */
    function persistWorkspaceState(opts = {}) {
      if (_restoringWorkspace) return;
      const snap = _collectWorkspaceSnapshot();
      try {
        if (typeof loadSettings === 'function' && typeof saveSettings === 'function') {
          const s = loadSettings();
          Object.assign(s, snap);
          saveSettings(s);
        }
      } catch (_) { /* best-effort localStorage update */ }
      if (opts.immediate) {
        if (_workspacePersistTimer) {
          clearTimeout(_workspacePersistTimer);
          _workspacePersistTimer = null;
        }
        _sendWorkspaceSnapshotToBackend(snap);
        return;
      }
      _workspacePersistDirty = true;
      if (_workspacePersistTimer) clearTimeout(_workspacePersistTimer);
      _workspacePersistTimer = setTimeout(() => {
        _workspacePersistTimer = null;
        _sendWorkspaceSnapshotToBackend(_collectWorkspaceSnapshot());
      }, 150);
    }

    /** Flush any pending debounced workspace save immediately (used on blur/unload). */
    function flushWorkspaceState() {
      if (_restoringWorkspace) return;
      if (_workspacePersistTimer) {
        clearTimeout(_workspacePersistTimer);
        _workspacePersistTimer = null;
      }
      if (_workspacePersistDirty) {
        _sendWorkspaceSnapshotToBackend(_collectWorkspaceSnapshot());
      }
    }

    /** Collect every node in a tree subtree into a map of normalizedPath -> node. */
    function _collectSubtreeNodesByNorm(node, out = new Map()) {
      if (!node) return out;
      out.set(_normRoot(node.path), node);
      if (Array.isArray(node.children)) {
        for (const c of node.children) _collectSubtreeNodesByNorm(c, out);
      }
      return out;
    }

    /** Restore the sidebar folder roots, checked folders, expanded branches, and
     *  collapsed folder groups saved in settings.json on app launch.
     *
     *  Skips missing/unmounted folders gracefully WITHOUT overwriting the saved
     *  workspace so a temporarily unplugged external drive isn't forgotten. */
    async function restoreSavedWorkspace() {
      if (_workspaceRestored || _restoringWorkspace) return false;
      if (_hasAnyRoots()) {
        _workspaceRestored = true;
        return false;
      }
      if (!hasPywebviewApi || !window.pywebview?.api?.list_subfolders) return false;

      const s = (typeof loadSettings === 'function') ? loadSettings() : {};
      const savedRoots = Array.isArray(s.workspace_roots) ? s.workspace_roots.filter(Boolean) : [];
      if (savedRoots.length === 0) {
        return false;
      }

      const hasExplicitChecked = Array.isArray(s.workspace_checked);
      const savedCheckedNorm = new Set((s.workspace_checked || []).map(_normRoot).filter(Boolean));
      const hasExplicitExpanded = Array.isArray(s.workspace_expanded);
      const savedExpandedNorm = new Set((s.workspace_expanded || []).map(_normRoot).filter(Boolean));
      const savedCollapsed = Array.isArray(s.workspace_collapsed_groups)
        ? s.workspace_collapsed_groups.filter(Boolean)
        : [];

      _restoringWorkspace = true;
      let restoredCount = 0;
      let missingCount = 0;
      try {
        if (typeof setStatus === 'function') {
          setStatus(T('Restoring previous workspace…'));
        }
        for (const p of savedRoots) {
          const r = await addFolderRoot(p, {
            persist: false,
            skipRender: true,
            skipAutoCheck: hasExplicitChecked,
          });
          if (r && (r.added || r.alreadyLoaded)) {
            restoredCount++;
          } else {
            missingCount++;
          }
        }

        if (restoredCount === 0) {
          if (missingCount > 0 && typeof setStatus === 'function') {
            setStatus(T.n(
              missingCount,
              '{n} previously open folder could not be found.',
              '{n} previously open folders could not be found.'
            ));
          }
          return false;
        }

        const allNodes = new Map();
        for (const root of _getAllRoots()) {
          _collectSubtreeNodesByNorm(root, allNodes);
        }

        if (hasExplicitChecked) {
          checkedFolderPaths.clear();
          for (const np of savedCheckedNorm) {
            const node = allNodes.get(np);
            if (node && node.has_kestrel) {
              checkedFolderPaths.add(node.path);
            }
          }
        }

        if (hasExplicitExpanded) {
          treeExpandedPaths.clear();
          for (const np of savedExpandedNorm) {
            const node = allNodes.get(np);
            if (node) {
              treeExpandedPaths.add(node.path);
            }
          }
        }

        if (typeof collapsedFolders !== 'undefined' && collapsedFolders) {
          collapsedFolders.clear();
          for (const fk of savedCollapsed) collapsedFolders.add(fk);
        }

        renderFolderTree();
        if (typeof updateSelectToggleVisibility === 'function') updateSelectToggleVisibility();
        if (typeof updateEmptyHintCopy === 'function') updateEmptyHintCopy();
        if (typeof renderFolderRecentsChips === 'function') renderFolderRecentsChips();
        if (typeof _snapshotCheckedFolderPathMap === 'function') {
          _checkedFolderPathSnapshot = _snapshotCheckedFolderPathMap();
        }
        if (typeof _updateAutoRefreshTimers === 'function') _updateAutoRefreshTimers();

        if (checkedFolderPaths.size > 0 && typeof loadMultipleFolders === 'function') {
          await loadMultipleFolders(Array.from(checkedFolderPaths));
        } else if (typeof setStatus === 'function') {
          setStatus(T.n(restoredCount, 'Restored {n} folder', 'Restored {n} folders'));
        }

        if (missingCount > 0 && typeof showToast === 'function') {
          showToast(T.n(
            missingCount,
            '{n} previously open folder could not be found.',
            '{n} previously open folders could not be found.'
          ), 5000);
        }
        return true;
      } catch (e) {
        console.warn('[workspace] restoreSavedWorkspace error:', e);
        return false;
      } finally {
        _restoringWorkspace = false;
        _workspaceRestored = true;
      }
    }

    /** Compare two semver strings. Returns -1 if a < b, 0 if equal, 1 if a > b. */
    function compareVersions(a, b) {
      if (!a || !b) return 0;
      const pa = a.split('.').map(Number), pb = b.split('.').map(Number);
      for (let i = 0; i < Math.max(pa.length, pb.length); i++) {
        const na = pa[i] || 0, nb = pb[i] || 0;
        if (na < nb) return -1;
        if (na > nb) return 1;
      }
      return 0;
    }

    // Analysis pipeline generation this build writes (config.PIPELINE_MAJOR).
    const CURRENT_PIPELINE_MAJOR = 4;

    /** True when a node's analysis pipeline is older than the current one.
     *  Judged only on pipeline_major (null = unknown, never flagged): the app
     *  version that created or last touched the folder says nothing about which
     *  pipeline produced its rows. */
    function isVersionOutdated(node) {
      if (!node || !node.has_kestrel) return false;
      if (node.pipeline_major == null) return false;
      const major = Number(node.pipeline_major);
      return Number.isFinite(major) && major < CURRENT_PIPELINE_MAJOR;
    }

    /** Tooltip first line for a current (not outdated) analysed node, '' when unknown. */
    function folderPipelineNote(node) {
      const label = folderPipelineLabel(node);
      if (!node || !node.has_kestrel || !label) return '';
      return node.upgraded ? T('Pipeline {label} (upgraded from saved crops)', { label }) : T('Pipeline {label}', { label });
    }

    /** Pipeline label for a node: the full recorded version ("4.0.0"), else the
     *  generation ("2.x") when only the major is known. */
    function folderPipelineLabel(node) {
      if (!node || node.pipeline_major == null) return '';
      if (node.pipeline_version) return node.pipeline_version;
      const major = Number(node.pipeline_major);
      if (!Number.isFinite(major)) return '';
      return major >= CURRENT_PIPELINE_MAJOR ? `${major}.0` : `${major}.x`;
    }

    /** Show a custom context menu at (x, y) with given items. */
    function showContextMenu(x, y, items) {
      dismissContextMenu();
      const menu = document.createElement('div');
      menu.className = 'kestrel-ctx-menu';
      menu.id = '_kestrelCtxMenu';
      for (const item of items) {
        const el = document.createElement('div');
        el.className = 'kestrel-ctx-menu-item' + (item.danger ? ' danger' : '');
        el.textContent = item.label;
        el.addEventListener('click', (e) => {
          e.stopPropagation();
          dismissContextMenu();
          item.action();
        });
        menu.appendChild(el);
      }
      menu.style.left = x + 'px';
      menu.style.top = y + 'px';
      document.body.appendChild(menu);
      // Adjust if off-screen
      const rect = menu.getBoundingClientRect();
      if (rect.right > window.innerWidth) menu.style.left = (window.innerWidth - rect.width - 8) + 'px';
      if (rect.bottom > window.innerHeight) menu.style.top = (window.innerHeight - rect.height - 8) + 'px';
      // Dismiss on any click outside
      setTimeout(() => document.addEventListener('click', dismissContextMenu, { once: true }), 0);
    }

    function dismissContextMenu() {
      const old = document.getElementById('_kestrelCtxMenu');
      if (old) old.remove();
    }

    /** Clear kestrel analysis data for a folder, behind the styled
     *  #clearKestrelConfirmDlg (it lists exactly what gets deleted). */
    async function clearKestrelDataForFolder(folderPath, folderName, refreshCallback) {
      const dlg = document.getElementById('clearKestrelConfirmDlg');
      const cancelBtn = document.getElementById('clearKestrelCancel');
      const proceedBtn = document.getElementById('clearKestrelProceed');
      const nameEl = document.getElementById('clearKestrelFolderName');
      const pathEl = document.getElementById('clearKestrelFolderPath');
      if (!dlg || !cancelBtn || !proceedBtn) {
        // Fallback for environments where the modal markup is missing.
        console.error('[clearKestrelDataForFolder] missing #clearKestrelConfirmDlg markup');
        return;
      }

      if (nameEl) nameEl.textContent = folderName || folderPath || 'this folder';
      if (pathEl) pathEl.textContent = folderPath || '';

      // Bind one-shot handlers so we don't accumulate listeners across calls.
      const close = () => { try { dlg.close(); } catch (_) {} };
      const onCancel = () => { cleanup(); close(); };
      const onProceed = async () => {
        cleanup();
        close();
        try {
          const result = await window.pywebview.api.clear_kestrel_data(folderPath);
          if (result && result.success) {
            if (typeof showToast === 'function') {
              showToast(T('Kestrel analysis data cleared for {folder}', { folder: folderName || folderPath }));
            }
            if (refreshCallback) refreshCallback();
          } else if (typeof showToast === 'function') {
            showToast(T('Failed to clear analysis data: {error}', { error: result?.error || T('Unknown error') }));
          }
        } catch (e) {
          if (typeof showToast === 'function') {
            showToast(T('Failed to clear analysis data: {error}', { error: e.message || e }));
          }
        }
      };
      function cleanup() {
        cancelBtn.removeEventListener('click', onCancel);
        proceedBtn.removeEventListener('click', onProceed);
        dlg.removeEventListener('cancel', onCancel);
      }
      cancelBtn.addEventListener('click', onCancel);
      proceedBtn.addEventListener('click', onProceed);
      dlg.addEventListener('cancel', onCancel);

      try { dlg.showModal(); } catch (_) { dlg.show(); }
      // Default-focus the Cancel button so Enter doesn't auto-confirm.
      try { cancelBtn.focus(); } catch (_) {}
    }

    function renderFolderTree() {
      const container = document.getElementById('folderTree');
      if (!container) return;
      // Rebuild the flat visible order for shift-range selection
      _treeFlatOrder = [];
      container.innerHTML = '';
      if (typeof syncICloudSyncAllButton === 'function') syncICloudSyncAllButton();
      if (typeof syncRegroupAllButton === 'function') syncRegroupAllButton();
      if (!_hasAnyRoots()) return;
      // Each loaded root renders as its own top-level node. Visual spacing
      // between roots is handled by CSS (.tree-node + .tree-node margin).
      for (const root of _getAllRoots()) {
        container.appendChild(buildTreeNode(root, _treeFlatOrder));
      }
      // Rows were just rebuilt, so re-apply the drift badges from the last
      // diff. Cheap DOM pass, no rescan.
      try { if (typeof syncRepairIndicators === 'function') syncRepairIndicators(); } catch (_) { }
      // Note: counts are only populated for the Analyze dialog tree.
    }

    /** Return every folder path currently in the workspace tree (deduplicated,
     *  excluding internal _KESTREL_Rejects / .kestrel directories). */
    function getAllWorkspaceFolderPaths() {
      const out = [];
      const seen = new Set();
      function walk(node) {
        if (!node || !node.path) return;
        const base = String(node.path).replace(/\\/g, '/').split('/').filter(Boolean).pop() || '';
        if (base === '_KESTREL_Rejects' || base === '.kestrel') return;
        const norm = _normRoot(node.path);
        if (!seen.has(norm)) {
          seen.add(norm);
          out.push(node.path);
        }
        if (Array.isArray(node.children)) {
          for (const c of node.children) walk(c);
        }
      }
      for (const root of _getAllRoots()) walk(root);
      return out;
    }

    /** Show the sidebar "Sync with iCloud Photos…" button on macOS whenever at
     *  least one folder is loaded in the workspace. */
    function syncICloudSyncAllButton() {
      const row = document.getElementById('treeICloudSyncAllRow');
      if (!row) return;
      const supported = Boolean(
        typeof KestrelICloudPhotosSync !== 'undefined'
        && window.pywebview?.api?.preview_icloud_photos_sync_batch
        && (_appPlatform === 'macos' || /Mac/i.test(navigator.platform || ''))
      );
      row.classList.toggle('hidden', !(supported && _hasAnyRoots()));
    }
    /** Show the sidebar "Regroup all folders…" button whenever at least one
     *  folder is loaded in the workspace. */
    function syncRegroupAllButton() {
      const row = document.getElementById('treeRegroupAllRow');
      if (!row) return;
      const supported = Boolean(
        typeof openBatchRegroupDialog === 'function'
        && window.pywebview?.api?.regroup_folders_batch_preview
      );
      row.classList.toggle('hidden', !(supported && _hasAnyRoots()));
    }
    window.getAllWorkspaceFolderPaths = getAllWorkspaceFolderPaths;
    window.syncICloudSyncAllButton = syncICloudSyncAllButton;
    window.syncRegroupAllButton = syncRegroupAllButton;

    document.getElementById('treeICloudSyncAll')?.addEventListener('click', () => {
      if (typeof KestrelICloudPhotosSync === 'undefined' || !KestrelICloudPhotosSync.openBatch) return;
      const paths = getAllWorkspaceFolderPaths();
      if (!paths.length) {
        if (typeof showToast === 'function') showToast(T('No folders loaded in workspace yet.'), 4000);
        return;
      }
      KestrelICloudPhotosSync.openBatch(paths, () => {
        if (typeof debouncedAutoLoad === 'function') debouncedAutoLoad();
      });
    });

    document.getElementById('treeRegroupAll')?.addEventListener('click', () => {
      if (typeof openBatchRegroupDialog !== 'function') return;
      const paths = getAllWorkspaceFolderPaths();
      if (!paths.length) {
        if (typeof showToast === 'function') showToast(T('No folders loaded in workspace yet.'), 4000);
        return;
      }
      openBatchRegroupDialog(paths);
    });

    /** Update a single main-folder-tree row for `path` without re-rendering whole tree.
     *  Makes the node appear as having kestrel data (icon + checkbox) but does not
     *  change selection or checked state. This avoids disturbing the user's view.
     */
    function updateFolderTreeNode(path) {
      try {
        const norm = p => (p || '').replace(/\\/g, '/');
        const target = norm(path);
        // Find rows in the main folder tree matching this path
        const rows = Array.from(document.querySelectorAll('#folderTree .tree-node-row'));
        for (const row of rows) {
          const rp = norm(row.dataset.path || '');
          if (rp !== target) continue;
          // Update classes
          row.classList.remove('no-kestrel');
          row.classList.add('has-kestrel');
          // Persist a transient marker so future rescans don't immediately clear it
          try { _tempKestrelPaths.add(norm(path)); } catch (e) { }
          // Update icon
          const icon = row.querySelector('.tree-icon');
          KestrelIcon.set(icon, 'folder-open');
          // Ensure checkbox exists (do not auto-check it)
          if (!row.querySelector('.tree-cb')) {
            const cb = document.createElement('input');
            cb.type = 'checkbox';
            cb.className = 'tree-cb';
            cb.title = T('Include in multi-folder view');
            cb.checked = _isPathChecked(row.dataset.path);
            cb.addEventListener('change', (e) => {
              e.stopPropagation();
              if (cb.checked) checkedFolderPaths.add(row.dataset.path);
              else checkedFolderPaths.delete(row.dataset.path);
              persistWorkspaceState();
              debouncedAutoLoad();
            });
            // Insert before the icon element if present
            if (icon && icon.parentNode) icon.parentNode.insertBefore(cb, icon);
            else row.insertBefore(cb, row.firstChild);
          }
        }
      } catch (e) { /* failsafe */ }
    }

    // Build a single tree node DOM element.
    // flatOrder is mutated to collect visible paths in order (for range-select).
    // ancestorContinueFlags: array of booleans, one per ancestor depth ≥ 1.
    //   Element i = true if the ancestor at depth i+1 has more siblings after the
    //   current branch (the vertical line at that ancestor's column continues
    //   downward past this row). null means "this is the root" — no rail at all.
    // isLastSibling: whether this node is the last among its own siblings.
    //   Determines elbow shape (└─ vs ├─).
    function buildTreeNode(node, flatOrder, ancestorContinueFlags = null, isLastSibling = true) {
      flatOrder.push(node.path);

      const wrap = document.createElement('div');
      wrap.className = 'tree-node';

      const row = document.createElement('div');

      function subtreeHasKestrel(n) {
        if (!n) return false;
        if (n.has_kestrel) return true;
        if (!n.children) return false;
        for (const c of n.children) if (subtreeHasKestrel(c)) return true;
        return false;
      }

      const norm = p => (p || '').replace(/\\/g, '/');
      const normPath = norm(node.path);
      const isUpgrading = (typeof _upgradeInProgressPaths !== 'undefined' && _upgradeInProgressPaths.has(normPath));
      const isInProgress = _inProgressFolderPaths.has(normPath) || isUpgrading
        || (window._ccInProgressFolderPaths && window._ccInProgressFolderPaths.has(normPath));

      const effectiveHasKestrel = subtreeHasKestrel(node) || isInProgress; // Show checkbox for in-progress too
      const outdated = isVersionOutdated(node);
      row.className = 'tree-node-row ' + (effectiveHasKestrel ? 'has-kestrel' : 'no-kestrel') + (outdated ? ' version-outdated' : '') + (isInProgress ? ' in-progress' : '');
      if (node.path === treeActivePath) row.classList.add('active');
      // Path is always visible on hover; in-progress / outdated states append context.
      if (isInProgress) row.title = `${isUpgrading && !_inProgressFolderPaths.has(normPath) ? T('Upgrading to analysis version {version}…', { version: `${CURRENT_PIPELINE_MAJOR}.0` }) : T('Currently analyzing…')}\n${node.path}`;
      else if (outdated) row.title = T('Analyzed with analysis version {folderPipelineLabel} (current: {CURRENT_PIPELINE_MAJOR}.0)\n{path}', { folderPipelineLabel: folderPipelineLabel(node), CURRENT_PIPELINE_MAJOR: CURRENT_PIPELINE_MAJOR, path: node.path });
      else row.title = folderPipelineNote(node) ? `${folderPipelineNote(node)}
${node.path}` : node.path;

      // ── Rail: ancestor continuation lines + own elbow ──────────────────────
      // Root (ancestorContinueFlags === null) has no rail. Every non-root row
      // gets one slot per ancestor depth ≥ 1 (vert if branch continues, blank
      // otherwise), then a final elbow slot at its own depth.
      const isRoot = ancestorContinueFlags === null;
      if (!isRoot) {
        for (let i = 0; i < ancestorContinueFlags.length; i++) {
          const rail = document.createElement('span');
          rail.className = ancestorContinueFlags[i] ? 'tree-rail tree-rail-vert' : 'tree-rail tree-rail-blank';
          row.appendChild(rail);
        }
        const elbow = document.createElement('span');
        elbow.className = isLastSibling ? 'tree-rail tree-rail-elbow-last' : 'tree-rail tree-rail-elbow-mid';
        row.appendChild(elbow);
      }

      // Arrow toggle
      const arrow = document.createElement('span');
      arrow.className = 'tree-arrow';
      const hasChildren = node.children && node.children.length > 0;
      if (hasChildren) {
        arrow.textContent = '▶';
        if (treeExpandedPaths.has(node.path)) arrow.classList.add('open');
      } else {
        arrow.classList.add('leaf');
        arrow.textContent = '▶';
      }

      // Folder icon
      const icon = KestrelIcon.el(node.has_kestrel ? 'folder-open' : 'folder');
      icon.classList.add('tree-icon');
      if (node.has_perch_link) icon.classList.add('has-perch');

      // Feather overlay — surfaces "this folder is on Perch" at a glance.
      const perchFeather = node.has_perch_link ? KestrelIcon.el('feather') : null;
      if (perchFeather) {
        perchFeather.classList.add('tree-perch-feather');
        perchFeather.title = T('Published to Perch');
      }

      // Hourglass overlay — surfaces "this folder is being analyzed" at a glance.
      const inProgressHourglass = isInProgress ? KestrelIcon.el('hourglass') : null;
      if (inProgressHourglass) {
        inProgressHourglass.classList.add('tree-in-progress-hourglass');
        inProgressHourglass.title = isUpgrading && !_inProgressFolderPaths.has(normPath)
          ? T('Upgrading to analysis version {version}', { version: `${CURRENT_PIPELINE_MAJOR}.0` }) : T('Analysis in progress');
      }

      // Label
      const label = document.createElement('span');
      label.className = 'tree-label';
      label.textContent = node.name;

      // Attach path to the row for async inspection
      row.dataset.path = node.path;

      // Count placeholder (populated asynchronously)
      const countSpan = document.createElement('span');
      countSpan.className = 'tree-count';
      countSpan.textContent = '';

      // ── Right-side checkbox column ─────────────────────────────────────────
      // Always present (placeholder if no checkbox) so the right edge stays
      // aligned across analyzed and unanalyzed rows. Reserved for future
      // per-row actions (quick-analyze, etc.) in the same column.
      const cbCol = document.createElement('span');
      cbCol.className = 'tree-cb-col';
      let loadCheckbox = null;
      if (node.has_kestrel || isInProgress) {
        loadCheckbox = document.createElement('input');
        loadCheckbox.type = 'checkbox';
        loadCheckbox.className = 'tree-cb';
        loadCheckbox.title = isInProgress ? T('Include in multi-folder view (analyzing now)') : T('Include in multi-folder view');
        loadCheckbox.checked = _isPathChecked(node.path);
        loadCheckbox.addEventListener('change', (e) => {
          e.stopPropagation();
          if (loadCheckbox.checked) checkedFolderPaths.add(node.path);
          else checkedFolderPaths.delete(node.path);
          _updateAutoRefreshTimers();
          if (typeof updateSelectToggleVisibility === 'function') updateSelectToggleVisibility();
          persistWorkspaceState();
          debouncedAutoLoad();
        });
        cbCol.appendChild(loadCheckbox);
      }

      row.appendChild(arrow);
      row.appendChild(icon);
      row.appendChild(label);
      row.appendChild(countSpan);
      // Status emojis sit on the right edge, adjacent to the checkbox, so they
      // don't crowd the folder name on the left.
      if (perchFeather) row.appendChild(perchFeather);
      if (inProgressHourglass) row.appendChild(inProgressHourglass);
      row.appendChild(cbCol);
      wrap.appendChild(row);

      // Children container
      let childWrap = null;
      if (hasChildren) {
        childWrap = document.createElement('div');
        childWrap.className = 'tree-children';
        if (!treeExpandedPaths.has(node.path)) childWrap.classList.add('hidden');
        // Children at depth (this.depth + 1). Their ancestorContinueFlags = our
        // flags + a new entry at our own depth saying "this row continues if I
        // have more siblings after me". Root passes [] (children start fresh).
        const childAncestors = isRoot ? [] : [...ancestorContinueFlags, !isLastSibling];
        const childCount = node.children.length;
        node.children.forEach((child, idx) => {
          const childIsLast = idx === childCount - 1;
          childWrap.appendChild(buildTreeNode(child, flatOrder, childAncestors, childIsLast));
        });
        wrap.appendChild(childWrap);

        arrow.addEventListener('click', (e) => {
          e.stopPropagation();
          const open = treeExpandedPaths.has(node.path);
          if (open) {
            treeExpandedPaths.delete(node.path);
            arrow.classList.remove('open');
            childWrap.classList.add('hidden');
          } else {
            treeExpandedPaths.add(node.path);
            arrow.classList.add('open');
            childWrap.classList.remove('hidden');
          }
          persistWorkspaceState();
        });
      }

      // Label/icon click toggles expand/collapse (same as clicking the chevron).
      // Loading/unloading a folder is reserved for the checkbox, so clicking
      // the label is non-destructive.
      const toggleExpand = (e) => {
        e.stopPropagation();
        treeActivePath = node.path;
        if (!hasChildren) {
          renderFolderTree();
          return;
        }
        const open = treeExpandedPaths.has(node.path);
        if (open) {
          treeExpandedPaths.delete(node.path);
          arrow.classList.remove('open');
          if (childWrap) childWrap.classList.add('hidden');
        } else {
          treeExpandedPaths.add(node.path);
          arrow.classList.add('open');
          if (childWrap) childWrap.classList.remove('hidden');
        }
        persistWorkspaceState();
        // Update the active highlight without a full re-render.
        document.querySelectorAll('#folderTree .tree-node-row.active').forEach(r => r.classList.remove('active'));
        row.classList.add('active');
      };
      label.addEventListener('click', toggleExpand);
      icon.addEventListener('click', toggleExpand);

      // Right-click menu on sidebar tree rows: lets the user remove a single
      // persisted root folder (without clearing the entire sidebar) or reveal it.
      row.addEventListener('contextmenu', (e) => {
        e.preventDefault();
        e.stopPropagation();
        const menuItems = [];
        if (hasPywebviewApi && window.pywebview?.api?.open_file_explorer) {
          menuItems.push({
            label: T('Open in File Explorer'),
            action: () => { try { window.pywebview.api.open_file_explorer(node.path); } catch (_) { } },
          });
        }
        if (isRoot) {
          menuItems.push({
            label: T('Remove folder from sidebar'),
            danger: true,
            action: () => {
              removeFolderRoot(node.path);
              if (!_hasAnyRoots()) {
                try {
                  rows = [];
                  header = [];
                  if (typeof renderScenes === 'function') renderScenes();
                  if (typeof hideRawWarnBanner === 'function') hideRawWarnBanner();
                } catch (_) { }
                if (typeof setStatus === 'function') setStatus(T('Idle'));
              } else if (typeof debouncedAutoLoad === 'function') {
                debouncedAutoLoad();
              }
            },
          });
        }
        if (menuItems.length > 0) showContextMenu(e.clientX, e.clientY, menuItems);
      });

      return wrap;
    }

    function _normRootPath(p) {
      return (p || '').replace(/\\/g, '/').replace(/\/+$/, '');
    }

    function ellipsizeRecentsPath(path, maxLen = 28) {
      if (!path) return '';
      const s = path.replace(/\\/g, '/');
      if (s.length <= maxLen) return s;
      const parts = s.split('/').filter(Boolean);
      if (parts.length <= 2) return s.slice(0, maxLen - 1) + '…';
      const t = `${parts[0]}/…/${parts[parts.length - 1]}`;
      return t.length <= maxLen ? t : (t.slice(0, maxLen - 1) + '…');
    }

    /**
     * Short chip labels for a list of recent folders: the folder's own name,
     * or "parent/name" when two recents share a name. The full path is the
     * chip's tooltip.
     */
    function recentsChipLabels(paths) {
      const parts = paths.map(p => String(p || '').replace(/\\/g, '/').split('/').filter(Boolean));
      const base = parts.map(ps => ps[ps.length - 1] || '');
      return parts.map((ps, i) => {
        const dup = base.some((b, j) => j !== i && b.toLowerCase() === base[i].toLowerCase());
        return (dup && ps.length > 1) ? `${ps[ps.length - 2]}/${base[i]}` : (base[i] || paths[i]);
      });
    }

    /**
     * Build recents chip (+ optional × dismiss). Returns a .folder-recents-chip-wrap.
     * ``label`` overrides the default middle-ellipsized path.
     */
    function buildFolderRecentsChip(path, onClick, onDismiss, label) {
      const wrap = document.createElement('span');
      wrap.className = 'folder-recents-chip-wrap';
      const chip = document.createElement('button');
      chip.type = 'button';
      chip.className = 'folder-recents-chip';
      chip.title = path;
      chip.dataset.path = path;
      const icon = document.createElement('span');
      icon.className = 'folder-recents-chip-icon';
      icon.appendChild(KestrelIcon.el('folder'));
      const text = document.createElement('span');
      text.className = 'folder-recents-chip-label';
      text.textContent = label || ellipsizeRecentsPath(path);
      chip.appendChild(icon);
      chip.appendChild(text);
      chip.addEventListener('click', onClick);
      wrap.appendChild(chip);
      if (onDismiss) {
        const x = document.createElement('button');
        x.type = 'button';
        x.className = 'folder-recents-chip-dismiss';
        x.setAttribute('aria-label', T('Remove from recent folders'));
        x.title = T('Remove from recent folders');
        x.textContent = '\u00d7';
        x.addEventListener('click', (e) => {
          e.stopPropagation();
          e.preventDefault();
          onDismiss(path);
        });
        wrap.appendChild(x);
      }
      return wrap;
    }

    async function persistFolderRecentsBump(path) {
      const np = _normRootPath(path);
      if (!np) return;
      try {
        const s = loadSettings();
        const existing = Array.isArray(s.folder_recents) ? s.folder_recents : [];
        const filtered = existing.filter(p => _normRootPath(p) !== np);
        s.folder_recents = [np, ...filtered].slice(0, 8);
        saveSettings(s);
        if (hasPywebviewApi && window.pywebview?.api?.save_settings_data) {
          try { await window.pywebview.api.save_settings_data(s); } catch (_) { }
        }
        if (typeof renderFolderRecentsChips === 'function') renderFolderRecentsChips();
      } catch (_) { /* best-effort */ }
    }

    async function persistFolderRecentsRemove(path) {
      const np = _normRootPath(path);
      if (!np) return;
      try {
        const s = loadSettings();
        const existing = Array.isArray(s.folder_recents) ? s.folder_recents : [];
        s.folder_recents = existing.filter(p => _normRootPath(p) !== np);
        saveSettings(s);
        if (hasPywebviewApi && window.pywebview?.api?.save_settings_data) {
          try { await window.pywebview.api.save_settings_data(s); } catch (_) { }
        }
        if (typeof renderFolderRecentsChips === 'function') renderFolderRecentsChips();
      } catch (_) { }
    }

    async function persistAnalyzeRecentsRemove(path) {
      const np = _normRootPath(path);
      if (!np) return;
      try {
        const s = loadSettings();
        const existing = Array.isArray(s.analyze_recents) ? s.analyze_recents : [];
        s.analyze_recents = existing.filter(e => e && _normRootPath(e.path) !== np);
        saveSettings(s);
        if (hasPywebviewApi && window.pywebview?.api?.save_settings_data) {
          try { await window.pywebview.api.save_settings_data(s); } catch (_) { }
        }
        if (typeof renderAnalyzeDlgRecentsChips === 'function') {
          renderAnalyzeDlgRecentsChips().catch(() => {});
        }
      } catch (_) { }
    }

    /**
     * When the sidebar tree is empty, add the analyzing folder as a root and
     * auto-check + auto-load it. Used by local queue and cloud submit paths.
     */
    async function autoLoadFolderWhenTreeEmpty(folderPath) {
      if (!folderPath) return;
      if (_hasAnyRoots()) return;
      if (!hasPywebviewApi || !window.pywebview?.api?.list_subfolders) return;
      try {
        const r = await addFolderRoot(folderPath);
        if (!r || (!r.added && !r.alreadyLoaded)) return;
        const loadPath = (r.node && r.node.path) ? r.node.path : _normRootPath(folderPath);
        checkedFolderPaths.add(loadPath);
        persistWorkspaceState({ immediate: true });
        renderFolderTree();
        if (typeof updateInProgressFoldersInTree === 'function') updateInProgressFoldersInTree();
        if (typeof debouncedAutoLoad === 'function') await debouncedAutoLoad();
        if (typeof setStatus === 'function') {
          setStatus(T('Auto-loaded folder (tree was empty)'));
        }
      } catch (e) {
        console.warn('[tree] autoLoadFolderWhenTreeEmpty failed:', e);
      }
    }

    // ── End Folder Tree ───────────────────────────────────────────────────────────

