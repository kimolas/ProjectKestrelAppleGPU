// Configurable 2-way sync between a Project Kestrel folder and macOS iCloud Photos.
// Opened from the Folder Actions menu:
//
//   KestrelICloudPhotosSync.open(folderPath, onAfterApply);
//
// Always runs a dry-run preview (preview_icloud_photos_sync) before enabling
// Apply (apply_icloud_photos_sync), so the user sees exact counts and filenames
// before importing, syncing favorites, pruning rejects, or rejecting photos
// deleted in iCloud Photos.
(function () {
  const TEXT = {
    title: T('Sync with iCloud Photos'),
    subtitle: T('Two-way sync for “{folder}” via macOS Photos. Preview runs before any changes.'),
    formatLabel: T('File format'),
    formatHint: T('Prefer RAW exports ARW/RAW and skips paired JPEGs while still keeping standalone JPEGs.'),
    scopeLabel: T('Photos to export'),
    scopeHint: T('Which non-rejected photos in this folder should be kept in iCloud Photos.'),
    pruneLabel: T('Auto-prune rejects from iCloud Photos'),
    pruneHint: T('Removes Kestrel rejects (and paired JPEGs) from iCloud Photos. macOS asks once and moves them to Recently Deleted.'),
    twoWayLabel: T('Two-way sync (Photos → Kestrel)'),
    twoWayHint: T('Reject photos in Kestrel if you deleted them in iCloud Photos, and pull Photos favorites back into Kestrel.'),
    albumLabel: T('Photos album'),
    albumHint: T('Optionally place synced photos into a macOS Photos album.'),
    customAlbumPlaceholder: T('Album name'),
    refreshPreview: T('Refresh preview'),
    previewLoading: T('Checking iCloud Photos library…'),
    previewInSync: T('Everything is already in sync ({n} photos matched).'),
    cancel: T('Cancel'),
    apply: T('Apply sync'),
    applying: T('Syncing…'),
    desktopOnly: T('iCloud Photos sync requires the macOS Kestrel desktop app'),
    syncFailed: T('iCloud Photos sync failed: {error}'),
    syncDone: T('iCloud Photos sync complete'),
  };

  function fill(t, p) {
    return String(t).replace(/\{(\w+)\}/g, (m, k) => (p && p[k] != null ? String(p[k]) : m));
  }

  function baseName(path) {
    return String(path || '').replace(/\\/g, '/').split('/').filter(Boolean).pop() || String(path || '');
  }

  function escapeHtml(s) {
    return String(s || '')
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;');
  }

  function formatSummaryToast(res) {
    if (!res || (!res.success && !res.imported && !res.pruned_from_icloud && !res.rejected_in_kestrel && !res.favorites_to_icloud && !res.favorites_to_kestrel)) {
      return fill(TEXT.syncFailed, { error: (res && res.error) || T('unknown error') });
    }
    const parts = [];
    if (res.imported) parts.push(T('{n} imported', { n: res.imported }));
    if (res.pruned_from_icloud) parts.push(T('{n} pruned from Photos', { n: res.pruned_from_icloud }));
    if (res.rejected_in_kestrel) parts.push(T('{n} rejected in Kestrel', { n: res.rejected_in_kestrel }));
    if (res.favorites_to_icloud) parts.push(T('{n} favorites → Photos', { n: res.favorites_to_icloud }));
    if (res.favorites_to_kestrel) parts.push(T('{n} favorites → Kestrel', { n: res.favorites_to_kestrel }));
    if (!parts.length) parts.push(T('already in sync'));
    const suffix = res.error ? ` (${res.error})` : '';
    return `${TEXT.syncDone}: ${parts.join(', ')}.${suffix}`;
  }

  function renderBucket(title, items, nameFn, tone) {
    if (!items || !items.length) return '';
    const sample = items.slice(0, 12).map(nameFn).map(escapeHtml).join(', ');
    const more = items.length > 12 ? ` (+${items.length - 12} more)` : '';
    const color = tone === 'danger'
      ? 'var(--danger, #e55353)'
      : tone === 'accent'
        ? 'var(--accent, #5b9cf6)'
        : 'var(--text-primary, #e6e8ec)';
    return `
      <details style="margin:6px 0;padding:6px 8px;border-radius:6px;background:rgba(255,255,255,0.04);border:1px solid rgba(255,255,255,0.08);">
        <summary style="cursor:pointer;font-weight:600;color:${color};">${escapeHtml(title)} (${items.length})</summary>
        <div style="margin-top:6px;font-size:12px;opacity:0.85;word-break:break-word;">${sample}${escapeHtml(more)}</div>
      </details>`;
  }

  function renderPreviewHtml(plan) {
    if (!plan) return '';
    if (!plan.success) {
      return `<div style="color:var(--danger,#e55353);font-size:13px;">${escapeHtml(plan.error || 'Preview failed')}</div>`;
    }
    const c = plan.counts || {};
    if (!plan.has_changes) {
      return `<div style="font-size:13px;color:var(--success,#4ec97b);font-weight:600;">✓ ${escapeHtml(fill(TEXT.previewInSync, { n: c.already_in_sync || 0 }))}</div>`
        + (c.skipped_paired_jpegs ? `<div style="font-size:12px;opacity:0.75;margin-top:4px;">${escapeHtml(T('{n} paired JPEG(s) skipped in favor of RAW.', { n: c.skipped_paired_jpegs }))}</div>` : '');
    }
    const blocks = [
      renderBucket('↑ Import to iCloud Photos', plan.to_import, (x) => x.filename, 'accent'),
      renderBucket('✕ Prune rejects from iCloud Photos', plan.to_prune_from_icloud, (x) => x.matched_filename || x.filename, 'danger'),
      renderBucket('↓ Reject in Kestrel (deleted in Photos)', plan.to_reject_in_kestrel, (x) => x.filename, 'danger'),
      renderBucket('♥ Mark favorite in iCloud Photos', plan.favorites_to_icloud, (x) => x.filename, 'normal'),
      renderBucket('♥ Mark favorite in Kestrel', plan.favorites_to_kestrel, (x) => x.filename, 'normal'),
    ].filter(Boolean);
    const metaParts = [];
    if (c.already_in_sync) metaParts.push(`${c.already_in_sync} already in sync`);
    if (c.skipped_paired_jpegs) metaParts.push(`${c.skipped_paired_jpegs} paired JPEG(s) skipped`);
    if (plan.album_name) metaParts.push(`Album: “${plan.album_name}”`);
    const meta = metaParts.length
      ? `<div style="margin-top:8px;font-size:12px;opacity:0.75;">${escapeHtml(metaParts.join(' · '))}</div>`
      : '';
    return blocks.join('') + meta;
  }

  function buildDialog(folderPath, cfg) {
    const dlg = document.createElement('dialog');
    dlg.className = 'kdlg kdlg--md kdlg--flex k-ask';
    dlg.setAttribute('aria-labelledby', 'icloudSyncTitle');
    dlg.innerHTML = `
      <div class="kdlg-body">
        <h3 class="k-dialog-title" id="icloudSyncTitle"></h3>
        <p class="k-ask-body" data-f="subtitle"></p>

        <div class="k-row">
          <label class="k-row-label" for="icFormat"><span data-f="formatLabel"></span>
            <span class="k-row-hint" data-f="formatHint"></span></label>
          <select id="icFormat" class="adlg-select">
            <option value="prefer_arw">Prefer RAW / ARW (keep standalone JPEGs)</option>
            <option value="raw_only">RAW / ARW only</option>
            <option value="raw_and_jpeg">RAW + JPEG (both)</option>
          </select>
        </div>

        <div class="k-row">
          <label class="k-row-label" for="icScope"><span data-f="scopeLabel"></span>
            <span class="k-row-hint" data-f="scopeHint"></span></label>
          <select id="icScope" class="adlg-select">
            <option value="kept">All kept photos</option>
            <option value="accepted">Accepted only</option>
            <option value="favorites">Favorites only</option>
          </select>
        </div>

        <div class="k-row">
          <label class="k-row-label" for="icPrune"><span data-f="pruneLabel"></span>
            <span class="k-row-hint" data-f="pruneHint"></span></label>
          <input type="checkbox" class="k-switch" id="icPrune" />
        </div>

        <div class="k-row">
          <label class="k-row-label" for="icTwoWay"><span data-f="twoWayLabel"></span>
            <span class="k-row-hint" data-f="twoWayHint"></span></label>
          <input type="checkbox" class="k-switch" id="icTwoWay" />
        </div>

        <div class="k-row">
          <label class="k-row-label" for="icAlbumMode"><span data-f="albumLabel"></span>
            <span class="k-row-hint" data-f="albumHint"></span></label>
          <div style="display:flex;gap:6px;align-items:center;">
            <select id="icAlbumMode" class="adlg-select">
              <option value="folder">Folder name (${escapeHtml(baseName(folderPath))})</option>
              <option value="none">No album</option>
              <option value="custom">Custom album…</option>
            </select>
            <input id="icCustomAlbum" type="text" class="adlg-num" style="width:140px;display:none;" />
          </div>
        </div>

        <div data-f="previewBox" style="margin-top:12px;padding:10px 12px;border-radius:8px;background:rgba(0,0,0,0.22);border:1px solid rgba(255,255,255,0.1);min-height:48px;"></div>
        <div data-f="progressBox" style="display:none;margin-top:12px;padding:12px 14px;border-radius:8px;background:rgba(91,156,246,0.08);border:1px solid rgba(91,156,246,0.28);">
          <div style="display:flex;align-items:center;justify-content:space-between;gap:10px;font-size:13px;font-weight:600;">
            <span data-f="progMsg" style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">Syncing…</span>
            <span data-f="progPct" style="font-variant-numeric:tabular-nums;color:var(--accent,#5b9cf6);flex-shrink:0;">0%</span>
          </div>
          <div style="margin-top:8px;height:8px;border-radius:999px;background:rgba(255,255,255,0.10);overflow:hidden;">
            <div data-f="progFill" style="height:100%;width:0%;border-radius:999px;background:linear-gradient(90deg,var(--accent,#5b9cf6),#7cb3ff);transition:width 0.25s ease;"></div>
          </div>
          <div data-f="progMeta" style="margin-top:6px;font-size:12px;opacity:0.8;font-variant-numeric:tabular-nums;display:flex;justify-content:space-between;gap:8px;flex-wrap:wrap;"></div>
        </div>
      </div>
      <div class="kdlg-footer">
        <button type="button" class="k-btn--quiet" data-f="refresh"></button>
        <div style="flex:1;"></div>
        <button type="button" class="k-btn--quiet" data-f="cancel"></button>
        <button type="button" class="primary" data-f="apply" disabled></button>
      </div>`;

    const f = (k) => dlg.querySelector(`[data-f="${k}"]`);
    dlg.querySelector('#icloudSyncTitle').textContent = TEXT.title;
    f('subtitle').textContent = fill(TEXT.subtitle, { folder: baseName(folderPath) });
    f('formatLabel').textContent = TEXT.formatLabel;
    f('formatHint').textContent = TEXT.formatHint;
    f('scopeLabel').textContent = TEXT.scopeLabel;
    f('scopeHint').textContent = TEXT.scopeHint;
    f('pruneLabel').textContent = TEXT.pruneLabel;
    f('pruneHint').textContent = TEXT.pruneHint;
    f('twoWayLabel').textContent = TEXT.twoWayLabel;
    f('twoWayHint').textContent = TEXT.twoWayHint;
    f('albumLabel').textContent = TEXT.albumLabel;
    f('albumHint').textContent = TEXT.albumHint;
    f('refresh').textContent = TEXT.refreshPreview;
    f('cancel').textContent = TEXT.cancel;
    f('apply').textContent = TEXT.apply;

    const elFormat = dlg.querySelector('#icFormat');
    const elScope = dlg.querySelector('#icScope');
    const elPrune = dlg.querySelector('#icPrune');
    const elTwoWay = dlg.querySelector('#icTwoWay');
    const elAlbumMode = dlg.querySelector('#icAlbumMode');
    const elCustomAlbum = dlg.querySelector('#icCustomAlbum');
    elCustomAlbum.placeholder = TEXT.customAlbumPlaceholder;

    elFormat.value = cfg.format_mode || 'prefer_arw';
    elScope.value = cfg.export_scope || 'kept';
    elPrune.checked = cfg.prune_rejects !== false;
    elTwoWay.checked = cfg.two_way !== false;
    elAlbumMode.value = cfg.album_mode || 'folder';
    elCustomAlbum.value = cfg.custom_album || '';
    elCustomAlbum.style.display = elAlbumMode.value === 'custom' ? '' : 'none';

    function fmtDuration(sec) {
      const s = Math.max(0, Math.round(Number(sec) || 0));
      const m = Math.floor(s / 60);
      const r = s % 60;
      return m > 0 ? `${m}m ${String(r).padStart(2, '0')}s` : `${r}s`;
    }

    function updateProgressUi(st, fallbackTotal) {
      const box = f('progressBox');
      if (!box) return;
      box.style.display = '';
      const pct = Math.max(0, Math.min(100, Number(st?.percent || 0)));
      const completed = Number(st?.completed || 0);
      const total = Number(st?.total || fallbackTotal || 0);
      const imported = Number(st?.imported || 0);
      const errs = Number(st?.errors || 0);
      const elapsed = Number(st?.elapsed_sec || 0);
      f('progMsg').textContent = st?.message || TEXT.applying;
      f('progPct').textContent = `${pct}%`;
      f('progFill').style.width = `${Math.max(pct, st?.phase === 'planning' ? 4 : pct)}%`;

      const leftParts = [];
      if (total > 0) leftParts.push(`${completed.toLocaleString()} / ${total.toLocaleString()} photos`);
      else if (imported > 0) leftParts.push(`${imported.toLocaleString()} imported`);
      if (errs > 0) leftParts.push(`${errs} error${errs === 1 ? '' : 's'}`);

      const rightParts = [];
      if (elapsed >= 1) rightParts.push(`${fmtDuration(elapsed)} elapsed`);
      if (total > 0 && completed >= 5 && completed < total && elapsed >= 1.5) {
        const rate = completed / elapsed;
        const eta = (total - completed) / rate;
        if (Number.isFinite(eta) && eta >= 1) rightParts.push(`~${fmtDuration(eta)} left`);
      }
      f('progMeta').innerHTML = `<span>${escapeHtml(leftParts.join(' · ') || 'Preparing…')}</span><span>${escapeHtml(rightParts.join(' · '))}</span>`;
    }

    function startProgressPolling(api, fallbackTotal) {
      let stopped = false;
      updateProgressUi({ phase: 'planning', percent: 2, message: TEXT.applying, completed: 0, total: fallbackTotal }, fallbackTotal);
      if (!api?.get_icloud_photos_sync_progress) {
        return () => { stopped = true; };
      }
      let inflight = false;
      const tick = async () => {
        if (stopped || inflight) return;
        inflight = true;
        try {
          const st = await api.get_icloud_photos_sync_progress();
          if (!stopped && st && st.success) {
            updateProgressUi(st, fallbackTotal);
          }
        } catch (_e) {
          // ignore transient bridge poll error
        } finally {
          inflight = false;
        }
      };
      const id = window.setInterval(tick, 250);
      tick();
      return () => {
        stopped = true;
        window.clearInterval(id);
      };
    }

    return { dlg, f, elFormat, elScope, elPrune, elTwoWay, elAlbumMode, elCustomAlbum, startProgressPolling };
  }

  async function open(folderPath, onAfterApply) {
    const api = window.pywebview?.api;
    if (!api?.preview_icloud_photos_sync || !api?.apply_icloud_photos_sync) {
      showToast(TEXT.desktopOnly, 4000);
      return;
    }

    let cfg = {
      format_mode: 'prefer_arw',
      export_scope: 'kept',
      prune_rejects: true,
      two_way: true,
      album_mode: 'folder',
      custom_album: '',
    };
    try {
      const status = await api.get_icloud_photos_status();
      if (status && status.supported === false) {
        showToast(TEXT.desktopOnly, 4000);
        return;
      }
      if (status && status.config) cfg = { ...cfg, ...status.config };
    } catch (e) {
      console.warn('[icloud-sync] status check failed', e);
    }

    const ui = buildDialog(folderPath, cfg);
    const { dlg, f, elFormat, elScope, elPrune, elTwoWay, elAlbumMode, elCustomAlbum, startProgressPolling } = ui;
    let previewSeq = 0;
    let lastPlanImportTotal = 0;
    let isSyncing = false;
    dlg.addEventListener('cancel', (ev) => { if (isSyncing) ev.preventDefault(); });

    const currentOptions = () => ({
      format_mode: elFormat.value,
      export_scope: elScope.value,
      prune_rejects: Boolean(elPrune.checked),
      two_way: Boolean(elTwoWay.checked),
      album_mode: elAlbumMode.value,
      custom_album: elCustomAlbum.value.trim(),
      save_settings: true,
    });

    async function runPreview() {
      const seq = ++previewSeq;
      f('apply').disabled = true;
      f('previewBox').innerHTML = `<div style="font-size:13px;opacity:0.75;">${escapeHtml(TEXT.previewLoading)}</div>`;
      let plan;
      try {
        plan = await api.preview_icloud_photos_sync(folderPath, currentOptions());
      } catch (e) {
        plan = { success: false, error: String(e) };
      }
      if (seq !== previewSeq) return;
      lastPlanImportTotal = Number(plan?.counts?.to_import || 0);
      f('previewBox').innerHTML = renderPreviewHtml(plan);
      f('apply').disabled = !(plan && plan.success && plan.has_changes);
    }

    const onConfigChange = () => {
      elCustomAlbum.style.display = elAlbumMode.value === 'custom' ? '' : 'none';
      runPreview();
    };
    elFormat.addEventListener('change', onConfigChange);
    elScope.addEventListener('change', onConfigChange);
    elPrune.addEventListener('change', onConfigChange);
    elTwoWay.addEventListener('change', onConfigChange);
    elAlbumMode.addEventListener('change', onConfigChange);
    elCustomAlbum.addEventListener('change', onConfigChange);
    f('refresh').addEventListener('click', runPreview);
    f('cancel').addEventListener('click', () => dlg.close());

    f('apply').addEventListener('click', async () => {
      const opts = currentOptions();
      isSyncing = true;
      dlg.querySelectorAll('button, input, select').forEach((el) => { el.disabled = true; });
      f('apply').textContent = TEXT.applying;
      const stopPoll = startProgressPolling(api, lastPlanImportTotal);
      let res;
      try {
        res = await api.apply_icloud_photos_sync(folderPath, opts);
      } catch (e) {
        res = { success: false, error: String(e) };
      } finally {
        stopPoll();
        isSyncing = false;
      }
      dlg.close();
      showToast(formatSummaryToast(res), 8000);
      if (res && res.kestrel_changed && typeof onAfterApply === 'function') {
        try { onAfterApply(); } catch (e) { console.error('[icloud-sync] refresh callback', e); }
      }
    });

    dlg.addEventListener('close', () => dlg.remove());
    document.body.append(dlg);
    dlg.showModal();
    runPreview();
  }

  function formatBatchSummaryToast(res) {
    if (!res || (!res.success && !res.imported && !res.pruned_from_icloud && !res.rejected_in_kestrel && !res.favorites_to_icloud && !res.favorites_to_kestrel)) {
      return fill(TEXT.syncFailed, { error: (res && res.error) || T('unknown error') });
    }
    const parts = [];
    if (res.synced_folders) parts.push(T('{n} folder(s)', { n: res.synced_folders }));
    if (res.imported) parts.push(T('{n} imported', { n: res.imported }));
    if (res.pruned_from_icloud) parts.push(T('{n} pruned from Photos', { n: res.pruned_from_icloud }));
    if (res.rejected_in_kestrel) parts.push(T('{n} rejected in Kestrel', { n: res.rejected_in_kestrel }));
    if (res.favorites_to_icloud) parts.push(T('{n} favorites → Photos', { n: res.favorites_to_icloud }));
    if (res.favorites_to_kestrel) parts.push(T('{n} favorites → Kestrel', { n: res.favorites_to_kestrel }));
    const skippedN = Array.isArray(res.skipped_folders) ? res.skipped_folders.length : 0;
    if (skippedN) parts.push(T('{n} unfinished skipped', { n: skippedN }));
    const suffix = res.error ? ` (${res.error})` : '';
    return `${TEXT.syncDone}: ${parts.join(', ')}.${suffix}`;
  }

  function renderBatchPreviewHtml(plan) {
    if (!plan) return '';
    if (!plan.success) {
      return `<div style="color:var(--danger,#e55353);font-size:13px;">${escapeHtml(plan.error || 'Preview failed')}</div>`;
    }
    const t = plan.totals || {};
    const folders = Array.isArray(plan.folders) ? plan.folders : [];
    const skipped = Array.isArray(plan.skipped_folders) ? plan.skipped_folders : [];

    let html = '';
    if (!t.eligible_folders) {
      html += `<div style="font-size:13px;color:var(--warning,#eab308);font-weight:600;">No fully-analyzed folders found in workspace.</div>`;
    } else if (!plan.has_changes) {
      html += `<div style="font-size:13px;color:var(--success,#4ec97b);font-weight:600;">✓ All ${t.eligible_folders} fully-analyzed folder(s) are already in sync (${t.already_in_sync || 0} photos matched).</div>`;
    } else {
      const summaryParts = [];
      if (t.to_import) summaryParts.push(`<span style="color:var(--accent,#5b9cf6);font-weight:600;">↑ ${t.to_import} import</span>`);
      if (t.to_prune_from_icloud) summaryParts.push(`<span style="color:var(--danger,#e55353);font-weight:600;">✕ ${t.to_prune_from_icloud} prune from Photos</span>`);
      if (t.to_reject_in_kestrel) summaryParts.push(`<span style="color:var(--danger,#e55353);font-weight:600;">↓ ${t.to_reject_in_kestrel} reject in Kestrel</span>`);
      if (t.favorites_to_icloud) summaryParts.push(`♥ ${t.favorites_to_icloud} → Photos`);
      if (t.favorites_to_kestrel) summaryParts.push(`♥ ${t.favorites_to_kestrel} → Kestrel`);
      html += `<div style="font-size:13px;margin-bottom:8px;">${summaryParts.join(' &nbsp;·&nbsp; ')}</div>`;

      const changed = folders.filter((f) => f.has_changes);
      const listHtml = changed.map((f, idx) => {
        const c = f.counts || {};
        const badges = [];
        if (c.to_import) badges.push(`↑${c.to_import}`);
        if (c.to_prune_from_icloud) badges.push(`✕${c.to_prune_from_icloud}`);
        if (c.to_reject_in_kestrel) badges.push(`↓${c.to_reject_in_kestrel}`);
        if (c.favorites_to_icloud) badges.push(`♥↑${c.favorites_to_icloud}`);
        if (c.favorites_to_kestrel) badges.push(`♥↓${c.favorites_to_kestrel}`);
        return `
          <label style="display:flex;align-items:center;gap:8px;padding:4px 0;font-size:12px;cursor:pointer;">
            <input type="checkbox" class="ic-batch-folder-cb" data-idx="${idx}" data-path="${escapeHtml(f.folder_path)}" checked />
            <span style="flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;" title="${escapeHtml(f.folder_path)}">${escapeHtml(f.folder_name || baseName(f.folder_path))}</span>
            <span style="opacity:0.85;font-variant-numeric:tabular-nums;">${escapeHtml(badges.join(' '))}</span>
          </label>`;
      }).join('');
      html += `
        <div style="max-height:190px;overflow-y:auto;padding:4px 6px;border-radius:6px;background:rgba(255,255,255,0.03);border:1px solid rgba(255,255,255,0.08);">
          ${listHtml}
        </div>`;
    }

    const metaParts = [];
    if (t.eligible_folders) metaParts.push(`${t.eligible_folders} fully-analyzed folder(s)`);
    if (t.already_in_sync) metaParts.push(`${t.already_in_sync} already in sync`);
    if (t.skipped_paired_jpegs) metaParts.push(`${t.skipped_paired_jpegs} paired JPEG(s) skipped`);
    if (metaParts.length) {
      html += `<div style="margin-top:6px;font-size:12px;opacity:0.75;">${escapeHtml(metaParts.join(' · '))}</div>`;
    }

    if (skipped.length) {
      const skipRows = skipped.slice(0, 30).map((s) =>
        `${escapeHtml(s.folder_name || baseName(s.folder_path))}: ${escapeHtml(s.reason)}`
      ).join('<br />');
      const more = skipped.length > 30 ? `<br />(+${skipped.length - 30} more)` : '';
      html += `
        <details style="margin-top:8px;padding:6px 8px;border-radius:6px;background:rgba(255,255,255,0.03);border:1px solid rgba(255,255,255,0.08);">
          <summary style="cursor:pointer;font-size:12px;opacity:0.85;">Skipped ${skipped.length} folder(s) not fully analyzed</summary>
          <div style="margin-top:6px;font-size:11.5px;opacity:0.75;max-height:110px;overflow-y:auto;">${skipRows}${more}</div>
        </details>`;
    }
    return html;
  }

  async function openBatch(folderPaths, onAfterApply) {
    const api = window.pywebview?.api;
    if (!api?.preview_icloud_photos_sync_batch || !api?.apply_icloud_photos_sync_batch) {
      showToast(TEXT.desktopOnly, 4000);
      return;
    }
    const paths = Array.isArray(folderPaths) ? folderPaths.filter(Boolean) : [];
    if (!paths.length) {
      showToast(T('No folders loaded in workspace yet.'), 4000);
      return;
    }

    let cfg = {
      format_mode: 'prefer_arw',
      export_scope: 'kept',
      prune_rejects: true,
      two_way: true,
      album_mode: 'folder',
      custom_album: '',
    };
    try {
      const status = await api.get_icloud_photos_status();
      if (status && status.supported === false) {
        showToast(TEXT.desktopOnly, 4000);
        return;
      }
      if (status && status.config) cfg = { ...cfg, ...status.config };
    } catch (e) {
      console.warn('[icloud-sync] status check failed', e);
    }

    const ui = buildDialog(`${paths.length} workspace folders`, cfg);
    const { dlg, f, elFormat, elScope, elPrune, elTwoWay, elAlbumMode, elCustomAlbum, startProgressPolling } = ui;
    dlg.querySelector('#icloudSyncTitle').textContent = T('Sync workspace with iCloud Photos');
    f('subtitle').textContent = T('Two-way sync for all fully-analyzed folders in your workspace ({n} checked). Unfinished folders are automatically skipped.', { n: paths.length });
    const folderOpt = elAlbumMode.querySelector('option[value="folder"]');
    if (folderOpt) folderOpt.textContent = T('Each folder’s name');

    let previewSeq = 0;
    let lastPlanImportTotal = 0;
    let isSyncing = false;
    dlg.addEventListener('cancel', (ev) => { if (isSyncing) ev.preventDefault(); });

    const currentOptions = () => ({
      format_mode: elFormat.value,
      export_scope: elScope.value,
      prune_rejects: Boolean(elPrune.checked),
      two_way: Boolean(elTwoWay.checked),
      album_mode: elAlbumMode.value,
      custom_album: elCustomAlbum.value.trim(),
      save_settings: true,
    });

    const selectedFolderPaths = () => {
      const cbs = Array.from(dlg.querySelectorAll('.ic-batch-folder-cb'));
      if (!cbs.length) return [];
      return cbs.filter((cb) => cb.checked).map((cb) => cb.dataset.path).filter(Boolean);
    };

    const syncApplyEnabled = (planOk) => {
      f('apply').disabled = !(planOk && selectedFolderPaths().length > 0);
    };

    async function runPreview() {
      const seq = ++previewSeq;
      f('apply').disabled = true;
      f('previewBox').innerHTML = `<div style="font-size:13px;opacity:0.75;">${escapeHtml(TEXT.previewLoading)}</div>`;
      let plan;
      try {
        plan = await api.preview_icloud_photos_sync_batch(paths, currentOptions());
      } catch (e) {
        plan = { success: false, error: String(e) };
      }
      if (seq !== previewSeq) return;
      lastPlanImportTotal = Number(plan?.totals?.to_import || 0);
      f('previewBox').innerHTML = renderBatchPreviewHtml(plan);
      const ok = Boolean(plan && plan.success && plan.has_changes);
      dlg.querySelectorAll('.ic-batch-folder-cb').forEach((cb) => {
        cb.addEventListener('change', () => syncApplyEnabled(ok));
      });
      syncApplyEnabled(ok);
    }

    const onConfigChange = () => {
      elCustomAlbum.style.display = elAlbumMode.value === 'custom' ? '' : 'none';
      runPreview();
    };
    elFormat.addEventListener('change', onConfigChange);
    elScope.addEventListener('change', onConfigChange);
    elPrune.addEventListener('change', onConfigChange);
    elTwoWay.addEventListener('change', onConfigChange);
    elAlbumMode.addEventListener('change', onConfigChange);
    elCustomAlbum.addEventListener('change', onConfigChange);
    f('refresh').addEventListener('click', runPreview);
    f('cancel').addEventListener('click', () => dlg.close());

    f('apply').addEventListener('click', async () => {
      const chosen = selectedFolderPaths();
      if (!chosen.length) return;
      const opts = currentOptions();
      isSyncing = true;
      dlg.querySelectorAll('button, input, select').forEach((el) => { el.disabled = true; });
      f('apply').textContent = TEXT.applying;
      const stopPoll = startProgressPolling(api, lastPlanImportTotal);
      let res;
      try {
        res = await api.apply_icloud_photos_sync_batch(chosen, opts);
      } catch (e) {
        res = { success: false, error: String(e) };
      } finally {
        stopPoll();
        isSyncing = false;
      }
      dlg.close();
      showToast(formatBatchSummaryToast(res), 9000);
      if (res && res.kestrel_changed && typeof onAfterApply === 'function') {
        try { onAfterApply(); } catch (e) { console.error('[icloud-sync] refresh callback', e); }
      }
    });

    dlg.addEventListener('close', () => dlg.remove());
    document.body.append(dlg);
    dlg.showModal();
    runPreview();
  }

  window.KestrelICloudPhotosSync = {
    open,
    openBatch,
    formatSummaryToast,
    formatBatchSummaryToast,
    renderPreviewHtml,
    renderBatchPreviewHtml,
    TEXT,
  };
})();
