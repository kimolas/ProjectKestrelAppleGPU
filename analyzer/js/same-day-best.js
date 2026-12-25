// Same-day best bird alert: while viewing a bird in Cull mode or the Scene
// Viewer, checks whether another scene from the same capture date already has
// a high-quality photo (>= configurable threshold, default 0.85) of the same
// species. Clicking the badge opens a quick preview of those other scenes (with
// one-click jump and an inline threshold selector).
(function () {
  'use strict';

  const SETTING_KEY = 'same_day_best_threshold';
  const DEFAULT_THRESHOLD = 0.85;
  const THRESHOLD_OPTIONS = [0, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95];
  const MAX_POPOVER_SCENES = 6;

  const TEXT = {
    keptOne: (q) => T('{q} kept elsewhere today', { q }),
    keptMany: (q, n) => T('{q} kept elsewhere today ({n} scenes)', { q, n }),
    otherOne: (q) => T('{q} in another scene today', { q }),
    otherMany: (q, n) => T('{q} in {n} other scenes today', { q, n }),
    tipSummary: (sp, date, count, scenes, q, thr) =>
      T('{species} on {date}: {photos} ≥ {thr} across {scenes} (best {q}). Click to preview or jump.', {
        species: sp,
        date,
        photos: T.n(count, '{n} photo', '{n} photos'),
        thr,
        scenes: T.n(scenes, '{n} other scene', '{n} other scenes'),
        q,
      }),
    popTitle: (sp) => T('{species} elsewhere today', { species: sp }),
    popPhotos: (n, thr) => T.n(n, '{n} photo ≥ {thr}', '{n} photos ≥ {thr}', { thr }),
    statusFav: T('Favorite'),
    statusAccepted: T('Accepted'),
    statusUnreviewed: T('Unreviewed'),
    minQuality: T('Min quality'),
    off: T('Off'),
    defaultOpt: (v) => T('{v} (default)', { v }),
    settingsLabel: T('Same-day best bird alert'),
    settingsHint: T('Show a badge while culling or viewing a scene when another scene from the same date already has a high-quality photo of the same species. Set to Off to hide.'),
    jumpOtherFolder: (folder, fn) => T('In another folder ({folder}): {file}', { folder, file: fn }),
    thresholdAria: T('Minimum quality threshold for same-day best bird alert'),
    closeAria: T('Close'),
  };

  let _popover = null;
  let _popAnchor = null;
  let _docClickBound = null;

  // ── Threshold setting ──────────────────────────────────────────────────────

  function normalizeThreshold(raw) {
    if (raw === null || raw === undefined || raw === '' || typeof raw === 'boolean') return DEFAULT_THRESHOLD;
    if (typeof raw === 'string' && raw.trim().toLowerCase() === 'off') return 0;
    const n = Number(raw);
    if (!Number.isFinite(n) || n < 0 || n > 1) return DEFAULT_THRESHOLD;
    return Math.round(n * 100) / 100;
  }

  function getThreshold() {
    if (typeof getSetting !== 'function') return DEFAULT_THRESHOLD;
    return normalizeThreshold(getSetting(SETTING_KEY, DEFAULT_THRESHOLD));
  }

  function setThreshold(val) {
    const clean = normalizeThreshold(val);
    if (typeof mergeSetting === 'function') {
      try { mergeSetting(SETTING_KEY, clean); } catch (e) { console.warn('[same-day-best] save failed', e); }
    } else if (typeof loadSettings === 'function' && typeof saveSettings === 'function') {
      try { const s = loadSettings(); s[SETTING_KEY] = clean; saveSettings(s); } catch (e) { console.warn('[same-day-best] save failed', e); }
    }
    return clean;
  }

  // ── Pure helpers (date, species, scene identity, quality) ──────────────────

  function _pad2(n) { return n < 10 ? '0' + n : String(n); }

  function _localYmd(ms) {
    const d = new Date(ms);
    if (!Number.isFinite(d.getTime())) return null;
    return `${d.getFullYear()}-${_pad2(d.getMonth() + 1)}-${_pad2(d.getDate())}`;
  }

  /**
   * Local calendar date 'YYYY-MM-DD' for a photo row, or null when unknown.
   * Reads `capture_time` first (avoiding UTC shifts on timezone-less strings),
   * then falls back to an ISO date in the folder basename when `capture_time`
   * is missing.
   */
  function rowDateKey(row) {
    if (!row || typeof row !== 'object') return null;
    const raw = row.capture_time == null ? '' : String(row.capture_time).trim();
    const cacheSig = raw + '\0' + String(row.__rootPath || '');
    if (row.__sdbDateSig === cacheSig) return row.__sdbDateKey;

    let key = null;
    if (raw) {
      // Timezone-less ISO or EXIF timestamp: take the literal calendar date so
      // date-only strings like "2025-05-24" never shift back a day in UTC-N.
      const hasTz = /(?:Z|[+-]\d{2}:?\d{2})$/i.test(raw);
      if (!hasTz) {
        const m = /^(\d{4})[-:](\d{2})[-:](\d{2})(?:$|[T\s])/.exec(raw);
        if (m) {
          const mo = Number(m[2]), da = Number(m[3]);
          if (mo >= 1 && mo <= 12 && da >= 1 && da <= 31) key = `${m[1]}-${m[2]}-${m[3]}`;
        }
      }
      if (!key) {
        const normalized = raw.replace(/^(\d{4}):(\d{2}):(\d{2})/, '$1-$2-$3');
        const ms = typeof parseCaptureTimeMs === 'function'
          ? parseCaptureTimeMs(normalized)
          : new Date(normalized.replace(' ', 'T')).getTime();
        if (Number.isFinite(ms)) key = _localYmd(ms);
      }
    }
    if (!key && row.__rootPath) {
      const base = String(row.__rootPath).replace(/[\\/]+$/, '').split(/[\\/]/).pop() || '';
      const fm = /(?:^|[^0-9])(\d{4}-\d{2}-\d{2})(?:$|[^0-9])/.exec(base);
      if (fm) {
        const mo = Number(fm[1].slice(5, 7)), da = Number(fm[1].slice(8, 10));
        if (mo >= 1 && mo <= 12 && da >= 1 && da <= 31) key = fm[1];
      }
    }
    row.__sdbDateSig = cacheSig;
    row.__sdbDateKey = key;
    return key;
  }

  function sceneKeyOf(row) {
    if (!row) return '';
    return `${String(row.__rootPath || '')}\0${String(row.scene_count ?? '')}`;
  }

  function _meaningfulSpecies(name) {
    const s = String(name == null ? '' : name).trim();
    if (!s) return false;
    if (typeof _isMeaningfulSpeciesLabel === 'function') return _isMeaningfulSpeciesLabel(s);
    const low = s.toLowerCase();
    return low !== 'unknown' && low !== 'none' && low !== 'n/a' && low !== 'no bird' && low !== 'no bird found';
  }

  function _isHiddenWildlife(row, name) {
    return typeof isHiddenWildlifeLabel === 'function' ? !!isHiddenWildlifeLabel(row, name) : false;
  }

  function _reviewedForRow(row, scenedataMap) {
    if (!row || !scenedataMap || !window.KestrelReviewedTags) return null;
    const sd = scenedataMap[row.__rootPath || ''];
    if (!sd || !sd.scenes) return null;
    return window.KestrelReviewedTags.reviewedTagsForScene(sd.scenes, row.scene_count);
  }

  function _resolveSpeciesName(rawSpecies, row, scenedataMap) {
    let sp = String(rawSpecies == null ? '' : rawSpecies).trim();
    const reviewed = _reviewedForRow(row, scenedataMap);
    if (reviewed && window.KestrelReviewedTags) {
      sp = window.KestrelReviewedTags.resolveTag(sp, reviewed.species);
    }
    if (!_meaningfulSpecies(sp) || _isHiddenWildlife(row, sp)) return '';
    return sp;
  }

  function _cropsOf(row) {
    if (!row) return [];
    if (typeof getRowCropRecords === 'function') {
      try { return getRowCropRecords(row) || []; } catch (_) { return []; }
    }
    if (row.crops_json) {
      try {
        const arr = JSON.parse(row.crops_json);
        return Array.isArray(arr) ? arr : [];
      } catch (_) { return []; }
    }
    return [];
  }

  function _defaultQualityOf(row, crop) {
    const raw = crop && crop.quality != null && crop.quality !== '' ? crop.quality : row?.quality;
    const n = typeof parseNumber === 'function' ? parseNumber(raw) : Number(raw);
    return Number.isFinite(n) ? n : Number.NaN;
  }

  function _originOf(row) {
    if (typeof normalizeCullOrigin === 'function') return normalizeCullOrigin(row);
    return String(row?.culled_origin || '').trim().toLowerCase();
  }

  function _defaultIsRejected(row) {
    if (!row || row.__moved) return true;
    if (row.culled !== 'reject') return false;
    const origin = _originOf(row);
    return origin === 'manual' || origin === 'verified';
  }

  function _defaultIsFav(row) {
    if (!row) return false;
    if (window.KestrelFavorites && typeof window.KestrelFavorites.isFavorite === 'function') {
      return !!window.KestrelFavorites.isFavorite(row);
    }
    return !!(row.favorite === true || row.favorite === 'true' || row.favorite === '1' || row.best === true || row.best === 'true');
  }

  function _defaultIsKept(row) {
    if (!row) return false;
    if (_defaultIsFav(row)) return true;
    if (row.culled !== 'accept') return false;
    const origin = _originOf(row);
    return origin === 'manual' || origin === 'verified';
  }

  function _rowTimeMs(row) {
    const raw = row?.capture_time;
    if (!raw) return Infinity;
    const ms = typeof parseCaptureTimeMs === 'function' ? parseCaptureTimeMs(raw) : new Date(String(raw).replace(' ', 'T')).getTime();
    return Number.isFinite(ms) ? ms : Infinity;
  }

  /**
   * Resolve the target bird species for the currently viewed photo/crop.
   * Falls back to `fallbackSpecies` when the selected frame has no bird.
   */
  function resolveTargetSpecies(row, activeCrop, fallbackSpecies, scenedataMap) {
    if (row) {
      const base = activeCrop?.species || row.species || '';
      const resolved = _resolveSpeciesName(base, row, scenedataMap);
      if (resolved) return resolved;
      // If activeCrop wasn't passed, try the primary crop if present.
      if (!activeCrop) {
        const crops = _cropsOf(row);
        if (crops.length) {
          const idx = typeof getRowPrimaryCropIndex === 'function' ? getRowPrimaryCropIndex(row, crops) : 0;
          const prim = crops[idx] || crops[0];
          const pRes = _resolveSpeciesName(prim?.species || '', row, scenedataMap);
          if (pRes) return pRes;
        }
      }
    }
    const fb = String(fallbackSpecies == null ? '' : fallbackSpecies).trim();
    return _meaningfulSpecies(fb) ? fb : '';
  }

  /**
   * Find the highest-quality matching crop (or whole row) on `cand` for
   * `targetNorm` meeting `threshold`. Returns `{ quality, crop, cropPath }` or null.
   */
  function _bestMatchOnRow(cand, targetNorm, threshold, scenedataMap, qualityOf) {
    const crops = _cropsOf(cand);
    if (crops.length) {
      let best = null;
      for (const c of crops) {
        const sp = _resolveSpeciesName(c?.species || '', cand, scenedataMap);
        if (!sp || sp.toLowerCase() !== targetNorm) continue;
        const q = qualityOf(cand, c);
        if (!(q >= threshold)) continue;
        if (!best || q > best.quality) {
          best = { quality: q, crop: c, cropPath: c.crop_path || cand.crop_path || cand.export_path || '' };
        }
      }
      if (best) return best;
      // Fallback: if the scene was manually reviewed to a single species and
      // crops had blank species fields, `_resolveSpeciesName` above already
      // resolved each crop to that single reviewed species, so no extra check
      // is needed.
      return null;
    }
    const sp = _resolveSpeciesName(cand.species || '', cand, scenedataMap);
    if (!sp || sp.toLowerCase() !== targetNorm) return null;
    const q = qualityOf(cand, null);
    if (!(q >= threshold)) return null;
    return { quality: q, crop: null, cropPath: cand.crop_path || cand.export_path || '' };
  }

  /**
   * Search `allRows` for non-rejected photos of the same species taken on the
   * same calendar date in a DIFFERENT scene with quality >= `threshold`.
   *
   * Returns null when disabled, date/species unknown, or no other scene qualifies.
   */
  function findSameDayBest(row, opts = {}) {
    if (!row) return null;
    const threshold = opts.threshold !== undefined ? normalizeThreshold(opts.threshold) : getThreshold();
    if (!(threshold > 0)) return null;

    const targetDate = rowDateKey(row);
    if (!targetDate) return null;

    const scenedataMap = opts.scenedataMap !== undefined
      ? opts.scenedataMap
      : (typeof _scenedata !== 'undefined' ? _scenedata : null);

    const targetSpecies = resolveTargetSpecies(row, opts.activeCrop || null, opts.fallbackSpecies || '', scenedataMap);
    if (!targetSpecies) return null;
    const targetNorm = targetSpecies.toLowerCase();

    const allRows = opts.allRows !== undefined
      ? opts.allRows
      : (typeof rows !== 'undefined' && Array.isArray(rows) ? rows : []);
    if (!allRows.length) return null;

    const qualityOf = typeof opts.qualityOf === 'function' ? opts.qualityOf : _defaultQualityOf;
    const isRejected = typeof opts.isRejected === 'function' ? opts.isRejected : _defaultIsRejected;
    const isKept = typeof opts.isKept === 'function' ? opts.isKept : _defaultIsKept;
    const isFav = typeof opts.isFav === 'function' ? opts.isFav : _defaultIsFav;

    const curSceneKey = sceneKeyOf(row);
    const curSet = new Set(opts.currentSceneRows || []);
    curSet.add(row);

    const byScene = new Map();
    let totalPhotos = 0;

    for (const cand of allRows) {
      if (!cand || curSet.has(cand)) continue;
      const sk = sceneKeyOf(cand);
      if (sk === curSceneKey) continue;
      if (rowDateKey(cand) !== targetDate) continue;
      if (isRejected(cand)) continue;

      const hit = _bestMatchOnRow(cand, targetNorm, threshold, scenedataMap, qualityOf);
      if (!hit) continue;

      totalPhotos += 1;
      const kept = !!isKept(cand);
      const fav = !!isFav(cand);
      const tMs = _rowTimeMs(cand);

      let entry = byScene.get(sk);
      if (!entry) {
        entry = {
          sceneKey: sk,
          rootPath: cand.__rootPath || '',
          sceneId: String(cand.scene_count ?? ''),
          bestRow: cand,
          bestCrop: hit.crop,
          bestQuality: hit.quality,
          bestCropPath: hit.cropPath,
          count: 1,
          keptCount: kept ? 1 : 0,
          favCount: fav ? 1 : 0,
          anyKept: kept,
          anyFav: fav,
          timeMs: tMs,
        };
        byScene.set(sk, entry);
      } else {
        entry.count += 1;
        if (kept) { entry.keptCount += 1; entry.anyKept = true; }
        if (fav) { entry.favCount += 1; entry.anyFav = true; }
        if (tMs < entry.timeMs) entry.timeMs = tMs;
        if (hit.quality > entry.bestQuality || (hit.quality === entry.bestQuality && kept && !isKept(entry.bestRow))) {
          entry.bestRow = cand;
          entry.bestCrop = hit.crop;
          entry.bestQuality = hit.quality;
          entry.bestCropPath = hit.cropPath;
        }
      }
    }

    if (!byScene.size) return null;

    const scenes = [...byScene.values()].sort((a, b) =>
      (b.bestQuality - a.bestQuality)
      || (Number(b.anyFav) - Number(a.anyFav))
      || (Number(b.anyKept) - Number(a.anyKept))
      || (a.timeMs - b.timeMs)
    );

    return {
      species: targetSpecies,
      date: targetDate,
      threshold,
      bestQuality: scenes[0].bestQuality,
      bestRow: scenes[0].bestRow,
      bestCropPath: scenes[0].bestCropPath,
      sceneCount: scenes.length,
      photoCount: totalPhotos,
      anyKept: scenes.some(s => s.anyKept),
      anyFav: scenes.some(s => s.anyFav),
      keptSceneCount: scenes.filter(s => s.anyKept).length,
      scenes,
    };
  }

  // ── Badge + preview popover UI ─────────────────────────────────────────────

  function _formatTime(ms) {
    if (!Number.isFinite(ms)) return '';
    try {
      return new Date(ms).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
    } catch (_) { return ''; }
  }

  function _folderName(root) {
    if (!root) return '';
    if (typeof folderBaseName === 'function') return folderBaseName(root);
    return String(root).replace(/[\\/]+$/, '').split(/[\\/]/).pop() || root;
  }

  function closePopover() {
    if (!_popover) return false;
    _popover.remove();
    _popover = null;
    _popAnchor = null;
    if (_docClickBound) {
      document.removeEventListener('mousedown', _docClickBound, true);
      _docClickBound = null;
    }
    return true;
  }

  function _positionPopover(pop, anchor) {
    if (!anchor?.getBoundingClientRect) return;
    const r = anchor.getBoundingClientRect();
    const w = 340;
    const vw = typeof window !== 'undefined' && window.innerWidth ? window.innerWidth : 1280;
    const vh = typeof window !== 'undefined' && window.innerHeight ? window.innerHeight : 800;
    const left = Math.max(12, Math.min(r.left, vw - w - 12));
    const top = Math.min(r.bottom + 6, Math.max(12, vh - 260));
    pop.style.left = `${Math.round(left)}px`;
    pop.style.top = `${Math.round(top)}px`;
  }

  function _openPopover(anchor, result, opts) {
    if (_popover && _popAnchor === anchor) { closePopover(); return; }
    closePopover();
    const portal = opts.portal || anchor.closest?.('dialog, #cullMode') || document.body;
    const pop = document.createElement('div');
    pop.className = 'sdb-pop';
    pop.setAttribute('role', 'dialog');

    const head = document.createElement('div');
    head.className = 'sdb-pop-head';
    const titleWrap = document.createElement('div');
    titleWrap.className = 'sdb-pop-titlewrap';
    const title = document.createElement('div');
    title.className = 'sdb-pop-title';
    const displaySpecies = typeof T === 'function' && T.species ? T.species(result.species) : result.species;
    title.textContent = TEXT.popTitle(displaySpecies);
    const sub = document.createElement('div');
    sub.className = 'sdb-pop-sub';
    sub.textContent = result.date;
    titleWrap.append(title, sub);
    const closeBtn = document.createElement('button');
    closeBtn.type = 'button';
    closeBtn.className = 'k-btn--quiet k-btn--icon sdb-pop-close';
    closeBtn.setAttribute('aria-label', TEXT.closeAria);
    closeBtn.textContent = '✕';
    closeBtn.addEventListener('click', (ev) => { ev.stopPropagation(); closePopover(); });
    head.append(titleWrap, closeBtn);
    pop.appendChild(head);

    const list = document.createElement('div');
    list.className = 'sdb-pop-list';
    const curRoot = opts.currentRoot || result.bestRow?.__rootPath || '';
    const thrStr = result.threshold.toFixed(2);
    for (const sc of result.scenes.slice(0, MAX_POPOVER_SCENES)) {
      const item = document.createElement('button');
      item.type = 'button';
      item.className = 'sdb-item';

      const img = document.createElement('img');
      img.className = 'sdb-thumb';
      img.alt = '';
      if (typeof lazyLoadImg === 'function' && typeof getBlobUrlForPath === 'function' && sc.bestCropPath) {
        lazyLoadImg(img, () => getBlobUrlForPath(sc.bestCropPath, sc.rootPath));
      }
      item.appendChild(img);

      const meta = document.createElement('div');
      meta.className = 'sdb-item-meta';
      const l1 = document.createElement('div');
      l1.className = 'sdb-item-l1';
      const qSpan = document.createElement('span');
      qSpan.className = 'sdb-item-q';
      qSpan.textContent = sc.bestQuality.toFixed(2);
      l1.appendChild(qSpan);

      const badge = document.createElement('span');
      if (sc.anyFav) {
        badge.className = 'sdb-item-st is-fav';
        badge.textContent = TEXT.statusFav;
      } else if (sc.anyKept) {
        badge.className = 'sdb-item-st is-kept';
        badge.textContent = TEXT.statusAccepted;
      } else {
        badge.className = 'sdb-item-st';
        badge.textContent = TEXT.statusUnreviewed;
      }
      l1.appendChild(badge);

      const tStr = _formatTime(sc.timeMs);
      if (tStr) {
        const ts = document.createElement('span');
        ts.className = 'sdb-item-time';
        ts.textContent = tStr;
        l1.appendChild(ts);
      }

      const l2 = document.createElement('div');
      l2.className = 'sdb-item-l2';
      let line2 = TEXT.popPhotos(sc.count, thrStr);
      if (sc.rootPath && curRoot && sc.rootPath !== curRoot) {
        line2 += ` · ${_folderName(sc.rootPath)}`;
      } else if (sc.bestRow?.filename) {
        line2 += ` · ${sc.bestRow.filename}`;
      }
      l2.textContent = line2;

      meta.append(l1, l2);
      item.appendChild(meta);

      item.addEventListener('click', (ev) => {
        ev.stopPropagation();
        closePopover();
        if (typeof opts.onJump === 'function') opts.onJump(sc);
      });
      list.appendChild(item);
    }
    pop.appendChild(list);

    const foot = document.createElement('div');
    foot.className = 'sdb-pop-foot';
    const lbl = document.createElement('label');
    lbl.className = 'sdb-thr-label';
    const span = document.createElement('span');
    span.textContent = TEXT.minQuality;
    const sel = document.createElement('select');
    sel.className = 'sdb-thr-select';
    sel.setAttribute('aria-label', TEXT.thresholdAria);
    _fillThresholdOptions(sel, result.threshold);
    sel.addEventListener('change', (ev) => {
      ev.stopPropagation();
      setThreshold(sel.value);
      sel.blur?.();
      closePopover();
      if (typeof opts.onThresholdChanged === 'function') opts.onThresholdChanged();
    });
    lbl.append(span, sel);
    foot.appendChild(lbl);
    pop.appendChild(foot);

    portal.appendChild(pop);
    _positionPopover(pop, anchor);
    _popover = pop;
    _popAnchor = anchor;

    _docClickBound = (ev) => {
      if (!_popover) return;
      if (_popover.contains(ev.target) || anchor.contains?.(ev.target)) return;
      closePopover();
    };
    document.addEventListener('mousedown', _docClickBound, true);
  }

  function _fillThresholdOptions(selectEl, currentVal) {
    selectEl.replaceChildren();
    const cur = normalizeThreshold(currentVal);
    const values = THRESHOLD_OPTIONS.includes(cur)
      ? THRESHOLD_OPTIONS
      : [...THRESHOLD_OPTIONS, cur].sort((a, b) => a - b);
    for (const v of values) {
      const opt = document.createElement('option');
      opt.value = String(v);
      if (v === 0) opt.textContent = TEXT.off;
      else if (v === DEFAULT_THRESHOLD) opt.textContent = TEXT.defaultOpt(v.toFixed(2));
      else opt.textContent = v.toFixed(2);
      selectEl.appendChild(opt);
    }
    selectEl.value = String(cur);
  }

  /**
   * Render (or hide) the same-day best indicator pill inside `host`.
   */
  function renderBadge(host, result, opts = {}) {
    if (!host) return null;
    if (_popover && _popAnchor && host.contains?.(_popAnchor)) closePopover();
    host.replaceChildren();
    if (!result) {
      host.hidden = true;
      return null;
    }
    host.hidden = false;
    const qStr = result.bestQuality.toFixed(2);
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'sdb-badge' + (result.anyKept ? ' is-kept' : '');
    const icon = result.anyKept ? '✓' : '★';
    const label = result.anyKept
      ? (result.sceneCount > 1 ? TEXT.keptMany(qStr, result.sceneCount) : TEXT.keptOne(qStr))
      : (result.sceneCount > 1 ? TEXT.otherMany(qStr, result.sceneCount) : TEXT.otherOne(qStr));
    btn.textContent = `${icon} ${label}`;
    const displaySpecies = typeof T === 'function' && T.species ? T.species(result.species) : result.species;
    btn.title = TEXT.tipSummary(displaySpecies, result.date, result.photoCount, result.sceneCount, qStr, result.threshold.toFixed(2));
    btn.addEventListener('click', (ev) => {
      ev.stopPropagation();
      _openPopover(btn, result, opts);
    });
    host.appendChild(btn);
    return btn;
  }

  // ── Settings row (injected into Settings → Star ratings) ───────────────────

  function addSettingsRow() {
    if (typeof document === 'undefined') return null;
    const existing = document.getElementById('settingsSameDayBestThreshold');
    if (existing) {
      _fillThresholdOptions(existing, getThreshold());
      return existing;
    }
    const anchor = document.getElementById('settingsOcclusionInfluence')?.closest('.k-row')
      || document.getElementById('ratingCustomEditor');
    if (!anchor) return null;
    const row = document.createElement('div');
    row.className = 'k-row';
    const lbl = document.createElement('label');
    lbl.className = 'k-row-label';
    lbl.htmlFor = 'settingsSameDayBestThreshold';
    lbl.textContent = TEXT.settingsLabel;
    const hint = document.createElement('span');
    hint.className = 'k-row-hint';
    hint.textContent = TEXT.settingsHint;
    lbl.appendChild(hint);
    const sel = document.createElement('select');
    sel.id = 'settingsSameDayBestThreshold';
    _fillThresholdOptions(sel, getThreshold());
    row.append(lbl, sel);
    anchor.after(row);
    return sel;
  }

  function readSettingFromDialog(existing = {}) {
    const sel = typeof document !== 'undefined' ? document.getElementById('settingsSameDayBestThreshold') : null;
    if (!sel) {
      return SETTING_KEY in existing ? { [SETTING_KEY]: normalizeThreshold(existing[SETTING_KEY]) } : {};
    }
    return { [SETTING_KEY]: normalizeThreshold(sel.value) };
  }

  window.KestrelSameDayBest = {
    SETTING_KEY,
    DEFAULT_THRESHOLD,
    THRESHOLD_OPTIONS,
    TEXT,
    normalizeThreshold,
    getThreshold,
    setThreshold,
    rowDateKey,
    sceneKeyOf,
    resolveTargetSpecies,
    findSameDayBest,
    renderBadge,
    closePopover,
    addSettingsRow,
    readSettingFromDialog,
  };
})();
