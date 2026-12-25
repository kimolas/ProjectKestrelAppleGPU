"""Unit tests for the same-day best bird indicator (js/same-day-best.js).

Covers:
1. Python settings sanitizer + SettingsBridgeMixin persistence for `same_day_best_threshold`.
2. Date extraction (`rowDateKey`), timezone-safety, EXIF formats, folder-name fallback.
3. Core matching (`findSameDayBest`): same-date/other-scene filtering, threshold boundary,
   multi-bird crop precision (no cross-species false positives), reviewed scene tag overrides,
   manual/verified reject exclusion, kept/favorite status detection, cross-folder same-day
   matching, no-bird frame fallback, hidden wildlife filtering.
4. Badge rendering, popover preview/jump, inline threshold persistence, and Settings row injection.
5. Full Cull Mode integration: badge display, click-to-jump, live update on accept/reject, Escape handling.
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import textwrap
from pathlib import Path

import pytest

import settings_utils

pytestmark = pytest.mark.unit

ANALYZER = Path(__file__).resolve().parents[2]
JS_DIR = ANALYZER / "js"
NODE = shutil.which("node")
needs_node = pytest.mark.skipif(NODE is None, reason="no node runtime available")


def _run_node(script: str, *args: str) -> dict:
    res = subprocess.run(
        [NODE, "-e", script, *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30,
    )
    assert res.returncode == 0, f"node failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    return json.loads(res.stdout)


# ── 1. Python settings sanitizer & persistence ─────────────────────────────────


@pytest.mark.parametrize(
    "raw,expected",
    [
        (0, 0.0),
        (0.0, 0.0),
        ("0", 0.0),
        ("off", 0.0),
        ("OFF", 0.0),
        (0.6, 0.6),
        (0.75, 0.75),
        (0.85, 0.85),
        ("0.9", 0.9),
        (0.95, 0.95),
        (1.0, 1.0),
        (0.854, 0.85),
        # Invalid / out-of-range values fall back safely to 0.85.
        (-0.01, 0.85),
        (1.01, 0.85),
        (99, 0.85),
        (True, 0.85),
        (False, 0.85),
        (None, 0.85),
        ("", 0.85),
        ("bogus", 0.85),
        (math.nan, 0.85),
        (math.inf, 0.85),
        (-math.inf, 0.85),
    ],
)
def test_settings_sanitizer_same_day_best_threshold(raw, expected):
    out = settings_utils._sanitize_settings_payload({"same_day_best_threshold": raw})
    assert out["same_day_best_threshold"] == expected


def test_settings_sanitizer_absent_same_day_best_threshold_stays_absent():
    out = settings_utils._sanitize_settings_payload({})
    assert "same_day_best_threshold" not in out


def test_settings_round_trip_preserves_same_day_best_threshold(tmp_path, monkeypatch):
    from settings_bridge import SettingsBridgeMixin

    settings_file = tmp_path / "settings.json"
    monkeypatch.setattr(settings_utils, "_get_settings_path", lambda: str(settings_file))
    bridge = SettingsBridgeMixin()

    assert bridge.save_settings_data({"same_day_best_threshold": 0.75})["success"] is True
    assert settings_utils.load_persisted_settings()["same_day_best_threshold"] == 0.75

    # Partial save must preserve threshold.
    assert bridge.save_settings_data({"gridDensity": "compact"})["success"] is True
    assert settings_utils.load_persisted_settings()["same_day_best_threshold"] == 0.75

    # Saving 0.0 (Off) persists cleanly as 0.0.
    assert bridge.save_settings_data({"same_day_best_threshold": 0.0})["success"] is True
    assert settings_utils.load_persisted_settings()["same_day_best_threshold"] == 0.0


# ── 2. Date extraction + core matching logic (js/same-day-best.js) ─────────────


@needs_node
def test_same_day_best_core_matching_and_edge_cases():
    script = textwrap.dedent(
        r"""
        const fs = require('fs');
        const assert = require('node:assert/strict');

        global.window = global;
        function T(s, p) {
          return String(s).replace(/\{(\w+)\}/g, (_, k) => (p && k in p ? String(p[k]) : ''));
        }
        T.n = (n, one, other, p) => T(n === 1 ? one : other, { n, ...(p || {}) });
        T.species = (s) => s;
        global.T = T;
        global.__settings = {};
        global.getSetting = (k, d) => (k in __settings ? __settings[k] : d);
        global.mergeSetting = (k, v) => { __settings[k] = v; };
        global.parseNumber = (v) => (v == null || v === '' ? NaN : Number(v));

        eval(fs.readFileSync(process.argv[1], 'utf8')); // reviewed-tags.js
        eval(fs.readFileSync(process.argv[2], 'utf8')); // same-day-best.js
        const SDB = window.KestrelSameDayBest;

        // ── Threshold normalization ──
        assert.equal(SDB.getThreshold(), 0.85);
        assert.equal(SDB.normalizeThreshold('off'), 0);
        assert.equal(SDB.normalizeThreshold(0), 0);
        assert.equal(SDB.normalizeThreshold('0.90'), 0.9);
        assert.equal(SDB.normalizeThreshold(-1), 0.85);
        assert.equal(SDB.normalizeThreshold(2), 0.85);
        assert.equal(SDB.normalizeThreshold(true), 0.85);
        assert.equal(SDB.normalizeThreshold('bad'), 0.85);

        // ── Date extraction ──
        assert.equal(SDB.rowDateKey({ capture_time: '2025-05-24T08:14:22' }), '2025-05-24');
        assert.equal(SDB.rowDateKey({ capture_time: '2025-05-24 08:14:22' }), '2025-05-24');
        assert.equal(SDB.rowDateKey({ capture_time: '2025:05:24 08:14:22' }), '2025-05-24');
        assert.equal(SDB.rowDateKey({ capture_time: '2025-05-24' }), '2025-05-24');
        assert.equal(SDB.rowDateKey({ capture_time: '', __rootPath: '/photos/kestrel_by_date/2025-05-24' }), '2025-05-24');
        assert.equal(SDB.rowDateKey({ capture_time: '', __rootPath: '/photos/undated' }), null);

        const mk = (fn, scene, species, q, date, extra = {}) => ({
          __rootPath: '/photos/day1',
          filename: fn,
          scene_count: scene,
          species,
          quality: q,
          capture_time: date ? `${date}T09:00:00` : '',
          culled: '',
          culled_origin: '',
          ...extra,
        });

        // Current photo: Scene 1, Blue Jay, 0.65 on 2025-05-24
        const cur = mk('cur.ARW', '1', 'Blue Jay', 0.65, '2025-05-24');
        const sameSceneHigh = mk('s1_hi.ARW', '1', 'Blue Jay', 0.96, '2025-05-24');
        const otherDayHigh = mk('day2_hi.ARW', '2', 'Blue Jay', 0.98, '2025-05-25');
        const otherSpeciesHigh = mk('sp2_hi.ARW', '3', 'Northern Cardinal', 0.97, '2025-05-24');
        const belowThr = mk('s4_low.ARW', '4', 'Blue Jay', 0.84, '2025-05-24');
        const manualRej = mk('s5_rej.ARW', '5', 'Blue Jay', 0.95, '2025-05-24', { culled: 'reject', culled_origin: 'manual' });
        const verifiedRej = mk('s5_vrej.ARW', '5', 'Blue Jay', 0.94, '2025-05-24', { culled: 'reject', culled_origin: 'verified' });
        const movedRej = mk('s5_mov.ARW', '5', 'Blue Jay', 0.93, '2025-05-24', { __moved: true });

        // None of the above should match!
        const nonMatches = [cur, sameSceneHigh, otherDayHigh, otherSpeciesHigh, belowThr, manualRej, verifiedRej, movedRej];
        assert.equal(SDB.findSameDayBest(cur, { allRows: nonMatches, threshold: 0.85 }), null);

        // Lowering threshold to 0.80 surfaces belowThr (0.84)
        const lowHit = SDB.findSameDayBest(cur, { allRows: nonMatches, threshold: 0.80 });
        assert.ok(lowHit);
        assert.equal(lowHit.bestRow, belowThr);
        assert.equal(lowHit.bestQuality, 0.84);
        assert.equal(lowHit.anyKept, false);

        // Threshold 0 disables completely
        assert.equal(SDB.findSameDayBest(cur, { allRows: nonMatches, threshold: 0 }), null);

        // Valid other-scene matches on same date:
        // Scene 6: 2 unreviewed photos (0.85 boundary + 0.91)
        // Scene 7: 1 manually accepted photo (0.89)
        // Scene 8 (different folder, same date): 1 favorited photo (0.94)
        const s6a = mk('s6_a.ARW', '6', 'Blue Jay', 0.85, '2025-05-24', { capture_time: '2025-05-24T08:10:00' });
        const s6b = mk('s6_b.ARW', '6', 'Blue Jay', 0.91, '2025-05-24', { capture_time: '2025-05-24T08:11:00' });
        const s7a = mk('s7_a.ARW', '7', 'Blue Jay', 0.89, '2025-05-24', { culled: 'accept', culled_origin: 'manual', capture_time: '2025-05-24T10:00:00' });
        const s8a = mk('s8_a.ARW', '1', 'Blue Jay', 0.94, '2025-05-24', { __rootPath: '/photos/card2', favorite: true, capture_time: '2025-05-24T11:30:00' });

        const hit = SDB.findSameDayBest(cur, { allRows: [...nonMatches, s6a, s6b, s7a, s8a], threshold: 0.85 });
        assert.ok(hit);
        assert.equal(hit.species, 'Blue Jay');
        assert.equal(hit.date, '2025-05-24');
        assert.equal(hit.sceneCount, 3);
        assert.equal(hit.photoCount, 4);
        assert.equal(hit.bestQuality, 0.94);
        assert.equal(hit.bestRow, s8a);
        assert.equal(hit.anyKept, true);
        assert.equal(hit.anyFav, true);
        assert.equal(hit.keptSceneCount, 2);
        assert.deepEqual(hit.scenes.map(s => s.bestRow.filename), ['s8_a.ARW', 's6_b.ARW', 's7_a.ARW']);
        assert.equal(hit.scenes[1].count, 2);

        // Multi-bird crop precision:
        // Crow (0.95) + Blue Jay (0.42) in another scene must NOT trigger for Blue Jay!
        const flockLowJay = mk('flock_low.ARW', '9', 'American Crow', 0.95, '2025-05-24', {
          crops_json: JSON.stringify([
            { crop_index: 0, species: 'American Crow', quality: 0.95, crop_path: 'crow.jpg' },
            { crop_index: 1, species: 'Blue Jay', quality: 0.42, crop_path: 'jay_blurry.jpg' },
          ]),
        });
        assert.equal(SDB.findSameDayBest(cur, { allRows: [cur, flockLowJay], threshold: 0.85 }), null);

        // Crow (0.95) + Blue Jay (0.89) MUST trigger for Blue Jay with quality 0.89 and jay_sharp.jpg!
        const flockHiJay = mk('flock_hi.ARW', '10', 'American Crow', 0.95, '2025-05-24', {
          crops_json: JSON.stringify([
            { crop_index: 0, species: 'American Crow', quality: 0.95, crop_path: 'crow.jpg' },
            { crop_index: 1, species: 'Blue Jay', quality: 0.89, crop_path: 'jay_sharp.jpg' },
          ]),
        });
        const flockHit = SDB.findSameDayBest(cur, { allRows: [cur, flockHiJay], threshold: 0.85 });
        assert.ok(flockHit);
        assert.equal(flockHit.bestQuality, 0.89);
        assert.equal(flockHit.bestCropPath, 'jay_sharp.jpg');

        // Switching activeCrop on a multi-bird current row switches matched species
        const activeCrowHit = SDB.findSameDayBest(cur, {
          allRows: [cur, flockHiJay],
          activeCrop: { species: 'American Crow', quality: 0.60 },
          threshold: 0.85,
        });
        assert.ok(activeCrowHit);
        assert.equal(activeCrowHit.species, 'American Crow');
        assert.equal(activeCrowHit.bestQuality, 0.95);
        assert.equal(activeCrowHit.bestCropPath, 'crow.jpg');

        // Reviewed scene tags override misidentified model species
        const misid = mk('misid.ARW', '11', 'Downy Woodpecker', 0.92, '2025-05-24');
        const hairyCur = mk('hairy.ARW', '12', 'Hairy Woodpecker', 0.60, '2025-05-24');
        const downyCur = mk('downy.ARW', '13', 'Downy Woodpecker', 0.60, '2025-05-24');
        const scenedataMap = {
          '/photos/day1': {
            scenes: {
              '11': { user_tags: { species: ['Hairy Woodpecker'], families: [], finalized: true } },
            },
          },
        };
        const hairyHit = SDB.findSameDayBest(hairyCur, { allRows: [misid, hairyCur, downyCur], scenedataMap, threshold: 0.85 });
        assert.ok(hairyHit);
        assert.equal(hairyHit.bestRow, misid);
        assert.equal(SDB.findSameDayBest(downyCur, { allRows: [misid, hairyCur, downyCur], scenedataMap, threshold: 0.85 }), null);

        // Cleared reviewed species tag (species: []) must NOT match
        const clearedSd = {
          '/photos/day1': { scenes: { '11': { user_tags: { species: [], families: [], finalized: true } } } },
        };
        assert.equal(SDB.findSameDayBest(downyCur, { allRows: [misid, downyCur], scenedataMap: clearedSd, threshold: 0.85 }), null);

        // No-bird frame inside a Blue Jay scene falls back to fallbackSpecies
        const noBirdFrame = mk('blank.ARW', '1', '', '', '2025-05-24');
        const fbHit = SDB.findSameDayBest(noBirdFrame, { allRows: [noBirdFrame, s6b], fallbackSpecies: 'Blue Jay', threshold: 0.85 });
        assert.ok(fbHit);
        assert.equal(fbHit.species, 'Blue Jay');
        assert.equal(fbHit.bestRow, s6b);

        // Undated photos never match each other
        const u1 = mk('u1.ARW', '1', 'Blue Jay', 0.60, '', { __rootPath: '/photos/undated' });
        const u2 = mk('u2.ARW', '2', 'Blue Jay', 0.95, '', { __rootPath: '/photos/undated' });
        assert.equal(SDB.findSameDayBest(u1, { allRows: [u1, u2], threshold: 0.85 }), null);

        process.stdout.write(JSON.stringify({ ok: true }));
        """
    )
    out = _run_node(script, str(JS_DIR / "reviewed-tags.js"), str(JS_DIR / "same-day-best.js"))
    assert out == {"ok": True}


# ── 3. Badge UI, popover, jump, inline threshold, Settings row + Cull Mode ────


@needs_node
def test_cull_mode_same_day_best_badge_popover_jump_and_live_updates():
    script = textwrap.dedent(
        r"""
        const fs = require('fs');
        const assert = require('node:assert/strict');

        class FakeClassList {
          constructor(el) { this.el = el; this.set = new Set(); }
          _sync() { this.el._className = [...this.set].join(' '); }
          add(...cls) { cls.filter(Boolean).forEach(c => this.set.add(c)); this._sync(); }
          remove(...cls) { cls.forEach(c => this.set.delete(c)); this._sync(); }
          toggle(c, on) {
            const next = on === undefined ? !this.set.has(c) : !!on;
            if (next) this.set.add(c); else this.set.delete(c);
            this._sync();
            return next;
          }
          contains(c) { return this.set.has(c); }
          setFromString(s) { this.set = new Set(String(s || '').trim().split(/\s+/).filter(Boolean)); }
        }

        function matchesSimple(el, sel) {
          sel = sel.trim();
          if (!sel) return false;
          let rem = sel;
          const tagMatch = /^[a-zA-Z0-9_-]+/.exec(rem);
          if (tagMatch) {
            if (el.tagName !== tagMatch[0].toUpperCase()) return false;
            rem = rem.slice(tagMatch[0].length);
          }
          const tokens = rem.match(/(#[a-zA-Z0-9_-]+|\.[a-zA-Z0-9_-]+|\[[^\]]+\])/g) || [];
          for (const tok of tokens) {
            if (tok.startsWith('#')) { if (el.id !== tok.slice(1)) return false; }
            else if (tok.startsWith('.')) { if (!el.classList.contains(tok.slice(1))) return false; }
            else if (tok.startsWith('[')) {
              const inner = tok.slice(1, -1);
              const eq = inner.indexOf('=');
              if (eq < 0) { if (!(inner in el.attributes)) return false; }
              else {
                const k = inner.slice(0, eq).trim();
                const v = inner.slice(eq + 1).trim().replace(/^["']|["']$/g, '');
                if (el.getAttribute(k) !== v) return false;
              }
            }
          }
          return true;
        }

        function matchesSelector(el, selector) {
          for (const branch of selector.split(',')) {
            const raw = branch.trim();
            if (raw.includes('>')) {
              const segs = raw.split(/\s*>\s*/);
              let cur = el, ok = true;
              for (let i = segs.length - 1; i >= 0; i--) {
                if (!cur || !matchesSimple(cur, segs[i])) { ok = false; break; }
                cur = cur.parentElement;
              }
              if (ok) return true;
            } else {
              const parts = raw.split(/\s+/).filter(Boolean);
              let cur = el, idx = parts.length - 1;
              if (!matchesSimple(cur, parts[idx])) continue;
              idx--; cur = cur.parentElement;
              while (idx >= 0 && cur) { if (matchesSimple(cur, parts[idx])) idx--; cur = cur.parentElement; }
              if (idx < 0) return true;
            }
          }
          return false;
        }

        function parseHtmlInto(parent, html) {
          parent.children = [];
          const stack = [parent];
          const re = /<\/([a-zA-Z0-9-]+)\s*>|<([a-zA-Z0-9-]+)([^>]*?)(\/?)>/g;
          let m;
          while ((m = re.exec(html))) {
            if (m[1]) { if (stack.length > 1) stack.pop(); continue; }
            const tag = m[2], attrStr = m[3] || '';
            const selfClose = !!m[4] || tag.toLowerCase() === 'input' || tag.toLowerCase() === 'img';
            const node = new FakeElement(tag);
            const attrRe = /([a-zA-Z0-9_-]+)(?:=(?:"([^"]*)"|'([^']*)'))?/g;
            let am;
            while ((am = attrRe.exec(attrStr))) {
              node.setAttribute(am[1], am[2] !== undefined ? am[2] : (am[3] !== undefined ? am[3] : ''));
            }
            stack[stack.length - 1].appendChild(node);
            if (!selfClose) stack.push(node);
          }
        }

        class FakeElement {
          constructor(tag) {
            this.tagName = String(tag).toUpperCase();
            this.children = [];
            this.parentElement = null;
            this.attributes = {};
            this.dataset = new Proxy({}, {
              get: (_, p) => this.attributes['data-' + String(p).replace(/[A-Z]/g, c => '-' + c.toLowerCase())],
              set: (_, p, v) => { this.attributes['data-' + String(p).replace(/[A-Z]/g, c => '-' + c.toLowerCase())] = String(v); return true; },
            });
            this.classList = new FakeClassList(this);
            this._className = '';
            this.id = '';
            this.style = {};
            this.listeners = {};
            this.textContent = '';
            this.title = '';
            this.disabled = false;
            this.hidden = false;
            this._value = '';
            this.clientWidth = 1122;
            this.clientHeight = 200;
            this.scrollTop = 0;
            this.offsetTop = 0;
            this.offsetLeft = 0;
            this.offsetWidth = 96;
            this.offsetHeight = 86;
          }
          get className() { return this._className; }
          set className(v) { this._className = String(v || ''); this.classList.setFromString(this._className); this.attributes.class = this._className; }
          get value() { return this._value; }
          set value(v) { this._value = String(v); }
          set innerHTML(html) { this._innerHTML = html; parseHtmlInto(this, html); }
          get innerHTML() { return this._innerHTML || ''; }
          setAttribute(k, v) {
            this.attributes[k] = String(v);
            if (k === 'id') this.id = String(v);
            if (k === 'class') { this._className = String(v); this.classList.setFromString(v); }
            if (k === 'value') this._value = String(v);
          }
          getAttribute(k) { return this.attributes[k]; }
          hasAttribute(k) { return Object.prototype.hasOwnProperty.call(this.attributes, k); }
          appendChild(child) { child.parentElement = this; this.children.push(child); return child; }
          append(...nodes) { for (const n of nodes) if (n && typeof n === 'object') this.appendChild(n); }
          prepend(n) { if (n && typeof n === 'object') { n.parentElement = this; this.children.unshift(n); } }
          after(...nodes) {
            if (!this.parentElement) return;
            const idx = this.parentElement.children.indexOf(this);
            for (let i = 0; i < nodes.length; i++) {
              nodes[i].parentElement = this.parentElement;
              this.parentElement.children.splice(idx + 1 + i, 0, nodes[i]);
            }
          }
          replaceChildren(...nodes) { this.children = []; this.append(...nodes); }
          replaceWith(...nodes) {
            if (!this.parentElement) return;
            const idx = this.parentElement.children.indexOf(this);
            if (idx < 0) return;
            for (const n of nodes) n.parentElement = this.parentElement;
            this.parentElement.children.splice(idx, 1, ...nodes);
            this.parentElement = null;
          }
          remove() { if (this.parentElement) this.parentElement.children = this.parentElement.children.filter(c => c !== this); this.parentElement = null; }
          insertAdjacentHTML() {}
          insertAdjacentText() {}
          scrollIntoView() {}
          blur() {}
          getBoundingClientRect() { return { left: 200, top: 60, right: 360, bottom: 86, width: 160, height: 26 }; }
          contains(other) { let cur = other; while (cur) { if (cur === this) return true; cur = cur.parentElement; } return false; }
          matches(sel) { return matchesSelector(this, sel); }
          closest(sel) { let cur = this; while (cur) { if (matchesSelector(cur, sel)) return cur; cur = cur.parentElement; } return null; }
          querySelectorAll(sel) {
            const out = [];
            const walk = (n) => { for (const c of n.children) { if (matchesSelector(c, sel)) out.push(c); walk(c); } };
            walk(this);
            return out;
          }
          querySelector(sel) { return this.querySelectorAll(sel)[0] || null; }
          addEventListener(type, fn) { (this.listeners[type] ||= []).push(fn); }
          removeEventListener(type, fn) { this.listeners[type] = (this.listeners[type] || []).filter(f => f !== fn); }
          dispatch(type, ev = {}) { for (const fn of (this.listeners[type] || [])) fn({ target: this, stopPropagation() {}, preventDefault() {}, ...ev }); }
        }

        const docListeners = {};
        const body = new FakeElement('body');
        global.window = global;
        global.innerWidth = 1280;
        global.innerHeight = 800;
        global.CSS = { escape: (s) => String(s) };
        global.requestAnimationFrame = () => 1;
        global.cancelAnimationFrame = () => {};
        global.CustomEvent = class { constructor(t) { this.type = t; } };
        global.document = {
          body,
          createElement: (tag) => new FakeElement(tag),
          getElementById: (id) => body.querySelector('#' + id),
          querySelector: (sel) => body.querySelector(sel),
          querySelectorAll: (sel) => body.querySelectorAll(sel),
          addEventListener: (t, fn) => { (docListeners[t] ||= []).push(fn); },
          removeEventListener: (t, fn) => { docListeners[t] = (docListeners[t] || []).filter(f => f !== fn); },
          dispatchEvent: () => {},
        };
        global.addEventListener = () => {};
        global.removeEventListener = () => {};

        function T(s, p) { return String(s).replace(/\{(\w+)\}/g, (_, k) => (p && k in p ? String(p[k]) : '')); }
        T.n = (n, one, other, p) => T(n === 1 ? one : other, { n, ...(p || {}) });
        T.species = (s) => s;
        T.lang = 'en';
        global.T = T;
        global.escapeHtml = (s) => String(s);
        global.KestrelIcon = () => '';
        global.folderBaseName = (p) => String(p).split('/').pop();
        global.parseNumber = (v) => (v == null || v === '' ? NaN : Number(v));
        global.parseCaptureTimeMs = (v) => new Date(String(v).replace(' ', 'T')).getTime();
        global.normalizeCullOrigin = (r) => r.culled_origin || '';
        global.getRating = () => 4;
        global.getRowCropRecords = (r) => r.crops_json ? JSON.parse(r.crops_json) : [{ crop_index: 0, species: r.species, quality: r.quality, crop_path: r.crop_path }];
        global.getRowPrimaryCropIndex = () => 0;
        global.getRowActiveCropState = (r) => { const crops = getRowCropRecords(r); return { crops, activeIndex: 0, activeCrop: crops[0] }; };
        global.getRowDisplayLabels = (r, c) => ({ species: c?.species || r.species || '' });
        global.getRowFallbackCropPath = (r) => r.crop_path || '';
        global.applyThumbnailExposureToImg = () => {};
        global.lazyLoadImg = (img, fn) => { img.src = fn(); };
        global.getBlobUrlForPath = (p) => 'blob:' + p;
        global.ensureRatingColumns = () => {};
        global._scenedata = {};
        global._initScenedata = () => ({ scenes: {} });
        global.KestrelSpeciesRow = {
          sceneLabel: (rs) => rs[0]?.species || '',
          needsCheck: () => false,
          sceneBand: () => 'high',
          render: () => {},
          select: () => {},
          confirm: () => {},
          openForSelected: () => {},
        };
        global.KestrelFavorites = {
          isFavorite: (r) => !!r.favorite,
          count: (rs) => rs.filter(r => r.favorite).length,
          decorateCard: () => {},
          syncButton: () => {},
          syncCard: () => {},
        };
        global.KestrelQualityInfluence = {
          rowQualityWith: (r) => Number(r.quality),
          scoreWith: (b) => Number(b),
        };
        global.KestrelCullStage = { show: () => {}, wire: () => {}, endZoom: () => { endZoomCalls++; }, toggleClip: () => {} };
        global.KestrelCullTour = { active: () => false };
        global.KestrelCullFlow = {
          newSession: () => ({ version: 1, current: 1, ended: false, started: true, rules: { threshold: 0.4, min_per_scene: 1, max_per_scene: 0, no_bird: 'reject' }, cuts: {}, confirmed: [], passes: [] }),
          onEnter: () => {},
          fillViewBar: () => {},
          formatTime: () => '',
          noticeEl: () => new FakeElement('div'),
          action: () => {},
          finish: () => {},
        };
        let endZoomCalls = 0;
        const merged = [];
        global.showToast = () => {};
        global.markDirty = () => {};
        global.dirty = false;
        global.saveCsv = async () => {};
        global.renderScenes = async () => {};
        global.__settings = {};
        global.loadSettings = () => ({ ...__settings });
        global.saveSettings = (s) => { Object.assign(__settings, s); };
        global.getSetting = (k, d) => (k in __settings ? __settings[k] : d);
        global.mergeSetting = (k, v) => { __settings[k] = v; merged.push([k, v]); };
        global.pywebview = {
          api: {
            get_rating_thresholds: async () => ({ success: false }),
            get_cull_session: async () => ({ success: true, session: null }),
            save_cull_session: async () => ({ success: true }),
          },
        };

        eval(fs.readFileSync(process.argv[1], 'utf8')); // reviewed-tags.js
        eval(fs.readFileSync(process.argv[2], 'utf8')); // keybindings.js
        eval(fs.readFileSync(process.argv[3], 'utf8')); // cull-logic.js
        eval(fs.readFileSync(process.argv[4], 'utf8')); // same-day-best.js
        eval(fs.readFileSync(process.argv[5], 'utf8')); // cull-mode.js

        const root = '/photos/2025-05-24';
        const r1 = { __rootPath: root, filename: 's1_ok.ARW', scene_count: '1', species: 'Northern Cardinal', quality: 0.62, capture_time: '2025-05-24T08:00:00', crop_path: 'c1.jpg', culled: 'accept', culled_origin: 'auto' };
        const r2 = { __rootPath: root, filename: 's2_great.ARW', scene_count: '2', species: 'Northern Cardinal', quality: 0.94, capture_time: '2025-05-24T09:15:00', crop_path: 'c2.jpg', culled: 'accept', culled_origin: 'auto' };
        const r3 = { __rootPath: root, filename: 's3_other.ARW', scene_count: '3', species: 'Bald Eagle', quality: 0.96, capture_time: '2025-05-24T10:00:00', crop_path: 'c3.jpg', culled: 'accept', culled_origin: 'auto' };
        global.rows = [r1, r2, r3];

        // Also test Settings row injection & readSettingFromDialog
        const settingsPane = new FakeElement('section');
        const anchor = new FakeElement('div');
        anchor.id = 'ratingCustomEditor';
        settingsPane.appendChild(anchor);
        body.appendChild(settingsPane);
        const settingsSel = window.KestrelSameDayBest.addSettingsRow();
        assert.ok(settingsSel);
        assert.equal(settingsSel.id, 'settingsSameDayBestThreshold');
        assert.equal(settingsSel.value, '0.85');
        settingsSel.value = '0.9';
        assert.deepEqual(window.KestrelSameDayBest.readSettingFromDialog({}), { same_day_best_threshold: 0.9 });

        (async () => {
          await KestrelCullMode.enter(root);
          const S = KestrelCullMode.state;

          // Currently on Scene 1 (Northern Cardinal 0.62) -> badge shows 0.94 in another scene today (unreviewed -> not is-kept)
          assert.equal(S.cur.id, '1');
          const host = S.el.querySelector('.cm-sameday');
          assert.equal(host.hidden, false);
          const badge = host.querySelector('.sdb-badge');
          assert.ok(badge);
          assert.match(badge.textContent, /0\.94 in another scene today/);
          assert.equal(badge.classList.contains('is-kept'), false);

          // Click badge -> popover opens inside S.el
          badge.dispatch('click');
          const pop = S.el.querySelector('.sdb-pop');
          assert.ok(pop, 'popover opened inside Cull Mode container');
          const items = pop.querySelectorAll('.sdb-item');
          assert.equal(items.length, 1);

          // Escape closes popover without calling endZoom
          endZoomCalls = 0;
          const escEv = { key: 'Escape', code: 'Escape', target: S.el, preventDefault() {}, stopPropagation() {} };
          for (const fn of (docListeners.keydown || [])) fn(escEv);
          assert.equal(S.el.querySelector('.sdb-pop'), null);
          assert.equal(endZoomCalls, 0);

          // Reopen popover and click the Scene 2 item -> jumps directly to Scene 2 & selects r2
          badge.dispatch('click');
          S.el.querySelector('.sdb-item').dispatch('click');
          assert.equal(S.cur.id, '2');
          assert.equal(S.sel, r2);
          // Scene 1 only had 0.62 (< 0.85), so on Scene 2 the badge is hidden
          assert.equal(S.el.querySelector('.cm-sameday').hidden, true);

          // Manually accept r2 ('z'), go back to Scene 1 -> badge now shows kept (green .is-kept)
          for (const fn of (docListeners.keydown || [])) fn({ key: 'z', code: 'KeyZ', target: S.el, preventDefault() {}, stopPropagation() {} });
          KestrelCullMode.go(S.scenes.find(s => s.id === '1'));
          const keptBadge = S.el.querySelector('.cm-sameday .sdb-badge');
          assert.ok(keptBadge);
          assert.equal(keptBadge.classList.contains('is-kept'), true);
          assert.match(keptBadge.textContent, /0\.94 kept elsewhere today/);

          // Change inline threshold to 0.95 inside popover -> persists 0.95 and hides badge (0.94 < 0.95)
          keptBadge.dispatch('click');
          const inlineSel = S.el.querySelector('.sdb-thr-select');
          assert.ok(inlineSel);
          inlineSel.value = '0.95';
          inlineSel.dispatch('change');
          assert.deepEqual(merged[merged.length - 1], ['same_day_best_threshold', 0.95]);
          assert.equal(S.el.querySelector('.cm-sameday').hidden, true);

          // Reset threshold to 0.85, manually reject r2 ('c') -> returning to Scene 1 hides badge!
          window.KestrelSameDayBest.setThreshold(0.85);
          KestrelCullMode.go(S.scenes.find(s => s.id === '2'));
          for (const fn of (docListeners.keydown || [])) fn({ key: 'c', code: 'KeyC', target: S.el, preventDefault() {}, stopPropagation() {} });
          KestrelCullMode.go(S.scenes.find(s => s.id === '1'));
          assert.equal(S.el.querySelector('.cm-sameday').hidden, true);

          await KestrelCullMode.exit();
          process.stdout.write(JSON.stringify({ ok: true }));
        })().catch(e => { console.error(e); process.exit(1); });
        """
    )
    out = _run_node(
        script,
        str(JS_DIR / "reviewed-tags.js"),
        str(JS_DIR / "keybindings.js"),
        str(JS_DIR / "cull-logic.js"),
        str(JS_DIR / "same-day-best.js"),
        str(JS_DIR / "cull-mode.js"),
    )
    assert out == {"ok": True}
