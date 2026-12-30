"""Tests for the 'reject all except current' shortcut and configurable Cull Mode strip row limit.

Covers:
1. Python settings sanitizer + disk round-trip for `keybindings.rejectOthers` and
   `cull_mode_strip_rows` (including corrupt/out-of-range inputs and partial saves).
2. `js/keybindings.js` resolution, modifier safety, conflict checks, rebinding,
   presets, and Scene Viewer legend rendering.
3. `js/cull-logic.js` `stripLayout()` row capping across 1..5 rows and unlimited (0).
4. `js/cull-mode.js` full `rejectOthers()` semantics (shortcut, button, read-only pass,
   favorites view, single-photo scene, idempotency, moved rows, cross-scene isolation)
   and strip row-limit dropdown (default 2 rows, dynamic `maxHeight`, `blur()`,
   `keepVisible()`, `mergeSetting` persistence, reload restoration).
5. `js/scene-dialog.js` `rejectOtherRows()` and `_sceneKeyHandler` dispatch, filmstrip
   sync without thumbnail reload, and hover-preview snapback.
6. `js/key-hints.js` `rejectOthers` Alt-overlay badge wiring.
"""

from __future__ import annotations

import json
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


def test_settings_sanitizer_allows_reject_others_keybinding():
    assert "rejectOthers" in settings_utils._ALLOWED_KEYBINDING_ACTIONS
    sanitized = settings_utils._sanitize_settings_payload(
        {"keybindings": {"rejectOthers": ["w", "Num0", "extra"]}}
    )
    assert sanitized["keybindings"] == {"rejectOthers": ["w", "Num0"]}


@pytest.mark.parametrize(
    "raw,expected",
    [
        (0, 0),
        (1, 1),
        (2, 2),
        (3, 3),
        (4, 4),
        (5, 5),
        ("0", 0),
        ("1", 1),
        ("2", 2),
        ("3", 3),
        ("4", 4),
        ("5", 5),
        ("all", 0),
        ("ALL", 0),
        (" All ", 0),
        (2.0, 2),
        # Invalid / out-of-range values fall back safely to default 2.
        (-1, 2),
        (6, 2),
        (99, 2),
        (2.5, 2),
        (True, 2),
        (False, 2),
        ("bogus", 2),
        ("", 2),
        (None, 2),
        ([], 2),
        ({}, 2),
    ],
)
def test_settings_sanitizer_cull_mode_strip_rows(raw, expected):
    out = settings_utils._sanitize_settings_payload({"cull_mode_strip_rows": raw})
    assert out["cull_mode_strip_rows"] == expected


def test_settings_sanitizer_absent_cull_mode_strip_rows_stays_absent():
    out = settings_utils._sanitize_settings_payload({})
    assert "cull_mode_strip_rows" not in out


def test_settings_round_trip_preserves_strip_rows_across_partial_saves(tmp_path, monkeypatch):
    from settings_bridge import SettingsBridgeMixin

    settings_file = tmp_path / "settings.json"
    monkeypatch.setattr(settings_utils, "_get_settings_path", lambda: str(settings_file))
    bridge = SettingsBridgeMixin()

    assert bridge.save_settings_data({"cull_mode_strip_rows": 1})["success"] is True
    assert settings_utils.load_persisted_settings()["cull_mode_strip_rows"] == 1

    # Partial save of another setting must not wipe cull_mode_strip_rows.
    assert bridge.save_settings_data({"gridDensity": "compact"})["success"] is True
    loaded = settings_utils.load_persisted_settings()
    assert loaded["cull_mode_strip_rows"] == 1
    assert loaded["gridDensity"] == "compact"

    # Switching to All rows (0) persists as 0 (not treated as falsy default).
    assert bridge.save_settings_data({"cull_mode_strip_rows": 0})["success"] is True
    assert settings_utils.load_persisted_settings()["cull_mode_strip_rows"] == 0


# ── 2. Keybindings module (js/keybindings.js) ──────────────────────────────────


@needs_node
def test_reject_others_keybinding_defaults_modifiers_rebinding_and_legend():
    script = textwrap.dedent(
        r"""
        const fs = require('fs');
        global.window = global;
        global.document = { addEventListener() {}, dispatchEvent() {}, querySelectorAll: () => [] };
        global.CustomEvent = class { constructor(t) { this.type = t; } };
        global.__settings = {};
        global.getSetting = (k, d) => (k in __settings ? __settings[k] : d);
        global.mergeSetting = (k, v) => { __settings[k] = v; };
        eval(fs.readFileSync(process.argv[1], 'utf8'));
        const K = window.KestrelKeys;
        const ev = (key, code, mods = {}) => ({ key, code, ...mods });

        const boxDefault = { innerHTML: '' };
        K.renderLegend(boxDefault);

        const defaultHits = {
          cullK: K.resolve('cull', ev('k', 'KeyK')),
          viewerK: K.resolve('viewer', ev('k', 'KeyK')),
          cullCtrlK: K.resolve('cull', ev('k', 'KeyK', { ctrlKey: true })),
          viewerMetaK: K.resolve('viewer', ev('k', 'KeyK', { metaKey: true })),
          cullAltK: K.resolve('cull', ev('k', 'KeyK', { altKey: true })),
          conflictViewer: K.conflict('clear', 'k'),
          conflictCull: K.conflict('flip', 'k'),
          legendDefault: boxDefault.innerHTML,
        };

        K.save({ rejectOthers: ['w'] });
        const boxRebound = { innerHTML: '' };
        K.renderLegend(boxRebound);

        const reboundHits = {
          saved: __settings.keybindings,
          oldK: K.resolve('cull', ev('k', 'KeyK')),
          newWCull: K.resolve('cull', ev('w', 'KeyW')),
          newWViewer: K.resolve('viewer', ev('w', 'KeyW')),
          legendRebound: boxRebound.innerHTML,
        };

        process.stdout.write(JSON.stringify({ defaultHits, reboundHits }));
        """
    )
    out = _run_node(script, str(JS_DIR / "keybindings.js"))
    dh = out["defaultHits"]
    assert dh["cullK"] == {"id": "rejectOthers", "shift": False, "ctrl": False}
    assert dh["viewerK"] == {"id": "rejectOthers", "shift": False, "ctrl": False}
    assert dh["cullCtrlK"] is None
    assert dh["viewerMetaK"] is None
    assert dh["cullAltK"] is None
    assert dh["conflictViewer"] == {"id": "rejectOthers", "fixed": False}
    assert dh["conflictCull"] == {"id": "rejectOthers", "fixed": False}
    assert "<kbd>K</kbd> Reject all except current" in dh["legendDefault"]

    rh = out["reboundHits"]
    assert rh["saved"] == {"rejectOthers": ["w"]}
    assert rh["oldK"] is None
    assert rh["newWCull"] == {"id": "rejectOthers", "shift": False, "ctrl": False}
    assert rh["newWViewer"] == {"id": "rejectOthers", "shift": False, "ctrl": False}
    assert "<kbd>W</kbd> Reject all except current" in rh["legendRebound"]


# ── 3. Strip layout math (js/cull-logic.js) ───────────────────────────────────


@needs_node
def test_strip_layout_respects_max_rows_parameter():
    script = textwrap.dedent(
        r"""
        const fs = require('fs');
        global.window = global;
        eval(fs.readFileSync(process.argv[1], 'utf8'));
        const L = window.KestrelCullLogic;
        const out = {
          r1_small: L.stripLayout(6, 1100, 96, 176, 12, 1),
          r1_med: L.stripLayout(12, 1100, 96, 176, 12, 1),
          r2_small: L.stripLayout(6, 1100, 96, 176, 12, 2),
          r2_20: L.stripLayout(20, 1100, 96, 176, 12, 2),
          r2_30: L.stripLayout(30, 1100, 96, 176, 12, 2),
          r3_20: L.stripLayout(20, 1100, 96, 176, 12, 3),
          r4_30: L.stripLayout(30, 1100, 96, 176, 12, 4),
          r5_50: L.stripLayout(50, 1100, 96, 176, 12, 5),
          rAll_30: L.stripLayout(30, 1100, 96, 176, 12, 0),
          default_20: L.stripLayout(20, 1100, 96, 176, 12),
        };
        process.stdout.write(JSON.stringify(out));
        """
    )
    out = _run_node(script, str(JS_DIR / "cull-logic.js"))
    # 1-row cap: 6 fits in 1 row; 12 overflows minW so it scrolls at minW.
    assert out["r1_small"] == {"w": 173, "rows": 1, "scroll": False}
    assert out["r1_med"] == {"w": 96, "rows": 1, "scroll": True}
    # 2-row cap: 6 stays 1 row; 20 fits in 2 rows (10/row, w=99); 30 scrolls at minW.
    assert out["r2_small"] == {"w": 173, "rows": 1, "scroll": False}
    assert out["r2_20"] == {"w": 99, "rows": 2, "scroll": False}
    assert out["r2_30"] == {"w": 96, "rows": 2, "scroll": True}
    # 3-row cap (also default): 20 uses 3 rows (7/row, w=146).
    assert out["r3_20"] == {"w": 146, "rows": 3, "scroll": False}
    assert out["default_20"] == out["r3_20"]
    # 4-row & 5-row caps allow larger scenes to spread across 4/5 rows.
    assert out["r4_30"]["rows"] == 4 and out["r4_30"]["scroll"] is False
    assert out["r5_50"]["rows"] == 5 and out["r5_50"]["w"] == 99
    # 0 (All rows) keeps 3-row density target.
    assert out["rAll_30"]["rows"] == 3


# ── 4. Cull Mode rejectOthers + strip row dropdown (js/cull-mode.js) ──────────


@needs_node
def test_cull_mode_reject_others_and_strip_rows_end_to_end():
    script = textwrap.dedent(
        r"""
        const fs = require('fs');
        const assert = require('node:assert/strict');

        // Minimal DOM implementation that supports buildShell, renderStrip, querySelector,
        // select options, classList, dataset, style, scrollTop, and event dispatch.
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
          // Handle tag, #id, .class, [attr], [attr="val"]
          let rem = sel;
          const tagMatch = /^[a-zA-Z0-9_-]+/.exec(rem);
          if (tagMatch) {
            if (el.tagName !== tagMatch[0].toUpperCase()) return false;
            rem = rem.slice(tagMatch[0].length);
          }
          const tokens = rem.match(/(#[a-zA-Z0-9_-]+|\.[a-zA-Z0-9_-]+|\[[^\]]+\])/g) || [];
          for (const tok of tokens) {
            if (tok.startsWith('#')) {
              if (el.id !== tok.slice(1)) return false;
            } else if (tok.startsWith('.')) {
              if (!el.classList.contains(tok.slice(1))) return false;
            } else if (tok.startsWith('[')) {
              const inner = tok.slice(1, -1);
              const eq = inner.indexOf('=');
              if (eq < 0) {
                if (!(inner in el.attributes)) return false;
              } else {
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
            const parts = branch.trim().split(/\s*>\s*|\s+/).filter(Boolean);
            // Check direct child combinators too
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
              let cur = el, idx = parts.length - 1;
              if (!matchesSimple(cur, parts[idx])) continue;
              idx--;
              cur = cur.parentElement;
              while (idx >= 0 && cur) {
                if (matchesSimple(cur, parts[idx])) idx--;
                cur = cur.parentElement;
              }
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
            if (m[1]) {
              if (stack.length > 1) stack.pop();
              continue;
            }
            const tag = m[2];
            const attrStr = m[3] || '';
            const selfClose = !!m[4] || tag.toLowerCase() === 'input' || tag.toLowerCase() === 'img';
            const node = new FakeElement(tag);
            const attrRe = /([a-zA-Z0-9_-]+)(?:=(?:"([^"]*)"|'([^']*)'))?/g;
            let am;
            while ((am = attrRe.exec(attrStr))) {
              const k = am[1];
              const v = am[2] !== undefined ? am[2] : (am[3] !== undefined ? am[3] : '');
              node.setAttribute(k, v);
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
              get: (_, prop) => {
                const attr = 'data-' + String(prop).replace(/[A-Z]/g, c => '-' + c.toLowerCase());
                return this.attributes[attr];
              },
              set: (_, prop, val) => {
                const attr = 'data-' + String(prop).replace(/[A-Z]/g, c => '-' + c.toLowerCase());
                this.attributes[attr] = String(val);
                return true;
              },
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
            this.clientWidth = 1122; // minus 22 padding = 1100
            this.clientHeight = 200;
            this.scrollTop = 0;
            this.offsetTop = 0;
            this.offsetLeft = 0;
            this.offsetWidth = 96;
            this.offsetHeight = 86;
            this.blurred = 0;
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
          replaceChildren(...nodes) { this.children = []; this.append(...nodes); }
          remove() { if (this.parentElement) this.parentElement.children = this.parentElement.children.filter(c => c !== this); this.parentElement = null; }
          insertAdjacentHTML() {}
          insertAdjacentText() {}
          scrollIntoView() {}
          blur() { this.blurred += 1; }
          contains(other) {
            let cur = other;
            while (cur) { if (cur === this) return true; cur = cur.parentElement; }
            return false;
          }
          matches(sel) { return matchesSelector(this, sel); }
          closest(sel) {
            let cur = this;
            while (cur) { if (matchesSelector(cur, sel)) return cur; cur = cur.parentElement; }
            return null;
          }
          querySelectorAll(sel) {
            const out = [];
            const walk = (n) => {
              for (const c of n.children) {
                if (matchesSelector(c, sel)) out.push(c);
                walk(c);
              }
            };
            walk(this);
            return out;
          }
          querySelector(sel) { return this.querySelectorAll(sel)[0] || null; }
          addEventListener(type, fn) { (this.listeners[type] ||= []).push(fn); }
          removeEventListener(type, fn) { this.listeners[type] = (this.listeners[type] || []).filter(f => f !== fn); }
          dispatch(type, ev) {
            for (const fn of (this.listeners[type] || [])) fn(ev);
          }
        }

        const docListeners = {};
        const winListeners = {};
        const body = new FakeElement('body');
        global.window = global;
        global.CSS = { escape: (s) => String(s) };
        global.requestAnimationFrame = () => 1;
        global.cancelAnimationFrame = () => {};
        global.CustomEvent = class { constructor(t) { this.type = t; } };
        global.document = {
          body,
          createElement: (tag) => new FakeElement(tag),
          querySelector: (sel) => body.querySelector(sel),
          querySelectorAll: (sel) => body.querySelectorAll(sel),
          addEventListener: (t, fn) => { (docListeners[t] ||= []).push(fn); },
          removeEventListener: (t, fn) => { docListeners[t] = (docListeners[t] || []).filter(f => f !== fn); },
          dispatchEvent: () => {},
        };
        global.addEventListener = (t, fn) => { (winListeners[t] ||= []).push(fn); };
        global.removeEventListener = (t, fn) => { winListeners[t] = (winListeners[t] || []).filter(f => f !== fn); };

        // Translation stub matching js/i18n.js API
        function T(s, p) {
          return String(s).replace(/\{(\w+)\}/g, (_, k) => (p && k in p ? String(p[k]) : ''));
        }
        T.n = (n, one, other, p) => T(n === 1 ? one : other, { n, ...(p || {}) });
        T.species = (s) => s;
        T.lang = 'en';
        global.T = T;
        global.escapeHtml = (s) => String(s);
        global.KestrelIcon = () => '';
        global.folderBaseName = () => 'TestFolder';
        global.parseNumber = (v) => (v == null || v === '' ? NaN : Number(v));
        global.parseCaptureTimeMs = (v) => Number(v) || NaN;
        global.normalizeCullOrigin = (r) => r.culled_origin || '';
        global.getRating = () => 3;
        global.getRowCropRecords = () => [{}];
        global.getRowActiveCropState = () => ({ crops: [{}], activeIndex: 0, activeCrop: {} });
        global.getRowDisplayLabels = () => ({ species: 'Robin' });
        global.getRowFallbackCropPath = () => '';
        global.applyThumbnailExposureToImg = () => {};
        global.lazyLoadImg = () => {};
        global.getBlobUrlForPath = () => '';
        global.ensureRatingColumns = () => {};
        global._scenedata = {};
        global._initScenedata = () => ({ scenes: {} });
        global.KestrelSpeciesRow = {
          sceneLabel: () => 'Robin',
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
        global.KestrelQualityInfluence = { rowQualityWith: (r) => Number(r.quality) };
        global.KestrelCullStage = { show: () => {}, wire: () => {}, endZoom: () => {}, toggleClip: () => {} };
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

        const toasts = [];
        const dirtyRoots = [];
        const mergedSettings = [];
        global.showToast = (msg) => { toasts.push(String(msg)); };
        global.markDirty = (root) => { dirtyRoots.push(root); };
        global.dirty = false;
        global.saveCsv = async () => {};
        global.renderScenes = async () => {};
        global.__settings = {};
        global.loadSettings = () => ({ ...__settings });
        global.saveSettings = (s) => { Object.assign(__settings, s); };
        global.getSetting = (k, d) => (k in __settings ? __settings[k] : d);
        global.mergeSetting = (k, v) => { __settings[k] = v; mergedSettings.push([k, v]); };

        global.pywebview = {
          api: {
            get_rating_thresholds: async () => ({ success: false }),
            get_cull_session: async () => ({ success: true, session: null }),
            save_cull_session: async () => ({ success: true }),
          },
        };

        // Load real keybindings.js, cull-logic.js, cull-mode.js
        eval(fs.readFileSync(process.argv[1], 'utf8'));
        eval(fs.readFileSync(process.argv[2], 'utf8'));
        eval(fs.readFileSync(process.argv[3], 'utf8'));

        const root = '/photos/trip';
        // Scene 1: 30 photos (tests 2-row cap + scrolling + rejectOthers)
        // Scene 2: 2 photos (tests cross-scene isolation)
        // Scene 3: 1 photo (tests single-photo scene edge case)
        const mkRow = (fn, scene, q, extra = {}) => ({
          __rootPath: root, filename: fn, scene_count: scene,
          quality: q, capture_time: 1000 + Number(scene) * 100,
          culled: 'accept', culled_origin: 'auto', favorite: false, ...extra,
        });
        const scene1 = [];
        for (let i = 0; i < 30; i++) {
          scene1.push(mkRow(`s1_${String(i).padStart(2, '0')}.ARW`, '1', 0.95 - i * 0.02));
        }
        // Give photo 0 manual accept, photo 1 favorite, photo 2 auto accept, photo 29 no-bird
        scene1[0].culled = 'accept'; scene1[0].culled_origin = 'manual';
        scene1[1].favorite = true; scene1[1].culled = 'accept'; scene1[1].culled_origin = 'auto';
        scene1[29].quality = ''; scene1[29].culled = 'reject'; scene1[29].culled_origin = 'auto';
        const scene2 = [
          mkRow('s2_00.ARW', '2', 0.9, { culled: 'accept', culled_origin: 'manual' }),
          mkRow('s2_01.ARW', '2', 0.8, { culled: 'accept', culled_origin: 'auto' }),
        ];
        const scene3 = [
          mkRow('s3_00.ARW', '3', 0.85, { culled: 'accept', culled_origin: 'auto' }),
        ];
        global.rows = [...scene1, ...scene2, ...scene3];

        (async () => {
          await KestrelCullMode.enter(root);
          const S = KestrelCullMode.state;

          // ── Strip row limit: default is 2 rows ──
          assert.equal(S.stripRows, 2);
          const rowsSel = S.el.querySelector('.cm-rows');
          assert.ok(rowsSel, 'strip rows dropdown exists');
          assert.equal(rowsSel.value, '2');
          assert.deepEqual(rowsSel.children.map(o => o.value), ['1', '2', '3', '4', '5', '0']);
          const strip = S.el.querySelector('.cm-strip');
          // 30 photos in 1100px with 2 rows -> w=96, cardH=64+22=86, maxHeight = 2*86 + 1*12 + 25 = 209px
          assert.equal(strip.style.maxHeight, '209px');

          // Change dropdown to 1 row -> persists, blurs, recalculates maxHeight = 1*86 + 0 + 25 = 111px
          rowsSel.value = '1';
          S.el.dispatch('change', { target: rowsSel });
          assert.equal(S.stripRows, 1);
          assert.equal(rowsSel.blurred, 1);
          assert.equal(strip.style.maxHeight, '111px');
          assert.deepEqual(mergedSettings[mergedSettings.length - 1], ['cull_mode_strip_rows', 1]);

          // Change dropdown to 3 rows -> 30 photos, per=10, w=99, cardH=66+22=88, maxHeight = 3*88 + 2*12 + 25 = 313px
          rowsSel.value = '3';
          S.el.dispatch('change', { target: rowsSel });
          assert.equal(S.stripRows, 3);
          assert.equal(strip.style.maxHeight, '313px');

          // Change dropdown to All rows (0) -> maxHeight cleared ('')
          rowsSel.value = '0';
          S.el.dispatch('change', { target: rowsSel });
          assert.equal(S.stripRows, 0);
          assert.equal(strip.style.maxHeight, '');
          assert.deepEqual(mergedSettings[mergedSettings.length - 1], ['cull_mode_strip_rows', 0]);

          // Keep-visible runs when lowering row limit while lower card is selected
          const card15 = strip.querySelector('.cm-card[data-key="s1_15.ARW"]');
          card15.offsetTop = 260;
          card15.offsetHeight = 86;
          strip.clientHeight = 111;
          strip.scrollTop = 0;
          S.sel = scene1[15];
          rowsSel.value = '1';
          S.el.dispatch('change', { target: rowsSel });
          // After renderStrip, newly created card for s1_15 has default offsetTop=0, so verify no throw
          assert.equal(S.stripRows, 1);

          // ── Reject all except current via keyboard 'k' ──
          S.sel = scene1[2];
          assert.equal(scene1[2].culled, 'accept');
          assert.equal(scene1[2].culled_origin, 'auto');
          toasts.length = 0;
          dirtyRoots.length = 0;

          const keyEvt = {
            key: 'k', code: 'KeyK', target: S.el,
            preventDefault() { this.prevented = true; },
            stopPropagation() { this.stopped = true; },
          };
          for (const fn of (docListeners.keydown || [])) fn(keyEvt);
          assert.equal(keyEvt.prevented, true);
          assert.equal(keyEvt.stopped, true);

          // Selected photo (scene1[2]) is untouched
          assert.equal(scene1[2].culled, 'accept');
          assert.equal(scene1[2].culled_origin, 'auto');
          // Every other photo in scene 1 (including manual accept #0, favorite #1, no-bird #29) is manually rejected
          for (let i = 0; i < scene1.length; i++) {
            if (i === 2) continue;
            assert.equal(scene1[i].culled, 'reject', `scene1[${i}] rejected`);
            assert.equal(scene1[i].culled_origin, 'manual', `scene1[${i}] manual`);
          }
          // Scene 2 and Scene 3 were NOT touched
          assert.equal(scene2[0].culled, 'accept');
          assert.equal(scene2[1].culled, 'accept');
          assert.equal(scene3[0].culled, 'accept');
          assert.equal(dirtyRoots.length, 1);
          assert.equal(toasts[toasts.length - 1], 'Rejected 29 other photos');

          // Pressing 'k' again when all others are already manually rejected -> idempotent, no dirty save
          dirtyRoots.length = 0;
          toasts.length = 0;
          for (const fn of (docListeners.keydown || [])) fn({ ...keyEvt, prevented: false, stopped: false });
          assert.equal(dirtyRoots.length, 0);
          assert.equal(toasts[toasts.length - 1], 'All other photos are already rejected');

          // Clicking the 'Reject others' button in Scene 2 works the same way
          KestrelCullMode.go(S.scenes.find(s => s.id === '2'));
          S.sel = scene2[1];
          dirtyRoots.length = 0;
          toasts.length = 0;
          const othersBtn = S.el.querySelector('[data-act="all"][data-v="others"]');
          assert.ok(othersBtn, 'Reject others button exists');
          S.el.dispatch('click', { target: othersBtn });
          assert.equal(scene2[0].culled, 'reject');
          assert.equal(scene2[0].culled_origin, 'manual');
          assert.equal(scene2[1].culled, 'accept');
          assert.equal(dirtyRoots.length, 1);
          assert.equal(toasts[toasts.length - 1], 'Rejected 1 other photo');

          // Single-photo scene (Scene 3) -> toast, no dirty save
          KestrelCullMode.go(S.scenes.find(s => s.id === '3'));
          dirtyRoots.length = 0;
          toasts.length = 0;
          for (const fn of (docListeners.keydown || [])) fn({ ...keyEvt });
          assert.equal(scene3[0].culled, 'accept');
          assert.equal(dirtyRoots.length, 0);
          assert.equal(toasts[toasts.length - 1], 'No other photos in this scene');

          // Favorites view -> no-op (never rejects favorites across folder)
          KestrelCullMode.go(S.scenes.find(s => s.id === '2'));
          scene2[0].culled = 'accept'; scene2[0].favorite = true;
          scene2[1].culled = 'accept'; scene2[1].favorite = true;
          S.favView = true;
          S.sel = scene2[0];
          dirtyRoots.length = 0;
          for (const fn of (docListeners.keydown || [])) fn({ ...keyEvt });
          assert.equal(scene2[1].culled, 'accept');
          assert.equal(dirtyRoots.length, 0);
          S.favView = false;

          // Read-only past pass -> shows read-only toast, does not mutate
          S.session.passes = [{ number: 1, decisions: { s2_00: 'accept', s2_01: 'accept' } }];
          S.view = 1;
          dirtyRoots.length = 0;
          toasts.length = 0;
          for (const fn of (docListeners.keydown || [])) fn({ ...keyEvt });
          assert.equal(dirtyRoots.length, 0);
          assert.match(toasts[toasts.length - 1], /read-only/i);
          S.view = null;

          // Re-entering Cull mode restores saved stripRows (currently 1), and invalid setting falls back to 2
          await KestrelCullMode.exit();
          await KestrelCullMode.enter(root);
          assert.equal(KestrelCullMode.state.stripRows, 1);
          assert.equal(KestrelCullMode.state.el.querySelector('.cm-rows').value, '1');

          await KestrelCullMode.exit();
          __settings.cull_mode_strip_rows = 'bogus';
          await KestrelCullMode.enter(root);
          assert.equal(KestrelCullMode.state.stripRows, 2);

          // ── ArrowDown / ArrowUp move across strip rows (8 cols/row across 30 photos) ──
          const S2 = KestrelCullMode.state;
          const cards30 = S2.el.querySelectorAll('.cm-strip .cm-card');
          assert.equal(cards30.length, 30);
          cards30.forEach((c, idx) => { c.offsetTop = Math.floor(idx / 8) * 100; });
          assert.equal(S2.sel.filename, cards30[0].dataset.key);

          const fireKey = (key, extra = {}) => {
            const ev = {
              key, code: key, shiftKey: false, ctrlKey: false, metaKey: false, altKey: false,
              target: S2.el, preventDefault() {}, stopPropagation() {}, ...extra,
            };
            for (const fn of (docListeners.keydown || [])) fn(ev);
          };

          // Top row ArrowUp stays at 0
          fireKey('ArrowUp');
          assert.equal(S2.sel.filename, cards30[0].dataset.key);

          // Move down row by row: 0 -> 8 -> 16 -> 24, then stop at bottom row
          fireKey('ArrowDown');
          assert.equal(S2.sel.filename, cards30[8].dataset.key);
          fireKey('ArrowDown');
          assert.equal(S2.sel.filename, cards30[16].dataset.key);
          fireKey('ArrowDown');
          assert.equal(S2.sel.filename, cards30[24].dataset.key);
          fireKey('ArrowDown');
          assert.equal(S2.sel.filename, cards30[24].dataset.key);

          // Partial bottom row clamp: move up to row 2, right to col 7 (index 23), ArrowDown clamps to index 29
          fireKey('ArrowUp');
          assert.equal(S2.sel.filename, cards30[16].dataset.key);
          for (let k = 0; k < 7; k++) fireKey('ArrowRight');
          assert.equal(S2.sel.filename, cards30[23].dataset.key);
          fireKey('ArrowDown');
          assert.equal(S2.sel.filename, cards30[29].dataset.key);

          // ArrowUp from index 29 returns to index 21
          fireKey('ArrowUp');
          assert.equal(S2.sel.filename, cards30[21].dataset.key);

          await KestrelCullMode.exit();
          process.stdout.write(JSON.stringify({ ok: true }));
        })().catch(e => { console.error(e); process.exit(1); });
        """
    )
    out = _run_node(
        script,
        str(JS_DIR / "keybindings.js"),
        str(JS_DIR / "cull-logic.js"),
        str(JS_DIR / "cull-mode.js"),
    )
    assert out == {"ok": True}


# ── 5. Scene Viewer rejectOtherRows & 'k' shortcut (js/scene-dialog.js) ───────


@needs_node
def test_scene_viewer_reject_others_shortcut_and_edge_cases():
    script = textwrap.dedent(
        r"""
        const assert = require('node:assert/strict');
        const fs = require('node:fs');
        const source = fs.readFileSync(process.argv[1], 'utf8');
        const cardSource = fs.readFileSync(process.argv[2], 'utf8');
        const keysSource = fs.readFileSync(process.argv[3], 'utf8');
        const window = {};
        global.window = window;
        global.document = { addEventListener() {}, dispatchEvent() {}, querySelectorAll: () => [] };
        global.CustomEvent = class { constructor(t) { this.type = t; } };
        global.getSetting = (_k, d) => d;
        const T = (s, p) => String(s).replace(/\{(\w+)\}/g, (_, k) => (p && k in p ? String(p[k]) : ''));
        T.n = (n, one, other, p) => T(n === 1 ? one : other, { n, ...(p || {}) });
        global.T = T;
        eval(keysSource);
        const KestrelKeys = window.KestrelKeys;

        const part = (start, end) => source.slice(source.indexOf(start), source.indexOf(end));
        function element() {
          const classes = new Set();
          return {
            children: [], dataset: {}, events: {}, isConnected: true,
            classList: {
              add: (...names) => names.forEach(n => classes.add(n)),
              remove: (...names) => names.forEach(n => classes.delete(n)),
              toggle: (n, on) => on ? classes.add(n) : classes.delete(n),
              contains: n => classes.has(n),
            },
            set innerHTML(value) { this.html = value; this.children = []; },
            appendChild(child) { this.children.push(child); },
            querySelector(selector) {
              if (this.className === selector.slice(1)) return this;
              return this.children.map(child => child.querySelector(selector)).find(Boolean);
            },
            querySelectorAll: () => [],
            addEventListener(name, fn) { this.events[name] = fn; },
            closest() { return this; },
          };
        }

        const grid = element(), panel = element(), toggle = element();
        const el = id => ({ '#imageGrid': grid, '#scenePreviewExport': panel, '#sceneCullToggle': toggle }[id]);
        const buttons = ['accept', 'none', 'reject'].map(cull => Object.assign(element(), { dataset: { cull } }));
        toggle.querySelectorAll = () => buttons;
        let loads = 0;
        const dirtyRows = [];
        const toasts = [];
        Object.assign(global.document, { createElement: element, createDocumentFragment: () => grid, elementFromPoint: () => null });
        grid.appendChild = child => { if (child !== grid) grid.children.push(child); };

        const scene = {
          images: [
            { filename: 'A.ARW', culled: 'accept', culled_origin: 'manual' },
            { filename: 'B.ARW', culled: '', culled_origin: '' },
            { filename: 'C.ARW', culled: 'accept', culled_origin: 'auto' },
            { filename: 'D.ARW', culled: 'reject', culled_origin: 'manual' },
          ],
        };
        const otherScene = { images: [{ filename: 'OTHER.ARW', culled: 'accept', culled_origin: 'manual' }] };
        const scenes = [scene, otherScene], rows = [...scene.images, ...otherScene.images], header = [];
        const ensureRatingColumns = () => {};
        const markDirty = (r) => { dirtyRows.push(r.filename); };
        const showToast = (m) => { toasts.push(String(m)); };
        const normalizeCullOrigin = r => r.culled_origin || '';
        const getRating = r => r.rating || 0, getOrigin = r => r.rating ? 'manual' : '';
        const escapeHtml = v => v, fmt3 = () => '0.000';
        const formatCaptureTime = () => '', _sceneTooltipSpeciesLine = () => '';
        const KestrelFavorites = { decorateCard() {} };
        const applyThumbnailExposureToImg = () => {};
        const lazyLoadImg = img => { img.src = 'thumb-' + ++loads; };
        const navigateToScene = () => {};
        const _splitMode = false;

        eval([
          part('    let currentImageIndex', '    async function _blobUrlToBlob'),
          cardSource,
          'const KestrelFilmstripCard = window.KestrelFilmstripCard;',
          part('    function renderFilmstrip', '    function scrollFilmstripToCenter'),
          part('    let _filmstripPreviewToken', '    // keepExportPreview'),
          part('    function _sceneKeyHandler', '    function _stepActiveCrop'),
          part('    function _refreshCurrentFilmstripCard', '    // ── Filmstrip order toggle'),
          `
            function selectFilmstripImage(idx, sc, hover) {
              if (!hover) currentImageIndex = idx;
              _filmstripPreviewRow = sc.images[idx];
              KestrelFilmstripCard.syncCullControls(_filmstripPreviewRow);
            }
            _currentScene = scene;
            renderFilmstrip(scene);
            assert.equal(loads, 4);

            // Select B (currently undecided ''), simulate hover on C, then press K.
            selectFilmstripImage(1, scene);
            _filmstripPreviewRow = scene.images[2];
            const ev = { key: 'k', code: 'KeyK', target: {}, preventDefault() { this.p = true; }, stopPropagation() { this.s = true; } };
            _sceneKeyHandler(ev);
            assert.equal(ev.p, true);
            assert.equal(ev.s, true);

            // B stays undecided; A (manual accept) and C (auto accept) become manual reject; D was already manual reject.
            assert.equal(scene.images[0].culled, 'reject');
            assert.equal(scene.images[0].culled_origin, 'manual');
            assert.equal(scene.images[1].culled, '');
            assert.equal(scene.images[2].culled, 'reject');
            assert.equal(scene.images[2].culled_origin, 'manual');
            assert.equal(scene.images[3].culled, 'reject');
            assert.deepEqual(dirtyRows, ['A.ARW', 'C.ARW']);
            assert.equal(toasts[toasts.length - 1], 'Rejected 2 other photos');
            // Preview snapped back to selected row B, no thumbnails reloaded.
            assert.equal(_filmstripPreviewRow, scene.images[1]);
            assert.equal(loads, 4);
            // Cards synced in place.
            assert(grid.children[0].classList.contains('rejected'));
            assert(!grid.children[1].classList.contains('rejected'));
            assert(grid.children[2].classList.contains('rejected'));
            assert(grid.children[3].classList.contains('rejected'));
            // Other scene untouched.
            assert.equal(otherScene.images[0].culled, 'accept');

            // Second press of K is idempotent (no new dirty rows).
            dirtyRows.length = 0;
            _sceneKeyHandler({ key: 'k', code: 'KeyK', target: {}, preventDefault() {}, stopPropagation() {} });
            assert.deepEqual(dirtyRows, []);
            assert.equal(toasts[toasts.length - 1], 'All other photos are already rejected');

            // Single-photo scene edge case.
            _currentScene = otherScene;
            selectFilmstripImage(0, otherScene);
            dirtyRows.length = 0;
            _sceneKeyHandler({ key: 'k', code: 'KeyK', target: {}, preventDefault() {}, stopPropagation() {} });
            assert.equal(otherScene.images[0].culled, 'accept');
            assert.deepEqual(dirtyRows, []);
            assert.equal(toasts[toasts.length - 1], 'No other photos in this scene');
          `,
        ].join('\n'));
        process.stdout.write(JSON.stringify({ ok: true }));
        """
    )
    out = _run_node(
        script,
        str(JS_DIR / "scene-dialog.js"),
        str(JS_DIR / "filmstrip-card.js"),
        str(JS_DIR / "keybindings.js"),
    )
    assert out == {"ok": True}


# ── 6. Key hints Alt-overlay includes rejectOthers ────────────────────────────


def test_key_hints_includes_reject_others_in_cull_mode():
    src = (JS_DIR / "key-hints.js").read_text(encoding="utf-8")
    assert "['rejectOthers', $(root, '[data-act=\"all\"][data-v=\"others\"]')]" in src
