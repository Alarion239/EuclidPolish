/* ViewerController — the engine behind one <ImageViewer>: a per-instance
 * zustand store plus the loading logic (meta, index/tier loads with revision
 * guards, prefetch, in-place parameter refresh, the BHR convolution refresh,
 * lens selection, save-to-results) and the
 * inspection features (pan/zoom view, pixel readout with WCS, residual
 * tiers, profiles). React components subscribe to slices of `store`; the
 * canvases draw imperatively through registered FrameHandles. */
import { type DisplaySettings } from "../state/display";
import { COLOR_KEYS, COLOR_MODES_EXTRA, sequencePending } from "./barModel";
import { exportStem } from "./export";
import { residualKey, type ResidualOp } from "./residual";
import type { Compare, Layout, ViewerApi } from "./types";
import { ZOOM_STEP, keyboard, keyTrack, trackKeys, shiftComboClaimed, saveViewLayout } from "./engine/shared";
import { EngineSave } from "./engine/save";

export {
  COLOR_KEYS, COLOR_MODES_EXTRA, NATIVE_F200W_SAVE_REASON, PIXEL_EXACT_STORAGE_KEY, PLAY_INTERVAL_MS,
  RESULT_MAX_TIERS, RESULT_SAVEABLE_TIERS, VIEW_MAX_ZOOM, ZOOM_STEP, shiftComboClaimed,
} from "./engine/shared";
export type { FrameHandle, ViewerStoreState } from "./engine/shared";
/** A viewer narrower than this (css px: the inspector panel, the bottom
 *  sheet) opens with at most NARROW_MAX_TIERS tiers unless the URL names them. */
export const NARROW_VIEWER_WIDTH = 480;
export const NARROW_MAX_TIERS = 2;

export class ViewerController extends EngineSave {
  readonly api: ViewerApi;

  constructor(props: ConstructorParameters<typeof EngineSave>[0]) {
    super(props);
    this.api = this.buildApi();
    trackKeys();
    // Window capture: ahead of Radix's Escape (document capture), so a viewer
    // in the inspector sheet (a modal dialog) leaves focus mode or unfreezes
    // its lens on Esc (preventDefault) instead of the sheet closing under it.
    window.addEventListener("keydown", this.onKey, true);
  }

  // ---- focus mode ---------------------------------------------------------------------
  /** Focus mode: the viewer covers the stage below the top bar (<ImageViewer>
   *  positions it); it keeps the keyboard until it is left (F or Esc). */
  setFocus(on: boolean) {
    if (on === this.s.focus) return;
    this.set({ focus: on });
    if (on) this.activate();
    this.clearAllLenses();
    this.notify();
  }

  // ---- navigation ---------------------------------------------------------------------
  go(i: number, wrap = true) {
    const n = this.s.meta?.count ?? 0;
    if (n === 0) return;
    this.set({ index: wrap ? ((i % n) + n) % n : Math.max(0, Math.min(i, n - 1)) });
    void this.show();
  }
  togglePlay() {
    if (this.playTimer) {
      clearInterval(this.playTimer);
      this.playTimer = null;
      this.set({ playing: false });
    } else {
      this.playTimer = setInterval(() => this.go(this.s.index + 1), this.s.playMs);
      this.set({ playing: true });
    }
  }
  setPlaySpeed(ms: number) {
    this.set({ playMs: ms });
    if (this.playTimer) {
      clearInterval(this.playTimer);
      this.playTimer = setInterval(() => this.go(this.s.index + 1), ms);
    }
  }
  setLayout(layout: Layout) {
    this.set({ layout });
    saveViewLayout(layout);
    this.notify();
  }
  /** Chip click: multi-select, canonical order, at least one tier. */
  toggleTier(key: string) {
    const s = this.s;
    if (!s.tiers.includes(key) && this.tierDisabled(key)) return;
    const set = new Set(s.tiers);
    if (set.has(key)) { if (set.size > 1) set.delete(key); } else set.add(key);
    const tiers = (s.meta?.tiers || []).map((t) => t.key).filter((k) => set.has(k));
    this.set({ tiers });
    void this.show({ preserveFrozen: true });
  }
  setTiers(keys: string | string[]) {
    const s = this.s;
    if (!s.meta) return;
    const wanted = (Array.isArray(keys) ? keys : [keys]).filter((k) => !this.tierDisabled(k));
    const next = (s.meta.tiers || []).map((t) => t.key).filter((k) => wanted.includes(k));
    if (!next.length) return;
    this.set({ tiers: next });
    void this.show({ preserveFrozen: true });
  }
  addResidual(op: ResidualOp, a: string, b: string) {
    const key = residualKey(op, a, b);
    if (a === b || this.s.residuals.includes(key)) return;
    this.set({ residuals: [...this.s.residuals, key] });
    void this.show({ preserveFrozen: true });
  }
  removeResidual(key: string) {
    this.set({ residuals: this.s.residuals.filter((k) => k !== key) });
    void this.show({ preserveFrozen: true });
  }
  setCompare(compare: Compare) {
    this.set({ compare, blinkAt: 0 });
    if (this.blinkTimer) { clearInterval(this.blinkTimer); this.blinkTimer = null; }
    if (compare === "blink") {
      this.blinkTimer = setInterval(() => {
        const n = this.frameKeys().length;
        if (n > 1) this.set({ blinkAt: (this.s.blinkAt + 1) % n });
      }, this.s.blinkMs);
    }
    this.clearAllLenses();
    this.notify();
  }
  setBlinkMs(ms: number) {
    this.set({ blinkMs: ms });
    if (this.s.compare === "blink") this.setCompare("blink");
  }

  // ---- keyboard -------------------------------------------------------------------------
  activate() { this.set({ hot: true }); keyboard.active = this; }
  deactivate() {
    // A viewer in focus mode keeps the keys while the pointer is elsewhere.
    if (this.s.focus) return;
    this.set({ hot: false });
    if (!this.s.frozen && keyboard.active === this) keyboard.active = null;
  }
  isActive() { return keyboard.active === this; }
  setRecorder(r: { stop: () => void } | null) { this.recorder = r; this.set({ recording: !!r }); }
  getRecorder() { return this.recorder; }

  /** The document-level keys: q–y color, ← →, Space, S (Shift+letter = the
   *  letter), and the view keys (+ − 0, L lens, B blink, F focus, Esc). */
  protected onKey = (e: KeyboardEvent) => {
    const t = e.target as HTMLElement | null;
    if (t && typeof t.matches === "function" && t.matches("input, textarea, select, [contenteditable]:not([contenteditable='false'])")) return;
    // Keys typed in a dialog or menu are its own — unless this viewer lives
    // in that dialog (the narrow-screen inspector sheet is one).
    const layer = t && typeof t.closest === "function" ? t.closest("[role='dialog'], [role='alertdialog'], [role='menu']") : null;
    if (layer && ![...this.frames.values()].some((h) => layer.contains(h.element))) return;
    if (e.ctrlKey || e.metaKey || e.altKey || e.defaultPrevented) return;
    // Keys pressed in the Display row belong to its controls (a slider's
    // arrows, typed values) — except Esc, which closes the row.
    if (t && typeof t.closest === "function" && t.closest(".cv-quick") && e.key !== "Escape") return;
    // Space / Enter on a focused control (a bar button) press that control.
    if ((e.key === " " || e.key === "Enter") && t && typeof t.closest === "function" && t.closest("button, a[href], [role='button'], [role='radio'], [role='slider'], [role='checkbox']")) return;
    const key = e.key.toLowerCase();
    // The second key of a shell "g <x>" sequence is the shell's.
    if (/^[a-z]$/.test(key) && sequencePending(keyTrack.before, e.timeStamp || Date.now())) return;
    // A Shift+letter the shell (Shift+D/J/T) or the page binds is theirs:
    // this listener (window, capture) runs before theirs (window, bubble).
    if (e.shiftKey && /^[a-z]$/.test(key) && shiftComboClaimed(key)) return;
    // A frozen viewer keeps S even after the pointer left its tiles.
    if (key === "s") {
      // Without a frozen crop the hovered viewer says what to do first.
      if (keyboard.active === this && (this.s.frozen || this.s.hot || this.s.focus)) { void this.saveCropToResults(); e.preventDefault(); }
      return;
    }
    if (keyboard.active !== this || !(this.s.hot || this.s.focus)) return;
    const meta = this.s.meta;
    const colorIndex = COLOR_KEYS.indexOf(key);
    if (colorIndex >= 0 && meta && meta.render_mode !== "log") {
      const colors = [...(meta.band_names || []), ...COLOR_MODES_EXTRA.map((m) => m.key)];
      const color = colors[colorIndex];
      if (color && color !== this.settings().color) this.setColor(color);
      if (color) e.preventDefault();
      return;
    }
    const first = this.frameKeys()[0];
    if (e.key === "ArrowLeft") { this.go(this.s.index - 1); e.preventDefault(); }
    else if (e.key === "ArrowRight") { this.go(this.s.index + 1); e.preventDefault(); }
    else if (e.key === " ") { this.togglePlay(); e.preventDefault(); }
    else if ((e.key === "+" || e.key === "=") && first) { this.zoomBy(ZOOM_STEP); e.preventDefault(); }
    else if ((e.key === "-" || e.key === "_") && first) { this.zoomBy(1 / ZOOM_STEP); e.preventDefault(); }
    else if (e.key === "0") { this.resetView(); e.preventDefault(); }
    else if (key === "l") { this.setTool(this.s.tool === "lens" ? "pan" : "lens"); e.preventDefault(); }   // notifies onState (a page's shared lens button)
    else if (key === "b" && this.frameKeys().length > 1) { this.setCompare(this.s.compare === "blink" ? "off" : "blink"); e.preventDefault(); }
    else if (key === "f") { this.setFocus(!this.s.focus); e.preventDefault(); }
    else if (e.key === "Escape") {
      if (this.s.frozen || this.s.profile) { this.clearAllLenses(); this.setProfile(null); e.preventDefault(); }
      else if (this.s.focus) { this.setFocus(false); e.preventDefault(); }
      else if (this.s.dock) { this.setDock(false); e.preventDefault(); }
    }
  };

  // ---- lifecycle --------------------------------------------------------------------------
  async start(): Promise<void> {
    try {
      await this.loadMeta();
    } catch {
      return;
    }
    await this.show();
  }
  /** Explicit reload: a fresh meta and fresh cubes (the collection's cache is dropped). */
  async reload(): Promise<void> {
    try { await this.loadMeta({ force: true }); } catch { return; }
    await this.show();
  }

  destroy() {
    this.paramRefreshToken++;
    this.showRevision++;
    this.tierRefreshRevisions.clear();
    if (this.bhrRefreshTimer) clearTimeout(this.bhrRefreshTimer);
    this.destroyed = true;
    this.saveController?.abort();
    this.life.abort();
    window.removeEventListener("keydown", this.onKey, true);
    if (keyboard.active === this) keyboard.active = null;
    if (this.playTimer) clearInterval(this.playTimer);
    if (this.blinkTimer) clearInterval(this.blinkTimer);
    this.recorder?.stop();
    this.frames.clear();
  }

  protected buildApi(): ViewerApi {
    return {
      goTo: (i) => this.go(i, false),
      goToId: async (id) => {
        const ok = await this.resolveId(id);
        if (ok) await this.show();
        return ok;
      },
      setTiers: (keys) => this.setTiers(keys),
      setView: (patch) => {
        const next = patch || {};
        const o: Partial<DisplaySettings> = { ...this.s.override };
        const meta = this.s.meta;
        if (typeof next.color === "string") {
          const allowed = !meta || meta.band_names.includes(next.color) || ["lupton", "temp"].includes(next.color);
          if (allowed) o.color = next.color as DisplaySettings["color"];
        }
        const knee = Number.isFinite(next.knee) && (next.knee as number) > 0 ? next.knee as number : null;
        const gain = Number.isFinite(next.gain) && (next.gain as number) > 0 ? next.gain as number : null;
        if (knee != null || gain != null) {
          const groups = { ...(o.groups ?? {}) };
          const cur = this.settings();
          for (const g of ["default", "euclid", "jwst"]) {
            const base = groups[g] ?? cur.groups[g] ?? { knee: 100, gain: 1, black: 0 };
            groups[g] = { ...base, ...(knee != null ? { knee } : {}), ...(gain != null ? { gain } : {}) };
          }
          o.groups = groups;
        }
        this.set({ override: o });
        this.afterDisplayChange();
      },
      setParams: (patch) => {
        this.set({ params: { ...this.s.params, ...(patch || {}) } });
        return this.refreshVisible();
      },
      getIndex: () => this.s.index,
      isReady: () => !!this.s.meta,
      getState: () => this.getState(),
      exportFigure: () => { this.onExportFigure?.(); },
      savePng: () => { this.onSavePng?.(); },
      saveCropToResults: () => this.saveCropToResults(),
      reload: () => this.reload(),
      zoomTo: (ra, dec, fov) => this.zoomTo(ra, dec, fov),
      resetView: () => this.resetView(),
      zoomBy: (factor) => this.zoomBy(factor),
      setTool: (tool) => this.pickTool(tool),
      setFocus: (on) => this.setFocus(on),
      getReadout: () => this.s.readout,
      destroy: () => this.destroy(),
    };
  }

  /** Set by <ImageViewer> (the exports need the mounted canvases). */
  onExportFigure: (() => void) | null = null;
  onSavePng: (() => void) | null = null;

  /** Stem for downloaded files. */
  stem(): string {
    return exportStem(this.collection, this.s.index, this.frameKeys(), this.settings().color);
  }
}
