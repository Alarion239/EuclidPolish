/* The pointer tools: the lens and its popups, the frozen selection, the
 * panels and profiles. */
import { rememberBarRows, safeStorage, sameBarLayout, type BarLayout } from "../barModel";
import { type Fit } from "../fit";
import { LENS_ZOOM_STEP, clampSelectionToFrames, contentBoxOrigin, currentViewport, imageToFrame, lensSide, placeLensPopup, rectOf, resolveLensOverlaps, selectionAt, zoomSelection, type LensPosition, type Selection } from "../selection";
import type { LensPlacement, ProfileGeom, SaveStatus, Tool, ViewerTool } from "../types";
import { keyboard } from "./shared";
import type { ViewerStoreState } from "./shared";
import { EngineView } from "./view";

export abstract class EngineLens extends EngineView {
  // ---- provided by a later layer ------------------------------------------
  abstract updateSaveControls(): void;
  protected abstract setSaveStatus(save: SaveStatus): void;

  setTool(tool: Tool) { this.set({ tool }); this.clearAllLenses(); this.notify(); }
  /** `ViewerApi.setTool`: the pointer tool by name — "lens" (the magnifier),
   *  "profile" (the profile panel: shift-drag a line, click a point) or
   *  "none" (pan and zoom, the profile panel closed). */
  pickTool(tool: ViewerTool) {
    if (tool === "lens") { this.setTool("lens"); return; }
    if (tool === "profile") { if (this.s.tool !== "pan") this.setTool("pan"); this.setPanels({ profileOpen: true }); this.notify(); return; }
    if (this.s.tool !== "pan") this.setTool("pan");
    if (this.s.profileOpen || this.s.profile) { this.set({ profileOpen: false, profile: null }); this.notify(); }
  }
  setAltLens(on: boolean) {
    if (on === this.s.altLens) return;
    this.set({ altLens: on });
    if (!on && !this.s.frozen) this.hideHover();
  }
  setPanels(patch: Partial<Pick<ViewerStoreState, "profileOpen" | "swipe">>) { this.set(patch); }
  /** The frame grid reports its fit (the figure follows the on-screen rows). */
  setFit(fit: Fit) {
    const f = this.s.fit;
    if (!f || f.columns !== fit.columns || f.rows !== fit.rows || f.side !== fit.side) this.set({ fit });
  }

  /** The bar reports its arrangement (one or two rows, icon-only). */
  setBarLayout(bar: BarLayout) {
    // The next mount reserves this height before its meta arrives.
    if (this.s.meta && bar.rows !== this.rememberedRows) {
      this.rememberedRows = bar.rows;
      rememberBarRows(this.collection, bar.rows, safeStorage());
    }
    if (!sameBarLayout(this.s.bar, bar)) this.set({ bar });
  }
  protected rememberedRows: 1 | 2 | 0 = 0;

  /** Open or close the Display row under the bar (the frames refit to the height left). */
  setDock(on: boolean) { if (on !== this.s.dock) this.set({ dock: on }); }

  // ---- lens (magnifier) -----------------------------------------------------------
  lensActive(): boolean { return this.s.tool === "lens" || this.s.altLens || !!this.s.frozen; }

  lensHover(tier: string, u: number, v: number) {
    const s = this.s;
    if (s.frozen) return;
    const g = this.geomOf(tier);
    if (!g || !g.ready) return;
    const hover = selectionAt(g, u, v, s.hover, this.readyGeoms(), lensSide(currentViewport()));
    this.set({ hover });
    this.refreshLenses();
  }
  lensZoom(tier: string, u: number, v: number, deltaY: number) {
    const s = this.s;
    if (s.frozen) return;
    const g = this.geomOf(tier);
    if (!g || !g.ready) return;
    const side = lensSide(currentViewport());
    let hover = selectionAt(g, u, v, s.hover, this.readyGeoms(), side);
    if (!hover) return;
    hover = zoomSelection(g, hover, deltaY < 0 ? LENS_ZOOM_STEP : 1 / LENS_ZOOM_STEP, this.readyGeoms(), side);
    this.set({ hover });
    this.refreshLenses();
  }
  /** Horizontal wheel over a frame: brightness of that frame's group. */
  wheelGain(tier: string, deltaX: number) {
    const shown = this.s.shown[tier];
    const group = this.groupOf(shown?.rec ?? null);
    const t = this.transfer(group);
    this.setTransfer(group, { gain: Math.max(0.1, Math.min(10, t.gain * Math.exp(-deltaX * 0.002))) });
  }
  hideHover() {
    if (!this.s.hover && !Object.keys(this.s.lens).length) return;
    this.set({ hover: null, lens: this.s.frozen ? this.s.lens : {} });
    this.updateSaveControls();
  }
  clearAllLenses() {
    this.set({ hover: null, frozen: null, lens: {} });
    this.setSaveStatus({ text: "", tone: "" });
    if (!this.s.hot && keyboard.active === this) keyboard.active = null;
    this.updateSaveControls();
  }
  toggleFrozen(tier: string, u: number, v: number) {
    const s = this.s;
    if (s.frozen) {
      this.clearAllLenses();
      this.notify();
      return;
    }
    const g = this.geomOf(tier);
    if (!g) return;
    // Freeze what the user can already see (recomputing from the click could shift it).
    const selected = s.hover || selectionAt(g, u, v, null, this.readyGeoms(), lensSide(currentViewport()));
    if (!selected) return;
    const frozen: Selection = Object.freeze({ ...selected, revision: ++this.selectionRevision });
    keyboard.active = this;
    // Frozen popups keep the (document) position they had while hovering.
    const lens = Object.keys(s.lens).length ? s.lens : this.computeLensPlacements(frozen, true);
    this.set({ frozen, hover: null, lens });
    this.setSaveStatus({ text: "", tone: "" });
    this.set({ drawn: this.s.drawn + 1 });
    this.updateSaveControls();
    this.notify();
  }

  /** Popup positions (document coordinates) for every ready frame. */
  protected computeLensPlacements(selection: Selection, frozen: boolean, vp = currentViewport()): Record<string, LensPlacement> {
    const side = lensSide(vp);
    const positions: (LensPosition & { tier: string })[] = [];
    for (const k of this.frameKeys()) {
      const h = this.frames.get(k);
      const g = this.geomOf(k);
      if (!h || !g || !g.ready) continue;
      const L = this.layoutOf(k);
      const crop = this.cropOf(k, selection);
      if (!L || !crop) continue;
      const rect = h.element.getBoundingClientRect();
      if (!(rect.width > 0 && rect.height > 0)) continue;
      // Frame CSS coordinates start at the padding box (inside the border).
      const o = contentBoxOrigin(h.element);
      const P = imageToFrame(L, crop.cx, crop.cy);
      const x = o.left + P.x, y = o.top + P.y;
      const init = placeLensPopup(side, x, y, vp, frozen);
      const docLeft = frozen ? init.left : init.left + vp.scrollX;
      const docTop = frozen ? init.top : init.top + vp.scrollY;
      const a = imageToFrame(L, crop.x, crop.y), b = imageToFrame(L, crop.x + crop.side, crop.y + crop.side);
      positions.push({
        tier: k, current: rectOf(docLeft, docTop, side, side),
        sourceRect: { left: o.left + a.x, top: o.top + a.y, width: b.x - a.x, height: b.y - a.y },
        corner: this.s.lens[k]?.corner ?? null,
      });
    }
    const placed = resolveLensOverlaps(positions, vp);
    const out: Record<string, LensPlacement> = {};
    positions.forEach((p, i) => { out[p.tier] = { left: placed[i].left, top: placed[i].top, corner: placed[i].corner }; });
    return out;
  }

  refreshLenses() {
    const s = this.s;
    if (s.frozen) {
      const frozen = Object.freeze({ ...clampSelectionToFrames(s.frozen, this.readyGeoms()), revision: s.frozen.revision });
      // Frozen popups stay where they were; frames added later get a placement.
      const missing = this.frameKeys().filter((k) => !s.lens[k]);
      const lens = missing.length ? { ...this.computeLensPlacements(frozen, true), ...s.lens } : s.lens;
      this.set({ frozen, lens });
    } else if (s.hover) {
      const hover = clampSelectionToFrames(s.hover, this.readyGeoms());
      this.set({ hover, lens: this.computeLensPlacements(hover, false) });
    }
    this.updateSaveControls();
  }

  // ---- profiles ---------------------------------------------------------------------
  setProfile(p: ProfileGeom | null) { this.set({ profile: p, profileOpen: p ? true : this.s.profileOpen }); }
}
