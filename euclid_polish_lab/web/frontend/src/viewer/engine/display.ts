/* How the cubes are shown: the effective settings and transfer groups, the
 * surface-brightness and f_ν scales, display edits, the state reported to the
 * page, rendering, residual scales, heat bars and frame labels. */
import { useDisplay, type DisplaySettings, type TransferGroup } from "../../state/display";
import { areaFactor, areaReference } from "../area";
import { fnuBand, fnuFollows, fnuReference, fnuScale } from "../fnu";
import { prepareCore, type Prepared } from "../color";
import { parseCssColor } from "../colormaps";
import { type CubeRec } from "../cube";
import { heatbarStops, publicationUnitLabel, type HeatbarInfo } from "../export";
import { magInfo, magLabel } from "../readout";
import { finiteSorted, percentile, robustStats } from "../stats";
import { frameAutoStats, prepareColor, renderPrepared, renderSigned, type DisplayParams } from "../render";
import { serializeSelection } from "../selection";
import type { Shown, ViewerMeta, ViewerState } from "../types";
import type { ViewerStoreState } from "./shared";
import { EngineCore } from "./core";

export abstract class EngineDisplay extends EngineCore {
  /** Transfer groups with their own sliders: meta.transfer_groups ∩ {euclid, jwst}, else default.
   *  JWST drops out while the shown JWST frames all follow Euclid (fnu.ts). */
  activeGroups(s: ViewerStoreState = this.s, settings = this.settings()): string[] {
    const g = this.servedGroups(s);
    if (!g.includes("jwst") || !g.includes("euclid")) return g;
    const jwst = Object.values(s.shown).filter((sh) => sh.kind === "cube" && sh.rec.transferGroup === "jwst").map((sh) => sh.rec);
    const follow = jwst.filter((r) => this.followsEuclid(r, s, settings));
    return follow.length && follow.length === jwst.length ? g.filter((x) => x !== "jwst") : g;
  }
  protected servedGroups(s: ViewerStoreState = this.s): string[] {
    const g = (s.meta?.transfer_groups ?? []).filter((x) => x === "euclid" || x === "jwst");
    return g.length ? Array.from(new Set(g)) : ["default"];
  }
  groupOf(rec: { transferGroup?: string; unit?: string; directRgb?: boolean } | null | undefined, settings = this.settings()): string {
    const groups = this.servedGroups();
    if (groups.length === 1 && groups[0] === "default") return "default";
    if (this.followsEuclid(rec, this.s, settings)) return "euclid";
    const g = rec?.transferGroup ?? "default";
    return groups.includes(g) ? g : groups[0];
  }
  transfer(group: string, settings = this.settings()): TransferGroup {
    return settings.groups[group] ?? settings.groups.default ?? { knee: 100, gain: 1, black: 0 };
  }
  displayParams(rec: { transferGroup?: string; pixscale?: number; unit?: string; displayScale?: number; directRgb?: boolean } | null,
    settings = this.settings(), perArea = true): DisplayParams {
    const t = this.transfer(this.groupOf(rec, settings), settings);
    // Per unit area (area.ts) and f_ν (fnu.ts): values × f before the stretch
    // ≡ knee, black and the white reference ÷ f (the same image, native
    // values untouched).
    const f = perArea && rec ? this.displayFactorOf(rec, this.s, settings) : 1;
    return {
      stretch: settings.stretch, knee: t.knee / f, gain: t.gain, black: t.black / f, K0: this.K0() / f,
      colormap: settings.colormap, invert: settings.invert, nanColor: parseCssColor(settings.nanColor),
    };
  }

  // ---- per unit area (area.ts) ------------------------------------------------
  /** The coarsest pixel scale among the shown e⁻ frames (0: one scale only). */
  areaRef(s: ViewerStoreState = this.s): number {
    return areaReference(Object.values(s.shown).filter((sh) => sh.kind === "cube").map((sh) => sh.rec));
  }
  /** A frame's per-area display factor: 1 unless the Display option "Match
   *  surface brightness across pixel scales" is on (and the shown e⁻ tiers
   *  have different pixel scales). */
  areaFactorOf(rec: { pixscale?: number; unit?: string }, s: ViewerStoreState = this.s, settings = this.settings()): number {
    return areaFactor(rec, this.areaRef(s), this.surfaceMatched(settings, s));
  }
  /** Whether e⁻ frames of different pixel scales are matched: the user's choice
   *  when there is one, else yes on real sky (meta.real_sky). */
  surfaceMatched(settings = this.settings(), s: ViewerStoreState = this.s): boolean {
    return settings.matchSurfaceBrightness ?? !!s.meta?.real_sky;
  }
  /** Native → display units of a cube: its served display scale × the per-area
   *  and f_ν factors (for a JWST frame following Euclid: φ, fnu.ts). */
  displayUnitsOf(rec: CubeRec): number {
    return (rec.displayScale > 0 ? rec.displayScale : 1) * this.displayFactorOf(rec);
  }

  // ---- JWST on the Euclid f_ν scale (fnu.ts) --------------------------------
  /** Whether a JWST frame follows Euclid (the option on, MJy/sr, a Euclid group). */
  followsEuclid(rec: { transferGroup?: string; unit?: string; directRgb?: boolean } | null | undefined,
    s: ViewerStoreState = this.s, settings = this.settings()): boolean {
    // a server without the f_ν constants (fnuBand falls back to VIS) leaves JWST on its own scale
    const served = Number(s.meta?.color?.bands?.VIS?.e_per_mjy_sr_arcsec2) > 0;
    return served && fnuFollows(rec, settings.jwstFollowsEuclid, this.servedGroups(s).includes("euclid"));
  }
  /** The Euclid band, reference pixel and φ (display units per MJy/sr) of the f_ν scale. */
  fnuInfo(s: ViewerStoreState = this.s, settings = this.settings()): { band: string; pixscale: number; refFactor: number; phi: number } {
    const color = s.meta?.color;
    const band = fnuBand(settings.color, color);
    const recs = Object.values(s.shown).filter((sh) => sh.kind === "cube").map((sh) => sh.rec as CubeRec);
    const ref = fnuReference(recs, (r) => (r.displayScale > 0 ? r.displayScale : 1) * this.areaFactorOf(r, s, settings), color);
    return { band, pixscale: ref.pixscale, refFactor: ref.factor, phi: fnuScale(color, band, ref) };
  }
  /** A frame's f_ν display factor: φ ÷ its served display scale when it
   *  follows Euclid, else 1. */
  fnuFactorOf(rec: { transferGroup?: string; unit?: string; displayScale?: number; directRgb?: boolean },
    s: ViewerStoreState = this.s, settings = this.settings()): number {
    if (!this.followsEuclid(rec, s, settings)) return 1;
    const phi = this.fnuInfo(s, settings).phi;
    const d = rec.displayScale && rec.displayScale > 0 ? rec.displayScale : 1;
    return phi > 0 ? phi / d : 1;
  }
  /** The per-area × f_ν display factor of a frame (knee, black, white ÷ it). */
  displayFactorOf(rec: { transferGroup?: string; pixscale?: number; unit?: string; displayScale?: number; directRgb?: boolean },
    s: ViewerStoreState = this.s, settings = this.settings()): number {
    return this.areaFactorOf(rec, s, settings) * this.fnuFactorOf(rec, s, settings);
  }

  // ---- display edits (toolbar / keyboard / histogram) -----------------------
  /** A color / transfer edit goes where the effective value comes from: this
   *  viewer's override when it has one (or is unlinked), else the Display panel. */
  setColor(color: string) {
    const o = this.s.override;
    if ("color" in o || !this.linked()) this.set({ override: { ...o, color: color as DisplaySettings["color"] } });
    else useDisplay.getState().set({ color: color as DisplaySettings["color"] });
    this.afterDisplayChange();
  }
  setTransfer(group: string, patch: Partial<TransferGroup>) {
    const o = this.s.override;
    if ((o.groups && group in o.groups) || !this.linked()) {
      const cur = this.transfer(group);
      this.set({ override: { ...o, groups: { ...(o.groups ?? {}), [group]: { ...cur, ...patch } } } });
    } else {
      useDisplay.getState().setGroup(group, patch);
    }
    this.afterDisplayChange();
  }
  setOverride(patch: Partial<DisplaySettings>) {
    this.set({ override: { ...this.s.override, ...patch } });
    this.afterDisplayChange();
  }
  /** Stretch, colormap, invert, NaN color … from the viewer's Display
   *  popover: each field goes to the Display panel while linked and not
   *  overridden here, else to this viewer's override. */
  setDisplay(patch: Partial<Omit<DisplaySettings, "groups" | "color" | "linked">>) {
    const toStore: Partial<DisplaySettings> = {}, toOverride: Partial<DisplaySettings> = {};
    const linked = this.linked();
    for (const [k, v] of Object.entries(patch) as [keyof DisplaySettings, never][]) {
      if (linked && !(k in this.s.override)) toStore[k] = v; else toOverride[k] = v;
    }
    if (Object.keys(toStore).length) useDisplay.getState().set(toStore);
    if (Object.keys(toOverride).length) this.set({ override: { ...this.s.override, ...toOverride } });
    this.afterDisplayChange();
  }
  /** Stop following the Display panel (a copy of it becomes this viewer's own). */
  setUnlinked(unlinked: boolean) {
    if (unlinked) {
      const cur = this.settings();
      this.set({ unlinked: true, override: { ...cur, groups: { ...cur.groups } } });
    } else {
      this.set({ unlinked: false, override: {} });
    }
    this.afterDisplayChange();
  }
  /** Color changed (store or override): refresh the overlays. */
  afterDisplayChange() {
    this.refreshOverlays();
    this.notify();
  }

  // ---- state out --------------------------------------------------------------
  getState(): ViewerState {
    const s = this.s;
    const settings = this.settings();
    const transfers: Record<string, { knee: number; gain: number }> = {};
    for (const g of this.activeGroups()) { const t = this.transfer(g, settings); transfers[g] = { knee: t.knee, gain: t.gain }; }
    const first = transfers[this.activeGroups()[0]] ?? { knee: 100, gain: 1 };
    const obj = s.meta?.objects?.[s.index];
    return {
      index: s.index, id: typeof obj?.id === "string" ? obj.id : null,
      tier: s.tiers[0], tiers: s.tiers.slice(), color: settings.color, layout: s.layout,
      knee: first.knee, gain: first.gain, transfers, params: { ...s.params },
      selection: serializeSelection(s.frozen), view: s.view, tool: s.tool, compare: s.compare,
    };
  }
  notify() { if (!this.destroyed) this.onState?.(this.getState()); }

  // ---- color prepare + render ------------------------------------------------
  prepare(rec: CubeRec, color: string, scheme: string[] | undefined): Prepared {
    const key = `${rec.key}:${color}:${scheme ? scheme.join(",") : ""}`;
    const hit = this.prepCache.get(key);
    if (hit) return hit;
    const prepared = prepareCore(rec, (this.s.meta as ViewerMeta).color, color, scheme);
    this.prepCache.set(key, prepared);
    if (this.prepCache.size > 48) this.prepCache.delete(this.prepCache.keys().next().value as string);
    return prepared;
  }

  /** The ImageData of a frame's content with the current display settings. */
  renderShown(shown: Shown, settings = this.settings()): ImageData | null {
    if (!this.s.meta) return null;
    if (shown.kind === "cube") {
      const { color, scheme } = prepareColor(settings.color, settings.rgb);
      return renderPrepared(this.prepare(shown.rec, color, scheme), this.displayParams(shown.rec, settings));
    }
    const rec = shown.rec;
    const k = Math.max(0, rec.bands.indexOf(settings.color));
    const band = new Float32Array(rec.h * rec.w);
    for (let p = 0; p < band.length; p++) band[p] = rec.data[p * rec.c + k];
    const params = this.displayParams(rec, settings, false);   // a residual has its own scale
    if (shown.op !== "diff") {
      return renderSigned(band, rec.w, rec.h, { ...params, gain: 1, colormap: settings.residualColormap, scale: "linear", range: shown.op === "ratio" ? 2 : 5 });
    }
    const st = this.residualScale_(rec.key, k, band);
    // Its own scale: the image gain / black point do not apply to a residual.
    return renderSigned(band, rec.w, rec.h, {
      ...params, gain: 1, knee: st.knee, range: st.range, colormap: settings.residualColormap, scale: "asinh",
    });
  }

  /** A − B is scaled by its own noise: knee = σ(MAD), white at the 99.5th
   *  percentile of |A − B| (the image knee would flatten a few-e⁻ residual). */
  protected residualScale_(key0: string, k: number, band: Float32Array): { knee: number; range: number } {
    const key = `${key0}:${k}`;
    let st = this.residualScale.get(key);
    if (!st) {
      const abs = Float32Array.from(band, (v) => Math.abs(v));
      const sigma = robustStats(band).sigma;
      const knee = sigma > 0 ? sigma : Math.max(percentile(finiteSorted(abs), 50), 1e-12);
      st = { knee, range: Math.max(percentile(finiteSorted(abs), 99.5), 3 * knee) };
      this.residualScale.set(key, st);
      if (this.residualScale.size > 64) this.residualScale.delete(this.residualScale.keys().next().value as string);
    }
    return st;
  }

  /** How a residual tier is displayed (the figure's signed heat bar). */
  residualDisplay(tier: string, settings = this.settings()): { scale: "asinh" | "linear"; knee: number; range: number; band: string } | null {
    const shown = this.s.shown[tier];
    if (!shown || shown.kind !== "residual") return null;
    const rec = shown.rec;
    const k = Math.max(0, rec.bands.indexOf(settings.color));
    const bandName = rec.bands[k] ?? "";
    if (shown.op !== "diff") return { scale: "linear", knee: 1, range: shown.op === "ratio" ? 2 : 5, band: bandName };
    const band = new Float32Array(rec.h * rec.w);
    for (let p = 0; p < band.length; p++) band[p] = rec.data[p * rec.c + k];
    return { scale: "asinh", ...this.residualScale_(rec.key, k, band), band: bandName };
  }

  /** The publication heat bar of one frame: its unit and display scale,
   *  and the display it is rendered with — stretch, black
   *  point, the auto limits of asinh-auto / zscale, colormap and invert —
   *  so the exported plate is labeled with what its panels show. */
  heatbarInfo(tier: string, settings = this.settings()): HeatbarInfo | null {
    const shown = this.s.shown[tier];
    if (!shown || !this.s.meta) return null;
    const rec = shown.rec;
    const t = this.transfer(this.groupOf(rec, settings), settings);
    const bandLabel = settings.color === "lupton" ? "Lupton RGB"
      : settings.color === "temp" ? "temperature composite"
        : settings.color === "rgb" ? `RGB ${settings.rgb.join("/")}`
          : rec.bands.length === 1 ? rec.bands[0] : settings.color;
    if (shown.kind === "residual") {
      const res = this.residualDisplay(tier, settings);
      if (!res) return null;
      return {
        band: res.band || bandLabel, knee: t.knee, gain: t.gain, log: false, unit: publicationUnitLabel(rec.unit), scale: 1,
        signed: { scale: res.scale, knee: res.knee, range: res.range, label: this.tierLabel(tier), stops: heatbarStops(settings.residualColormap, settings.invert, "gray", 9) },
      };
    }
    const cubeRec = shown.rec;
    const { color, scheme } = prepareColor(settings.color, settings.rgb);
    const prep = this.prepare(cubeRec, color, scheme);
    const info: HeatbarInfo = {
      band: bandLabel, knee: t.knee, gain: t.gain,
      log: prep.mode === "gray-log" || this.s.meta.color?.render_mode === "log",
      unit: publicationUnitLabel(cubeRec.unit || this.tierMeta(tier)?.unit),
      // native = display ÷ (served display scale × per-area × f_ν factor)
      scale: (cubeRec.displayScale > 0 ? cubeRec.displayScale : 1) * this.displayFactorOf(cubeRec, this.s, settings),
      stretch: settings.stretch, black: t.black,
      stops: heatbarStops(settings.colormap, settings.invert, prep.mode),
    };
    if (settings.stretch === "asinh-auto" || settings.stretch === "zscale") {
      const st = frameAutoStats(prep);
      // the frame's limits in the bar's display units (× the per-area and
      // f_ν factors, which `scale` divides back out)
      const f = (prep.factor > 0 ? prep.factor : 1) / this.displayFactorOf(cubeRec, this.s, settings);
      info.auto = settings.stretch === "zscale"
        ? { lo: st.z1 / f, hi: st.z2 / f }
        : { lo: st.lo / f, hi: st.hi / f, knee: st.knee / f };
    }
    return info;
  }

  /** Frame labels: tier label + magnitude. */
  refreshOverlays() {
    const s = this.s;
    if (!s.meta) return;
    const color = this.settings().color;
    const overlay: Record<string, string> = {};
    const mags: Record<string, string> = {};
    for (const [tier, shown] of Object.entries(s.shown)) {
      if (shown.kind === "residual") {
        const sig = shown.op === "chi" ? " (σ: robust MAD)" : "";
        overlay[tier] = `${this.tierLabel(tier)}${sig}`;
        continue;
      }
      const mag = magLabel(magInfo(shown.rec, s.meta.color, color));
      overlay[tier] = (shown.rec.label || this.tierLabel(tier)) + mag;
      if (mag) mags[tier] = mag.replace(/^ · /, "");
    }
    this.set({ overlay: { ...s.overlay, ...overlay }, mags });
  }
}
