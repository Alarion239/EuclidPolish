/* Geometry: the mounted frames, matched crops through the WCS, the shared
 * pan / zoom view and the pixel readout. */
import { writeStorage } from "../../state/storage";
import { SNAP_MIN_FILL, frameDpr, snappedDrawSide, zoomPreset } from "../draw";
import { pixelValues } from "../readout";
import { prepareColor } from "../render";
import { clampSelectionToFrames, frameLayout, resolveCrop, type Crop, type FrameGeom, type FrameLayout, type Selection } from "../selection";
import type { ReadoutTier, Shown } from "../types";
import { pixToSky, skyToPix } from "../wcs";
import { VIEW_MAX_ZOOM, PIXEL_EXACT_STORAGE_KEY } from "./shared";
import type { FrameHandle } from "./shared";
import { EngineLoading } from "./loading";

export abstract class EngineView extends EngineLoading {
  // ---- provided by a later layer ------------------------------------------
  abstract refreshLenses(): void;
  abstract clearAllLenses(): void;

  // ---- frames / geometry ----------------------------------------------------------
  registerFrame(h: FrameHandle): () => void {
    this.frames.set(h.tier, h);
    return () => { if (this.frames.get(h.tier) === h) this.frames.delete(h.tier); };
  }

  geomOf(tier: string): FrameGeom | null {
    const shown = this.s.shown[tier];
    const st = this.s.status[tier];
    if (!shown) return null;
    const rec = shown.rec;
    return { tier, width: rec.w, height: rec.h, pixscale: rec.pixscale > 0 ? rec.pixscale : null, ready: st?.kind === "ready" };
  }
  readyGeoms(): FrameGeom[] {
    return this.frameKeys().map((k) => this.geomOf(k)).filter((g): g is FrameGeom => !!g && g.ready);
  }
  /** `sel` as `tier` sees it. A selection (the pan/zoom view, the lens, the
   *  frozen crop) is made on one tier (`sourceTier`); its center is that
   *  tier's point mapped through both tiers' WCS (as the readout and the
   *  profiles are), so frames whose footprints differ slightly still show the
   *  same sky. Without a WCS on either side (or when the source tier is not
   *  shown) the normalized (u, v) is shared as-is. The side is angular. */
  selectionOn(tier: string, sel: Selection): Selection {
    const src = sel.sourceTier;
    if (!src || src === tier) return sel;
    const a = this.s.shown[src]?.rec, b = this.s.shown[tier]?.rec;
    if (!a || !b || !a.wcs || !b.wcs) return sel;
    const p = this.mapPoint(src, tier, sel.u * a.w, sel.v * a.h);
    if (!p || !Number.isFinite(p.x) || !Number.isFinite(p.y)) return sel;
    return { ...sel, u: p.x / b.w, v: p.y / b.h };
  }
  /** The pixel crop of `sel` on `tier` (matched through the WCS). */
  cropOf(tier: string, sel: Selection | null): Crop | null {
    const g = this.geomOf(tier);
    return g && sel ? resolveCrop(g, this.selectionOn(tier, sel)) : null;
  }
  /** Which part of the image `tier`'s frame of side S draws for `view`: the
   *  view's crop filling the frame, or the whole image at the grid's snapped
   *  side (an integer multiple of native pixels in device px, draw.ts),
   *  centered. Markers, the readout, the lens, profiles, swipe and the PNG
   *  export all go through this rectangle. */
  layoutOf(tier: string, S?: number, view: Selection | null = this.s.view): FrameLayout | null {
    const g = this.geomOf(tier);
    const h = this.frames.get(tier);
    if (!g) return null;
    const size = S ?? h?.size() ?? 1;
    if (view) return frameLayout(g, this.selectionOn(tier, view), size);
    const dpr = frameDpr();
    return frameLayout(g, null, size, this.drawSide(size, dpr), dpr);
  }
  /** The whole image's drawn side (css px) in a frame of side S: ONE side for
   *  every frame of the grid (draw.ts snappedDrawSide), so frames of different
   *  pixel scales show the same sky at the same size. */
  drawSide(S: number, dpr = frameDpr()): number {
    const extents = this.frameKeys().map((k) => this.geomOf(k)).filter((g): g is FrameGeom => !!g && g.width > 0)
      .map((g) => Math.max(g.width, g.height));
    return snappedDrawSide(S, dpr, extents, this.s.pixelExact ? 0 : SNAP_MIN_FILL);
  }
  setPixelExact(on: boolean) {
    if (on === this.s.pixelExact) return;
    writeStorage(PIXEL_EXACT_STORAGE_KEY, on ? "1" : "0");
    this.set({ pixelExact: on });
    this.afterViewChange();
  }

  // ---- pan / zoom view ------------------------------------------------------------
  /** Zoom the shared view by `factor` about normalized (u, v) of `tier`. */
  zoomView(tier: string, factor: number, anchor?: { u: number; v: number }) {
    const g = this.geomOf(tier) ?? this.readyGeoms()[0];
    if (!g) return;
    const frames = this.readyGeoms();
    const cur = this.s.view;
    const crop = cur ? this.cropOf(g.tier, cur) : null;
    const extent = Math.min(g.width, g.height);
    const side = crop ? crop.side : extent;
    const nextSide = Math.max(extent / VIEW_MAX_ZOOM, Math.min(extent, side / factor));
    if (nextSide >= extent - 1e-9) { this.set({ view: null }); this.afterViewChange(); return; }
    const cu = cur ? (crop as NonNullable<typeof crop>).cx / g.width : 0.5;
    const cv = cur ? (crop as NonNullable<typeof crop>).cy / g.height : 0.5;
    const a = anchor ?? { u: cu, v: cv };
    // keep the anchor fixed on screen: new center = a + (c − a)·(nextSide/side)
    const r = nextSide / side;
    const u = a.u + (cu - a.u) * r;
    const v = a.v + (cv - a.v) * r;
    const pixscale = g.pixscale;
    const view: Selection = {
      u, v, angularSideArcsec: pixscale ? nextSide * pixscale : null, relativeSide: nextSide / extent, sourceTier: g.tier,
    };
    this.set({ view: clampSelectionToFrames(view, frames) });
    this.afterViewChange();
  }
  /** Pan the view by a frame-pixel drag delta on `tier`. */
  panBy(tier: string, dX: number, dY: number, start: Selection) {
    const g = this.geomOf(tier);
    const L = this.layoutOf(tier);
    if (!g || !L || !this.s.view) return;
    const du = -(dX * (L.sw / L.dw)) / g.width;
    const dv = -(dY * (L.sh / L.dh)) / g.height;
    // The drag is measured on `tier`: move the view's center in its coordinates.
    const base = this.selectionOn(tier, start);
    this.set({ view: clampSelectionToFrames({ ...base, sourceTier: tier, u: base.u + du, v: base.v + dv }, this.readyGeoms()) });
    this.afterViewChange();
  }
  /** One zoom step (+ / −, the bar, `ViewerApi.zoomBy`): by about `factor`,
   *  landing on an integer device-pixel magnification of the finest shown
   *  tier (draw.ts zoomPreset; coarser tiers on integer fractions of its
   *  grid are then integers too). Out past the smallest zoomed view: fit. */
  zoomBy(factor: number) {
    if (!(factor > 0) || factor === 1) return;
    const geoms = this.frameKeys().map((k) => this.geomOf(k)).filter((g): g is FrameGeom => !!g && g.width > 0 && g.height > 0);
    const ref = geoms.reduce<FrameGeom | null>((a, g) => (!a || Math.max(g.width, g.height) > Math.max(a.width, a.height) ? g : a), null);
    if (!ref) return;
    const S = this.frames.get(ref.tier)?.size() ?? 0;
    if (!(S > 0)) { this.zoomView(ref.tier, factor); return; }
    const dpr = frameDpr();
    const D = S * dpr;
    const extent = Math.min(ref.width, ref.height);
    const full = D / extent;
    const fit = (this.drawSide(S, dpr) * dpr) / Math.max(ref.width, ref.height);
    const crop = this.s.view ? this.cropOf(ref.tier, this.s.view) : null;
    const m = crop ? D / crop.side : fit;
    const next = zoomPreset(m, factor, { fit, full, max: full * VIEW_MAX_ZOOM });
    if (next === "fit") { if (this.s.view) this.resetView(); return; }
    if (Math.abs(next - m) < 1e-9) return;
    this.zoomView(ref.tier, (crop ? crop.side : extent) / (D / next));
  }
  resetView() { this.set({ view: null }); this.afterViewChange(); }
  setViewSelection(view: Selection | null) {
    this.set({ view: view ? clampSelectionToFrames(view, this.readyGeoms()) : null });
    this.afterViewChange();
  }
  protected afterViewChange() {
    for (const h of this.frames.values()) h.redraw();
    if (this.s.hover || this.s.frozen) this.refreshLenses();
    this.notify();
  }
  zoomTo(ra: number, dec: number, fovArcsec = 5): boolean {
    for (const k of this.frameKeys()) {
      const shown = this.s.shown[k];
      if (!shown || !shown.rec.wcs) continue;
      const p = skyToPix(shown.rec.wcs, ra, dec);
      if (!p) continue;
      const rec = shown.rec;
      const u = (p.x + 0.5) / rec.w, v = (p.y + 0.5) / rec.h;
      if (u < 0 || u > 1 || v < 0 || v > 1) continue;
      this.setViewSelection({ u, v, angularSideArcsec: fovArcsec, relativeSide: rec.pixscale > 0 ? fovArcsec / rec.pixscale / Math.min(rec.w, rec.h) : 0.2, sourceTier: k });
      return true;
    }
    return false;
  }

  // ---- readout ------------------------------------------------------------------
  /** The pointer is over (fx, fy) — continuous image coordinates — of `tier`. */
  hoverAt(tier: string, fx: number, fy: number) {
    const s = this.s;
    const src = s.shown[tier];
    const srcRec = src?.rec ?? null;
    const srcW = srcRec?.w ?? this.geomOf(tier)?.width ?? 1;
    const srcH = srcRec?.h ?? this.geomOf(tier)?.height ?? 1;
    const sky = srcRec?.wcs ? pixToSky(srcRec.wcs, fx - 0.5, fy - 0.5) : null;
    const tiers: ReadoutTier[] = [];
    for (const k of this.frameKeys()) {
      const shown = s.shown[k];
      if (!shown) continue;
      const rec = shown.rec;
      let px: number, py: number;
      if (k === tier) { px = fx; py = fy; }
      else if (sky && rec.wcs) {
        const p = skyToPix(rec.wcs, sky.ra, sky.dec);
        if (!p) continue;
        px = p.x + 0.5; py = p.y + 0.5;
      } else {
        px = (fx / srcW) * rec.w; py = (fy / srcH) * rec.h;
      }
      const ix = Math.floor(px), iy = Math.floor(py);
      const inside = ix >= 0 && iy >= 0 && ix < rec.w && iy < rec.h;
      const bands = shown.kind === "cube"
        ? (rec.bands.length === rec.c ? rec.bands : (s.meta?.band_names ?? []).slice(0, rec.c))
        : rec.bands;
      tiers.push({
        tier: k, label: this.tierLabel(k), x: inside ? ix : null, y: inside ? iy : null, fx: px, fy: py,
        bands, values: inside ? pixelValues(rec, ix, iy) : null,
        unit: shown.kind === "cube" ? (rec.unit || this.tierMeta(k)?.unit || "") : rec.unit,
      });
    }
    this.set({ readout: { tier, sky, tiers } });
  }
  clearReadout() { if (this.s.readout) this.set({ readout: null }); }

  /** A continuous point of `from` on the grid of `to`: through the sky when
   *  both tiers have a WCS, else by normalized position. */
  mapPoint(from: string, to: string, fx: number, fy: number): { x: number; y: number } | null {
    if (from === to) return { x: fx, y: fy };
    const a = this.s.shown[from]?.rec, b = this.s.shown[to]?.rec;
    if (!a || !b) return null;
    if (a.wcs && b.wcs) {
      const sky = pixToSky(a.wcs, fx - 0.5, fy - 0.5);
      const p = sky ? skyToPix(b.wcs, sky.ra, sky.dec) : null;
      return p ? { x: p.x + 0.5, y: p.y + 0.5 } : null;
    }
    return { x: (fx / a.w) * b.w, y: (fy / a.h) * b.h };
  }

  /** The prepared color mode a frame renders in (temp legend, histogram). */
  preparedMode(shown: Shown, settings = this.settings()): string {
    if (shown.kind !== "cube" || !this.s.meta) return "signed";
    const { color, scheme } = prepareColor(settings.color, settings.rgb);
    return this.prepare(shown.rec, color, scheme).mode;
  }

  /** A frame's pixels changed: lens popups redraw. */
  bumpDrawn() { if (this.s.hover || this.s.frozen) this.set({ drawn: this.s.drawn + 1 }); }
}
