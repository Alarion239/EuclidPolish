/* Loading: meta, object lookup, the cubes of every frame with revision
 * guards, prefetch, in-place parameter refresh and the BHR convolution. */
import { isAbortError } from "../../api/client";
import { mergeDisplay, useDisplay, type DisplaySettings } from "../../state/display";
import { cubeKey, cubeUrl, fetchMeta, metaUrl, noteMeta, ViewerError, type CubeRec } from "../cube";
import { computeResidual, parseResidualKey, residualMismatch } from "../residual";
import type { FrameStatus, Shown, ViewerMeta } from "../types";
import { errMessage } from "./shared";
import { EngineDisplay } from "./display";

export abstract class EngineLoading extends EngineDisplay {
  // ---- provided by a later layer ------------------------------------------
  abstract clearAllLenses(): void;
  abstract hideHover(): void;
  abstract updateSaveControls(): void;

  // ---- meta + loading ---------------------------------------------------------
  /** Load the collection meta (shared with the page through the query
   *  cache). The collection's cached cubes are dropped only when the meta
   *  changed or on an explicit reload (`force`) — never merely on mount. */
  async loadMeta({ force = false } = {}): Promise<void> {
    const s = this.s;
    let meta: ViewerMeta;
    try {
      meta = await fetchMeta<ViewerMeta>(this.collection, s.params, this.life.signal, { force });
    } catch (e) {
      if (isAbortError(e) || this.destroyed) return;
      this.set({ metaError: errMessage(e), meta: null });
      throw e;
    }
    if (this.destroyed) return;
    const params = { ...this.s.params };
    const bhr = meta.bhr_fwhm_control;
    if (bhr) {
      const param = bhr.param || "bhr_fwhm_arcsec";
      if (params[param] == null) params[param] = String(Number(bhr.default_arcsec));
    }
    const jwstOptions = meta.jwst_band_options || [];
    if (jwstOptions.length && !jwstOptions.some((o) => o.value === params.jwst_band)) params.jwst_band = jwstOptions[0].value;
    // Cubes cached under a different meta may be stale (a regenerated SR, a
    // new field); an unchanged meta keeps them, so a remount downloads nothing.
    const changed = noteMeta(metaUrl(this.collection, s.params), meta);
    if (changed || force) this.cache.deletePrefix(`${this.collection}|`);
    this.prepCache.clear();
    this.set({ meta, metaError: null, params });
    // The object first (initialId / the URL's object), THEN its tiers: which
    // tiers are available is per object, so filtering before the object is
    // known could settle on a tier that object does not have.
    if (this.initialId) {
      const id = this.initialId;
      this.initialId = null;
      await this.resolveId(id);
      if (this.destroyed) return;
    }
    if (meta.count > 0) this.set({ index: Math.max(0, Math.min(this.s.index, meta.count - 1)) });
    const tierKeys = (meta.tiers || []).map((t) => t.key);
    let tiers = this.s.tiers.filter((t) => tierKeys.includes(t) && !this.tierDisabled(t));
    if (!tiers.length) {
      const def = meta.default_tier as string;
      const firstEnabled = (meta.tiers || []).find((t) => !this.tierDisabled(t.key));
      tiers = tierKeys.includes(def) && !this.tierDisabled(def) ? [def]
        : firstEnabled ? [firstEnabled.key] : tierKeys.slice(0, 1);
    }
    // A narrow viewer opens with at most `tierLimit` tiers (canonical order);
    // the rest stay one click away (chips, blink, swipe).
    if (this.tierLimit != null) {
      tiers = tierKeys.filter((k) => tiers.includes(k)).slice(0, this.tierLimit);
      this.tierLimit = null;
    }
    const residuals = this.s.residuals.filter((k) => {
      const r = parseResidualKey(k);
      return !!r && tierKeys.includes(r.a) && tierKeys.includes(r.b);
    });
    this.set({ tiers, residuals });
    if (this.initialTiers == null) this.initialTiers = tiers.slice();
  }

  /** Index of an object id (meta objects, else the server's ?id= lookup). */
  async resolveId(id: string): Promise<boolean> {
    const objs = this.s.meta?.objects ?? [];
    const i = objs.findIndex((o) => o.id === id);
    if (i >= 0) { this.set({ index: i }); return true; }
    try {
      const m = await fetchMeta<ViewerMeta>(this.collection, { ...this.s.params, id }, this.life.signal);
      if (Number.isInteger(m.index)) { this.set({ index: m.index as number }); return true; }
    } catch { /* unknown id */ }
    return false;
  }

  protected cacheKeyFor(tier: string, index: number) {
    return cubeKey(this.collection, tier, index, this.s.params);
  }

  fetchCube(tier: string, index: number, signal?: AbortSignal): Promise<CubeRec> {
    const key = this.cacheKeyFor(tier, index);
    return this.cache.load(key, cubeUrl(this.collection, index, tier, this.s.params), signal ?? this.life.signal);
  }

  protected setStatus(tier: string, st: FrameStatus) {
    this.set({ status: { ...this.s.status, [tier]: st } });
  }
  protected setShown(tier: string, shown: Shown | null) {
    const next = { ...this.s.shown };
    if (shown) next[tier] = shown; else delete next[tier];
    this.set({ shown: next });
  }
  protected failureStatus(tier: string, e: unknown): FrameStatus {
    if (!this.tierAvail(tier)) return { kind: "missing", message: this.missingTierLabel(tier) };
    const hint = this.s.meta?.missing_tier_labels?.[tier];
    return { kind: "error", message: errMessage(e), hint };
  }

  /** Load + show the current index across every frame. */
  async show({ preserveFrozen = false } = {}): Promise<void> {
    const revision = ++this.showRevision;
    if (!preserveFrozen) this.clearAllLenses();
    else this.hideHover();
    const meta = this.s.meta;
    if (!meta || meta.count === 0) {
      const msg = meta?.empty_label || "No cutouts available.";
      const status: Record<string, FrameStatus> = {};
      for (const k of this.frameKeys()) status[k] = { kind: "missing", message: msg };
      this.set({ status, shown: {} });
      this.notify();
      return;
    }
    const index = Math.max(0, Math.min(this.s.index, meta.count - 1));
    const params = { ...this.s.params };
    if (!this.jwstBandAvailable(params.jwst_band || "colour") && params.jwst_band) {
      params.jwst_band = "colour";
    }
    this.set({ index, params });
    const keys = this.frameKeys();
    this.set({ shown: {}, status: Object.fromEntries(keys.map((k) => [k, { kind: "loading" } as FrameStatus])), readout: null });
    this.updateSaveControls();
    await Promise.all(keys.map(async (tier) => {
      if (!this.tierAvail(tier)) { this.setStatus(tier, { kind: "missing", message: this.missingTierLabel(tier) }); return; }
      const tierRevision = this.tierRefreshRevisions.get(tier) || 0;
      const stale = () => revision !== this.showRevision || this.s.index !== index || !this.frameKeys().includes(tier)
        || (this.tierRefreshRevisions.get(tier) || 0) !== tierRevision;
      try {
        const shown = await this.loadShown(tier, index);
        if (stale()) return;
        this.setShown(tier, shown);
        this.setStatus(tier, { kind: "ready" });
      } catch (e) {
        if (stale() || isAbortError(e)) return;
        this.setStatus(tier, this.failureStatus(tier, e));
      }
    }));
    if (revision !== this.showRevision || this.s.index !== index) return;
    this.refreshOverlays();
    this.prefetch(index);
    this.notify();
  }

  /** A served cube, or a residual computed from two served cubes. */
  protected async loadShown(tier: string, index: number): Promise<Shown> {
    const r = parseResidualKey(tier);
    if (!r) return { kind: "cube", rec: await this.fetchCube(tier, index) };
    const [A0, B0] = await Promise.all([this.fetchCube(r.a, index), this.fetchCube(r.b, index)]);
    // Units: X-Cube-Unit, else the meta tier's (as the readout reads them).
    const A = { ...A0, unit: A0.unit || this.tierMeta(r.a)?.unit || "" };
    const B = { ...B0, unit: B0.unit || this.tierMeta(r.b)?.unit || "" };
    const why = residualMismatch(A, B);
    if (why) throw new ViewerError(0, `${this.tierLabel(r.a)} (${A.w}×${A.h}) and ${this.tierLabel(r.b)} (${B.w}×${B.h}) ${why}`);
    const res = computeResidual(r.op, A, B);
    if (!res) throw new ViewerError(0, `${this.tierLabel(r.a)} and ${this.tierLabel(r.b)} cannot be combined`);
    const fine = res.h === A.h ? A : B;
    return {
      kind: "residual", op: r.op, a: r.a, b: r.b,
      rec: { ...res, key: `${A.key}~${B.key}~${r.op}`, pixscale: fine.pixscale, wcs: fine.wcs, displayScale: 1, transferGroup: A.transferGroup },
    };
  }

  /** Warm the cubes of the next indices (+1..+3, −1) for every frame — each
   *  neighbor's own tiers only (meta.objects[j].tiers: a tile without JWST
   *  is not asked for it), and nothing for a viewer without navigation. */
  prefetch(index: number) {
    const s = this.s;
    if (!this.nav || s.params.psf_warp === "1" || !s.meta) return;
    for (const di of [1, 2, 3, -1]) {
      const j = index + di;
      if (j < 0 || j >= s.meta.count) continue;
      for (const t of this.frameKeys()) {
        const r = parseResidualKey(t);
        for (const key of r ? [r.a, r.b] : [t]) if (this.tierAvailAt(key, j)) this.fetchCube(key, j).catch(() => {});
      }
    }
  }

  /** Refresh only the visible cubes after a parameter change (frames stay mounted). */
  async refreshVisible(): Promise<void> {
    const meta = this.s.meta;
    if (!meta || meta.count === 0) return;
    const token = ++this.paramRefreshToken;
    const revision = ++this.showRevision;
    const index = this.s.index;
    this.cache.deletePrefix(`${this.collection}|`);
    this.prepCache.clear();
    this.updateSaveControls();
    const keys = this.frameKeys();
    await Promise.all(keys.map(async (tier) => {
      if (!this.tierAvail(tier)) return;
      const stale = () => token !== this.paramRefreshToken || revision !== this.showRevision
        || this.s.index !== index || !this.frameKeys().includes(tier);
      this.setStatus(tier, { kind: "loading" });
      try {
        const shown = await this.loadShown(tier, index);
        if (stale()) return;
        this.setShown(tier, shown);
        this.setStatus(tier, { kind: "ready" });
      } catch (e) {
        if (stale() || isAbortError(e)) return;
        this.setStatus(tier, this.failureStatus(tier, e));
      }
    }));
    if (token === this.paramRefreshToken && revision === this.showRevision && this.s.index === index) {
      this.refreshOverlays();
      this.notify();
    }
  }

  /** Refresh one parameter-derived tier (the BHR convolution) in place. */
  async refreshTier(tier: string): Promise<void> {
    const meta = this.s.meta;
    if (!meta || meta.count === 0 || !this.s.tiers.includes(tier) || !this.tierAvail(tier)) return;
    const token = ++this.paramRefreshToken;
    const revision = this.showRevision;
    const tierRevision = (this.tierRefreshRevisions.get(tier) || 0) + 1;
    this.tierRefreshRevisions.set(tier, tierRevision);
    const index = this.s.index;
    const stale = () => token !== this.paramRefreshToken || revision !== this.showRevision
      || this.s.index !== index || this.tierRefreshRevisions.get(tier) !== tierRevision;
    this.setStatus(tier, { kind: "loading" });
    try {
      const rec = await this.fetchCube(tier, index);
      if (stale()) return;
      this.setShown(tier, { kind: "cube", rec });
      this.setStatus(tier, { kind: "ready" });
      this.refreshOverlays();
    } catch (e) {
      if (stale() || isAbortError(e)) return;
      this.setStatus(tier, this.failureStatus(tier, e));
    }
    if (!stale()) this.notify();
  }

  setParam(key: string, value: string, { reloadMeta = true } = {}) {
    const params = { ...this.s.params, [key]: value };
    this.set({ params });
    if (key === "jwst_band") {
      // The temperature band is a choice about THIS viewer's JWST frame: its
      // Temp color is a per-viewer override (the Display panel, and so every
      // other linked viewer, keeps its color); leaving it drops the override.
      if (value === "temperature") this.setOverride({ color: "temp" });
      else if (this.settings().color === "temp") {
        const { color: _drop, ...rest } = this.s.override;
        void _drop;
        if (this.s.unlinked || mergeDisplay(useDisplay.getState(), rest).color === "temp") {
          this.setOverride({ color: (this.s.meta?.band_names[0] ?? "VIS") as DisplaySettings["color"] });
        } else {
          this.set({ override: rest });
          this.afterDisplayChange();
        }
      }
    }
    if (reloadMeta) this.loadMeta().then(() => this.show(), () => this.show());
  }

  setBhrFwhm(arcsec: number) {
    const param = this.s.meta?.bhr_fwhm_control?.param || "bhr_fwhm_arcsec";
    this.set({ params: { ...this.s.params, [param]: String(Number(arcsec.toFixed(6))) } });
    if (this.bhrRefreshTimer) clearTimeout(this.bhrRefreshTimer);
    this.bhrRefreshTimer = setTimeout(() => { void this.refreshTier("bhr"); }, 90);
  }
}
