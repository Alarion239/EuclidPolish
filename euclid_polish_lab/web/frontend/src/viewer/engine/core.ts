/* The engine's state: the per-instance store, the loading bookkeeping and
 * the small questions about tiers that every layer asks. */
import { createStore, type StoreApi } from "zustand/vanilla";
import { mergeDisplay, useDisplay, type DisplaySettings } from "../../state/display";
import { readStorage } from "../../state/storage";
import { plainLabel, reservedBarRows, safeStorage } from "../barModel";
import { shownBandIndex, type Prepared } from "../color";
import { sharedCubeCache } from "../cube";
import { parseResidualKey, residualLabel } from "../residual";
import type { ImageViewerProps, ViewerState } from "../types";
import { PLAY_INTERVAL_MS, PIXEL_EXACT_STORAGE_KEY, savedViewLayout } from "./shared";
import type { FrameHandle, ViewerStoreState } from "./shared";

export abstract class EngineCore {
  readonly collection: string;
  readonly store: StoreApi<ViewerStoreState>;
  readonly id: string;
  protected cache = sharedCubeCache;
  protected prepCache = new Map<string, Prepared>();
  protected residualScale = new Map<string, { knee: number; range: number }>();
  readonly frames = new Map<string, FrameHandle>();
  protected showRevision = 0;
  protected paramRefreshToken = 0;
  protected tierRefreshRevisions = new Map<string, number>();
  protected bhrRefreshTimer: ReturnType<typeof setTimeout> | null = null;
  protected playTimer: ReturnType<typeof setInterval> | null = null;
  protected blinkTimer: ReturnType<typeof setInterval> | null = null;
  protected saveController: AbortController | null = null;
  protected life = new AbortController();
  protected destroyed = false;
  protected selectionRevision = 0;
  protected initialId: string | null;
  protected onState: ((s: ViewerState) => void) | undefined;
  protected recorder: { stop: () => void } | null = null;
  /** At most this many tiers on the first load (a narrow viewer), then null. */
  protected tierLimit: number | null;
  /** The tiers the viewer settled on at its first load (UrlSync's default). */
  initialTiers: string[] | null = null;
  /** Whether the viewer navigates (the bar's ◀ ▶): only then are neighbors prefetched. */
  nav = true;

  constructor(props: Pick<ImageViewerProps, "collection" | "params" | "tiers" | "initialIndex" | "initialId" | "id" | "display" | "nav"> & { maxTiers?: number | null }) {
    this.collection = props.collection;
    this.id = props.id ?? props.collection;
    this.initialId = props.initialId ?? null;
    this.tierLimit = props.maxTiers && props.maxTiers > 0 ? props.maxTiers : null;
    this.nav = props.nav ?? true;
    this.store = createStore<ViewerStoreState>()(() => ({
      meta: null, metaError: null,
      params: { ...(props.params ?? {}) },
      index: props.initialIndex ?? 0,
      tiers: Array.isArray(props.tiers) ? props.tiers.map(String) : [],
      residuals: [],
      layout: savedViewLayout(),
      override: { ...(props.display ?? {}) },
      unlinked: false,
      view: null, tool: "pan", altLens: false, hover: null, frozen: null, lens: {},
      shown: {}, status: {}, overlay: {}, readout: null,
      compare: "off", blinkMs: 700, blinkAt: 0, swipe: 0.5,
      profileOpen: false, profile: null, focus: false, dock: false, fit: null,
      pixelExact: readStorage(PIXEL_EXACT_STORAGE_KEY) === "1",
      bar: { rows: reservedBarRows(props.collection, 0, safeStorage()), compact: false, wrap: [], overflow: [], collapsed: [] }, mags: {},
      playing: false, playMs: PLAY_INTERVAL_MS,
      save: { text: "", tone: "" }, saveInFlight: false, saveBlocked: null, saved: null, recording: false, hot: false, drawn: 0,
    }));
  }

  // ---- small accessors ----------------------------------------------------
  get s(): ViewerStoreState { return this.store.getState(); }
  protected set(patch: Partial<ViewerStoreState>) { if (!this.destroyed) this.store.setState(patch); }

  setOnState(fn: ((s: ViewerState) => void) | undefined) { this.onState = fn; }

  /** Effective display settings: the Display panel merged with this viewer's override. */
  settings(): DisplaySettings {
    return mergeDisplay(useDisplay.getState(), this.s.override);
  }
  linked(): boolean { return useDisplay.getState().linked && !this.s.unlinked; }
  K0(): number { return (this.s.meta && this.s.meta.color && this.s.meta.color.default_asinh) || 100; }

  /** "JWST F200W": the JWST tier with the filter its frame draws (the band
   *  switch of a NEXUS cube moves through F090W to F200W); "JWST" until drawn. */
  private jwstName(): string {
    const shown = this.s.shown.jwst;
    if (shown?.kind !== "cube") return "JWST";
    const rec = shown.rec;
    if (rec.directRgb) return this.s.params.jwst_band === "temperature" ? "JWST temperature" : "JWST color";
    const color = this.settings().color;
    if (color === "temp" && rec.bands.length > 1) return "JWST temperature";
    const band = rec.bands[shownBandIndex(rec.bands, color, this.s.meta?.color.bands)];
    return band ? `JWST ${band}` : "JWST";
  }
  /** The name of a tier where space is short ("257 @ 4M", "JWST F200W"). */
  tierShort(key: string): string {
    if (key === "jwst" && this.tierMeta(key)) return this.jwstName();
    return this.tierMeta(key)?.short_label ?? this.tierLabel(key);
  }
  tierMeta(key: string) { return (this.s.meta?.tiers ?? []).find((t) => t.key === key); }
  tierLabel(key: string): string {
    const r = parseResidualKey(key);
    if (r) return residualLabel(r.op, this.tierLabel(r.a), this.tierLabel(r.b));
    const label = this.tierMeta(key)?.label;
    if (key === "jwst" && label != null && this.s.shown.jwst?.kind === "cube") {
      return `${this.jwstName()}${/native/.test(label) ? " (native)" : ""}`;
    }
    return label != null ? plainLabel(label) : key;
  }
  protected currentObject() { return this.s.meta?.objects?.[this.s.index]; }
  tierAvail(key: string): boolean {
    return this.tierAvailAt(key, this.s.index);
  }
  /** Whether object `index` has `key` (its meta `tiers`; every tier without a list). */
  tierAvailAt(key: string, index: number): boolean {
    const r = parseResidualKey(key);
    if (r) return this.tierAvailAt(r.a, index) && this.tierAvailAt(r.b, index);
    const obj = this.s.meta?.objects?.[index];
    return !obj || !obj.tiers || obj.tiers.includes(key);
  }
  tierDisabled(key: string): boolean {
    const tm = this.tierMeta(key);
    return !!(tm && tm.disabled) || !this.tierAvail(key);
  }
  /** Why a tier has no data for this object: the backend's reason
   *  (`missing_tier_labels`), else a plain sentence. */
  missingTierLabel(key: string): string {
    return this.s.meta?.missing_tier_labels?.[key] || "Not available for this object";
  }
  jwstBandAvailable(value: string): boolean {
    if (value === "colour") return true;
    const obj = this.currentObject();
    return !obj || !obj.jwst_bands || obj.jwst_bands.includes(value);
  }
  /** Selected tiers in the meta's canonical order, then the residual tiers. */
  frameKeys(): string[] {
    const s = this.s;
    const real = (s.meta?.tiers ?? []).map((t) => t.key).filter((k) => s.tiers.includes(k));
    return [...real, ...s.residuals];
  }
}
