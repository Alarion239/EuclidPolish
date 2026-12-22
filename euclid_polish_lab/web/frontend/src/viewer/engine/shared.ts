/* What the layers of the viewer engine share: constants, the store's state,
 * a mounted frame's handle and which viewer owns the keys. */
import { useShortcutRegistry } from "../../hooks/useShortcut";
import { type DisplaySettings } from "../../state/display";
import { readStorage, writeStorage } from "../../state/storage";
import { COLOR_KEYS, COLOR_MODES_EXTRA, type BarLayout } from "../barModel";
import { type Params } from "../cube";
import { LAYOUT_STORAGE_KEY, LEGACY_LAYOUT_STORAGE_KEY, parseLayout, type Fit } from "../fit";
import { type Selection } from "../selection";
import type { Compare, FrameStatus, Layout, LensPlacement, ProfileGeom, Readout, SaveStatus, Shown, Tool, ViewerMeta, SaveChoice } from "../types";

export const PLAY_INTERVAL_MS = 1500;
export const RESULT_MAX_TIERS = 8;
export const RESULT_SAVEABLE_TIERS = new Set(["dirty", "lr", "real", "original", "original_stack", "sr", "hr", "jwst"]);
export const NATIVE_F200W_SAVE_REASON = "Choose native F200W first.";
export { COLOR_KEYS, COLOR_MODES_EXTRA };
/** Maximum view zoom (relative to the full frame). */
export const VIEW_MAX_ZOOM = 64;
/** The zoom step of + / − and the bar's buttons (landing on integer presets, draw.ts). */
export const ZOOM_STEP = 1.5;

export function savedViewLayout(): Layout {
  return parseLayout(readStorage(LAYOUT_STORAGE_KEY), readStorage(LEGACY_LAYOUT_STORAGE_KEY));
}
export function saveViewLayout(value: Layout): void {
  writeStorage(LAYOUT_STORAGE_KEY, value);
}
/** "Pixel-exact fit" (the layout menu): always snap the whole image to whole
 *  device pixels per image pixel, however much smaller it gets (draw.ts). */
export const PIXEL_EXACT_STORAGE_KEY = "euclid-polish.viewer.pixel-exact";

/** What a mounted <Frame> exposes to the engine. */
export type FrameHandle = {
  tier: string;
  /** Natural-resolution rendered image (h × w). */
  source: HTMLCanvasElement;
  /** The on-screen canvas. */
  visible: HTMLCanvasElement;
  element: HTMLElement;
  /** Frame CSS side (px). */
  size(): number;
  /** Re-blit source → visible. */
  redraw(): void;
};

export type ViewerStoreState = {
  meta: ViewerMeta | null;
  metaError: string | null;
  params: Params;
  index: number;
  tiers: string[];
  residuals: string[];
  layout: Layout;
  override: Partial<DisplaySettings>;
  unlinked: boolean;
  view: Selection | null;
  tool: Tool;
  altLens: boolean;
  hover: Selection | null;
  frozen: Selection | null;
  lens: Record<string, LensPlacement>;
  shown: Record<string, Shown>;
  status: Record<string, FrameStatus>;
  overlay: Record<string, string>;
  readout: Readout | null;
  compare: Compare;
  blinkMs: number;
  blinkAt: number;
  swipe: number;
  profileOpen: boolean;
  /** Focus mode: the viewer covers the stage (key F, Esc returns). */
  focus: boolean;
  /** The Display row under the bar (the bar's Display button). */
  dock: boolean;
  /** Always snap the fit to whole device pixels per image pixel (else only
   *  when that keeps ≥ 80 % of the frame, draw.ts SNAP_MIN_FILL). */
  pixelExact: boolean;
  /** The frame grid's current fit (columns, rows, side), set by TierGrid. */
  fit: Fit | null;
  /** The control bar's arrangement (Bar.tsx measures it; TierGrid refits on a change). */
  bar: BarLayout;
  /** Per tier, the magnitude of the shown band ("VIS 21.43 AB"), for the readout. */
  mags: Record<string, string>;
  profile: ProfileGeom | null;
  playing: boolean;
  playMs: number;
  save: SaveStatus;
  saveInFlight: boolean;
  /** The last save that could not happen, and the last one that did (`seq`
   *  grows, so a repeat is announced again). */
  saveBlocked: { seq: number; reason: string; choices: SaveChoice[] } | null;
  saved: { seq: number; id: string; regime: string; recipes: string[]; note: string } | null;
  recording: boolean;
  hot: boolean;
  /** Bumped when a frame's pixels change (lens popups redraw). */
  drawn: number;
};

/** The one viewer that answers document-level keys (most recently hovered,
 *  focused or frozen) — several viewers can be mounted on one page. */
export const keyboard: { active: object | null } = { active: null };

/* The key pressed before the current one (a capture listener runs before
   every viewer's handler): after a plain "g" the next key belongs to the
   shell's "g <x>" navigation, so the viewer leaves it alone. */
export const keyTrack: { before: { key: string; t: number } | null; last: { key: string; t: number } | null; bound: boolean } = { before: null, last: null, bound: false };
export function trackKeys() {
  if (keyTrack.bound || typeof window === "undefined") return;
  keyTrack.bound = true;
  // Window capture, registered before any viewer's own (also window capture) listener.
  window.addEventListener("keydown", (e) => {
    keyTrack.before = keyTrack.last;
    const plain = !e.ctrlKey && !e.metaKey && !e.altKey && !e.shiftKey;
    keyTrack.last = { key: plain ? e.key.toLowerCase() : "", t: e.timeStamp || Date.now() };
  }, { capture: true });
}

export const errMessage = (e: unknown) => (e instanceof Error ? e.message : String(e));

/** The shell's own Shift+letters (FOUNDATION §10.3: pages must not rebind them). */
const SHELL_SHIFT_KEYS = new Set(["d", "j", "t"]);

/** Whether Shift+`letter` belongs to the shell or to a shortcut a page has
 *  bound (the useShortcut registry, e.g. a page's Shift+E). */
export function shiftComboClaimed(letter: string): boolean {
  const l = letter.toLowerCase();
  if (SHELL_SHIFT_KEYS.has(l)) return true;
  return useShortcutRegistry.getState().entries.some((en) => {
    const press = en.combo.trim().toLowerCase().replace(/[[\]]/g, "");
    return press === `shift+${l}`;
  });
}
