// POLISH Euclid viewer: fetch Q1 MER blocks from this server, super-resolve them
// in the browser with ONNX Runtime Web, and show Euclid vs POLISH side by side.
//
// Geometry. A MER tile is a 19200×19200 grid of 0.1″ pixels. The view is cut into
// blocks of B×B tile pixels aligned on that grid; each block is fetched with an
// M-pixel margin on every side (the model's receptive field) and its centre is kept,
// so neighbouring SR blocks meet without seams. Array row 0 is the first FITS row
// (south); the screen shows north up, east left.
//
// Model. Input (1, H, W, 32): asinh(e⁻ / q) of the four bands at 8 knees, knee-major
// (channel k·4 + band). Output (1, 2H, 2W, 4): electrons per 0.05″ pixel.

import { parseQuery, normName, findObject, indexObjects, suggest, fovFor, fovForType, sesame } from "./search.js";
import { headerCards, cutoutHeader, card, textCards, fitsFile, multiExtensionFile, zipParts } from "./fits.js";

const B = 256;                 // block side, LR pixels
const M = 32;                  // fetch margin, LR pixels
const SCALE = 2;               // SR factor
// Releases: IRSA's MER mosaics, served by this server (?release=…). DR1 has no
// HiPS yet, so its coverage is drawn from its own MOCs: IRSA's Wide and Deep MOCs at
// HEALPix order 10 (static/moc, from scripts/viewer_mocs.py). Aladin rebuilds a MOC's
// outline or fill on every frame the map moves; at IRSA's order 13 that took ~29 ms
// per frame at a 1° view, at order 10 ~7 ms (and 155 KB to load instead of 892 KB).
const DR1_MOC = new URL("static/moc/", location.href).href;
const RELEASES = {
  q1: { label: "Q1", mocs: [] },
  dr1: { label: "DR1", mocs: [`${DR1_MOC}dr1_wide.o10.fits`, `${DR1_MOC}dr1_deep.o10.fits`] },
};
// Draw every tile outline up to this many tiles; beyond, only the ones near the view.
const ALL_OUTLINES_MAX = 1000;
// Places: [name, RA, Dec, map field of view in degrees, release]. The first opens
// straight in the POLISH view; the others open the map at their field of view.
// Choosing one switches to its release (its chip says which).
const PRESETS = [
  ["NGC 6621", 273.2308875, 68.3636556, 0.04, "dr1"],      // the poster galaxy (Arp 81)
  ["Deep Field North", 270.0791195, 66.0000139, 3, "q1"],
  ["Deep Field South", 61.2735175, -48.4999861, 5, "q1"],
  ["Deep Field Fornax", 52.9869358, -27.9999861, 3, "q1"],
  ["Orion dark cloud", 85.8353297, -8.4999861, 1, "q1"],
];
// Where the page opens without a position in the URL (user, 2026-12-02): the
// poster galaxy in DR1, in the POLISH view on every screen. The talk's QR code
// links to the bare page.
const HOME = PRESETS[0];
const ORT_DIST = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";
// The map (no model, no cutouts): Aladin Lite on a sphere (SIN projection: zoomed
// out it is a globe, zoomed in the usual flat view). Underneath, an all-sky survey
// (the "Map" menu; each has mirrors, the first that answers is used); on top,
// Euclid's own pre-rendered Q1 colour HiPS where Q1 exists (no DR1 HiPS exists
// yet: DR1 shows as its filled coverage), with ESA's VIS HiPS as the fallback.
const ALADIN_URL = "https://cdn.jsdelivr.net/npm/aladin-lite@3.8.2/dist/aladin.js";
const SURVEYS = [
  // Mellinger is one seamless mosaic but coarse (36″ pixels); DSS2 is sharp but shows its plate seams zoomed out.
  { id: "auto", label: "Auto", auto: { wide: "mellinger", close: "dss", fov: 20 } },
  { id: "dss", label: "DSS2", format: "jpeg",
    urls: ["https://alasky.cds.unistra.fr/DSS/DSSColor", "https://irsa.ipac.caltech.edu/data/hips/CDS/DSS2/color"] },
  { id: "mellinger", label: "Mellinger", format: "jpeg", urls: ["https://alasky.cds.unistra.fr/MellingerRGB"],
    tone: { gamma: 1.4, saturation: 1.2 } },
  { id: "ps1", label: "Pan-STARRS", format: "jpeg",
    urls: ["https://alasky.cds.unistra.fr/Pan-STARRS/DR1/color-z-zg-g"] },
  { id: "2mass", label: "2MASS", format: "jpeg",
    urls: ["https://alasky.cds.unistra.fr/2MASS/Color", "https://irsa.ipac.caltech.edu/data/hips/CDS/2MASS/Color"] },
];
const EUCLID_LAYERS = [
  { label: "Euclid Q1 color", url: "https://alasky.cds.unistra.fr/Euclid/Q1/CDS_P_Euclid_Q1_color", format: "png" },
  // ESA's PNG tiles are a near-black linear stretch; its FITS tiles (ADU/s, sky σ ≈ 0.003)
  // are stretched here instead.
  { label: "Euclid Q1 VIS", url: "https://esdchips.esac.esa.int/Euclid/Q1_MER/VIS/ESAC_P_EUC_VIS",
    format: "fits", color: { colormap: "grayscale", stretch: "asinh", minCut: -0.003, maxCut: 0.3 } },
];
// Reference circles on the map (great circles, ICRS): drawn as short arcs so the
// far side of the globe is culled.
const LINES = [
  { name: "Galactic plane", color: "#ff9f43", pole: { ra: 192.85948, dec: 27.12825 } },
  { name: "Ecliptic", color: "#7bd88f", pole: { ra: 270.0, dec: 66.560708 } },
];
// Zooming the map in to one Euclid pixel (0.1″) per screen pixel switches to the
// POLISH view; zooming that out past ENTER/EXIT (hysteresis) switches back.
const ENTER_ZOOM = 0.5;        // screen px per SR px: 1 screen px = 0.1″
const EXIT_ZOOM = 0.4;
const SR_ARCSEC = 0.05;
// Blocks kept (bitmaps here, data in the worker) beyond those wanted now.
const CACHE_BLOCKS = 48;
const CACHE_SPARE = 16;
// More blocks than this in view (zoomed far out): fetch nothing.
const MAX_VISIBLE = 64;
// The one model the page runs (scripts/export_onnx.py): member_291 @1M (smooth extended
// light augmentation, p 0.2; 2.5-3x fewer disk holes than its control, same quality).
const MODEL_FILE = "static/m291.onnx";
const MODEL_NAME = "member_291 @1M";           // as the FITS export names it
const SELFTEST_FILE = "static/selftest.bin";
const D2R = Math.PI / 180;
// Blink mode: Euclid and POLISH alternate in place every BLINK_MS.
const BLINK_MS = 1000;
// Blocks fade in over what is under them (the dimmed map, or the Euclid stand-in).
const FADE_MS = matchMedia("(prefers-reduced-motion: reduce)").matches ? 0 : 250;
const MODES = ["split", "hold", "blink"];
// Blinking is motion: with reduced motion asked for, the page opens on Split (WCAG 2.2.2).
const REDUCED_MOTION = matchMedia("(prefers-reduced-motion: reduce)").matches;
const PHONE = matchMedia("(max-width: 720px)");

const $ = (id) => document.getElementById(id);
const canvas = $("view");
const ctx = canvas.getContext("2d");

const state = {
  view: "map",           // map | detail
  release: "dr1",        // q1 | dr1 (set from the URL or HOME at start)
  tile: null,            // {id, width, height, wcs, bands}
  cx: 0, cy: 0,          // view centre, tile LR pixel coordinates (0-based, float)
  zoom: 1,               // screen CSS px per SR pixel
  mode: "blink",         // split (Euclid left of a line, POLISH right) | hold (POLISH; Euclid while touched) | blink
  split: 0.5,            // split mode: the line, as a fraction of the view width
  holding: false,        // hold mode: a pointer is down, so Euclid shows
  spaceHeld: false,      // Space held: Euclid in any mode
  blinkPaused: false,
  colour: "colour",      // default: the console's "vivid" balance (user, 2026-12-01)
  white: 3e5,            // VIS-equivalent white level, e⁻ per LR pixel
  autoWhite: true,       // the white level follows the data in view (until the slider is moved)
  blinkSr: false,        // blink mode: POLISH is the image shown now
  pin: null,             // right-clicked pixel: {x, y} (its centre, view coords), size (view px), kind
  region: null,          // selected region (right drag): {x0, y0, w, h}, whole Euclid pixels of the tile
};
const blocks = new Map();      // key → {key, tile, i, j, state, fromServer, bmp: {lr, sr}, used}
const map = { A: null, al: null, survey: null, outlines: null, mocs: [], euclid: null, lines: {}, shown: {},
              hidden: new Set(["tiles"]) };      // layers switched off (the tile grid starts off)
const indexes = {};            // release → {cd, tiles: [{id, ra, dec, w, h, wcs, deep}]}
const loadedIndexes = {};      // the same, once loaded (for synchronous coverage checks)
let modelReady = false, modelRequested = false, providerName = "", deviceNote = "", modelMs = [];
let drawScheduled = false;

// ───────────────────────── WCS (gnomonic) and tile choice ─────────────────────────

function world2pix(wcs, ra, dec) {
  const a0 = wcs.CRVAL1 * D2R, d0 = wcs.CRVAL2 * D2R, a = ra * D2R, d = dec * D2R;
  const cosc = Math.sin(d0) * Math.sin(d) + Math.cos(d0) * Math.cos(d) * Math.cos(a - a0);
  const xi = Math.cos(d) * Math.sin(a - a0) / cosc / D2R;
  const eta = (Math.cos(d0) * Math.sin(d) - Math.sin(d0) * Math.cos(d) * Math.cos(a - a0)) / cosc / D2R;
  const det = wcs.CD1_1 * wcs.CD2_2 - wcs.CD1_2 * wcs.CD2_1;
  const dx = (wcs.CD2_2 * xi - wcs.CD1_2 * eta) / det;
  const dy = (-wcs.CD2_1 * xi + wcs.CD1_1 * eta) / det;
  return [wcs.CRPIX1 + dx - 1, wcs.CRPIX2 + dy - 1];      // 0-based array col, row
}

function pix2world(wcs, x, y) {
  const dx = x + 1 - wcs.CRPIX1, dy = y + 1 - wcs.CRPIX2;
  const xi = (wcs.CD1_1 * dx + wcs.CD1_2 * dy) * D2R;
  const eta = (wcs.CD2_1 * dx + wcs.CD2_2 * dy) * D2R;
  const a0 = wcs.CRVAL1 * D2R, d0 = wcs.CRVAL2 * D2R;
  const den = Math.cos(d0) - eta * Math.sin(d0);
  const ra = (a0 + Math.atan2(xi, den)) / D2R;
  const dec = Math.atan2(eta * Math.cos(d0) + Math.sin(d0), Math.hypot(xi, den)) / D2R;
  return [((ra % 360) + 360) % 360, dec];
}

// The view's coordinates put LR pixel (column c, row r) on [c, c+1) × [r, r+1) (blocks
// start at c = i·B), so its centre is (c + ½, r + ½), while the WCS above takes the
// 0-based pixel centre (c, r). Everything on screen goes through these two.
const viewToSky = (wcs, x, y) => pix2world(wcs, x - 0.5, y - 0.5);
function skyToView(wcs, ra, dec) {
  const [x, y] = world2pix(wcs, ra, dec);
  return [x + 0.5, y + 0.5];
}

// Tangent-plane offsets (deg) of (ra, dec) about (ra0, dec0).
function project(ra0, dec0, ra, dec) {
  const a0 = ra0 * D2R, d0 = dec0 * D2R, a = ra * D2R, d = dec * D2R;
  const cosc = Math.sin(d0) * Math.sin(d) + Math.cos(d0) * Math.cos(d) * Math.cos(a - a0);
  return [Math.cos(d) * Math.sin(a - a0) / cosc / D2R,
          (Math.cos(d0) * Math.sin(d) - Math.sin(d0) * Math.cos(d) * Math.cos(a - a0)) / cosc / D2R];
}

// The release's tile index (server: /v1/tiles), with each tile's TAN WCS.
async function loadIndex(release) {
  if (!indexes[release]) {
    indexes[release] = fetch(`v1/tiles?release=${release}`).then(async (resp) => {
      if (!resp.ok) throw new Error(`tile index ${release}: ${resp.status} ${await resp.text()}`);
      const raw = await resp.json();
      const [c11, c12, c21, c22] = raw.cd, col = Object.fromEntries(raw.columns.map((c, i) => [c, i]));
      const tiles = raw.tiles.map((r) => ({
        id: r[col.tile], ra: r[col.ra], dec: r[col.dec], w: r[col.naxis1], h: r[col.naxis2], deep: !!r[col.deep],
        wcs: { CRVAL1: r[col.ra], CRVAL2: r[col.dec], CRPIX1: r[col.crpix1], CRPIX2: r[col.crpix2],
               CD1_1: c11, CD1_2: c12, CD2_1: c21, CD2_2: c22 },
      }));
      tileCells(tiles);
      return (loadedIndexes[release] = { release, dataset: raw.dataset, tiles });
    });
    indexes[release].catch(() => { delete indexes[release]; });
  }
  return indexes[release];
}

let index = null;              // the current release's resolved index

// Blocks whose tile has no data there (all 0/NaN: no exposure, e.g. a Wide tile's
// corner inside a deep field), "release:tile:i:j", as the worker reports them.
const emptyBlocks = new Set();

// The tile whose image holds (ra, dec) deepest (MER tile images overlap), skipping
// a tile whose block there is known to be empty when another tile holds the point.
// In the current release's index unless another is given.
function locateTile(ra, dec, idx = index) {
  if (!idx) return null;
  let best = null, bestDepth = 0, any = null, anyDepth = 0;
  const cosd = Math.max(0.05, Math.cos(dec * D2R));
  for (const t of idx.tiles) {
    if (Math.abs(t.dec - dec) > 0.6) continue;
    let dra = Math.abs(t.ra - ra);
    if (dra > 180) dra = 360 - dra;
    if (dra * cosd > 0.6) continue;
    const [x, y] = skyToView(t.wcs, ra, dec);
    const depth = Math.min(x, t.w - x, y, t.h - y);
    if (depth > anyDepth) { any = t; anyDepth = depth; }
    if (emptyBlocks.has(blockKey(`${idx.release}:${t.id}`, Math.floor(x / B), Math.floor(y / B)))) continue;
    if (depth > bestDepth) { best = t; bestDepth = depth; }
  }
  return best || any;
}

// A tile's outline on the sky: its own cell of the MER tiling, not its image.
// MER tile images overlap their neighbours by 1–3′. Two tilings exist: 32–36′
// images on rows 30′ apart in Dec, and (DR1, around the deep fields) 17′ images
// on rows 15′ apart, laid over each other. Within a row the tiles are evenly
// spaced in RA. The cell is half-way to the neighbours: ± half the row spacing in
// Dec, ± half the RA gap to the nearest tile of the same row and tiling (the
// row half-spacing / cos δ for a tile alone in its row).
const cellHalfDec = (t) => (t.h <= 12000 ? 0.125 : 0.25);
function tileCells(tiles) {
  const rows = new Map();
  for (const t of tiles) {
    const key = `${cellHalfDec(t)}${t.deep ? "d" : "w"}${t.dec.toFixed(3)}`;
    if (!rows.has(key)) rows.set(key, []);
    rows.get(key).push(t);
  }
  for (const row of rows.values()) {
    row.sort((a, b) => a.ra - b.ra);
    const hd = cellHalfDec(row[0]), lone = hd / Math.max(0.05, Math.cos(row[0].dec * D2R));
    row.forEach((t, k) => {
      const gaps = [];
      if (row.length > 1) {
        const prev = row[(k + row.length - 1) % row.length], next = row[(k + 1) % row.length];
        gaps.push((t.ra - prev.ra + 360) % 360, (next.ra - t.ra + 360) % 360);
      }
      const near = gaps.filter((g) => g > 0 && g < 2.5 * lone);
      const half = near.length ? Math.min(...near) / 2 : lone;
      t.cell = [t.ra - half, t.ra + half, t.dec - hd, t.dec + hd];
    });
  }
}

function tileOutline(t) {
  const [r0, r1, d0, d1] = t.cell, n = 6, pts = [];
  for (let k = 0; k < n; k++) pts.push([r0 + (r1 - r0) * k / n, d0]);
  for (let k = 0; k < n; k++) pts.push([r1, d0 + (d1 - d0) * k / n]);
  for (let k = 0; k < n; k++) pts.push([r1 - (r1 - r0) * k / n, d1]);
  for (let k = 0; k < n; k++) pts.push([r0, d1 - (d1 - d0) * k / n]);
  return pts.map(([ra, dec]) => [(ra + 360) % 360, dec]);
}

const releaseLabel = () => RELEASES[state.release].label;

async function openTile(id) {
  const key = `${state.release}:${id}`;
  if (state.tile && state.tile.key === key) return state.tile;
  const resp = await fetch(`v1/tile/${id}?release=${state.release}`);
  if (!resp.ok) throw new Error(`tile ${id}: ${resp.status} ${await resp.text()}`);
  const info = await resp.json();
  const vis = info.bands[0];
  srLatched = false;                              // a new tile: POLISH is not ready on it yet
  clearPin(); clearRegion();                       // both are in the old tile's pixel frame
  state.tile = { id, key, release: state.release, dataset: info.dataset, deep: !!info.deep,
                 width: vis.width, height: vis.height,
                 wcs: vis.wcs, bands: info.bands };
  return state.tile;
}

async function goTo(ra, dec) {
  const t = locateTile(ra, dec);
  if (!t) {
    setStatus(`No ${releaseLabel()} tile covers RA ${ra.toFixed(4)}, Dec ${dec.toFixed(4)}`, true);
    return false;
  }
  await openTile(t.id);
  [state.cx, state.cy] = skyToView(state.tile.wcs, ra, dec);
  saveHash();
  schedule();
  return true;
}

// ─────────────────────────────── map ⇄ POLISH view ───────────────────────────────

// Leaving the POLISH view, the canvas fades out over the map (CSS) and is cleared
// once it is gone; until then draw() leaves it alone.
let exitFade = 0;
function setView(view) {
  document.body.classList.remove("booting");
  if (view !== state.view) {
    clearPin(); clearRegion();
    if (view === "map" && state.view === "detail" && FADE_MS) {
      exitFade = performance.now() + FADE_MS + 10;
      setTimeout(() => { if (state.view === "map") ctx.clearRect(0, 0, canvas.width, canvas.height); }, FADE_MS + 10);
    } else {
      // A hidden canvas keeps its last frame: clear it so a switch never shows the old field.
      exitFade = 0;
      ctx.clearRect(0, 0, canvas.width, canvas.height);
    }
  }
  state.view = view;
  worker.postMessage({ type: "away", on: view !== "detail" });   // the map has the GPU: the model waits
  document.body.classList.toggle("map-mode", view === "map");
  document.body.classList.toggle("detail-mode", view === "detail");
  if (view === "detail") { closeFinder(); hintPending = true; }
  renderCard();
  requestAnimationFrame(measureLayout);
}

// Switch to the POLISH view at (ra, dec); false (and nothing changes) outside the
// release's coverage. From a map at this same place and zoom (`fromMap`), the map
// stays, dimmed, under the view until the Euclid blocks arrive.
async function enterDetail(ra, dec, zoom, fromMap = false) {
  if (!locateTile(ra, dec)) return false;
  state.zoom = Math.max(ENTER_ZOOM, zoom);
  statusError = "";
  underlay = fromMap ? { pending: true } : null;
  document.body.classList.toggle("underlay", fromMap);
  arriving = true;                          // nothing drawn until the view is at (ra, dec)
  srLatched = false;
  setView("detail");
  try { await goTo(ra, dec); } finally { arriving = false; schedule(); }
  if (underlay) underlay = { cx: state.cx, cy: state.cy, zoom: state.zoom };
  autoLevel.pending = true;
  ensureModel();
  return true;
}

let arriving = false;

// The map under a fresh POLISH view: kept until every block in view has faded in
// its Euclid image (or failed), whatever the mode, or until the view moves off the
// map's framing.
let underlay = null;
function underlayActive(visible, now) {
  if (!underlay) return false;
  if (underlay.pending) return true;
  const moved = state.cx !== underlay.cx || state.cy !== underlay.cy || state.zoom !== underlay.zoom;
  const arrived = visible.length && visible.every((b) => b.state === "error" || (b.bmp.lr && now - b.at.lr >= FADE_MS));
  if (moved || state.view !== "detail" || arrived) {
    underlay = null;
    document.body.classList.remove("underlay");
    return false;
  }
  return true;
}

function enterMap(ra, dec, fov) {
  setView("map");
  statusError = "";
  if (map.al) {
    map.al.gotoRaDec(ra, dec);
    map.al.setFoV(fov);
  } else map.pending = [ra, dec, fov];          // the map opens there once loaded
  saveHash();
  updateMapStatus();
}

// The map's field of view (deg) that frames the POLISH view at the switch-back zoom.
const detailFov = (widen = 1) => (widen * canvas.clientWidth * SR_ARCSEC) / Math.min(state.zoom, EXIT_ZOOM) / 3600;

// Back to the map at the view centre. The map is opened at most at the switch-back
// zoom (EXIT_ZOOM): at the view's own zoom it would be past ENTER_ZOOM and switch
// straight back here. `widen` zooms further out (the map button: some context).
function detailToMap(widen = 1) {
  if (!state.tile) { enterMap(HOME[1], HOME[2], 1); return; }
  const [ra, dec] = viewToSky(state.tile.wcs, state.cx, state.cy);
  enterMap(ra, dec, detailFov(widen));
}

// Map zoom expressed as the POLISH view's zoom (screen px per 0.05″ SR pixel).
function mapZoom() {
  const [fov] = map.al.getFov();
  return SR_ARCSEC / ((fov * 3600) / Math.max(1, $("map").clientWidth));
}

function mapCentre() {
  const [ra, dec] = map.al.getRaDec();
  return [ra, dec];
}

// The map, opened at `target` ([ra, dec, fov]).
async function loadMap([ra, dec, fov]) {
  const A = (await import(ALADIN_URL)).default;
  await A.init;
  map.A = A;
  map.al = A.aladin($("map"), {
    survey: [], target: `${ra} ${dec}`, fov, projection: "SIN", cooFrame: "ICRS",
    hipsList: [], log: false, samp: false, showReticle: false, showCooGrid: false,
    showCooGridControl: false, showProjectionControl: false, showLayersControl: false,
    showFullscreenControl: false, showSettingsControl: false, showShareControl: false,
    showSimbadPointerControl: false, showColorPickerControl: false, showContextMenu: false,
    showFrame: false, showFov: false, showCooLocation: false, showZoomControl: false, showStatusBar: true,
    backgroundColor: "rgb(11,13,16)",
    // North stays up, as in the POLISH view. Without the lock a drag across the
    // globe (or a two-finger twist) rotates the map, and zooming in from a
    // rotated map lands on a north-up POLISH view that no longer matches it.
    lockNorthUp: true,
    // Its fling glide ignores the field of view and has no speed limit: a quick flick at
    // a 20° view went on 60–90° in under two seconds. bindMapGlide does it instead.
    inertia: false,
  });
  map.al.contextMenu = null;
  for (const s of SURVEYS) $("survey").add(new Option(s.label, s.id));
  $("survey").addEventListener("change", (e) => setSurvey(e.target.value));
  await setSurvey(SURVEYS[0].id);
  loadIndex("q1").then(() => setTimeout(refreshEuclidLayer, 0), () => null);   // where the Q1 colour HiPS has tiles
  setEuclidLayer(await firstLive(EUCLID_LAYERS.map((l) => l.url)));
  showCoverage();
  drawLines();
  // Aladin's WASM core is borrowed while it fires these events: calling back into
  // it (getFov, getRaDec, setFoV…) from inside the callback throws "recursive use
  // of an object". Handle them on the next tick instead, coalesced.
  let pending = false;
  const later = () => {
    if (pending) return;
    pending = true;
    setTimeout(() => { pending = false; onMapMove(); }, 0);
  };
  // A drag across the globe tilts north away from up even with lockNorthUp (that
  // only stops two-finger twists); put it back after every move. The view's own
  // setRotation: Aladin's rejects 0 as "not valid".
  let unrotate = false;
  const northUp = () => {
    if (unrotate) return;
    unrotate = true;
    setTimeout(() => {
      unrotate = false;
      if (Math.abs(map.al.getRotation()) > 1e-6) map.al.view.setRotation(0);
    }, 0);
  };
  map.al.on("zoomChanged", () => { updateOrient(); mapMoving(); later(); });
  for (const type of ["pointerdown", "wheel"]) $("map").addEventListener(type, () => { flight = null; }, { capture: true, passive: true });
  map.al.on("positionChanged", (p) => { northUp(); mapMoving(); if (!p || !p.dragging) later(); });
  bindMapZoom();
  bindMapGlide();
}

// While the map moves (a drag, a pinch, the wheel, a glide) the coverage outline is
// hidden: Aladin rebuilds it on every frame the view changes (~7–10 ms of page time
// per frame on a desktop CPU at 1–4° views, more on a phone), the rest of the map's
// frame well under 1 ms. It is back 0.3 s after the map stops. The fill shown on wide
// views stays (~4 ms a frame).
function mapMoving() {
  if (!map.moving) { map.moving = true; refreshLayers(); }
  clearTimeout(map.movingTimer);
  map.movingTimer = setTimeout(() => { map.moving = false; refreshLayers(); }, 300);
}

// ───────────── map zoom anchored at the cursor / the fingers ─────────────
// Aladin zooms about the centre of the view (and, locked north-up, drops its own
// two-finger pinch). The POLISH view zooms about the cursor, so the map does too:
// the sky point under the cursor (or between the fingers) stays there, and
// zooming in on something off-centre lands on it in the POLISH view.

const radecVec = (ra, dec) => {
  const a = ra * D2R, d = dec * D2R;
  return [Math.cos(d) * Math.cos(a), Math.cos(d) * Math.sin(a), Math.sin(d)];
};
const vecRadec = ([x, y, z]) => [((Math.atan2(y, x) / D2R) + 360) % 360, Math.asin(Math.max(-1, Math.min(1, z))) / D2R];

// v rotated by the rotation that takes unit vector a onto b (Rodrigues).
function rotateLike(v, a, b) {
  const k = [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const s = Math.hypot(...k), c = a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  if (s < 1e-15) return v;
  const u = k.map((t) => t / s);
  const uv = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
  const ud = u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
  return v.map((t, i) => t * c + uv[i] * s + u[i] * ud * (1 - c));
}

// The sky [ra, dec] at map pixel (x, y), or null off the globe.
function mapSky(x, y) {
  try {
    const r = map.al.pix2world(x, y);
    return r && Number.isFinite(r[0]) && Number.isFinite(r[1]) ? [r[0], r[1]] : null;
  } catch { return null; }
}

// Set the field of view to fov with the sky point `sky` ([ra, dec]) at map pixel
// (x, y). Must run outside Aladin's own event callbacks.
function zoomMapTo(fov, x, y, sky) {
  const al = map.al;
  al.setFoV(fov);
  if (!sky) return;
  const target = radecVec(sky[0], sky[1]);
  for (let k = 0; k < 3; k++) {                    // north-up re-alignment: converge in a few steps
    const now = mapSky(x, y);
    if (!now) break;
    const v = radecVec(now[0], now[1]);
    if (Math.acos(Math.min(1, v[0] * target[0] + v[1] * target[1] + v[2] * target[2])) < 1e-9) break;
    const [ra, dec] = al.getRaDec();
    al.gotoRaDec(...vecRadec(rotateLike(radecVec(ra, dec), v, target)));
  }
}

// Wheel deltas in pixels (Firefox reports lines), and the zoom rate the POLISH view uses.
const wheelPx = (e) => e.deltaY * (e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? window.innerHeight : 1);
const WHEEL_RATE = 300;                            // px of wheel per factor 2

function bindMapZoom() {
  const el = $("map");
  const local = (cx, cy) => { const r = el.getBoundingClientRect(); return [cx - r.left, cy - r.top]; };
  let wheel = null;                                // coalesced to one zoom per frame
  map.al.on("wheelTriggered", (e) => {
    const [x, y] = local(e.clientX, e.clientY);
    if (!wheel) {
      wheel = { px: 0, x, y };
      requestAnimationFrame(() => {
        const w = wheel; wheel = null;
        const sky = mapSky(w.x, w.y);
        zoomMapTo(map.al.getFov()[0] * Math.pow(2, w.px / WHEEL_RATE), w.x, w.y, sky);
      });
    }
    wheel.px += wheelPx(e); wheel.x = x; wheel.y = y;
  });

  // Two fingers: pinch-zoom and pan, keeping the pinched sky point between them.
  let pinch = null, frame = 0;
  const geom = (t) => {
    const [a, b] = [local(t[0].clientX, t[0].clientY), local(t[1].clientX, t[1].clientY)];
    return { d: Math.hypot(a[0] - b[0], a[1] - b[1]), x: (a[0] + b[0]) / 2, y: (a[1] + b[1]) / 2 };
  };
  el.addEventListener("touchstart", (e) => {
    if (e.touches.length !== 2 || state.view !== "map" || !map.al) return;
    const g = geom(e.touches);
    pinch = { ...g, fov: map.al.getFov()[0], sky: mapSky(g.x, g.y), now: g };
  }, { capture: true, passive: true });
  el.addEventListener("touchmove", (e) => {
    if (!pinch || e.touches.length !== 2) return;
    e.preventDefault();                            // no page zoom
    e.stopPropagation();                           // and no Aladin pan
    pinch.now = geom(e.touches);
    if (frame) return;
    frame = requestAnimationFrame(() => {
      frame = 0;
      if (!pinch || state.view !== "map") return;
      const g = pinch.now;
      zoomMapTo(pinch.fov * pinch.d / Math.max(1, g.d), g.x, g.y, pinch.sky);
    });
  }, { capture: true, passive: false });
  const end = (e) => { if (e.touches.length < 2) pinch = null; };
  el.addEventListener("touchend", end, { capture: true });
  el.addEventListener("touchcancel", end, { capture: true });
}

// ───────────── flights: a smooth zoom (and glide) on the map ─────────────
// "Super-resolve" flies down to the switch-over zoom instead of jumping there;
// the POLISH view then takes over where the flight lands (onMapMove). Frame-synced
// (Aladin's own zoomToFoV steps every 50 ms). Any touch, click or wheel on the map stops it.
let flight = null;
function slerp(a, b, t) {
  const d = Math.min(1, Math.max(-1, a[0] * b[0] + a[1] * b[1] + a[2] * b[2])), w = Math.acos(d);
  if (w < 1e-9) return b;
  const sa = Math.sin((1 - t) * w) / Math.sin(w), sb = Math.sin(t * w) / Math.sin(w);
  return [a[0] * sa + b[0] * sb, a[1] * sa + b[1] * sb, a[2] * sa + b[2] * sb];
}
function flyTo(ra, dec, fovEnd) {
  const al = map.al, [fov0] = al.getFov(), v0 = radecVec(...al.getRaDec()), v1 = radecVec(ra, dec);
  const octaves = Math.abs(Math.log2(fov0 / fovEnd));
  const ms = REDUCED_MOTION ? 0 : Math.min(2200, 500 + 110 * octaves), t0 = performance.now(), me = {};
  flight = me;
  const step = (now) => {
    if (flight !== me || state.view !== "map") return;
    const u = ms ? Math.min(1, (now - t0) / ms) : 1;
    const e = u < 0.5 ? 4 * u * u * u : 1 - Math.pow(-2 * u + 2, 3) / 2;     // ease in-out
    al.gotoRaDec(...vecRadec(slerp(v0, v1, Math.min(1, e / 0.5))));          // glide first, then zoom on
    al.setFoV(Math.exp(Math.log(fov0) + (Math.log(fovEnd) - Math.log(fov0)) * e));
    if (u < 1) requestAnimationFrame(step); else flight = null;
  };
  requestAnimationFrame(step);
}
// Fly to (ra, dec) and super-resolve there: down to just past the switch-over zoom.
function flyIn(ra, dec) {
  if (!map.al) return;
  const fov = (0.97 * $("map").clientWidth * SR_ARCSEC) / ENTER_ZOOM / 3600;
  flyTo(ra, dec, Math.min(fov, map.al.getFov()[0]));
}

// ───────────── glide: a flick keeps the map going, briefly ─────────────
// In screen pixels, like the drag itself, so the same at every zoom: the release speed
// (over the drag's last GLIDE_WINDOW ms) slows with time constant GLIDE_TAU, and is capped
// so the glide ends within one screen width (or height, the smaller). A finger that
// stopped before lifting, a second finger, a new touch, click or wheel: no glide.
const GLIDE_TAU = 0.3;                             // s
const GLIDE_WINDOW = 100;                          // ms
const GLIDE_MIN = 150;                             // px/s: slower releases just stop

// The glide's speed (px/s) at release, from a drag's samples [t ms, x, y] (the press,
// then each move, then the release): over its last GLIDE_WINDOW ms of motion. The release
// often repeats the last move's position, so a gap before it is no slowing down; a gap
// longer than the window is a finger that stopped before lifting.
function releaseSpeed(pts, size) {
  const moved = pts.filter((q, i) => i === 0 || q[1] !== pts[i - 1][1] || q[2] !== pts[i - 1][2]);
  const last = moved[moved.length - 1];
  if (moved.length < 2 || pts[pts.length - 1][0] - last[0] > GLIDE_WINDOW) return null;
  const recent = moved.filter(([t]) => last[0] - t <= GLIDE_WINDOW);
  const first = recent.length > 1 ? recent[0] : moved[moved.length - 2];
  const dt = (last[0] - first[0]) / 1000;
  if (dt <= 0) return null;
  let vx = (last[1] - first[1]) / dt, vy = (last[2] - first[2]) / dt;
  const v = Math.hypot(vx, vy), cap = size / GLIDE_TAU;
  if (v < GLIDE_MIN) return null;
  if (v > cap) { vx *= cap / v; vy *= cap / v; }
  return [vx, vy];
}

function bindMapGlide() {
  const el = $("map");
  let drag = null;                                 // the primary pointer's samples
  el.addEventListener("pointerdown", (e) => {
    drag = e.isPrimary && e.button === 0 ? { id: e.pointerId, pts: [[e.timeStamp, e.clientX, e.clientY]] } : null;
  }, { capture: true, passive: true });
  el.addEventListener("pointermove", (e) => {
    if (!drag || e.pointerId !== drag.id) return;
    drag.pts.push([e.timeStamp, e.clientX, e.clientY]);
    if (drag.pts.length > 64) drag.pts.splice(0, 32);
  }, { capture: true, passive: true });
  el.addEventListener("pointerup", (e) => {
    const d = drag;
    drag = null;
    if (!d || e.pointerId !== d.id || REDUCED_MOTION || state.view !== "map" || !map.al) return;
    d.pts.push([e.timeStamp, e.clientX, e.clientY]);
    const v = releaseSpeed(d.pts, Math.min(el.clientWidth, el.clientHeight));
    if (v) glide(v);
  }, { capture: true, passive: true });
  el.addEventListener("pointercancel", () => { drag = null; }, { capture: true, passive: true });
}

// Pan the map on by v·τ·(1 − e^(−t/τ)): the sky point that was at the centre minus the
// step goes to the centre. Shares `flight`, so anything that stops a flight stops it.
function glide([vx, vy]) {
  const al = map.al, el = $("map"), me = {};
  let t0 = null, done = [0, 0];
  flight = me;
  const step = (now) => {
    if (flight !== me || state.view !== "map") return;
    if (t0 === null) t0 = now;
    const k = GLIDE_TAU * (1 - Math.exp(-(now - t0) / 1000 / GLIDE_TAU));
    const to = [vx * k, vy * k], dx = to[0] - done[0], dy = to[1] - done[1];
    done = to;
    const sky = dx || dy ? mapSky(el.clientWidth / 2 - dx, el.clientHeight / 2 - dy) : null;
    if (sky) al.gotoRaDec(sky[0], sky[1]);
    const left = Math.hypot(vx, vy) * GLIDE_TAU - Math.hypot(...to);
    if ((sky || !(dx || dy)) && left > 0.5) requestAnimationFrame(step); else if (flight === me) flight = null;
  };
  requestAnimationFrame(step);
}

// The first HiPS (base URL) whose properties file answers within 5 s; else the last.
async function firstLive(urls) {
  for (const url of urls) {
    try {
      const ctrl = new AbortController(), timer = setTimeout(() => ctrl.abort(), 5000);
      const resp = await fetch(`${url}/properties`, { signal: ctrl.signal });
      clearTimeout(timer);
      if (resp.ok) return url;
    } catch { /* try the next one */ }
  }
  return urls[urls.length - 1];
}

// The all-sky survey under everything ("auto" picks one by the field of view).
async function setSurvey(id) {
  const s = SURVEYS.find((x) => x.id === id) || SURVEYS[0];
  map.survey = s;
  $("survey").value = s.id;
  map.baseId = null;
  await refreshBase();
}

async function refreshBase() {
  const s = map.survey;
  const pick = s.auto ? SURVEYS.find((x) => x.id === (map.al.getFov()[0] > s.auto.fov ? s.auto.wide : s.auto.close)) : s;
  if (pick.id === map.baseId) return;
  map.baseId = pick.id;
  const url = pick.urls.length > 1 ? await firstLive(pick.urls) : pick.urls[0];
  if (map.baseId !== pick.id) return;              // changed again meanwhile
  const layer = map.A.HiPS(url, { name: pick.label, imgFormat: pick.format });
  map.al.setBaseImageLayer(layer);
  // Mellinger's JPEGs carry a grey sky haze: a little gamma and colour clean it up.
  if (pick.tone) { layer.setGamma(pick.tone.gamma); layer.setSaturation(pick.tone.saturation); }
  updateMapStatus();
}

// Euclid's own imagery on top of the survey, where it exists (Q1 only). The CDS
// colour HiPS is more saturated than the viewer's own stretch: toned down so the
// switch from the POLISH view to the map does not look like another object.
function setEuclidLayer(url) {
  map.euclid = EUCLID_LAYERS.find((x) => x.url === url) || EUCLID_LAYERS[0];
  map.euclidOn = null;
  refreshEuclidLayer();
}
function addEuclidLayer() {
  const e = map.euclid;
  const layer = map.A.HiPS(e.url, { name: e.label, imgFormat: e.format });
  map.al.setOverlayImageLayer(layer, "euclid");
  if (e.color) {
    layer.setColormap(e.color.colormap, { stretch: e.color.stretch });
    layer.setCuts(e.color.minCut, e.color.maxCut);
  } else {
    layer.setSaturation(-0.4);                       // Aladin: 0 unchanged, −1 grey (≈ 0.6× saturation)
    layer.setGamma(1.1);
  }
  map.euclidLayer = layer;
}
// The layer is only on the map near Q1: elsewhere every one of its tiles is a 404. Checked on map moves (coalesced), never per frame.
function refreshEuclidLayer() {
  if (!map.al || !map.euclid) return;
  const q1 = loadedIndexes.q1;
  if (!q1) return;                                 // decided once the Q1 index is in
  // Any Q1 tile within reach of the view (on wide views an angular test: the RA
  // box of a box test degenerates near the poles).
  const [fov] = map.al.getFov(), [ra, dec] = mapCentre(), r = Math.min(180, fov * 0.75 + 0.6);
  const near = q1.tiles.some((t) => angDist(ra, dec, t.ra, t.dec) < r);
  if (near === map.euclidOn) return;
  map.euclidOn = near;
  if (near) addEuclidLayer();
  else if (map.euclidLayer) { try { map.al.removeImageLayer("euclid"); } catch { /* gone */ } map.euclidLayer = null; }
}

// The great circle with this pole, as [ra, dec] points every `step` degrees.
function greatCircle({ ra, dec }, step = 1) {
  const a = ra * D2R, d = dec * D2R;
  const p = [Math.cos(d) * Math.cos(a), Math.cos(d) * Math.sin(a), Math.sin(d)];
  // Two unit vectors perpendicular to the pole (u toward RA = ra + 90°, Dec 0; v = p × u).
  const u = [-Math.sin(a), Math.cos(a), 0];
  const v = [p[1] * u[2] - p[2] * u[1], p[2] * u[0] - p[0] * u[2], p[0] * u[1] - p[1] * u[0]];
  const pts = [];
  for (let t = 0; t <= 360; t += step) {
    const c = Math.cos(t * D2R), s = Math.sin(t * D2R);
    const x = c * u[0] + s * v[0], y = c * u[1] + s * v[1], z = c * u[2] + s * v[2];
    pts.push([((Math.atan2(y, x) / D2R) + 360) % 360, Math.asin(Math.max(-1, Math.min(1, z))) / D2R]);
  }
  return pts;
}

// The Galactic plane and the ecliptic, in short arcs (an arc with a point on the
// far side of the globe is not drawn, a single long polyline would cut across).
// Faint, and only on wide views (LINES_FOV): close in they only cross the image.
const LINES_FOV = 2;
function drawLines() {
  map.lines = {};
  for (const line of LINES) {
    const ov = map.A.graphicOverlay({ color: line.color, lineWidth: 1.2, opacity: 0.5, name: line.name });
    map.al.addOverlay(ov);
    map.lines[line.name] = ov;
    const pts = greatCircle(line.pole, 1);
    for (let k = 0; k + 2 < pts.length; k += 2) ov.add(map.A.polyline(pts.slice(k, k + 3)));
  }
  map.shown = {};
  refreshLayers();
}

// Coverage on the map. With a release's MOCs (DR1): on wide views (COVER_FILL_FOV)
// a soft fill shows the footprint; closer in only its outline, so the imagery
// inside is not tinted. Wide in blue, deep fields in violet. The tile grid is an
// optional layer then. Without MOCs (Q1) the tile outlines are the coverage.
// The MOC outline is the MOC's outer edge, not its HEALPix cells.
const COVER_FILL_FOV = 6;
const COVER_COLOURS = ["#6cb6ff", "#d4a5ff"];      // wide, deep (RELEASES[…].mocs order)
function showCoverage() {
  if (!map.al) return;
  for (const m of map.mocs) { try { map.al.removeOverlay(m); } catch { /* gone */ } }
  map.mocs = [];
  RELEASES[state.release].mocs.forEach((url, k) => {
    const color = COVER_COLOURS[k] || COVER_COLOURS[0], name = `${releaseLabel()} coverage`;
    const loaded = (m) => () => { m.loaded = true; map.shown = {}; refreshLayers(); };
    const fill = map.A.MOCFromURL(url, { color, fillColor: color, opacity: 0.16, lineWidth: 1, fill: true, edge: false,
                                         perimeter: true, name }, () => loaded(fill)());
    const line = map.A.MOCFromURL(url, { color, opacity: 0.9, lineWidth: 1.5, fill: false, edge: false,
                                         perimeter: true, name }, () => loaded(line)());
    fill.kind = "fill"; line.kind = "line";
    map.al.addMOC(fill); map.al.addMOC(line);
    map.mocs.push(fill, line);
  });
  map.outlinesKey = null;
  map.shown = {};
  refreshOutlines();
}

// Show or hide each layer for the zoom and the switches, on a change only and
// outside Aladin's own callbacks (calling into it from one throws).
function refreshLayers() {
  if (!map.al) return;
  setTimeout(() => {
    const [fov] = map.al.getFov(), cov = !map.hidden.has("coverage");
    const want = {};
    for (const [k, m] of map.mocs.entries()) {          // not before it has loaded
      if (m.loaded) want[`moc:${k}`] = [m, cov && (m.kind === "fill" ? fov > COVER_FILL_FOV : fov <= COVER_FILL_FOV && !map.moving)];
    }
    const grid = RELEASES[state.release].mocs.length ? !map.hidden.has("tiles") : cov;
    for (const [k, ov] of [["outlines", map.outlines], ["deep", map.deepOutlines]]) if (ov) want[k] = [ov, grid];
    for (const [name, ov] of Object.entries(map.lines)) want[`line:${name}`] = [ov, !map.hidden.has(name) && fov > LINES_FOV];
    const linesOff = fov <= LINES_FOV;            // their switches say so (legend)
    if (linesOff !== map.linesOff) {
      map.linesOff = linesOff;
      for (const l of document.querySelectorAll(".layers [data-line]")) {
        l.classList.toggle("off", linesOff);
        l.title = linesOff ? "Shown when zoomed out" : "";
      }
    }
    for (const [k, [ov, on]] of Object.entries(want)) {
      if (map.shown[k] === on && map.shown[`${k}#`] === ov) continue;
      if (on) ov.show(); else ov.hide();
      map.shown[k] = on; map.shown[`${k}#`] = ov;
    }
  }, 0);
}

function refreshOutlines() {
  if (!map.al || !index) return;
  let tiles = index.tiles, key = state.release;
  if (tiles.length > ALL_OUTLINES_MAX) {
    const [fov] = map.al.getFov(), [ra, dec] = mapCentre();
    if (fov > 3 || map.hidden.has("tiles")) tiles = [];
    else {
      const r = fov * 0.75 + 0.4, cosd = Math.max(0.05, Math.cos(dec * D2R));
      tiles = tiles.filter((t) => {
        let dra = Math.abs(t.ra - ra);
        if (dra > 180) dra = 360 - dra;
        return Math.abs(t.dec - dec) < r && dra * cosd < r;
      });
    }
    key += ":" + tiles.map((t) => t.id).join(",");
  }
  if (key !== map.outlinesKey) {
    map.outlinesKey = key;
    if (map.outlines) { try { map.al.removeOverlay(map.outlines); } catch { /* gone */ } }
    if (map.deepOutlines) { try { map.al.removeOverlay(map.deepOutlines); } catch { /* gone */ } }
    map.outlines = map.A.graphicOverlay({ color: COVER_COLOURS[0], lineWidth: 1, opacity: 0.5, name: `${releaseLabel()} tiles` });
    map.deepOutlines = map.A.graphicOverlay({ color: COVER_COLOURS[1], lineWidth: 1, opacity: 0.6, name: `${releaseLabel()} deep tiles` });
    map.al.addOverlay(map.outlines);
    map.al.addOverlay(map.deepOutlines);
    for (const t of tiles) (t.deep ? map.deepOutlines : map.outlines).add(map.A.polygon(tileOutline(t)));
  }
  refreshLayers();
}

// The layer switches in the settings sheet (they double as the map's legend).
function setLayer(name, on) {
  if (on) map.hidden.delete(name); else map.hidden.add(name);
  if (name === "tiles") map.outlinesKey = null;
  if (map.al) refreshOutlines();
}

// Switch release. In the POLISH view, only where the other release has data there:
// otherwise the view stays and a hint says so.
let releaseSeq = 0;
async function setRelease(release, { keepView = true } = {}) {
  if (!RELEASES[release]) release = "q1";
  const me = ++releaseSeq, changed = release !== state.release;
  const stay = keepView && changed && state.view === "detail" && state.tile;
  const at = stay ? viewToSky(state.tile.wcs, state.cx, state.cy) : null;
  const idx = await loadIndex(release);
  if (me !== releaseSeq) return;                   // switched again meanwhile
  if (stay && !locateTile(at[0], at[1], idx)) {
    if (PHONE.matches) closeSheet();               // the hint shows under the sheet
    flashHint(`No ${RELEASES[release].label} data here`);
    return;
  }
  state.release = release;
  index = idx;
  document.body.classList.toggle("rel-q1", release === "q1");
  syncSeg("release", "release", release);
  statusError = "";
  if (changed || !map.outlines) showCoverage();
  if (stay) {
    state.tile = null;
    if (!(await enterDetail(at[0], at[1], state.zoom))) enterMap(at[0], at[1], 1);
  }
  saveHash();
  updateMapStatus();
}

function onMapMove() {
  if (state.view !== "map" || !map.al) return;
  if (state.pin && state.pin.map) clearPin();        // its dot would no longer be on its point
  if (map.survey) refreshBase();
  refreshEuclidLayer();
  refreshOutlines();
  updateMapStatus();
  clearTimeout(map.hashTimer);                         // once settled: a pinch moves it every frame, and
  map.hashTimer = setTimeout(saveHash, 300);           // Chrome ignores history updates past ~100 in 10 s
  if (mapZoom() >= ENTER_ZOOM) {
    const [ra, dec] = mapCentre();
    enterDetail(ra, dec, mapZoom(), true).catch((e) => setStatus(String(e.message || e), true));
  }
}

function updateMapStatus() {
  if (state.view !== "map") return;
  if (!statusError) setStatus("");
  setProgress(null);
  if (map.al) updateOrient();
  renderCard();
}

// The card under the search box (in the bottom sheet on phones): exactly one next
// step. A search note ("Looking up…", "No object called…") until the next search,
// ✕ or an edit of the box; else the search result with its coverage and action;
// else, at the map centre, "Super-resolve here" or the way to the nearest field.
let cardNote = "", cardHtml = null;
function noteCard(text) {
  cardNote = text;
  renderCard();
}
const CARD_CLOSE = `<button id="card-close" data-act="clear" aria-label="Clear">✕</button>`;
function renderCard() {
  if (state.view !== "map") return;
  const set = (html) => { if (html !== cardHtml) { cardHtml = html; $("card").innerHTML = html; } };
  if (cardNote) { set(`<div class="act"><span class="note">${cardNote}</span>${CARD_CLOSE}</div>`); return; }
  if (!map.al) { set(map.failed ? "" : `<div class="act"><span class="note">Loading the map…</span></div>`); return; }
  const [ra, dec] = mapCentre(), [fov] = map.al.getFov();
  if (found && angDist(found.ra, found.dec, ra, dec) < Math.max(fov, 0.05)) {
    const cov = found.cov || coverageOf(found.ra, found.dec, found.r);
    const here = cov[state.release];
    const other = Object.keys(cov).find((rel) => rel !== state.release && cov[rel] !== "none");
    const act = here === "all" || here === "part" ? `<button class="primary" data-act="enter-found">Super-resolve</button>`
      : other ? `<button class="secondary" data-act="switch" data-rel="${other}">Switch to ${RELEASES[other].label}</button>`
      : here === "none" ? `<button class="secondary" data-act="nearest">Nearest field</button>` : "";
    const c = covLong(cov);
    set(`<div class="title"><span>${escapeHtml(found.label)}</span>${CARD_CLOSE}</div>` +
        `<div class="act"><span class="cov badge ${c.cls}">${c.text}</span>${act}</div>`);
    return;
  }
  if (locateTile(ra, dec)) set(`<button class="primary wide" data-act="enter-here">Super-resolve here</button>`);
  else if (fov > COVER_FILL_FOV) set("");               // the globe: the coverage is in sight
  else set(`<div class="act"><span class="note">No ${releaseLabel()} data here</span>` +
           `<button class="secondary" data-act="nearest">Nearest field</button></div>`);
}

// The tile centre of the current release nearest (ra, dec) (a one-off loop on a click).
function nearestTile(ra, dec) {
  let best = null, bestD = Infinity;
  for (const t of index.tiles) {
    const d = angDist(ra, dec, t.ra, t.dec);
    if (d < bestD) { bestD = d; best = t; }
  }
  return best;
}

function ensureModel() {
  if (!modelRequested) { modelRequested = true; worker.postMessage({ type: "model" }); }
}

// After a pan, move to the tile that holds the view centre deepest.
async function retileIfNeeded() {
  if (!state.tile) return;
  const [ra, dec] = viewToSky(state.tile.wcs, state.cx, state.cy);
  const t = locateTile(ra, dec);
  if (t && t.id !== state.tile.id) await goTo(ra, dec);
}

// ──────────────────────── the block worker (static/blocks_worker.js) ────────────────────────
// Fetching, decoding, the model and pixel rendering all run in the worker, so
// moving the camera never waits on them: draw() only tells the worker which
// blocks are in view (and the ring around them) and draws the bitmaps it sends.

function blockKey(tile, i, j) { return `${tile}:${i}:${j}`; }

const worker = new Worker("static/blocks_worker.js");
const query = new URLSearchParams(location.search);
worker.postMessage({
  type: "init", B, M, base: location.href, modelFile: MODEL_FILE, selftestFile: SELFTEST_FILE, ortDist: ORT_DIST,
  forceCpu: query.get("ep") === "wasm",                // ?ep=wasm: compare devices
  threads: Number(query.get("threads")) || 0,          // ?threads=N: the model's CPU threads (default: half the cores, ≤ 4)
});
let sentStyle = "", sentWant = "", wanted = new Set();

// While a finger (or the wheel) moves the view the worker starts no new model run,
// so the device's CPU (or GPU) is free to move the image. The gesture ends a moment
// after the last finger lifts, so a quick series of swipes is one gesture.
let gestureOn = false, gestureTimer = null;
function gesture(on, graceMs = 400) {
  clearTimeout(gestureTimer);
  if (on && !gestureOn) { gestureOn = true; worker.postMessage({ type: "gesture", on: true }); }
  if (!on) gestureTimer = setTimeout(() => { gestureOn = false; worker.postMessage({ type: "gesture", on: false }); }, graceMs);
}

// ?perf=1: a readout for checking a device by hand (a phone, where the scripted
// scenarios of services/cutout/perf cannot run): frame rate, dropped frames and the
// slowest frame over the last 2 s, the model's device and time per block, and the
// blocks in view showing Euclid and POLISH. Its own frame loop keeps the page
// rendering, so read the frame numbers while moving the view.
if (query.get("perf")) {
  const hud = document.createElement("div");
  hud.style.cssText = "position:fixed;right:8px;top:calc(8px + env(safe-area-inset-top));z-index:1000;padding:4px 8px;" +
    "border-radius:6px;background:rgba(0,0,0,.7);color:#d8f0e0;font:11px/1.4 ui-monospace,monospace;pointer-events:none;white-space:pre";
  document.body.append(hud);
  const frames = [];
  const loop = (t) => { frames.push(t); requestAnimationFrame(loop); };
  requestAnimationFrame(loop);
  setInterval(() => {
    const now = performance.now();
    while (frames.length && frames[0] < now - 2000) frames.shift();
    const iv = frames.slice(1).map((t, k) => t - frames[k]), sorted = [...iv].sort((a, b) => a - b);
    const period = sorted[Math.floor(sorted.length * 0.1)] || 16.7;
    const dropped = iv.filter((d) => d > 1.5 * period).length;
    const view = [...blocks.values()].filter(isVisible);
    const ms = modelMs.length ? Math.round(modelMs.reduce((a, b) => a + b, 0) / modelMs.length) : "–";
    hud.textContent =
      `${(iv.length / 2).toFixed(0)} fps  dropped ${iv.length ? Math.round(100 * dropped / iv.length) : 0}%  ` +
      `worst ${Math.round(Math.max(0, ...iv))} ms${gestureOn ? "  ✋" : ""}\n` +
      `model ${providerName || (modelRequested ? "loading" : "off")}  ${ms} ms/block\n` +
      `view ${view.length}: Euclid ${view.filter((b) => b.bmp.lr).length}  POLISH ${view.filter((b) => b.bmp.sr).length}`;
  }, 500);
}

worker.onmessage = (ev) => {
  const m = ev.data;
  if (m.type === "bitmap") {
    const blk = blocks.get(m.key);
    if (!blk) { m.bitmap.close(); return; }
    if (blk.bmp[m.which]) blk.bmp[m.which].close();
    else blk.at[m.which] = performance.now();      // its first image of this kind: fade it in
    blk.bmp[m.which] = m.bitmap;
    if (isVisible(blk)) schedule();
  } else if (m.type === "block") {
    const blk = blocks.get(m.key);
    if (!blk) return;
    blk.state = m.state;
    blk.fromServer = m.fromServer;
    if (m.empty && !emptyBlocks.has(m.key)) {          // no data here: another tile may have it
      emptyBlocks.add(m.key);
      if (state.view === "detail" && !canvas.classList.contains("dragging")) retileIfNeeded().catch((e) => setStatus(String(e), true));
    }
    if (m.state === "done" && m.ms) { modelMs.push(m.ms); if (modelMs.length > 20) modelMs.shift(); }
    if (isVisible(blk)) schedule();
  } else if (m.type === "model") {
    modelReady = true; providerName = m.provider; deviceNote = m.deviceNote;
    schedule();
  } else if (m.type === "status") {
    setStatus(m.text, true);
  } else if (m.type === "export") {
    onExport(m);
  } else if (m.type === "levels") {
    // The 99.9th percentile, but at most 100σ above the sky: on a sparse field a few
    // bright stars would otherwise set it and leave the faint galaxies black. Not
    // below 4× the 99th percentile: where extended light fills the view (the poster
    // galaxy: q99 ≈ 5·10³) it sets q999 as well, and σ there is the light's spread,
    // so 100σ alone would cut the galaxy's white by ~75%.
    if (m.id !== autoLevel.id) return;
    autoLevel.last = m;
    const white = m.sigma > 0 ? Math.min(m.q999, Math.max(m.median + 100 * m.sigma, 4 * m.q99)) : m.q999;
    if (state.autoWhite && white > 0) setWhite(white, true);
  }
};

function syncStyle() {
  const first = state.mode === "hold" && state.holding ? "lr" : "sr";   // render the shown image first
  const key = `${state.colour}:${state.white}:${first}`;
  if (key === sentStyle) return;
  sentStyle = key;
  worker.postMessage({ type: "style", colour: state.colour, white: state.white, first });
}

// Tell the worker which blocks to have: those in view, then one ring around them
// (fetched once the view is complete), each list nearest the centre first.
function syncWant(tile, visible, ring) {
  const key = `${tile.key}|${visible.map((b) => b.key).join(",")}|${ring.map((b) => b.key).join(",")}`;
  if (key === sentWant) return;
  sentWant = key;
  wanted = new Set([...visible, ...ring].map((b) => b.key));
  const entry = (b) => ({ key: b.key, i: b.i, j: b.j });
  worker.postMessage({ type: "want", release: tile.release, tileId: tile.id,
                       visible: visible.map(entry), ring: ring.map(entry) });
}

function blockAt(tile, i, j) {
  const key = blockKey(tile.key, i, j);
  let blk = blocks.get(key);
  if (!blk) {
    blk = { key, tile: tile.key, i, j, state: "queued", fromServer: false, bmp: { lr: null, sr: null }, at: { lr: 0, sr: 0 }, used: 0 };
    blocks.set(key, blk);
  }
  blk.used = performance.now();
  return blk;
}

function dist2(blk) {
  const dx = (blk.i + 0.5) * B - state.cx, dy = (blk.j + 0.5) * B - state.cy;
  return dx * dx + dy * dy;
}

// ─────────────────────────────────── rendering ───────────────────────────────────

function lrPerScreenPx() { return 1 / (SCALE * state.zoom); }

function viewRect() {
  const w = canvas.clientWidth, h = canvas.clientHeight, k = lrPerScreenPx();
  return { w, h, x0: state.cx - (w / 2) * k, x1: state.cx + (w / 2) * k,
           y0: state.cy - (h / 2) * k, y1: state.cy + (h / 2) * k };
}

function isVisible(blk) {
  if (!state.tile || blk.tile !== state.tile.key) return false;
  const v = viewRect();
  return (blk.i + 1) * B > v.x0 && blk.i * B < v.x1 && (blk.j + 1) * B > v.y0 && blk.j * B < v.y1;
}

// Screen position of tile pixel coordinates (north up: array row grows upward).
function toScreen(x, y) {
  const k = lrPerScreenPx(), w = canvas.clientWidth, h = canvas.clientHeight;
  return [w / 2 + (x - state.cx) / k, h / 2 - (y - state.cy) / k];
}
function fromScreen(sx, sy) {
  const k = lrPerScreenPx(), w = canvas.clientWidth, h = canvas.clientHeight;
  return [state.cx + (sx - w / 2) * k, state.cy - (sy - h / 2) * k];
}

function schedule() {
  if (drawScheduled) return;
  drawScheduled = true;
  requestAnimationFrame(() => { drawScheduled = false; draw(); });
}

// Where the floating controls are, read once per layout change, never while drawing:
// a layout read in a frame after a style write forces a synchronous reflow.
const layout = { w: 0, h: 0, left: 0, top: 0, freeRight: 0, dock: null };
function measureLayout() {
  const r = canvas.getBoundingClientRect();
  layout.w = canvas.clientWidth; layout.h = canvas.clientHeight; layout.left = r.left; layout.top = r.top;
  const sheetOpen = document.body.classList.contains("sheet-open") && !PHONE.matches;
  layout.freeRight = sheetOpen ? $("sheet").getBoundingClientRect().left - r.left - 12 : layout.w;
  tagWidths.a = $("tag-a").offsetWidth; tagWidths.b = $("tag-b").offsetWidth;
  const d = $("dock").getBoundingClientRect();     // desktop: the names sit level with it
  layout.dock = PHONE.matches || !d.width ? null : [d.left - 8, d.right + 8];
  tagSet.ta = tagSet.tb = null;
  schedule();
}
const tagWidths = { a: 0, b: 0 };
// Device pixels per CSS pixel, at most 2: phones are 3×, and a 3× full-screen canvas is
// 2.25× the pixels to fill per frame for no visible gain (SR pixels are ≥ 1 CSS px).
const DPR_MAX = 2;

// POLISH is drawn for every block in view (blink waits for it, the hint too).
let srReady = false, srLatched = false, hintPending = false;

// The split line in canvas px: a fraction of the image left of an open desktop
// sheet (layout.freeRight), kept 24 px from either edge so its 22 px handle shows whole.
function splitLine() {
  const fr = layout.freeRight || canvas.clientWidth;
  return Math.round(Math.max(24, Math.min(fr - 24, state.split * fr)));
}

function draw() {
  const dpr = Math.min(DPR_MAX, window.devicePixelRatio || 1), w = canvas.clientWidth, h = canvas.clientHeight;
  if (state.view !== "detail" && performance.now() < exitFade) return;     // fading out: keep the last frame
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr);
  }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  if (!state.tile || state.view !== "detail" || arriving) { ctx.clearRect(0, 0, w, h); return; }

  const v = viewRect(), tile = state.tile, now = performance.now();
  const nI = Math.ceil(tile.width / B), nJ = Math.ceil(tile.height / B);
  const i0 = Math.max(0, Math.floor(v.x0 / B)), i1 = Math.min(nI - 1, Math.floor(v.x1 / B));
  const j0 = Math.max(0, Math.floor(v.y0 / B)), j1 = Math.min(nJ - 1, Math.floor(v.y1 / B));
  const visible = [], ring = [];
  if ((i1 - i0 + 1) * (j1 - j0 + 1) <= MAX_VISIBLE) {     // don't fetch a whole tile when zoomed out
    for (let j = j0; j <= j1; j++) for (let i = i0; i <= i1; i++) visible.push(blockAt(tile, i, j));
    // One block beyond the view on every side, fetched once the view is complete.
    for (let j = Math.max(0, j0 - 1); j <= Math.min(nJ - 1, j1 + 1); j++)
      for (let i = Math.max(0, i0 - 1); i <= Math.min(nI - 1, i1 + 1); i++)
        if (i < i0 || i > i1 || j < j0 || j > j1) ring.push(blockAt(tile, i, j));
    visible.sort((a, b) => dist2(a) - dist2(b));
    ring.sort((a, b) => dist2(a) - dist2(b));
  }
  let anyImage = false;
  srReady = visible.length > 0;
  for (const b of visible) {
    if (!b.bmp.sr && b.state !== "error") srReady = false;
    if (b.bmp.lr || b.bmp.sr) anyImage = true;
  }
  if (srReady && !srLatched) { srLatched = true; if (state.mode === "blink") startBlink(); }
  syncStyle();
  syncWant(tile, visible, ring);
  evict();

  // Euclid left of the line and POLISH right of it (split), or one image filling the view.
  const kind = shownKind();
  autoWhiteCheck(visible);
  const under = underlayActive(visible, now);       // the dimmed map shows through where a block is missing
  if (under) ctx.clearRect(0, 0, w, h);
  else { ctx.fillStyle = "#0b0d10"; ctx.fillRect(0, 0, w, h); }
  const line = splitLine();
  ctx.imageSmoothingEnabled = false;
  // Each image fades in over FADE_MS from its arrival (alpha only: no DOM work).
  let fading = false;
  const alpha = (blk, which) => {
    const a = FADE_MS ? (now - blk.at[which]) / FADE_MS : 1;
    if (a < 1) { fading = true; return Math.max(0, a); }
    return 1;
  };
  // Block edges snapped to device pixels, shared by neighbours: no hairline seams.
  const snap = (v) => Math.round(v * dpr) / dpr;
  for (const blk of visible) {
    const [ax, ay] = toScreen(blk.i * B, (blk.j + 1) * B);
    const [bx] = toScreen((blk.i + 1) * B, blk.j * B);
    const sx = snap(ax), sy = snap(ay), size = snap(bx) - sx;
    const parts = kind === "split" ? [["lr", 0, line], ["sr", line, w]] : [[kind, 0, w]];
    for (const [which, xa, xb] of parts) {
      const img = blk.bmp[which], a = img ? alpha(blk, which) : 0;
      // POLISH not there yet (or still fading in): the Euclid image stands in,
      // smoothly upsampled and dimmed so it reads as pending.
      if (which === "sr" && a < 1 && blk.bmp.lr) {
        ctx.globalAlpha = alpha(blk, "lr");
        ctx.imageSmoothingEnabled = true;
        drawClipped(blk.bmp.lr, sx, sy, size, xa, xb);
        ctx.imageSmoothingEnabled = false;
        ctx.fillStyle = "rgba(11,13,16,.35)";
        fillClipped(sx, sy, size, xa, xb);
      }
      if (img) { ctx.globalAlpha = a; drawClipped(img, sx, sy, size, xa, xb); }
      ctx.globalAlpha = 1;
    }
    if (blk.state === "error" && !blk.bmp.lr) {         // a block that could not be fetched
      ctx.strokeStyle = "rgba(255,138,128,.35)"; ctx.lineWidth = 1;
      ctx.strokeRect(sx + .5, sy + .5, size - 1, size - 1);
    }
  }
  if (kind === "split") drawSplitLine(line, h);
  updateTags(kind, line, under || !anyImage);
  syncPeek();
  if (state.pin) drawPin();
  if (state.region) drawRegion();
  updateOrient();
  updateStatus(visible);
  // The gesture hint once the image is there (blink: once there is something to blink).
  if (hintPending && !under && anyImage && (state.mode !== "blink" || srReady)) { hintPending = false; showHint(); }
  if (fading) schedule();
}

// The image on screen: "lr" (Euclid), "sr" (POLISH) or "split". Blink shows
// Euclid until POLISH is drawn for the whole view.
function shownKind() {
  if (state.spaceHeld) return "lr";
  if (state.mode === "split") return "split";
  if (state.mode === "hold") return state.holding ? "lr" : "sr";
  return state.blinkSr && srReady ? "sr" : "lr";
}

function drawSplitLine(x, h) {
  const y = h / 2;
  ctx.save();
  ctx.shadowColor = "rgba(0,0,0,.6)"; ctx.shadowBlur = 12;
  ctx.fillStyle = "rgba(255,255,255,.9)"; ctx.fillRect(x - 1, 0, 2, h);
  ctx.beginPath(); ctx.arc(x, y, 22, 0, 2 * Math.PI);
  ctx.fillStyle = "rgba(16,20,26,.78)"; ctx.fill();
  ctx.shadowBlur = 0; ctx.lineWidth = 1.5; ctx.strokeStyle = "rgba(255,255,255,.9)"; ctx.stroke();
  ctx.beginPath(); ctx.lineWidth = 2; ctx.lineCap = "round"; ctx.lineJoin = "round"; ctx.strokeStyle = "#eef1f5";
  for (const d of [-1, 1]) { ctx.moveTo(x + 4 * d, y - 5); ctx.lineTo(x + 9 * d, y); ctx.lineTo(x + 4 * d, y + 5); }
  ctx.stroke();
  ctx.restore();
}

// The image names over it: one, or Euclid just left and POLISH just right of the
// split line. A name without room on its side fades out (it never slides off the
// screen), and no name shows before the view has real pixels (`pending`). Widths
// come from the cached tagWidths; the DOM is written only when a value changes.
let tagKey = "";
const tagSet = { oa: null, ob: null, ta: null, tb: null };
// A name that would sit under the mode bar (desktop, top centre) goes just below it.
const TAG_DROP = " translateY(56px)";
const underDock = (x, w) => !!layout.dock && x < layout.dock[1] && x + w > layout.dock[0];
function updateTags(kind, line, pending) {
  const a = $("tag-a"), b = $("tag-b");
  const key = kind === "sr" ? "sr" : "lr";
  if (key !== tagKey) {
    tagKey = key;
    a.className = `tag glass detail-only ${key === "sr" ? "sr" : "euclid"}`;
    a.innerHTML = key === "sr" ? "POLISH <small>0.05″</small>" : "Euclid <small>0.1″</small>";
    tagWidths.a = a.offsetWidth;
  }
  const split = kind === "split";
  if (b.hidden === split) { b.hidden = !split; if (split) tagWidths.b = b.offsetWidth; }
  const fr = layout.freeRight || canvas.clientWidth;
  const oa = pending || (split && line - 10 - 16 < tagWidths.a) ? "0" : "1";
  const ob = !pending && split && fr - line - 10 - 16 >= tagWidths.b ? "1" : "0";
  const bx = Math.round(Math.min(line + 10, fr - 16 - tagWidths.b));
  const tb = split ? `translateX(${bx}px)${underDock(bx, tagWidths.b) ? TAG_DROP : ""}` : "";
  const ta = underDock(16, tagWidths.a) ? TAG_DROP.trim() : "";
  if (ta !== tagSet.ta) { tagSet.ta = ta; a.style.transform = ta; }
  if (oa !== tagSet.oa) { tagSet.oa = oa; a.style.opacity = oa; }
  if (ob !== tagSet.ob) { tagSet.ob = ob; b.style.opacity = ob; }
  if (tb !== tagSet.tb) { tagSet.tb = tb; b.style.transform = tb; }
}

function drawClipped(img, sx, sy, size, xa, xb) {
  if (!img || xb <= xa || sx >= xb || sx + size <= xa) return;
  if (sx >= xa && sx + size <= xb) { ctx.drawImage(img, sx, sy, size, size); return; }
  const x0 = Math.max(xa, sx), x1 = Math.min(xb, sx + size), k = img.width / size;
  ctx.drawImage(img, (x0 - sx) * k, 0, (x1 - x0) * k, img.height, x0, sy, x1 - x0, size);
}
function fillClipped(sx, sy, size, xa, xb) {
  const x0 = Math.max(xa, sx), x1 = Math.min(xb, sx + size);
  if (x1 > x0) ctx.fillRect(x0, sy, x1 - x0, size);
}

// Drop the least recently wanted blocks beyond the cache, here and in the worker.
function evict() {
  const limit = Math.max(CACHE_BLOCKS, wanted.size + CACHE_SPARE);
  if (blocks.size <= limit) return;
  const old = [...blocks.values()].filter((b) => !wanted.has(b.key)).sort((a, b) => a.used - b.used);
  const drop = old.slice(0, blocks.size - limit);
  for (const b of drop) {
    if (b.bmp.lr) b.bmp.lr.close();
    if (b.bmp.sr) b.bmp.sr.close();
    blocks.delete(b.key);
  }
  if (drop.length) worker.postMessage({ type: "drop", keys: drop.map((b) => b.key) });
}

// ───────────────────────────────── HUD and status ─────────────────────────────────

const narrow = () => PHONE.matches;

// Bottom left: the spectrum (below), a scale bar, and a ring that fills as the blocks in
// view are super-resolved (spinning while the model loads). The numbers are in its tooltip.
// The view is always north up, east left (Euclid's MER tiles), so there are no arrows.
const SCALES = [0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 30, 60, 120, 300, 600, 1200, 1800,
                3600, 7200, 18000, 36000, 72000, 108000, 162000, 324000];
const orient = { label: "", len: 0, ring: "", title: "" };
function updateOrient() {
  const arcsecPerPx = state.view === "detail" ? SR_ARCSEC / state.zoom
    : map.al ? (map.al.getFov()[0] * 3600) / Math.max(1, $("map").clientWidth) : 0;
  if (!arcsecPerPx) return;
  let best = SCALES[0];
  for (const v of SCALES) if (v / arcsecPerPx <= 120) best = v;
  const len = Math.round(best / arcsecPerPx);
  const label = best >= 3600 ? `${best / 3600}°` : best >= 60 ? `${best / 60}′` : `${best}″`;
  if (label !== orient.label || len !== orient.len) {
    orient.label = label; orient.len = len;
    $("scale-label").textContent = label;
    $("scale-bar").style.width = `${len}px`;
    $("info").hidden = false;
  }
}
function setProgress(fraction, title) {         // fraction null: idle; NaN: loading the model
  const ring = $("progress"), key = `${fraction}`, t = title || "";
  if (t !== orient.title) { orient.title = t; $("progress-title").textContent = t; }   // its tooltip (an SVG <title>)
  if (key === orient.ring) return;
  orient.ring = key;
  ring.toggleAttribute("hidden", fraction == null);     // an SVG element: no .hidden property
  ring.classList.toggle("spin", Number.isNaN(fraction));
  ring.querySelector(".arc").style.strokeDasharray = Number.isNaN(fraction) ? "12 38" : `${(fraction || 0) * 50.27} 60`;
}

let statusError = "";
function setStatus(text, isError) {
  if (isError) { if (text !== statusError) console.error(text); statusError = text; }
  const el = $("status");
  if (el.textContent !== text) el.textContent = text;
  el.classList.toggle("err", !!isError);
}
function escapeHtml(s) { return s.replace(/[&<>]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" })[c]); }

function updateStatus(visible) {
  if (statusError) { setProgress(null); return; }
  setStatus("");
  const done = visible.filter((b) => b.state === "done" || b.state === "error").length;
  const ms = modelMs.length ? modelMs.reduce((a, b) => a + b, 0) / modelMs.length : null;
  const title = `${modelReady ? providerName : "Loading model"} · ${done}/${visible.length}` +
    `${ms ? ` · ${Math.round(ms)} ms` : ""}${deviceNote ? " · CPU: WebGPU self-test failed" : ""}`;
  setProgress(!modelReady ? NaN : visible.length && done < visible.length ? done / visible.length : null, title);
}

// ─────────────────────────── right click: a pixel's coordinates ───────────────────────────
// On the POLISH view the pin snaps to the centre of the pixel shown there (Euclid 0.1″ or
// POLISH 0.05″) and follows it through zooms; on the map it is the sky under the cursor.
function bindPin() {
  canvas.addEventListener("contextmenu", (e) => {
    e.preventDefault();
    if (e.pointerType === "touch") return;             // phones: a touch and hold selects a region
    // A right drag selects a region; only a right click (no drag) pins. (Windows sends
    // this event after the button comes up, macOS and Linux when it goes down.)
    if ((region.drag && region.drag.moved) || performance.now() - region.dragged < 400) return;
    pinAt(e.clientX - layout.left, e.clientY - layout.top);
  });
  const m = $("map");
  // Aladin drags (and sets contrast) with the right button: keep it for the pin.
  for (const type of ["pointerdown", "mousedown"])
    m.addEventListener(type, (e) => { if (e.button === 2) e.stopPropagation(); }, { capture: true });
  m.addEventListener("contextmenu", (e) => {
    e.preventDefault(); e.stopPropagation();
    if (!map.al || state.view !== "map" || e.pointerType === "touch") return;
    const r = m.getBoundingClientRect(), sky = map.al.pix2world(e.clientX - r.left, e.clientY - r.top);
    if (!sky || !Number.isFinite(sky[0])) return;
    state.pin = { map: [e.clientX, e.clientY] };        // page coordinates
    showPin(((sky[0] % 360) + 360) % 360, sky[1], "Sky");
  }, { capture: true });
  // A row copies itself: a check replaces its copy icon for a moment. Without
  // clipboard access its text is selected instead, for Cmd/Ctrl+C.
  for (const row of document.querySelectorAll("#pin .pin-row")) row.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(row.dataset.copy);
      row.classList.add("ok");
      clearTimeout(row.okTimer);
      row.okTimer = setTimeout(() => row.classList.remove("ok"), 1200);
    } catch { window.getSelection().selectAllChildren(row.querySelector(".v")); }
  });
  $("pin").addEventListener("pointerdown", (e) => e.stopPropagation());
}
// Pin the pixel at canvas point (sx, sy).
function pinAt(sx, sy) {
  if (!state.tile) return;
  const [x, y] = fromScreen(sx, sy);
  const kind = shownKind() === "split" ? (sx < splitLine() ? "lr" : "sr") : shownKind();
  const size = kind === "lr" ? 1 : 1 / SCALE;
  const px = (Math.floor(x / size) + 0.5) * size, py = (Math.floor(y / size) + 0.5) * size;
  const [ra, dec] = viewToSky(state.tile.wcs, px, py);
  state.pin = { x: px, y: py, size, kind };
  showPin(ra, dec, kind === "lr" ? "Euclid pixel" : "POLISH pixel");
  schedule();
}
function showPin(ra, dec, kind) {
  const hms = `${sexa(ra, true, 1)} ${sexa(dec, false, 1)}`;
  const deg = `${ra.toFixed(6)} ${dec >= 0 ? "+" : "−"}${Math.abs(dec).toFixed(6)}`;
  const rows = document.querySelectorAll("#pin .pin-row");
  rows[0].querySelector(".v").textContent = hms; rows[0].dataset.copy = hms.replace(/−/g, "-");
  rows[1].querySelector(".v").textContent = deg; rows[1].dataset.copy = deg.replace(/−/g, "-");
  rows.forEach((r) => r.classList.remove("ok"));
  $("pin-kind").textContent = kind;
  $("pin").hidden = false;
  placePin();
}
// The card sits right of and below the point, flipped when it would leave the screen.
function placePin() {
  const el = $("pin");
  if (!state.pin || el.hidden) return;
  const [vx, vy] = state.pin.map || toScreen(state.pin.x, state.pin.y);
  const sx = vx + (state.pin.map ? 0 : layout.left), sy = vy + (state.pin.map ? 0 : layout.top);
  const W = window.innerWidth, H = window.innerHeight, w = el.offsetWidth, h = el.offsetHeight;
  const x = sx + 14 + w > W - 8 ? sx - 14 - w : sx + 14, y = sy + 14 + h > H - 8 ? sy - 14 - h : sy + 14;
  el.style.transform = `translate(${Math.round(x)}px, ${Math.round(y)}px)`;
  el.style.visibility = sx < 0 || sy < 0 || sx > W || sy > H ? "hidden" : "visible";
  if (state.pin.map) {
    const dot = $("pin-dot");
    dot.hidden = false;
    dot.style.transform = `translate(${sx - 7}px, ${sy - 7}px)`;
  }
}
function clearPin() {
  if (!state.pin) return;
  state.pin = null;
  $("pin").hidden = true;
  $("pin-dot").hidden = true;
  schedule();
}
// The pixel's outline when it is big enough to see, else a ring around its centre.
function drawPin() {
  const k = lrPerScreenPx(), [sx, sy] = toScreen(state.pin.x, state.pin.y), side = state.pin.size / k;
  ctx.save();
  ctx.shadowColor = "rgba(0,0,0,.9)"; ctx.shadowBlur = 3;
  ctx.strokeStyle = "#f2c14e"; ctx.lineWidth = 1.5;
  if (side >= 8) ctx.strokeRect(sx - side / 2, sy - side / 2, side, side);
  else { ctx.beginPath(); ctx.arc(sx, sy, 7, 0, 2 * Math.PI); ctx.stroke(); }
  ctx.restore();
  placePin();
}

// ──────────────────────── a region, saved as FITS (right drag) ────────────────────────
// Right-drag on the image (phones: touch and hold, then drag) selects a rectangle of
// whole Euclid pixels. Its card (bottom left) shows the size and takes a new one, and
// saves the region as FITS in the format of Euclid's own MER mosaics (fits.js): Euclid's
// pixels exactly as the archive has them, and POLISH's on its 2× finer grid, each with
// its band file's header. On the image, the handles resize it and its size label moves it.

const REGION_MAX = 1024;       // Euclid pixels per side: the server's cutout limit
const REGION_MIN = 2;
const REGION_HOLD = 100;       // a touch and hold without a drag: 10″ × 10″ around the point
const BAND_KEYS = ["VIS", "Y_E", "J_E", "H_E"];
const BAND_LABEL = { VIS: "VIS", Y_E: "Y", J_E: "J", H_E: "H" };
const MODEL_TAG = `M${MODEL_FILE.match(/m(\d+)/)[1]}`;
const region = { drag: null, label: null, job: null, seq: 0, note: "", error: false, pending: new Map(),
                 image: "both", bands: "all", format: "fits", dragged: 0 };
try {
  const saved = JSON.parse(localStorage.getItem("polish.fits") || "{}");
  if (["polish", "euclid", "both"].includes(saved.image)) region.image = saved.image;
  if (["all", ...BAND_KEYS].includes(saved.bands)) region.bands = saved.bands;
  if (["fits", "zip"].includes(saved.format)) region.format = saved.format;
} catch { /* storage off */ }

const arcsecPerPx = () => (state.tile ? Math.hypot(state.tile.wcs.CD1_1, state.tile.wcs.CD2_1) * 3600 : 0.1);
const fmtArcsec = (px) => (px * arcsecPerPx()).toFixed(1);

// The region from edges in view coordinates (x0 < x1, y0 < y1), whole pixels inside the
// tile, at least REGION_MIN and at most REGION_MAX per side. `keep` says which edge
// stays when a side is too long or short: "lo" (x0/y0), "hi", or "mid".
function fitRegion(x0, x1, y0, y1, keepX = "lo", keepY = "lo") {
  const t = state.tile;
  const axis = (a, b, size, keep) => {
    a = Math.round(a); b = Math.round(b);
    let n = Math.max(REGION_MIN, Math.min(REGION_MAX, b - a, size));
    if (b - a !== n) {
      if (keep === "lo") b = a + n;
      else if (keep === "hi") a = b - n;
      else { const c = (a + b) / 2; a = Math.round(c - n / 2); b = a + n; }
    }
    if (a < 0) { b -= a; a = 0; }
    if (b > size) { a -= b - size; b = size; }
    n = b - a;
    return [Math.max(0, a), n];
  };
  const [rx, w] = axis(x0, x1, t.width, keepX), [ry, h] = axis(y0, y1, t.height, keepY);
  return { x0: rx, y0: ry, w, h };
}

function setRegion(r) {
  if (!state.tile) return;
  state.region = r;
  if (!region.job) { region.note = ""; region.error = false; }
  renderRegionCard();
  schedule();
}

function clearRegion() {
  if (region.job) cancelExport();
  region.drag = null;
  if (!state.region) return;
  state.region = null;
  region.note = ""; region.error = false;
  renderRegionCard();
  schedule();
}

// The region on screen: left, top, right, bottom (north up: its top is y0 + h).
function regionScreen() {
  const r = state.region, [l, t] = toScreen(r.x0, r.y0 + r.h), [rt, b] = toScreen(r.x0 + r.w, r.y0);
  return { l, t, r: rt, b };
}

const HANDLES = ["nw", "n", "ne", "e", "se", "s", "sw", "w"];
function handlePoints() {
  const { l, t, r, b } = regionScreen(), mx = (l + r) / 2, my = (t + b) / 2;
  return { nw: [l, t], n: [mx, t], ne: [r, t], e: [r, my], se: [r, b], s: [mx, b], sw: [l, b], w: [l, my] };
}
// What a press at canvas point (sx, sy) takes hold of: a handle, the label ("move"), or nothing.
function regionHit(sx, sy, touch) {
  if (!state.region || state.view !== "detail") return null;
  const lab = region.label;
  if (lab && sx >= lab.x && sx <= lab.x + lab.w && sy >= lab.y && sy <= lab.y + lab.h) return "move";
  const pts = handlePoints(), reach = touch ? 20 : 8;
  let best = null, bestD = reach;
  for (const k of HANDLES) {            // corners first: on a small region they win
    const d = Math.hypot(sx - pts[k][0], sy - pts[k][1]) - (k.length === 2 ? 2 : 0);
    if (d < bestD) { best = k; bestD = d; }
  }
  return best;
}
const HIT_CURSOR = { nw: "nwse-resize", se: "nwse-resize", ne: "nesw-resize", sw: "nesw-resize",
                     n: "ns-resize", s: "ns-resize", e: "ew-resize", w: "ew-resize", move: "move" };

// Drag in progress: "new" (from an anchor), a handle, or "move".
function startRegionDrag(kind, sx, sy, pointerId) {
  const [x, y] = fromScreen(sx, sy);
  region.drag = { kind, pointerId, ax: x, ay: y, sx, sy, start: state.region && { ...state.region }, moved: kind !== "new" };
  if (kind !== "new") canvas.style.cursor = HIT_CURSOR[kind];
}
function moveRegionDrag(sx, sy) {
  const d = region.drag, [x, y] = fromScreen(sx, sy);
  if (d.kind === "new") {
    if (!d.moved && Math.hypot(sx - d.sx, sy - d.sy) < (d.touch ? 8 : 4)) return;
    if (!d.moved) { d.moved = true; clearPin(); }
    const xa = Math.min(d.ax, x), xb = Math.max(d.ax, x), ya = Math.min(d.ay, y), yb = Math.max(d.ay, y);
    setRegion(fitRegion(Math.floor(xa), Math.ceil(xb), Math.floor(ya), Math.ceil(yb),
                        x < d.ax ? "hi" : "lo", y < d.ay ? "hi" : "lo"));
    return;
  }
  const s = d.start;
  let x0 = s.x0, x1 = s.x0 + s.w, y0 = s.y0, y1 = s.y0 + s.h;
  if (d.kind === "move") {
    const dx = Math.round(x - d.ax), dy = Math.round(y - d.ay);
    setRegion(fitRegion(x0 + dx, x1 + dx, y0 + dy, y1 + dy));
    return;
  }
  // Screen north is +y: "n" moves the top edge (y1), "s" the bottom (y0).
  if (d.kind.includes("w")) x0 = Math.min(x, x1 - REGION_MIN);
  if (d.kind.includes("e")) x1 = Math.max(x, x0 + REGION_MIN);
  if (d.kind.includes("n")) y1 = Math.max(y, y0 + REGION_MIN);
  if (d.kind.includes("s")) y0 = Math.min(y, y1 - REGION_MIN);
  setRegion(fitRegion(x0, x1, y0, y1, d.kind.includes("w") ? "hi" : "lo", d.kind.includes("s") ? "hi" : "lo"));
}
function endRegionDrag() {
  const d = region.drag;
  region.drag = null;
  canvas.style.cursor = "";
  if (d && d.moved) region.dragged = performance.now();
  schedule();
  if (d) requestAnimationFrame(revealRegion);
}

// The rectangle: the outside dimmed, a gold outline, handles, and its size on a label
// above it (inside it when there is no room above).
function drawRegion() {
  const { l, t, r, b } = regionScreen(), w = canvas.clientWidth, h = canvas.clientHeight;
  ctx.save();
  ctx.fillStyle = "rgba(5,7,10,.42)";
  ctx.fillRect(0, 0, w, Math.max(0, t));
  ctx.fillRect(0, b, w, Math.max(0, h - b));
  ctx.fillRect(0, t, Math.max(0, l), b - t);
  ctx.fillRect(r, t, Math.max(0, w - r), b - t);
  ctx.shadowColor = "rgba(0,0,0,.85)"; ctx.shadowBlur = 3;
  ctx.strokeStyle = "#f2c14e"; ctx.lineWidth = 1.5;
  ctx.strokeRect(l, t, r - l, b - t);
  ctx.shadowBlur = 0;
  const creating = region.drag && region.drag.kind === "new";
  if (!creating && r - l >= 16 && b - t >= 16) {
    const pts = handlePoints(), big = r - l >= 48 && b - t >= 48;
    ctx.lineWidth = 1.5; ctx.strokeStyle = "#f2c14e"; ctx.fillStyle = "#0e1116";
    for (const k of HANDLES) {
      if (!big && k.length === 1) continue;           // small: corners only
      const [x, y] = pts[k];
      ctx.beginPath(); ctx.arc(x, y, 4.5, 0, 2 * Math.PI); ctx.fill(); ctx.stroke();
    }
  }
  const s = state.region, text = `${fmtArcsec(s.w)}″ × ${fmtArcsec(s.h)}″`;
  ctx.font = "600 12px Inter, system-ui, -apple-system, sans-serif";
  const lw = Math.ceil(ctx.measureText(text).width) + 20, lh = 24;
  const lx = Math.round(Math.max(4, Math.min(w - lw - 4, l))), ly = Math.round(t - lh - 8 >= 4 ? t - lh - 8 : t + 8);
  ctx.beginPath(); ctx.roundRect(lx, ly, lw, lh, 12);
  ctx.fillStyle = "rgba(14,17,22,.88)"; ctx.fill();
  ctx.strokeStyle = "rgba(255,255,255,.12)"; ctx.lineWidth = 1; ctx.stroke();
  ctx.fillStyle = "#f2c14e"; ctx.textBaseline = "middle";
  ctx.fillText(text, lx + 10, ly + lh / 2 + 0.5);
  region.label = { x: lx, y: ly, w: lw, h: lh };
  ctx.restore();
}

// ── the card ──

const fmtBytes = (n) => (n < 1e6 ? `${Math.max(1, Math.round(n / 1e3))} KB` : `${(n / 1e6).toFixed(n < 1e7 ? 1 : 0)} MB`);
function regionFiles() {
  const r = state.region, nb = region.bands === "all" ? 4 : 1;
  const fileBytes = (w, h) => 2880 * 2 + Math.ceil((4 * w * h) / 2880) * 2880;   // a MER header and ours: 2 blocks
  const kinds = region.image === "both" ? [1, 2] : region.image === "euclid" ? [1] : [2];
  const n = nb * kinds.length;
  return { n, bytes: nb * kinds.reduce((sum, s) => sum + fileBytes(s * r.w, s * r.h), 0) + (n > 1 && region.format === "fits" ? 2880 : 0) };
}

function renderRegionCard() {
  const el = $("region"), r = state.region, open = !!(r && state.tile);
  $("region-hint").hidden = !!r;
  document.body.classList.toggle("region-open", open);
  if (!open) { el.hidden = true; el.classList.remove("more"); $("region-more").setAttribute("aria-expanded", "false"); return; }
  el.hidden = false;
  for (const [id, n] of [["region-w", r.w], ["region-h", r.h]]) {
    const input = $(id);
    if (document.activeElement !== input) input.value = fmtArcsec(n);
  }
  $("region-px").textContent = `${r.w} × ${r.h} px`;
  $("region-px").title = `${r.w} × ${r.h} Euclid pixels (0.1″); POLISH ${SCALE * r.w} × ${SCALE * r.h}`;
  const [ra, dec] = viewToSky(state.tile.wcs, r.x0 + r.w / 2, r.y0 + r.h / 2);
  $("region-at").textContent = `${sexa(ra, true, 1)} ${sexa(dec, false, 1)}`;
  syncSeg("region-image", "image", region.image);
  syncSeg("region-bands", "bands", region.bands);
  const save = $("region-save"), job = region.job, f = regionFiles();
  syncSeg("region-format", "format", region.format);
  for (const b of $("region-format").querySelectorAll("button")) b.disabled = f.n === 1;   // one image: one plain file either way
  save.disabled = !!job;
  save.textContent = job ? job.label : "Save FITS";
  const what = { polish: "POLISH", euclid: "Euclid", both: "POLISH and Euclid" }[region.image];
  const bands = region.bands === "all" ? "all bands" : `${BAND_LABEL[region.bands]} only`;
  $("region-sum").textContent = `${what}, ${bands}${f.n > 1 ? (region.format === "fits" ? ", one file" : ", zip") : ""}`;
  const note = $("region-note");
  note.textContent = job ? "" : region.note || (f.n === 1 ? `1 file, ${fmtBytes(f.bytes)}`
    : region.format === "fits" ? `1 file with ${f.n} images, ${fmtBytes(f.bytes)}` : `${f.n} files in a zip, ${fmtBytes(f.bytes)}`);
  note.classList.toggle("err", !!region.error && !job);
}

// A size typed in arcseconds: the region keeps its centre.
function onRegionSize(e) {
  const r = state.region;
  if (!r) return;
  const v = parseFloat(String(e.target.value).replace(",", "."));
  if (!(v > 0)) { renderRegionCard(); return; }
  const n = Math.round(v / arcsecPerPx());           // whole pixels: 20″ is 200, not 199.99…
  if (e.target.id === "region-w") { const a = Math.round(r.x0 + (r.w - n) / 2); setRegion(fitRegion(a, a + n, r.y0, r.y0 + r.h, "mid")); }
  else { const a = Math.round(r.y0 + (r.h - n) / 2); setRegion(fitRegion(r.x0, r.x0 + r.w, a, a + n, "lo", "mid")); }
  e.target.value = fmtArcsec(e.target.id === "region-w" ? state.region.w : state.region.h);
  revealRegion();
}

function bindRegion() {
  for (const id of ["region-w", "region-h"]) {
    $(id).addEventListener("change", onRegionSize);
    $(id).addEventListener("keydown", (e) => { if (e.key === "Enter") { e.preventDefault(); e.target.blur(); } });
  }
  $("region-image").addEventListener("click", (e) => {
    const b = e.target.closest("[data-image]");
    if (b) { region.image = b.dataset.image; saveFitsPrefs(); renderRegionCard(); }
  });
  $("region-bands").addEventListener("click", (e) => {
    const b = e.target.closest("[data-bands]");
    if (b) { region.bands = b.dataset.bands; saveFitsPrefs(); renderRegionCard(); }
  });
  $("region-format").addEventListener("click", (e) => {
    const b = e.target.closest("[data-format]");
    if (b && !b.disabled) { region.format = b.dataset.format; saveFitsPrefs(); renderRegionCard(); }
  });
  $("region-save").addEventListener("click", () => saveRegion());
  $("region-more").addEventListener("click", () => {
    const more = $("region").classList.toggle("more");
    $("region-more").setAttribute("aria-expanded", String(more));
    requestAnimationFrame(revealRegion);
  });
  $("region-close").addEventListener("click", clearRegion);
  // Presses on the card stay on the card (no pan, no pin drop, no sheet close).
  $("region").addEventListener("pointerdown", (e) => e.stopPropagation());
  const hint = () => {
    $("region-hint").textContent = PHONE.matches ? "Hold, then drag, to save a region as FITS"
      : "Right-drag to save a region as FITS";
  };
  hint();
  PHONE.addEventListener("change", hint);
}
function saveFitsPrefs() {
  try { localStorage.setItem("polish.fits", JSON.stringify({ image: region.image, bands: region.bands, format: region.format })); } catch { /* storage off */ }
}

// ── on a phone: keep the region in sight above the sheet ──
// After the region is drawn, resized by typing, or the sheet grows, the view pans (and,
// if the region is too big, zooms out) so that the region and its label sit in the
// image above the sheet. Nothing moves if they are in sight already.
let revealRun = 0;
function revealRegion() {
  if (!PHONE.matches || !state.region || state.view !== "detail" || region.drag) return;
  const W = canvas.clientWidth, H = canvas.clientHeight;
  const sheetTop = $("region").getBoundingClientRect().top - canvas.getBoundingClientRect().top;
  const box = { l: 16, r: W - 16, t: 64 + 34, b: sheetTop - 16 };          // below the tag, label room above
  if (box.b - box.t < 60) return;
  const s = regionScreen();
  if (s.l >= box.l && s.r <= box.r && s.t >= box.t && s.b <= box.b) return;
  const fit = Math.min(1, (box.r - box.l) / (s.r - s.l), (box.b - box.t) / (s.b - s.t));
  const z1 = Math.max(EXIT_ZOOM + 0.01, state.zoom * fit), k1 = 1 / (SCALE * z1);
  const r = state.region, x = r.x0 + r.w / 2, y = r.y0 + r.h / 2;
  const to = { cx: x - ((box.l + box.r) / 2 - W / 2) * k1, cy: y + ((box.t + box.b) / 2 - H / 2) * k1, zoom: z1 };
  const from = { cx: state.cx, cy: state.cy, zoom: state.zoom }, run = ++revealRun, t0 = performance.now();
  const ms = REDUCED_MOTION ? 0 : 280;
  const step = (now) => {
    if (run !== revealRun) return;
    const u = ms ? Math.min(1, (now - t0) / ms) : 1, e = 1 - (1 - u) ** 3;
    state.zoom = from.zoom * (to.zoom / from.zoom) ** e;
    state.cx = from.cx + (to.cx - from.cx) * e; state.cy = from.cy + (to.cy - from.cy) * e;
    schedule();
    if (u < 1) requestAnimationFrame(step); else saveHash();
  };
  requestAnimationFrame(step);
}
function stopReveal() { revealRun++; }

// ── saving ──

function setJob(label) { if (region.job) { region.job.label = label; renderRegionCard(); } }

// The worker's POLISH pixels of the region (it fetches and super-resolves what it lacks).
function requestPolish(id, tile, r, bands) {
  return new Promise((resolve, reject) => {
    region.pending.set(id, { resolve, reject });
    ensureModel();
    worker.postMessage({ type: "export", id, release: tile.release, tileId: tile.id, ...r, bands });
  });
}
function onExport(m) {
  const p = region.pending.get(m.id);
  if (!p) return;
  if (m.error) { region.pending.delete(m.id); p.reject(new Error(`POLISH: ${m.error}`)); return; }
  if (m.bands) { region.pending.delete(m.id); p.resolve(m); return; }
  if (region.job && region.job.id === m.id) {
    region.job.polish = `${m.done} of ${m.total}`;
    setJob(modelReady || m.done ? `Super-resolving ${m.done} of ${m.total}` : "Loading the model");
  }
}
function cancelExport() {
  const id = region.job.id;
  region.job = null;
  worker.postMessage({ type: "export-cancel", id });
  const p = region.pending.get(id);
  if (p) { region.pending.delete(id); p.reject(new Error("cancelled")); }
}

function decodeCutout(buf) {
  const dv = new DataView(buf), n = dv.getUint32(4, true);
  if (String.fromCharCode(...new Uint8Array(buf, 0, 4)) !== "EPCT") throw new Error("bad cutout frame");
  const meta = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 8, n)));
  const start = 8 + n + ((8 - ((8 + n) % 8)) % 8);
  return { meta, data: new Float32Array(buf, start, meta.bands.length * meta.h * meta.w) };
}

function download(blob, name) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = name;
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 60000);
}

// The cards this site adds to a cutout's header, before END.
function cutoutCards(file, r, scale, polish) {
  const when = new Date().toISOString().slice(0, 19);
  const out = ["COMMENT".padEnd(80), ...textCards("COMMENT", "Cutout made at https://www.euclidpolish.app"),
    card("CUTX0", r.x0 + 1, "mosaic column of the cutout's first pixel (1-based)"),
    card("CUTY0", r.y0 + 1, "mosaic row of the cutout's first pixel (1-based)"),
    ...textCards("HISTORY", `Cut out of ${file} on ${when} UTC.`)];
  if (scale === 1) return out;
  out.push(card("SRFACTOR", scale, "POLISH pixels per mosaic pixel, per axis"),
           card("SRMODEL", MODEL_NAME, "POLISH super-resolution model"),
           ...textCards("HISTORY", `Super-resolved by POLISH (${MODEL_NAME}) from all four Euclid bands, ` +
             `on a grid ${scale}x finer per axis (${(arcsecPerPx() / scale).toFixed(3)} arcsec pixels). Values are ` +
             `ADU/s per POLISH pixel: ${scale * scale} of them sum to one mosaic pixel, so MAGZERO applies unchanged.`));
  if (polish.fromServer) out.push(...textCards("HISTORY", `${polish.fromServer} of ${polish.blocks} blocks came ` +
    "from the server's cache, stored as bfloat16 (relative rounding up to 0.4%)."));
  return out;
}

// The primary HDU of a combined file: where the cut is, what each extension holds.
function primaryCards(tile, r, ra, dec, images, info, heads) {
  const first = heads[0].cards, copy = (k) => first.find((c) => c.slice(0, 8).trimEnd() === k);
  const out = [card("NEXTEND", images.length, "number of image extensions"),
    card("TILEID", Number(tile.id), "Euclid MER tile"),
    ...["DATASETR", "EQUINOX", "RADESYS"].map(copy).filter(Boolean),
    card("RA_CTR", +ra.toFixed(7), "[deg] right ascension of the cutout centre"),
    card("DEC_CTR", +dec.toFixed(7), "[deg] declination of the cutout centre"),
    card("CUTX0", r.x0 + 1, "mosaic column of the cutout's first pixel (1-based)"),
    card("CUTY0", r.y0 + 1, "mosaic row of the cutout's first pixel (1-based)"),
    card("CUTNX", r.w, "cutout width, mosaic pixels"),
    card("CUTNY", r.h, "cutout height, mosaic pixels")];
  if (info) out.push(card("SRMODEL", MODEL_NAME, "POLISH super-resolution model"));
  out.push(...textCards("COMMENT", "Euclid MER mosaic cutouts" + (info ? " and their POLISH super-resolution" : "") +
             ", one band image per extension (EXTNAME). Each extension's header is its mosaic file's own, cut to the " +
             "region, so its WCS, MAGZERO and BUNIT apply as in the mosaic."),
           ...textCards("COMMENT", `Extensions: ${images.map((im) => im.extname).join(", ")}.`),
           ...textCards("HISTORY", `Made at https://www.euclidpolish.app on ${new Date().toISOString().slice(0, 19)} UTC.`));
  return out;
}

async function saveRegion() {
  if (!state.region || !state.tile || region.job) return;
  const r = { ...state.region }, tile = state.tile, id = ++region.seq;
  const bandIdx = region.bands === "all" ? [0, 1, 2, 3] : [BAND_KEYS.indexOf(region.bands)];
  const wantEuclid = region.image !== "polish", wantPolish = region.image !== "euclid";
  region.job = { id, label: "Preparing" };
  region.error = false;
  renderRegionCard();
  const live = () => region.job && region.job.id === id;
  try {
    const q = `release=${tile.release}&tile=${tile.id}`;
    const polishP = wantPolish ? requestPolish(id, tile, r, bandIdx) : null;
    if (polishP) polishP.catch(() => {});            // awaited below; a failure must not go unhandled meanwhile
    const heads = await Promise.all(bandIdx.map(async (c) => {
      const resp = await fetch(`v1/header?${q}&band=${BAND_KEYS[c]}`);
      if (!resp.ok) throw new Error(`header ${BAND_KEYS[c]}: ${resp.status} ${await resp.text()}`);
      return { cards: headerCards(await resp.text()),
               file: resp.headers.get("X-Euclid-File") || tile.bands[c].key.split("/").pop() };
    }));
    let euclid = null;
    if (wantEuclid) {
      setJob("Reading Euclid");
      const resp = await fetch(`v1/cutout?${q}&x0=${r.x0}&y0=${r.y0}&w=${r.w}&h=${r.h}`);
      if (!resp.ok) throw new Error(`cutout: ${resp.status} ${await resp.text()}`);
      const { data } = decodeCutout(await resp.arrayBuffer()), n = r.w * r.h;
      euclid = bandIdx.map((c) => data.subarray(c * n, (c + 1) * n));
    }
    let polish = null;
    if (polishP) {
      if (live() && region.job.label === "Reading Euclid") setJob(region.job.polish ? `Super-resolving ${region.job.polish}` : "Super-resolving");
      polish = await polishP;
    }
    if (!live()) return;
    setJob("Writing");
    // Every image: Euclid's bands, then POLISH's, each with its cutout header.
    const images = [];
    const stem = (file) => file.replace(/\.fits$/i, "");
    const info = polish && { fromServer: polish.fromServer, blocks: polish.total };
    for (const [kind, s, data] of [["EUCLID", 1, euclid], ["POLISH", SCALE, polish && polish.bands]]) {
      if (!data) continue;
      bandIdx.forEach((c, k) => {
        const { cards, file } = heads[k];
        const prefix = s === 1 ? stem(file) : stem(file).replace(/^EUC_MER_/, `POLISH-${MODEL_TAG}_`);
        images.push({ extname: `${kind}_${BAND_KEYS[c].replace("_E", "")}`, data: data[k],
                      cards: cutoutHeader(cards, { ...r, scale: s, extra: cutoutCards(file, r, s, info) }),
                      name: `${prefix}_CUTOUT_x${r.x0 + 1}_y${r.y0 + 1}_${s * r.w}x${s * r.h}.fits` });
      });
    }
    const [ra, dec] = viewToSky(tile.wcs, r.x0 + r.w / 2, r.y0 + r.h / 2);
    const base = `POLISH_TILE${tile.id}_${ra.toFixed(5)}${dec < 0 ? "-" : "+"}${Math.abs(dec).toFixed(5)}_${fmtArcsec(r.w)}x${fmtArcsec(r.h)}arcsec`;
    if (images.length === 1) {
      download(new Blob([fitsFile(images[0].cards, images[0].data)], { type: "application/fits" }), images[0].name);
      region.note = "Saved 1 file";
    } else if (region.format === "fits") {
      const bytes = multiExtensionFile(primaryCards(tile, r, ra, dec, images, info, heads), images);
      download(new Blob([bytes], { type: "application/fits" }), `${base}.fits`);
      region.note = `Saved 1 file with ${images.length} images`;
    } else {
      const files = images.map((im) => ({ name: im.name, bytes: fitsFile(im.cards, im.data) }));
      download(new Blob(zipParts(files), { type: "application/zip" }), `${base}.zip`);
      region.note = `Saved ${files.length} files`;
    }
    region.job = null;
  } catch (e) {
    if (!live()) return;
    console.error("FITS export:", e);
    region.job = null;
    region.note = `Could not save: ${e.message || e}`;
    region.error = true;
    worker.postMessage({ type: "export-cancel", id });
  }
  renderRegionCard();
}

// ───────────────────────────────── interaction ─────────────────────────────────

function saveHash() {
  const rel = `&rel=${state.release}`;
  if (state.view === "map") {
    if (!map.al) return;
    const [ra, dec] = mapCentre();
    history.replaceState(null, "", `#ra=${ra.toFixed(6)}&dec=${dec.toFixed(6)}&fov=${map.al.getFov()[0].toPrecision(4)}${rel}`);
    return;
  }
  if (!state.tile) return;
  const [ra, dec] = viewToSky(state.tile.wcs, state.cx, state.cy);
  history.replaceState(null, "", `#ra=${ra.toFixed(6)}&dec=${dec.toFixed(6)}&z=${+state.zoom.toPrecision(4)}${rel}`);
}

// ─────────────── search box (parsing and the name list: static/search.js) ───────────────
let objects = null;            // the built-in named objects, indexed
let found = null;              // {label, ra, dec, r, cov}: the last search result, named in the map status
fetch("static/objects.json").then((r) => r.json()).then((list) => { objects = indexObjects(list); })
  .catch((e) => console.error("objects.json", e));

const sexa = (x, hours, extra = 0) => {
  const sign = x < 0 ? "−" : hours ? "" : "+", v = Math.abs(hours ? x / 15 : x), d = (hours ? 2 : 1) + extra;
  let a = Math.floor(v), b = Math.floor((v - a) * 60), c = ((v - a) * 60 - b) * 60;
  c = +c.toFixed(d);
  if (c >= 60) { c = 0; b += 1; } if (b >= 60) { b = 0; a += 1; }
  const p = (n) => String(n).padStart(2, "0");
  return `${sign}${p(a)}:${p(b)}:${c.toFixed(d).padStart(d + 3, "0")}`;
};
// Angle between two sky positions, degrees.
function angDist(ra1, dec1, ra2, dec2) {
  const r = Math.PI / 180;
  const c = Math.sin(dec1 * r) * Math.sin(dec2 * r) + Math.cos(dec1 * r) * Math.cos(dec2 * r) * Math.cos((ra1 - ra2) * r);
  return Math.acos(Math.max(-1, Math.min(1, c))) / r;
}
// An object's everyday name ("Andromeda Galaxy" for M 31), if it has one.
const common = (o) => (o.a || []).find((a) => !/^(M\d|Messier )/.test(a));

// ── Euclid coverage of a search result ──
// How much of a disc of radius r° about (ra, dec) one release's tiles cover:
// "all", "part" or "none", judged from its centre and two rings of 8 points (only
// the centre for r = 0, e.g. a star or a name the name service gives no size for).
function discCoverage(idx, ra, dec, r) {
  const pts = [[ra, dec]];
  const cosd = Math.max(0.05, Math.cos(dec * D2R));
  if (r > 0) for (const f of [0.5, 1]) for (let k = 0; k < 8; k++) {
    const a = (k * Math.PI) / 4;
    pts.push([(((ra + (f * r * Math.sin(a)) / cosd) % 360) + 360) % 360,
              Math.max(-90, Math.min(90, dec + f * r * Math.cos(a)))]);
  }
  const n = pts.filter(([a, d]) => locateTile(a, d, idx)).length;
  return n === 0 ? "none" : n === pts.length ? "all" : "part";
}
// The coverage in every release whose tile index is loaded: {q1: "none", dr1: "all"}.
function coverageOf(ra, dec, r = 0) {
  const cov = {};
  for (const rel of Object.keys(RELEASES)) if (loadedIndexes[rel]) cov[rel] = discCoverage(loadedIndexes[rel], ra, dec, r);
  return cov;
}
// The same once every release's index has loaded (they load on demand).
async function coverageAll(ra, dec, r = 0) {
  await Promise.all(Object.keys(RELEASES).map((rel) => loadIndex(rel).catch(() => null)));
  return coverageOf(ra, dec, r);
}
const radiusOf = (o) => (o.s > 0 ? o.s / 120 : 0);     // object size (arcmin, major axis) → radius, degrees

// Coverage, said shortly (result rows) or as a badge (the card).
function covShort(cov) {
  const here = cov[state.release], label = releaseLabel();
  if (here === undefined) return { cls: "", text: "" };
  if (here === "all") return { cls: "all", text: label };
  if (here === "part") return { cls: "part", text: `Part ${label}` };
  const other = Object.keys(cov).find((rel) => rel !== state.release && cov[rel] !== "none");
  return { cls: "", text: other ? `${RELEASES[other].label} only` : "Not in Euclid" };
}
function covLong(cov) {
  const here = cov[state.release], label = releaseLabel();
  if (here === undefined) return { cls: "", text: "Checking coverage…" };
  if (here === "all") return { cls: "all", text: `Covered by ${label}` };
  if (here === "part") return { cls: "part", text: `Partly in ${label}` };
  const other = Object.keys(cov).some((rel) => rel !== state.release && cov[rel] !== "none");
  return { cls: "", text: other ? `Not in ${label}` : "Not in Euclid" };
}
// Name matches with Euclid's first: in the shown release, then only in another, then
// not in Euclid; name order (starts, then contains) within each. Until a release's
// index has loaded its objects count as outside it (openFinder loads them all).
function euclidFirst(list) {
  const tier = (o) => {
    const cov = coverageOf(o.ra, o.dec, radiusOf(o)), here = cov[state.release];
    return here && here !== "none" ? 0 : Object.values(cov).some((c) => c !== "none") ? 1 : 2;
  };
  return list.map((o, i) => [tier(o), i, o]).sort((a, b) => a[0] - b[0] || a[1] - b[1]).map((t) => t[2]);
}
const covMark = (ra, dec, r) => {
  if (!loadedIndexes[state.release]) return "";
  const c = covShort(coverageOf(ra, dec, r));
  return `<span class="cov ${c.cls}">${c.text}</span>`;
};

// Recent results, kept in this browser only.
const RECENT_KEY = "polish.recent";
function recent() {
  try { return JSON.parse(localStorage.getItem(RECENT_KEY)) || []; } catch { return []; }
}
function remember(item) {
  const list = [item, ...recent().filter((x) => x.label !== item.label)].slice(0, 4);
  try { localStorage.setItem(RECENT_KEY, JSON.stringify(list)); } catch { /* storage off */ }
}

// The list under the box: what the typed text was read as (coordinates, or the
// built-in names it starts), each with its coverage; recent results and places
// while the box is empty.
let results = [], activeRow = -1;
function renderResults() {
  const text = $("where").value.trim(), html = [];
  results = []; activeRow = -1;
  $("where").removeAttribute("aria-activedescendant");
  const row = (main, sub, mark, go) => {
    html.push(`<button type="button" class="row" role="option" id="row${results.length}" data-i="${results.length}">` +
      `<span class="name"><b>${escapeHtml(main)}</b>${sub ? ` <span class="sub">${escapeHtml(sub)}</span>` : ""}</span>${mark}</button>`);
    results.push(go);
  };
  if (!text) {
    const rec = recent();
    if (rec.length) html.push(`<div class="group-title">Recent</div>`);
    for (const it of rec) row(it.label, "", covMark(it.ra, it.dec, it.r || 0), () => showFound(it.label, it.ra, it.dec, it.fov, it.r || 0));
    html.push(`<div class="group-title">Places</div><div class="chips">${placesHtml()}</div>`);
  } else {
    const q = parseQuery(text);
    if (q.kind === "coords") row(`${sexa(q.ra, true)} ${sexa(q.dec, false)}`, q.note || "", covMark(q.ra, q.dec, 0), () => onSearch());
    else if (q.kind === "tile") row(`Tile ${q.tile}`, `x ${q.x}, y ${q.y}`, "", () => onSearch());
    else if (q.kind === "name") {
      for (const o of euclidFirst(suggest(objects, text, Infinity)).slice(0, 6)) row(o.n, common(o) || "", covMark(o.ra, o.dec, radiusOf(o)), () => goObject(o));
      if (!findObject(objects, text)) row(`Look up “${text}”`, "online", "", () => onSearch());
    } else html.push(`<div class="row muted">${escapeHtml(q.message)}</div>`);
  }
  $("results").innerHTML = html.join("");
}
const placesHtml = () => PRESETS.map(([name, , , , rel], i) =>
  `<button type="button" class="chip" data-place="${i}">${escapeHtml(name)} <small>${RELEASES[rel].label}</small></button>`).join("");

function setActiveRow(k) {
  const rows = $("results").querySelectorAll(".row[data-i]");
  if (!rows.length) return;
  activeRow = (k + rows.length) % rows.length;
  rows.forEach((r, i) => r.classList.toggle("active", i === activeRow));
  rows[activeRow].scrollIntoView({ block: "nearest" });
  $("where").setAttribute("aria-activedescendant", rows[activeRow].id);
}

function openFinder() {
  $("finder").classList.add("open");
  document.body.classList.add("finding");
  $("where").setAttribute("aria-expanded", "true");
  if (PHONE.matches) closeSheet();
  renderResults();
  // Every release's tiles, for the ranking (euclidFirst) and the coverage marks.
  if (Object.keys(RELEASES).some((rel) => !loadedIndexes[rel]))
    Promise.all(Object.keys(RELEASES).map((rel) => loadIndex(rel).catch(() => null)))
      .then(() => { if ($("finder").classList.contains("open")) renderResults(); });
}
function closeFinder() {
  $("finder").classList.remove("open");
  document.body.classList.remove("finding");
  $("where").setAttribute("aria-expanded", "false");
  if (document.activeElement === $("where")) $("where").blur();
}

function goObject(o) {
  $("where").value = o.n;
  showFound(common(o) ? `${o.n} · ${common(o)}` : o.n, o.ra, o.dec, fovFor(o.s), radiusOf(o));
}

async function goPreset(i) {
  const [, ra, dec, fov, release] = PRESETS[i];
  closeFinder();
  if (PHONE.matches) closeSheet();
  await setRelease(release, { keepView: false });
  found = null; cardNote = "";
  if (i === 0 && (await enterDetail(ra, dec, ENTER_ZOOM))) return;     // the home galaxy: straight in
  enterMap(ra, dec, Math.max(fov, 1));
}

// Go to a search result on the map; the card names it with its coverage.
function showFound(label, ra, dec, fov, r = 0) {
  closeFinder();
  remember({ label, ra, dec, fov, r });
  found = { label, ra, dec, r };
  cardNote = "";
  enterMap(ra, dec, fov);
  const mine = found;
  coverageAll(ra, dec, r).then((cov) => { if (found === mine) { mine.cov = cov; renderCard(); } });
}

async function onSearch(ev) {
  if (ev) ev.preventDefault();
  if (ev && activeRow >= 0 && results[activeRow]) { results[activeRow](); return; }
  statusError = "";
  const text = $("where").value.trim();
  const q = parseQuery(text);
  try {
    if (q.kind === "error") { renderResults(); return; }
    closeFinder();
    found = null; cardNote = "";
    if (q.kind === "name") {
      const local = findObject(objects, text);
      if (local) { goObject(local); return; }
      noteCard(`Looking up “${escapeHtml(text)}”…`);
      let hit = null, failed = null;
      try { hit = await sesame(text); } catch (e) { failed = e; } finally { cardNote = ""; }   // replaced below
      if (hit) {                                   // "Betelgeuse (* alf Ori)": what was typed, then SIMBAD's name
        const same = normName(hit.name) === normName(text);
        showFound(same ? hit.name : `${text} (${hit.name})`, hit.ra, hit.dec, fovForType(hit.otype));
        return;
      }
      const near = euclidFirst(suggest(objects, text, Infinity))[0];
      if (near) { goObject(near); return; }
      noteCard(failed ? "Name service not answering; try coordinates" : `No object called “${escapeHtml(text)}”`);
      return;
    }
    if (q.kind === "tile") {
      setView("detail"); ensureModel();
      await openTile(q.tile); state.cx = q.x; state.cy = q.y; saveHash(); schedule();
      return;
    }
    const label = q.note || `${sexa(q.ra, true)} ${sexa(q.dec, false)}`;
    if (await enterDetail(q.ra, q.dec, Math.max(state.zoom, 1))) { remember({ label, ra: q.ra, dec: q.dec, fov: 0.2, r: 0 }); return; }
    showFound(label, q.ra, q.dec, 0.2);
  } catch (e) { setStatus(String(e.message || e), true); }
}

function setZoom(z, sx, sy) {
  if (map.failed) z = Math.max(z, EXIT_ZOOM);       // no map to go back to
  if (z < EXIT_ZOOM) {
    // Out to the map. A zoom step that crosses the switch (one big wheel event,
    // a fast pinch) still keeps the point under the cursor: anchored down to the
    // switch here, the rest of the step on the map, about the same screen point.
    anchorZoom(EXIT_ZOOM, sx, sy);
    detailToMap();
    if (sx != null && map.al) {
      const rest = EXIT_ZOOM / z;
      requestAnimationFrame(() => {
        if (state.view !== "map") return;
        zoomMapTo(map.al.getFov()[0] * rest, sx, sy, mapSky(sx, sy));
      });
    }
    return;
  }
  anchorZoom(Math.min(8, z), sx, sy);
  saveHash(); schedule();
}

// Set the zoom keeping the sky under screen point (sx, sy) fixed, if given.
function anchorZoom(z, sx, sy) {
  if (sx == null) { state.zoom = z; return; }
  const [x, y] = fromScreen(sx, sy);
  state.zoom = z;
  const [x2, y2] = fromScreen(sx, sy);
  state.cx += x - x2; state.cy += y - y2;
}

// Segmented controls: mark the button whose data-<attr> is `value`.
function syncSeg(id, attr, value) {
  for (const b of $(id).querySelectorAll(`[data-${attr}]`)) {
    const on = b.dataset[attr] === value;
    b.classList.toggle("on", on);
    b.setAttribute("aria-pressed", String(on));
  }
}
let balance = "colour";                   // the colour balance kept while a single band shows
function syncDisplay() {
  const band = state.colour === "colour" || state.colour === "ab" ? "colour" : state.colour;
  if (band === "colour") balance = state.colour;
  syncSeg("bands", "band", band);
  syncSeg("balance", "balance", balance);
  $("balance").querySelectorAll("button").forEach((b) => { b.disabled = band !== "colour"; });
  const e = Math.floor(Math.log10(state.white)), m = Math.round(state.white / 10 ** e);
  const label = `${m}·10${[..."" + e].map((d) => "⁰¹²³⁴⁵⁶⁷⁸⁹"[d]).join("")} e⁻`;
  if (label !== $("white-label").textContent) {
    $("white-label").textContent = label;
    $("white").setAttribute("aria-valuetext", label);
  }
  $("white-auto").classList.toggle("on", state.autoWhite);
  $("white-auto").setAttribute("aria-pressed", String(state.autoWhite));
}

// Brightness. The white level (VIS-equivalent e⁻ per LR pixel) runs 300 → 3·10⁵ on
// the slider (log). Automatic: on each new view, the 99.9th percentile of VIS over
// the blocks in view, as soon as they are all fetched, capped at the sky median
// + 100σ (worker: robust σ) so a few bright stars cannot black out a sparse field;
// that matches Euclid's own Q1 color images on the map for faint fields (≈2·10³)
// and bright galaxies (the poster galaxy ≈2·10⁴) alike.
const WHITE_MIN = 300, WHITE_MAX = 3e5;
const autoLevel = { id: 0, pending: false, last: null };
function setWhite(w, auto) {
  state.white = Math.round(Math.min(WHITE_MAX, Math.max(WHITE_MIN, w)));
  state.autoWhite = auto;
  $("white").value = String(Math.round(100 - (100 / 3) * Math.log10(state.white / WHITE_MIN)));
  syncDisplay();
  schedule();
}
// Ask the worker for the levels once every block in view has its Euclid image.
function autoWhiteCheck(visible) {
  if (!autoLevel.pending || !state.autoWhite || !visible.length || !visible.every((b) => b.bmp.lr || b.state === "error")) return;
  autoLevel.pending = false;
  worker.postMessage({ type: "levels", id: ++autoLevel.id, keys: visible.filter((b) => b.bmp.lr).map((b) => b.key) });
}

function openSheet() {
  document.body.classList.add("sheet-open");
  if (PHONE.matches) { closeFinder(); $("sheet-done").focus({ preventScroll: true }); }
  else try { localStorage.setItem("polish.sheet", "1"); } catch { /* storage off */ }
  measureLayout();
}
function closeSheet() {
  if (!document.body.classList.contains("sheet-open")) return;
  document.body.classList.remove("sheet-open");
  if (!PHONE.matches) try { localStorage.setItem("polish.sheet", "0"); } catch { /* storage off */ }
  measureLayout();
}

function bindUi() {
  document.addEventListener("click", (e) => {
    const place = e.target.closest("[data-place]");
    if (place) goPreset(+place.dataset.place);
  });
  $("release").addEventListener("click", (e) => {
    const b = e.target.closest("[data-release]");
    if (b) setRelease(b.dataset.release).catch((err) => setStatus(String(err.message || err), true));
  });
  $("tomap").addEventListener("click", () => detailToMap(8));
  $("card").addEventListener("click", (e) => {
    const b = e.target.closest("[data-act]");
    if (!b) return;
    if (b.dataset.act === "enter-found" && found) flyIn(found.ra, found.dec);
    else if (b.dataset.act === "enter-here" && map.al) flyIn(...mapCentre());
    else if (b.dataset.act === "switch") setRelease(b.dataset.rel).catch((err) => setStatus(String(err.message || err), true));
    else if (b.dataset.act === "nearest" && map.al && index) {
      const [ra, dec] = found ? [found.ra, found.dec] : mapCentre(), t = nearestTile(ra, dec);
      found = null; renderCard();
      if (t) flyTo(t.ra, t.dec, 3);
    } else if (b.dataset.act === "clear") { found = null; cardNote = ""; renderCard(); }
  });

  // Search: the list opens with the box; every release's tile index loads then,
  // so each row can say which release covers it.
  $("search").addEventListener("submit", onSearch);
  const where = $("where");
  // Focusing the box selects the last query, so typing replaces it (the click's
  // own mouseup would otherwise drop the selection).
  let selectOnUp = false;
  where.addEventListener("mouseup", (e) => { if (selectOnUp) { selectOnUp = false; e.preventDefault(); } });
  where.addEventListener("focus", () => {
    openFinder();
    where.select();
    selectOnUp = true;
    setTimeout(() => { selectOnUp = false; }, 500);
    for (const rel of Object.keys(RELEASES)) loadIndex(rel).then(() => { if ($("finder").classList.contains("open")) renderResults(); }, () => {});
  });
  where.addEventListener("blur", () => setTimeout(() => { if (document.activeElement !== where) closeFinder(); }, 0));
  where.addEventListener("input", () => {
    if (cardNote) { cardNote = ""; renderCard(); }
    renderResults();
  });
  where.addEventListener("keydown", (e) => {
    if (e.key === "ArrowDown") { e.preventDefault(); setActiveRow(activeRow + 1); }
    else if (e.key === "ArrowUp") { e.preventDefault(); setActiveRow(activeRow - 1); }
    else if (e.key === "Escape") closeFinder();
  });
  // Clicks in the list keep the focus in the box (no blur-close before the click lands).
  $("results").addEventListener("pointerdown", (e) => e.preventDefault());
  $("results").addEventListener("click", (e) => {
    const r = e.target.closest(".row[data-i]");
    if (r && results[+r.dataset.i]) results[+r.dataset.i]();
  });
  $("cancel").addEventListener("click", closeFinder);

  document.querySelectorAll("[data-mode]").forEach((b) => b.addEventListener("click", () => setMode(b.dataset.mode)));
  $("bands").addEventListener("click", (e) => {
    const b = e.target.closest("[data-band]");
    if (!b) return;
    state.colour = b.dataset.band === "colour" ? balance : b.dataset.band;
    syncDisplay(); schedule();
  });
  $("balance").addEventListener("click", (e) => {
    const b = e.target.closest("[data-balance]");
    if (!b || b.disabled) return;
    state.colour = balance = b.dataset.balance;
    syncDisplay(); schedule();
  });
  $("white").addEventListener("input", () => setWhite(WHITE_MIN * Math.pow(10, 3 * (100 - +$("white").value) / 100), false));
  $("white-auto").addEventListener("click", () => { state.autoWhite = true; autoLevel.pending = true; syncDisplay(); schedule(); });
  setWhite(state.white, true);
  $("sheet").addEventListener("change", (e) => {
    if (e.target.dataset.layer) setLayer(e.target.dataset.layer, e.target.checked);
  });

  document.querySelectorAll(".open-sheet").forEach((b) => b.addEventListener("click", () => {
    if (document.body.classList.contains("sheet-open")) closeSheet(); else openSheet();
  }));
  $("sheet-done").addEventListener("click", closeSheet);
  // Phones: a touch on the image closes the sheets over it. Any press but the right button drops the pin.
  $("stage").addEventListener("pointerdown", (e) => {
    if (PHONE.matches) closeSheet();
    if (e.button !== 2) clearPin();
  }, { capture: true });
  bindPin();
  bindRegion();
  // Hold mode: the round button at the bottom shows Euclid while pressed (the image pans).
  const peek = $("peek");
  peek.addEventListener("pointerdown", (e) => {
    if (e.button !== 0) return;
    e.preventDefault();
    try { peek.setPointerCapture(e.pointerId); } catch { /* not an active pointer */ }
    setPeek(true);
  });
  for (const type of ["pointerup", "pointercancel", "lostpointercapture"]) peek.addEventListener(type, () => setPeek(false));
  peek.addEventListener("keydown", (e) => { if (e.key === "Enter") { e.preventDefault(); setPeek(true); } });
  peek.addEventListener("keyup", (e) => { if (e.key === "Enter") setPeek(false); });
  peek.addEventListener("blur", () => setPeek(false));
  peek.addEventListener("contextmenu", (e) => e.preventDefault());
  window.addEventListener("resize", measureLayout);
  const zoomBy = (f) => {
    if (state.view === "detail") setZoom(state.zoom * f);
    else if (map.al) map.al.setFoV(map.al.getFov()[0] / f);
  };
  $("zoom-in").addEventListener("click", () => zoomBy(2));
  $("zoom-out").addEventListener("click", () => zoomBy(0.5));

  // Pointers: one drags the view; two pinch-zoom and pan around their midpoint;
  // a double tap zooms in ×2 there. Split: a drag that starts on the line moves
  // the line. Hold: Euclid shows while a pointer is down. Blink: a tap pauses.
  const pointers = new Map();
  let drag = null, pinch = null, lastTap = null, tapZoomed = -1e9, splitDrag = false, tapTimer = null;
  // Touch and hold (still, 500 ms) selects a 10″ region there, and a drag from there
  // draws one, as a right drag does with a mouse.
  let hold = null;
  const HOLD_MS = 500;
  const cancelHold = () => { if (hold) { clearTimeout(hold.timer); hold = null; } };
  const nearSplit = (x) => state.mode === "split" && !state.spaceHeld && Math.abs(x - splitLine()) < 28;
  const moveSplit = (x) => { state.split = Math.max(0, Math.min(1, x / Math.max(1, layout.freeRight || canvas.clientWidth))); };
  // Event position in canvas CSS pixels (clientX/Y against the canvas box:
  // offsetX/Y is unreliable across browsers and with page zoom).
  const pos = (e) => [e.clientX - layout.left, e.clientY - layout.top];      // canvas rect: measureLayout()
  const startDrag = (x, y) => { stopReveal(); drag = { x, y, cx: state.cx, cy: state.cy, moved: false }; };
  const pinchGeom = () => {
    const [a, b] = [...pointers.values()];
    return { d: Math.hypot(a[0] - b[0], a[1] - b[1]), mx: (a[0] + b[0]) / 2, my: (a[1] + b[1]) / 2 };
  };
  const endGesture = () => { saveHash(); retileIfNeeded().catch((e) => setStatus(String(e), true)); };
  canvas.addEventListener("pointerdown", (e) => {
    if (e.button === 2 && e.pointerType === "mouse") {   // right drag: a region (a right click: the pin)
      if (state.view !== "detail" || !state.tile) return;
      try { canvas.setPointerCapture(e.pointerId); } catch { /* not an active pointer */ }
      startRegionDrag("new", ...pos(e), e.pointerId);
      return;
    }
    if (e.button !== 0) return;                     // middle button: nothing
    // The region's handles resize it and its label moves it, before any pan.
    const hit = pointers.size ? null : regionHit(...pos(e), e.pointerType !== "mouse");
    if (hit) {
      try { canvas.setPointerCapture(e.pointerId); } catch { /* not an active pointer */ }
      startRegionDrag(hit, ...pos(e), e.pointerId);
      return;
    }
    try { canvas.setPointerCapture(e.pointerId); } catch { /* not an active pointer */ }
    pointers.set(e.pointerId, pos(e));
    gesture(true);
    cancelHold();
    if (e.pointerType !== "mouse" && pointers.size === 1) {
      const [hx, hy] = pos(e);
      hold = { x: hx, y: hy, timer: setTimeout(() => {
        hold = null;
        drag = null;                                // the finger's lift is not a tap
        clearTimeout(tapTimer); lastTap = null;
        if (state.view !== "detail" || !state.tile) return;
        const [x, y] = fromScreen(hx, hy), n = REGION_HOLD;
        setRegion(fitRegion(x - n / 2, x + n / 2, y - n / 2, y + n / 2, "mid", "mid"));
        startRegionDrag("new", hx, hy, e.pointerId);
        region.drag.touch = true;
        if (navigator.vibrate) navigator.vibrate(8);
      }, HOLD_MS) };
    }
    if (pointers.size === 1 && nearSplit(pos(e)[0])) { splitDrag = true; drag = null; return; }
    if (pointers.size === 2) {                     // second finger: from drag to pinch
      drag = null;
      if (region.drag) endRegionDrag();
      splitDrag = false;
      const g = pinchGeom();
      stopReveal(); pinch = { ...g, zoom: state.zoom, anchor: fromScreen(g.mx, g.my) };
    } else if (pointers.size === 1) startDrag(...pos(e));
    canvas.classList.add("dragging");
  });
  canvas.addEventListener("pointermove", (e) => {
    if (region.drag && e.pointerId === region.drag.pointerId) {
      if (pointers.has(e.pointerId)) pointers.set(e.pointerId, pos(e));
      moveRegionDrag(...pos(e));
      return;
    }
    if (e.pointerType === "mouse" && !e.buttons) {     // hovering: the region's handles show their cursors
      const hit = regionHit(...pos(e), false);
      canvas.style.cursor = hit ? HIT_CURSOR[hit] : "";
    }
    if (e.pointerType === "mouse") canvas.classList.toggle("near-split", splitDrag || nearSplit(pos(e)[0]));
    if (hold && Math.hypot(pos(e)[0] - hold.x, pos(e)[1] - hold.y) > 8) cancelHold();
    if (pointers.has(e.pointerId)) pointers.set(e.pointerId, pos(e));
    if (splitDrag) { moveSplit(pos(e)[0]); schedule(); return; }
    if (pinch && pointers.size === 2) {
      const g = pinchGeom();
      const z = pinch.zoom * g.d / Math.max(1, pinch.d);
      if (z < EXIT_ZOOM) { pinch = null; pointers.clear(); setZoom(z, g.mx, g.my); return; }
      state.zoom = Math.min(8, z);
      const [x, y] = fromScreen(g.mx, g.my);       // keep the pinched sky point under the fingers
      state.cx += pinch.anchor[0] - x; state.cy += pinch.anchor[1] - y;
    } else if (drag) {
      const k = lrPerScreenPx(), [x, y] = pos(e);
      if (Math.hypot(x - drag.x, y - drag.y) > 6) drag.moved = true;
      state.cx = drag.cx - (x - drag.x) * k;
      state.cy = drag.cy + (y - drag.y) * k;
    }
    schedule();
  });
  const pointerEnd = (e) => {
    cancelHold();
    if (region.drag && e.pointerId === region.drag.pointerId) {
      endRegionDrag();
      pointers.delete(e.pointerId);
      drag = null;
      if (!pointers.size) canvas.classList.remove("dragging");
      return;
    }
    if (!pointers.has(e.pointerId)) return;
    pointers.delete(e.pointerId);
    if (splitDrag) { splitDrag = false; return; }
    if (pinch) {
      pinch = null;
      endGesture();
      const rest = [...pointers.values()][0];       // one finger left: keep dragging with it
      if (rest) startDrag(rest[0], rest[1]);
      return;
    }
    if (drag) {
      if (drag.moved) endGesture();
      else {
        // Blink: a tap (or click) pauses or resumes, once it is clear it is not a double tap.
        clearTimeout(tapTimer);
        if (state.mode === "blink") tapTimer = setTimeout(toggleBlinkPause, 320);
        if (e.pointerType !== "mouse") {           // a tap: two within 300 ms zoom in
          const now = performance.now(), [x, y] = pos(e);
          if (lastTap && now - lastTap.t < 300 && Math.hypot(x - lastTap.x, y - lastTap.y) < 30) {
            clearTimeout(tapTimer);
            setZoom(state.zoom * 2, ...pos(e));
            lastTap = null;
            tapZoomed = now;
          } else lastTap = { t: now, x, y };
        }
      }
    }
    drag = null;
    if (!pointers.size) canvas.classList.remove("dragging");
  };
  // Every lift (a pinch's or a drag's, or a tap) ends the gesture once no finger is left.
  const pointerGone = () => { if (!pointers.size) gesture(false); };
  for (const type of ["pointerup", "pointercancel"]) canvas.addEventListener(type, (e) => { pointerEnd(e); pointerGone(); });
  // Mouse double-click; some phones also send one after a double tap, already handled.
  canvas.addEventListener("dblclick", (e) => {
    clearTimeout(tapTimer);
    if (performance.now() - tapZoomed > 600) setZoom(state.zoom * 2, ...pos(e));
  });
  canvas.addEventListener("wheel", (e) => {
    e.preventDefault();
    if (!pointers.size) { gesture(true); gesture(false); }            // ends a moment after the last notch
    setZoom(state.zoom * Math.pow(2, -wheelPx(e) / WHEEL_RATE), ...pos(e));
  }, { passive: false });
  // Keys: / search, 1–3 compare modes (B blink), Space holds Euclid, +/− zoom, Esc closes.
  const spaceUp = () => { if (state.spaceHeld) { state.spaceHeld = false; schedule(); } };
  window.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      if (e.target === $("where")) return;          // the box's own handler closes the list only
      closeFinder(); closeSheet(); clearPin(); clearRegion(); return;
    }
    if (e.target.tagName === "INPUT" || e.target.tagName === "SELECT" || e.metaKey || e.ctrlKey || e.altKey) return;
    if (e.key === "+" || e.key === "=") { zoomBy(2); return; }
    if (e.key === "-") { zoomBy(0.5); return; }
    if (state.view !== "detail") {
      if (e.key === "/") { e.preventDefault(); $("where").focus(); }
      return;
    }
    if (e.key === "1") setMode("split");
    else if (e.key === "2") setMode("hold");
    else if (e.key === "3" || e.key === "b" || e.key === "B") setMode("blink");
    else if (e.key === " ") { e.preventDefault(); if (!state.spaceHeld) { state.spaceHeld = true; schedule(); } }
  });
  window.addEventListener("keyup", (e) => { if (e.key === " ") spaceUp(); });
  window.addEventListener("blur", spaceUp);
  window.addEventListener("resize", schedule);
}

let blinkTimer = null, hintTimer = null;
function setMode(mode) {
  if (!MODES.includes(mode)) mode = "blink";
  state.mode = mode;
  state.holding = false;
  document.body.classList.toggle("hold-mode", mode === "hold");
  state.blinkPaused = false;
  clearInterval(blinkTimer);
  blinkTimer = null;
  if (mode === "blink") { startBlink(); state.blinkSr = srReady; }     // POLISH first when it is there
  try { localStorage.setItem("polish.mode", mode); } catch { /* storage off */ }
  // The last mode's hint goes at once, not fading out where this mode puts the hint.
  const hint = $("hint");
  clearTimeout(hintTimer);
  hint.style.transition = "none";
  hint.classList.add("fade");
  void hint.offsetWidth;
  hint.style.transition = "";
  if (state.view === "detail") { ensureModel(); hintPending = true; }
  syncSeg("dock", "mode", mode);
  schedule();
}

// Blink: Euclid and POLISH alternate every BLINK_MS, once POLISH is drawn for the
// whole view (until then Euclid shows and the timer idles). Started again when it
// first is, so the first flip comes after a full BLINK_MS of Euclid.
function startBlink() {
  clearInterval(blinkTimer);
  state.blinkSr = false;
  blinkTimer = setInterval(() => {
    if (!srReady || state.view !== "detail" || document.hidden || state.blinkPaused) return;
    state.blinkSr = !state.blinkSr;
    schedule();
  }, BLINK_MS);
}

function setPeek(on) {
  if (on !== state.holding) { state.holding = on; schedule(); }
}
// The button shows what is on screen: Euclid while it (or Space) is held.
let peekShown = null;
function syncPeek() {
  const on = state.holding || state.spaceHeld;
  if (on === peekShown) return;
  peekShown = on;
  $("peek").classList.toggle("on", on);
}

function toggleBlinkPause() {
  if (state.mode !== "blink" || !srReady) return;
  state.blinkPaused = !state.blinkPaused;
  showHint();
  schedule();
}

// What the gesture of the current mode is, shown for a few seconds (and while blink is paused).
function showHint() {
  const touch = matchMedia("(pointer: coarse)").matches, el = $("hint");
  el.textContent = state.mode === "split" ? "Drag the line"
    : state.mode === "hold" ? (touch ? "Hold to see Euclid" : "Hold the button or Space to see Euclid")
    : state.blinkPaused ? `Paused · ${touch ? "tap" : "click"} to resume` : `${touch ? "Tap" : "Click"} to pause`;
  el.classList.remove("fade");
  clearTimeout(hintTimer);
  if (!state.blinkPaused) hintTimer = setTimeout(() => el.classList.add("fade"), 3500);
}
// A passing note in the hint's place ("No Q1 data here").
function flashHint(text, ms = 2500) {
  const el = $("hint");
  el.textContent = text;
  el.classList.remove("fade");
  clearTimeout(hintTimer);
  hintTimer = setTimeout(() => el.classList.add("fade"), ms);
}

// Follow a link (#ra=…&dec=…&z=…|fov=…&rel=…): its release, then the POLISH view at
// zoom z, or the map at fov. No position: the home galaxy in the POLISH view. A
// POLISH link outside the release's coverage opens the map there at ≥ 1°.
async function applyHash(hash) {
  const num = (k) => (hash.get(k) && Number.isFinite(+hash.get(k)) ? +hash.get(k) : null);
  const ra = num("ra"), dec = num("dec"), z = num("z"), fov = num("fov");
  const hasPos = ra != null && dec != null;
  const rel = RELEASES[hash.get("rel")] ? hash.get("rel") : HOME[4];
  if (rel !== state.release || !index) await setRelease(rel, { keepView: false });
  const [r, d] = hasPos ? [ra, dec] : [HOME[1], HOME[2]];
  if (!hasPos || z != null || fov == null) {
    if (await enterDetail(r, d, z > 0 ? z : ENTER_ZOOM)) return;
    enterMap(r, d, Math.max(fov || 0, 1));
    return;
  }
  enterMap(r, d, fov);
}

async function main() {
  bindUi();
  let saved = null;
  try { saved = localStorage.getItem("polish.mode"); } catch { /* storage off */ }
  setMode(MODES.includes(saved) ? saved : REDUCED_MOTION ? "split" : state.mode);     // starts the blink
  // The desktop settings sheet opens only for those who left it open.
  let sheetPref = null;
  try { sheetPref = localStorage.getItem("polish.sheet"); } catch { /* storage off */ }
  if (!PHONE.matches && sheetPref === "1") document.body.classList.add("sheet-open");
  // The view first (only the tile index is needed), the map behind it: framed on
  // the view, so leaving the POLISH view lands on the same spot.
  await applyHash(new URLSearchParams(location.hash.slice(1)));
  window.addEventListener("hashchange", () => {     // a pasted link, back/forward (saveHash replaces: no loop)
    applyHash(new URLSearchParams(location.hash.slice(1))).catch((e) => setStatus(String(e.message || e), true));
  });
  const target = state.view === "detail" && state.tile
    ? [...viewToSky(state.tile.wcs, state.cx, state.cy), detailFov()] : map.pending || [HOME[1], HOME[2], 1];
  try {
    await loadMap(target);
  } catch (e) {                                  // no WebGL2 or Aladin unreachable: POLISH view only
    console.error("map unavailable", e);
    map.failed = true;
    $("tomap").hidden = true;
    if (state.view !== "detail") {
      statusError = "";
      await enterDetail(target[0], target[1], 1);
      setStatus("Map unavailable here (needs WebGL2); showing the POLISH view only", true);
    }
    return;
  }
  if (state.view === "map") {
    if (map.pending) enterMap(...map.pending);   // a link followed while the map loaded
    else { saveHash(); updateMapStatus(); }
  }
  map.pending = null;
}

// For checks from the console (and services/cutout/perf/scenarios.mjs): the block
// cache, the blocks in view, the model call and its recent run times (ms per block).
window.polish = { state, blocks, map, worker, provider: () => providerName, levels: () => autoLevel.last, region: () => state.region, regionUi: () => region,
                  inView: () => [...blocks.values()].filter(isVisible), modelMs: () => modelMs.slice(), gesturing: () => gestureOn };

main().catch((e) => setStatus(String(e.message || e), true));
