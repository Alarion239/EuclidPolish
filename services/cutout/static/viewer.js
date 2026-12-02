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

const B = 256;                 // block side, LR pixels
const M = 32;                  // fetch margin, LR pixels
const SCALE = 2;               // SR factor
// Releases: IRSA's MER mosaics, served by this server (?release=…). DR1 has no
// HiPS yet, so its coverage is drawn from its own MOCs.
const DR1_MOC = "https://nasa-irsa-euclid-dr1.s3.us-east-1.amazonaws.com/dr1/MOC/";
const RELEASES = {
  q1: { label: "Q1", mocs: [] },
  dr1: { label: "DR1", mocs: [`${DR1_MOC}euclid_dr1_wide.moc.moc.fits`, `${DR1_MOC}euclid_dr1_deep.moc.moc.fits`] },
};
// Draw every tile outline up to this many tiles; beyond, only the ones near the view.
const ALL_OUTLINES_MAX = 1000;
// [name, RA, Dec, map field of view in degrees, release]
const PRESETS = [
  ["Poster galaxy (EDF-N)", 273.2308875, 68.3636556, 0.04, "q1"],
  ["EDF-N", 270.0791195, 66.0000139, 3, "q1"],
  ["EDF-S", 61.2735175, -48.4999861, 5, "q1"],
  ["EDF-F", 52.9869358, -27.9999861, 3, "q1"],
  ["LDN 1641 (Orion)", 85.8353297, -8.4999861, 1, "q1"],
  ["DR1 · whole sky", 0, 0, 160, "dr1"],          // the globe, centred on the DR1 tiles
  ["DR1 · poster galaxy", 273.2308875, 68.3636556, 0.04, "dr1"],
  ["DR1 · EDF-F", 52.9869358, -27.9999861, 3, "dr1"],
];
// Where the page opens without a position in the URL (user, 2026-12-02): the
// poster galaxy in DR1. The talk's QR code links to the bare page.
const HOME = PRESETS.find(([name]) => name === "DR1 · poster galaxy");
const ORT_DIST = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";
// The map (no model, no cutouts): Aladin Lite on a sphere (SIN projection: zoomed
// out it is a globe, zoomed in the usual flat view). Underneath, an all-sky survey
// (the "Map" menu; each has mirrors, the first that answers is used); on top,
// Euclid's own pre-rendered Q1 colour HiPS where Q1 exists (no DR1 HiPS exists
// yet: DR1 shows as its filled coverage), with ESA's VIS HiPS as the fallback.
const ALADIN_URL = "https://cdn.jsdelivr.net/npm/aladin-lite@3.8.2/dist/aladin.js";
const SURVEYS = [
  // Mellinger is one seamless mosaic but coarse (36″ pixels); DSS2 is sharp but shows its plate seams zoomed out.
  { id: "auto", label: "Auto (Mellinger wide, DSS2 close)", auto: { wide: "mellinger", close: "dss", fov: 20 } },
  { id: "dss", label: "DSS2 color", format: "jpeg",
    urls: ["https://alasky.cds.unistra.fr/DSS/DSSColor", "https://irsa.ipac.caltech.edu/data/hips/CDS/DSS2/color"] },
  { id: "mellinger", label: "Mellinger (wide views)", format: "jpeg", urls: ["https://alasky.cds.unistra.fr/MellingerRGB"] },
  { id: "ps1", label: "Pan-STARRS color (Dec > −30°)", format: "jpeg",
    urls: ["https://alasky.cds.unistra.fr/Pan-STARRS/DR1/color-z-zg-g"] },
  { id: "2mass", label: "2MASS color (infrared)", format: "jpeg",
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
// The one model the page runs (scripts/export_onnx.py): member_285 @3M, trained
// from scratch (user's choice 2026-12-01).
const MODEL_FILE = "static/m285.onnx";
const SELFTEST_FILE = "static/selftest.bin";
const D2R = Math.PI / 180;
// Blink mode: Euclid and POLISH alternate in place every BLINK_MS.
const BLINK_MS = 1000;

const $ = (id) => document.getElementById(id);
const canvas = $("view");
const ctx = canvas.getContext("2d");

const state = {
  view: "map",           // map | detail
  release: "dr1",        // q1 | dr1 (set from the URL or HOME at start)
  tile: null,            // {id, width, height, wcs, bands}
  cx: 0, cy: 0,          // view centre, tile LR pixel coordinates (0-based, float)
  zoom: 1,               // screen CSS px per SR pixel
  mode: "blink",         // blink (alternate) | lr | sr
  colour: "colour",      // default: the console's "vivid" balance (user, 2026-12-01)
  white: 3e5,            // VIS-equivalent white level, e⁻ per LR pixel (default: the slider's lowest)
  blinkSr: false,        // blink mode: POLISH is the image shown now
  hover: null,
};
const blocks = new Map();      // key → {key, tile, i, j, state, fromServer, bmp: {lr, sr}, used}
const map = { A: null, al: null, survey: null, outlines: null, mocs: [], euclid: null };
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
    const [x, y] = world2pix(t.wcs, ra, dec);
    const depth = Math.min(x + 0.5, t.w - 0.5 - x, y + 0.5, t.h - 0.5 - y);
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
  [state.cx, state.cy] = world2pix(state.tile.wcs, ra, dec);
  saveHash();
  schedule();
  return true;
}

// ─────────────────────────────── map ⇄ POLISH view ───────────────────────────────

function setView(view) {
  state.view = view;
  document.body.classList.toggle("map-mode", view === "map");
  document.body.classList.toggle("detail-mode", view === "detail");
}

// Switch to the POLISH view at (ra, dec); stays on the map outside Q1 coverage.
async function enterDetail(ra, dec, zoom) {
  if (!locateTile(ra, dec)) {
    $("hint").innerHTML = `<span>No Euclid ${releaseLabel()} data here — zoom in on the <b>marked</b> coverage.</span>`;
    return false;
  }
  state.zoom = Math.max(ENTER_ZOOM, zoom);
  statusError = "";
  setView("detail");
  await goTo(ra, dec);
  ensureModel();
  return true;
}

function enterMap(ra, dec, fov) {
  setView("map");
  statusError = "";
  if (map.al) {
    map.al.gotoRaDec(ra, dec);
    map.al.setFoV(fov);
  }
  saveHash();
  updateMapStatus();
}

function detailToMap() {
  if (!state.tile) { enterMap(HOME[1], HOME[2], HOME[3]); return; }
  const [ra, dec] = pix2world(state.tile.wcs, state.cx, state.cy);
  enterMap(ra, dec, (canvas.clientWidth * SR_ARCSEC) / state.zoom / 3600);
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

async function loadMap() {
  const A = (await import(ALADIN_URL)).default;
  await A.init;
  map.A = A;
  const [ra, dec] = [HOME[1], HOME[2]];
  map.al = A.aladin($("map"), {
    survey: [], target: `${ra} ${dec}`, fov: HOME[3], projection: "SIN", cooFrame: "ICRS",
    hipsList: [], log: false, samp: false, showReticle: false, showCooGrid: false,
    showCooGridControl: false, showProjectionControl: false, showLayersControl: false,
    showFullscreenControl: false, showSettingsControl: false, showShareControl: false,
    showSimbadPointerControl: false, showColorPickerControl: false, showContextMenu: false,
    showFrame: false, showFov: false, showCooLocation: true, showZoomControl: true, showStatusBar: true,
    backgroundColor: "rgb(11,13,16)",
    // North stays up, as in the POLISH view. Without the lock a drag across the
    // globe (or a two-finger twist) rotates the map, and zooming in from a
    // rotated map lands on a north-up POLISH view that no longer matches it.
    lockNorthUp: true,
  });
  map.al.contextMenu = null;
  for (const s of SURVEYS) $("survey").add(new Option(s.label, s.id));
  $("survey").addEventListener("change", (e) => setSurvey(e.target.value));
  await setSurvey(SURVEYS[0].id);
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
  map.al.on("zoomChanged", later);
  map.al.on("positionChanged", (p) => { northUp(); if (!p || !p.dragging) later(); });
  bindMapZoom();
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
  map.al.setBaseImageLayer(map.A.HiPS(url, { name: pick.label, imgFormat: pick.format }));
  updateMapStatus();
}

// Euclid's own imagery on top of the survey, where it exists (Q1 only).
function setEuclidLayer(url) {
  const e = EUCLID_LAYERS.find((x) => x.url === url) || EUCLID_LAYERS[0];
  map.euclid = e;
  const layer = map.A.HiPS(e.url, { name: e.label, imgFormat: e.format });
  map.al.setOverlayImageLayer(layer, "euclid");
  if (e.color) {
    layer.setColormap(e.color.colormap, { stretch: e.color.stretch });
    layer.setCuts(e.color.minCut, e.color.maxCut);
  }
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
function drawLines() {
  for (const line of LINES) {
    const ov = map.A.graphicOverlay({ color: line.color, lineWidth: 1.5, opacity: 0.8, name: line.name });
    map.al.addOverlay(ov);
    const pts = greatCircle(line.pole, 1);
    for (let k = 0; k + 2 < pts.length; k += 2) ov.add(map.A.polyline(pts.slice(k, k + 3)));
  }
}

// Coverage on the map: tile outlines (all of them for Q1; for DR1's ~11,000 only
// those near the view once zoomed in) and the release's MOCs.
function showCoverage() {
  if (!map.al) return;
  for (const m of map.mocs) { try { map.al.removeOverlay(m); } catch { /* gone */ } }
  map.mocs = RELEASES[state.release].mocs.map((url) => {
    // Filled, outer edge only: the MOC's own HEALPix cells (mixed sizes) are not Euclid's tiles.
    const moc = map.A.MOCFromURL(url, { color: "#6cb6ff", fillColor: "#6cb6ff", opacity: 0.18, lineWidth: 1.5,
                                        fill: true, edge: false, perimeter: true, name: `${releaseLabel()} coverage` },
                                 () => { moc.loaded = true; map.mocsShownNow = null; setMocsShown(map.mocsWanted); });
    map.al.addMOC(moc);
    return moc;
  });
  map.outlinesKey = null;
  map.mocsShownNow = null;
  refreshOutlines();
}

// Zoomed in, the tile cells show the coverage; the MOC fill (two overlapping
// MOCs, with seams along their HEALPix cells) would only clutter them. Toggled
// only on a change, once loaded, and outside Aladin's own callbacks.
function setMocsShown(shown) {
  map.mocsWanted = shown;
  if (map.mocsShownNow === shown) return;
  setTimeout(() => {
    if (map.mocsWanted !== shown) return;
    let all = true;
    for (const m of map.mocs) {
      if (!m.loaded) { all = false; continue; }
      if (shown) m.show(); else m.hide();
    }
    if (all) map.mocsShownNow = shown;
  }, 0);
}

function refreshOutlines() {
  if (!map.al || !index) return;
  let tiles = index.tiles, key = state.release;
  if (tiles.length > ALL_OUTLINES_MAX) {
    const [fov] = map.al.getFov(), [ra, dec] = mapCentre();
    if (fov > 3) tiles = [];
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
  setMocsShown(!tiles.length);
  if (key === map.outlinesKey) return;
  map.outlinesKey = key;
  if (map.outlines) { try { map.al.removeOverlay(map.outlines); } catch { /* gone */ } }
  if (map.deepOutlines) { try { map.al.removeOverlay(map.deepOutlines); } catch { /* gone */ } }
  map.outlines = map.A.graphicOverlay({ color: "#6cb6ff", lineWidth: 1, opacity: 0.55, name: `${releaseLabel()} tiles` });
  map.deepOutlines = map.A.graphicOverlay({ color: "#d4a5ff", lineWidth: 1, opacity: 0.7, name: `${releaseLabel()} deep tiles` });
  map.al.addOverlay(map.outlines);
  map.al.addOverlay(map.deepOutlines);
  for (const t of tiles) (t.deep ? map.deepOutlines : map.outlines).add(map.A.polygon(tileOutline(t)));
}

async function setRelease(release, { keepView = true } = {}) {
  if (!RELEASES[release]) release = "q1";
  const changed = release !== state.release;
  state.release = release;
  $("release").value = release;
  index = await loadIndex(release);
  if (index.release !== state.release) return;     // switched again meanwhile
  if (changed || !map.outlines) showCoverage();
  if (keepView && changed && state.view === "detail" && state.tile) {
    const tileWcs = state.tile.wcs;
    const [ra, dec] = pix2world(tileWcs, state.cx, state.cy);
    state.tile = null;
    if (!(await enterDetail(ra, dec, state.zoom))) {
      enterMap(ra, dec, 0.3);
      setStatus(`No Euclid ${releaseLabel()} data here`, true);
    }
  }
  saveHash();
  updateMapStatus();
}

function onMapMove() {
  if (state.view !== "map" || !map.al) return;
  if (map.survey) refreshBase();
  refreshOutlines();
  updateMapStatus();
  saveHash();
  if (mapZoom() >= ENTER_ZOOM) {
    const [ra, dec] = mapCentre();
    enterDetail(ra, dec, mapZoom()).catch((e) => setStatus(String(e.message || e), true));
  }
}

function updateMapStatus() {
  if (state.view !== "map") return;
  if (!map.al) { setStatus(statusError || "Loading the map…", !!statusError); return; }
  const arcsecPerPx = (map.al.getFov()[0] * 3600) / Math.max(1, $("map").clientWidth);
  const [ra, dec] = mapCentre();
  const covered = !!locateTile(ra, dec);
  const scale = arcsecPerPx >= 60 ? `${(arcsecPerPx / 60).toFixed(1)}′/px` : `${arcsecPerPx.toFixed(arcsecPerPx < 10 ? 2 : 0)}″/px`;
  const base = SURVEYS.find((x) => x.id === map.baseId);
  let what = "";
  if (found && angDist(found.ra, found.dec, ra, dec) < map.al.getFov()[0]) {
    what = `${found.label} — ${coverageText(found.cov || coverageOf(found.ra, found.dec, found.r))} · `;
  }
  setStatus(`${what}${releaseLabel()} · map · ${base ? base.label.replace(/ \(.*/, "") : ""} · ${scale}`);
  $("hint").innerHTML = covered
    ? `<span>Zoom in to <b>0.1″/px</b> to super-resolve (now ${scale})</span><button id="enter-now">Super-resolve here</button>`
    : `<span>Euclid ${releaseLabel()} coverage is ${state.release === "q1" ? "outlined" : "shaded"}. <b>Zoom in</b> on it to super-resolve.</span>`;
  const btn = document.getElementById("enter-now");
  if (btn) btn.onclick = () => enterDetail(ra, dec, ENTER_ZOOM);
}

function ensureModel() {
  if (!modelRequested) { modelRequested = true; worker.postMessage({ type: "model" }); }
}

// After a pan, move to the tile that holds the view centre deepest.
async function retileIfNeeded() {
  if (!state.tile) return;
  const [ra, dec] = pix2world(state.tile.wcs, state.cx, state.cy);
  const t = locateTile(ra, dec);
  if (t && t.id !== state.tile.id) await goTo(ra, dec);
}

// ──────────────────────── the block worker (static/blocks_worker.js) ────────────────────────
// Fetching, decoding, the model and pixel rendering all run in the worker, so
// moving the camera never waits on them: draw() only tells the worker which
// blocks are in view (and the ring around them) and draws the bitmaps it sends.

function blockKey(tile, i, j) { return `${tile}:${i}:${j}`; }

const worker = new Worker("static/blocks_worker.js");
worker.postMessage({
  type: "init", B, M, base: location.href, modelFile: MODEL_FILE, selftestFile: SELFTEST_FILE, ortDist: ORT_DIST,
  forceCpu: new URLSearchParams(location.search).get("ep") === "wasm",     // ?ep=wasm: compare devices
});
let sentStyle = "", sentWant = "", wanted = new Set();
let sample = { sig: "", id: 0, value: null };

worker.onmessage = (ev) => {
  const m = ev.data;
  if (m.type === "bitmap") {
    const blk = blocks.get(m.key);
    if (!blk) { m.bitmap.close(); return; }
    if (blk.bmp[m.which]) blk.bmp[m.which].close();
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
    if (sample.sig.startsWith(`${m.key}:`)) sample.sig = "";      // its SR may have arrived
    if (isVisible(blk)) schedule();
  } else if (m.type === "model") {
    modelReady = true; providerName = m.provider; deviceNote = m.deviceNote;
    schedule();
  } else if (m.type === "status") {
    setStatus(m.text, true);
  } else if (m.type === "sample") {
    if (m.id === sample.id) { sample.value = { lr: m.lr, sr: m.sr }; updateHud(); }
  }
};

function syncStyle() {
  const first = state.mode === "lr" ? "lr" : "sr";          // render the shown image first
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
    blk = { key, tile: tile.key, i, j, state: "queued", fromServer: false, bmp: { lr: null, sr: null }, used: 0 };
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

function draw() {
  const dpr = window.devicePixelRatio || 1, w = canvas.clientWidth, h = canvas.clientHeight;
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr);
  }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.fillStyle = "#0b0d10";
  ctx.fillRect(0, 0, w, h);
  if (!state.tile || state.view !== "detail") return;

  const v = viewRect(), tile = state.tile;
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
  syncStyle();
  syncWant(tile, visible, ring);
  evict();

  // One image fills the view: Euclid, POLISH, or (blink) the two in turn.
  const kind = state.mode === "blink" ? (state.blinkSr ? "sr" : "lr") : state.mode;
  ctx.imageSmoothingEnabled = false;
  // Block edges snapped to device pixels, shared by neighbours: no hairline seams.
  const snap = (v) => Math.round(v * dpr) / dpr;
  for (const blk of visible) {
    const [ax, ay] = toScreen(blk.i * B, (blk.j + 1) * B);
    const [bx] = toScreen((blk.i + 1) * B, blk.j * B);
    const sx = snap(ax), sy = snap(ay), size = snap(bx) - sx;
    const img = blk.bmp[kind];                       // may be a moment behind a colour change
    drawClipped(img, sx, sy, size, 0, w);
    if (!img) placeholder(blk, sx, sy, size, 0, w);   // not ready: dark, never the other image
  }

  ctx.font = "600 13px system-ui"; ctx.textAlign = "left";
  const [text, colour] = kind === "lr" ? ["EUCLID 0.1″", "#e6e8eb"] : ["POLISH 0.05″", "#f2c14e"];
  ctx.fillStyle = "rgba(11,13,16,.7)"; ctx.fillRect(6, 8, ctx.measureText(text).width + 12, 22);
  ctx.fillStyle = colour; ctx.fillText(text, 12, 23);
  drawScaleBar(w, h);
  updateHud();
  updateStatus(visible);
}

function drawClipped(img, sx, sy, size, xa, xb) {
  if (!img || xb <= xa || sx >= xb || sx + size <= xa) return;
  ctx.save();
  ctx.beginPath(); ctx.rect(Math.max(xa, sx), sy, Math.min(xb, sx + size) - Math.max(xa, sx), size); ctx.clip();
  ctx.drawImage(img, sx, sy, size, size);
  ctx.restore();
}

function placeholder(blk, sx, sy, size, xa, xb) {
  xa = Math.max(xa, sx);
  xb = Math.min(xb, sx + size);
  if (xb <= xa) return;
  ctx.save();
  ctx.beginPath(); ctx.rect(xa, sy, xb - xa, size); ctx.clip();
  ctx.strokeStyle = "rgba(108,182,255,.25)"; ctx.strokeRect(sx + .5, sy + .5, size - 1, size - 1);
  if (size > 90) {
    ctx.fillStyle = "rgba(139,147,160,.9)"; ctx.font = "12px system-ui"; ctx.textAlign = "center";
    const text = blk.state === "error" ? "fetch failed" : blk.state === "lr" ? "super-resolving…" : "fetching…";
    ctx.fillText(text, (xa + xb) / 2, sy + size / 2);
  }
  ctx.restore();
}

function drawScaleBar(w, h) {
  const px = 10 / 0.1 / lrPerScreenPx();            // 10″ on screen
  const len = px > w / 3 ? px / 10 : px, label = px > w / 3 ? "1″" : "10″";
  ctx.fillStyle = "#e6e8eb"; ctx.fillRect(w - 16 - len, h - 52, len, 3);
  ctx.font = "12px system-ui"; ctx.textAlign = "right"; ctx.fillText(label, w - 16, h - 58);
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

function sexagesimal(deg, hours) {
  const sign = deg < 0 ? "-" : hours ? "" : "+";
  let v = Math.abs(deg) / (hours ? 15 : 1);
  const a = Math.floor(v); v = (v - a) * 60; const b = Math.floor(v); const c = (v - b) * 60;
  return `${sign}${String(a).padStart(2, "0")}:${String(b).padStart(2, "0")}:${c.toFixed(hours ? 2 : 1).padStart(hours ? 5 : 4, "0")}`;
}

// The hovered pixel's values live in the worker: ask for them when the pointer
// moves to another SR pixel; the answer redraws the readout.
function sampleAt(x, y) {
  const i = Math.floor(x / B), j = Math.floor(y / B), key = blockKey(state.tile.key, i, j), blk = blocks.get(key);
  if (!blk || !blk.bmp.lr) return null;
  const bx = x - i * B, by = y - j * B;
  const sig = `${key}:${Math.floor(2 * bx)}:${Math.floor(2 * by)}`;
  if (sig !== sample.sig) {
    sample.sig = sig;
    sample.value = null;
    worker.postMessage({ type: "sample", id: ++sample.id, key, x: bx, y: by });
  }
  return sample.value;
}

function updateHud() {
  if (!state.tile) { $("hud").textContent = ""; return; }
  const [x, y] = state.hover ? fromScreen(...state.hover) : [state.cx, state.cy];
  const [ra, dec] = pix2world(state.tile.wcs, x, y);
  if (narrow()) { $("hud").textContent = `${sexagesimal(ra, true)} ${sexagesimal(dec, false)}`; return; }
  let text = `RA ${ra.toFixed(5)}  Dec ${dec.toFixed(5)}   ${sexagesimal(ra, true)} ${sexagesimal(dec, false)}\n` +
    `${releaseLabel()} tile ${state.tile.id}${state.tile.dataset ? ` (${state.tile.dataset})` : ""}  x ${x.toFixed(1)}  y ${y.toFixed(1)}`;
  const s = state.hover && sampleAt(x, y);
  if (s) text += `\nVIS  Euclid ${fmt(s.lr)} e⁻/px   POLISH ${s.sr == null ? "…" : fmt(s.sr * 4)} e⁻/(0.1″)²`;
  $("hud").textContent = text;
}
const fmt = (v) => (Number.isFinite(v) ? (Math.abs(v) >= 1000 ? v.toExponential(2) : v.toFixed(1)) : "—");
const narrow = () => window.innerWidth <= 640;

let statusError = "";
function setStatus(text, isError) {
  if (isError) { statusError = text; console.error(text); }
  $("status").innerHTML = isError ? `<span class="err">${escapeHtml(text)}</span>` : escapeHtml(text);
}
function escapeHtml(s) { return s.replace(/[&<>]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" })[c]); }

function updateStatus(visible) {
  if (statusError) return;
  const waiting = visible.filter((b) => b.state === "queued" || b.state === "fetching").length;
  const srDone = visible.filter((b) => b.state === "done").length;
  const pendingInfer = visible.filter((b) => b.state === "lr").length;
  const fromServer = visible.filter((b) => b.fromServer).length;
  const ms = modelMs.length ? modelMs.reduce((a, b) => a + b, 0) / modelMs.length : null;
  const deep = state.tile && state.tile.deep;
  const work = visible.length === 0 ? "zoom in to load blocks" : `${srDone}/${visible.length} blocks` +
    (waiting ? ` · fetching ${waiting}` : "") + (pendingInfer ? ` · model queue ${pendingInfer}` : "");
  if (narrow()) {                                  // phones: the essentials only
    setStatus(modelReady ? `${releaseLabel()}${deep ? " deep" : ""}${deviceNote ? " · CPU" : ""} · ${work}` : "loading model…");
    return;
  }
  const rel = `${releaseLabel()}${deep ? " deep field (model trained on Wide depth)" : ""}`;
  const model = modelReady ? `${rel} · ${providerName}${ms ? ` · ${Math.round(ms)} ms/block` : ""}` +
    (fromServer ? ` · ${fromServer} from the server cache` : "") : "loading model…";
  setStatus(`${model} · ${work}`);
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
  const [ra, dec] = pix2world(state.tile.wcs, state.cx, state.cy);
  history.replaceState(null, "", `#ra=${ra.toFixed(6)}&dec=${dec.toFixed(6)}&z=${+state.zoom.toPrecision(4)}${rel}`);
}

// ─────────────── search box (parsing and the name list: static/search.js) ───────────────
let objects = null;            // the built-in named objects, indexed
let found = null;              // {label, ra, dec, r, cov}: the last search result, named in the map status
fetch("static/objects.json").then((r) => r.json()).then((list) => { objects = indexObjects(list); })
  .catch((e) => console.error("objects.json", e));

const sexa = (x, hours) => {
  const sign = x < 0 ? "−" : hours ? "" : "+", v = Math.abs(hours ? x / 15 : x);
  let a = Math.floor(v), b = Math.floor((v - a) * 60), c = ((v - a) * 60 - b) * 60;
  c = +c.toFixed(hours ? 2 : 1);
  if (c >= 60) { c = 0; b += 1; } if (b >= 60) { b = 0; a += 1; }
  const p = (n) => String(n).padStart(2, "0");
  return `${sign}${p(a)}:${p(b)}:${c.toFixed(hours ? 2 : 1).padStart(hours ? 5 : 4, "0")}`;
};
// Angle between two sky positions, degrees.
function angDist(ra1, dec1, ra2, dec2) {
  const r = Math.PI / 180;
  const c = Math.sin(dec1 * r) * Math.sin(dec2 * r) + Math.cos(dec1 * r) * Math.cos(dec2 * r) * Math.cos((ra1 - ra2) * r);
  return Math.acos(Math.max(-1, Math.min(1, c))) / r;
}
const describe = (ra, dec) => `RA ${ra.toFixed(5)}° Dec ${dec >= 0 ? "+" : ""}${dec.toFixed(5)}° (${sexa(ra, true)} ${sexa(dec, false)})`;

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
// "covered by Euclid DR1", "partly covered by …", "not covered by Euclid DR1, but by Q1 (Release menu)".
function coverageText(cov, short = false) {
  const here = cov[state.release], label = releaseLabel();
  if (here === "all") return `covered by Euclid ${label}`;
  if (here === "part") return `partly covered by Euclid ${label}`;
  const others = Object.keys(cov).filter((rel) => rel !== state.release && cov[rel] !== "none")
    .map((rel) => `${cov[rel] === "part" ? "partly " : ""}by ${RELEASES[rel].label}`);
  if (here === undefined) return `Euclid ${label} coverage: loading`;
  if (others.length) return `not covered by Euclid ${label}, but ${others.join(", ")}${short ? "" : " (Release menu)"}`;
  const all = Object.keys(RELEASES).filter((rel) => rel in cov).map((rel) => RELEASES[rel].label);
  return `not covered by Euclid${all.length > 1 ? ` (${all.join(" or ")})` : ` ${label}`}`;
}
const radiusOf = (o) => (o.s > 0 ? o.s / 120 : 0);     // object size (arcmin, major axis) → radius, degrees

// Name suggestions under the box, from the built-in list, each saying whether
// Euclid covers it.
function updateSuggestions() {
  const text = $("where").value;
  const list = $("where-list");
  list.replaceChildren(...(parseQuery(text).kind === "name" ? suggest(objects, text) : []).map((o) => {
    const opt = new Option(common(o) ? `${o.n} · ${common(o)}` : o.n);
    if (loadedIndexes[state.release]) opt.label = coverageText(coverageOf(o.ra, o.dec, radiusOf(o)), true);
    return opt;
  }));
}

// Go to a search result on the map, naming it and its coverage in the status line.
function showFound(label, ra, dec, fov, r = 0) {
  found = { label, ra, dec, r };
  enterMap(ra, dec, fov);
  const mine = found;
  coverageAll(ra, dec, r).then((cov) => { if (found === mine) { mine.cov = cov; updateMapStatus(); } });
}

async function onSearch(ev) {
  ev.preventDefault();
  statusError = "";
  found = null;
  const text = $("where").value.trim();
  const q = parseQuery(text);
  try {
    if (q.kind === "error") { setStatus(`${q.message}. Examples: M 51 · NGC 1300 · 150.1 2.2 · 10:00:28.6 +02:12:21 · RA 10h00m28s Dec 2°12′`, true); return; }
    if (q.kind === "name") {
      const local = findObject(objects, text);
      if (local) { showFound(common(local) ? `${local.n} (${common(local)})` : local.n, local.ra, local.dec, fovFor(local.s), radiusOf(local)); return; }
      setStatus(`Looking up "${text}"…`);
      let hit = null, failed = null;
      try { hit = await sesame(text); } catch (e) { failed = e; }
      if (hit) {                                   // "Betelgeuse (* alf Ori)": what was typed, then SIMBAD's name
        const same = normName(hit.name) === normName(text);
        showFound(same ? hit.name : `${text} (${hit.name})`, hit.ra, hit.dec, fovForType(hit.otype));
        return;
      }
      const near = suggest(objects, text, 1)[0];
      if (near) { showFound(near.n, near.ra, near.dec, fovFor(near.s), radiusOf(near)); return; }
      setStatus(failed ? `The name service is not answering; try coordinates or a Messier/NGC name from the list`
                       : `No object called "${text}"`, true);
      return;
    }
    if (q.kind === "tile") {
      setView("detail"); ensureModel();
      await openTile(q.tile); state.cx = q.x; state.cy = q.y; saveHash(); schedule();
      return;
    }
    const label = `${q.note ? q.note + " → " : ""}${describe(q.ra, q.dec)}`;
    if (await enterDetail(q.ra, q.dec, Math.max(state.zoom, 1))) return;
    showFound(label, q.ra, q.dec, 0.2);
  } catch (e) { setStatus(String(e.message || e), true); }
}

function setZoom(z, sx, sy) {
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

function bindUi() {
  // Phones: short release names, so the header stays one row.
  const releaseNames = () => {
    for (const o of $("release").options) {
      o.dataset.long = o.dataset.long || o.text;
      o.text = narrow() ? RELEASES[o.value].label : o.dataset.long;
    }
  };
  releaseNames();
  window.addEventListener("resize", releaseNames);
  PRESETS.forEach(([name], i) => $("presets").add(new Option(name, String(i))));
  $("presets").addEventListener("change", async (e) => {
    if (!e.target.value) return;
    let [, ra, dec, fov, release] = PRESETS[+e.target.value];
    e.target.value = "";
    await setRelease(release, { keepView: false });
    if (release === "dr1" && ra === 0 && dec === 0) [ra, dec] = medianTile();
    enterMap(ra, dec, fov);
  });
  $("release").addEventListener("change", (e) => {
    setRelease(e.target.value).catch((err) => setStatus(String(err.message || err), true));
  });
  $("tomap").addEventListener("click", detailToMap);
  $("enter").addEventListener("click", () => {
    if (!map.al) return;
    const [ra, dec] = mapCentre();
    enterDetail(ra, dec, Math.max(ENTER_ZOOM, mapZoom()));
  });
  $("search").addEventListener("submit", onSearch);
  // Every release's tile index, so suggestions can say which release covers them.
  $("where").addEventListener("focus", () => {
    for (const rel of Object.keys(RELEASES)) loadIndex(rel).then(updateSuggestions, () => {});
  }, { once: true });
  $("where").addEventListener("input", (e) => {
    updateSuggestions();
    // Picking a suggestion goes there at once.
    if (e.inputType === "insertReplacementText" || e.inputType === undefined) $("search").requestSubmit();
  });
  document.querySelectorAll("[data-mode]").forEach((b) => b.addEventListener("click", () => setMode(b.dataset.mode)));
  $("colour").value = state.colour;              // not a value the browser restored
  $("white").value = "0";
  $("colour").addEventListener("change", (e) => { state.colour = e.target.value; schedule(); });
  // White level 300 → 3·10⁵ e⁻ (VIS-equivalent per LR pixel): bright nearby galaxies
  // need the top decade to keep their cores unclipped.
  const white = () => { state.white = Math.round(300 * Math.pow(10, 3 * (100 - +$("white").value) / 100)); schedule(); };
  $("white").addEventListener("input", white); white();
  $("info").addEventListener("click", () => { $("about").classList.toggle("show"); $("controls").classList.remove("show"); });
  $("about").addEventListener("click", (e) => { if (e.target.id === "about-close") $("about").classList.remove("show"); });
  $("more").addEventListener("click", () => { $("controls").classList.toggle("show"); $("about").classList.remove("show"); });

  // Pointers: one drags the view; two pinch-zoom and pan around their midpoint;
  // a double tap zooms in ×2 there.
  const pointers = new Map();
  let drag = null, pinch = null, lastTap = null, tapZoomed = -1e9;
  // Event position in canvas CSS pixels (clientX/Y against the canvas box:
  // offsetX/Y is unreliable across browsers and with page zoom).
  const pos = (e) => { const r = canvas.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
  const startDrag = (x, y) => { drag = { x, y, cx: state.cx, cy: state.cy, moved: false }; };
  const pinchGeom = () => {
    const [a, b] = [...pointers.values()];
    return { d: Math.hypot(a[0] - b[0], a[1] - b[1]), mx: (a[0] + b[0]) / 2, my: (a[1] + b[1]) / 2 };
  };
  const endGesture = () => { saveHash(); retileIfNeeded().catch((e) => setStatus(String(e), true)); };
  canvas.addEventListener("pointerdown", (e) => {
    try { canvas.setPointerCapture(e.pointerId); } catch { /* not an active pointer */ }
    pointers.set(e.pointerId, pos(e));
    if (pointers.size === 2) {                     // second finger: from drag to pinch
      drag = null;
      const g = pinchGeom();
      pinch = { ...g, zoom: state.zoom, anchor: fromScreen(g.mx, g.my) };
    } else if (pointers.size === 1) startDrag(...pos(e));
    canvas.classList.add("dragging");
  });
  canvas.addEventListener("pointermove", (e) => {
    if (e.pointerType === "mouse") state.hover = pos(e);
    if (pointers.has(e.pointerId)) pointers.set(e.pointerId, pos(e));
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
    if (!pointers.has(e.pointerId)) return;
    pointers.delete(e.pointerId);
    if (pinch) {
      pinch = null;
      endGesture();
      const rest = [...pointers.values()][0];       // one finger left: keep dragging with it
      if (rest) startDrag(rest[0], rest[1]);
      return;
    }
    if (drag) {
      if (drag.moved) endGesture();
      else if (e.pointerType !== "mouse") {        // a tap: two within 300 ms zoom in
        const now = performance.now(), [x, y] = pos(e);
        if (lastTap && now - lastTap.t < 300 && Math.hypot(x - lastTap.x, y - lastTap.y) < 30) {
          setZoom(state.zoom * 2, ...pos(e));
          lastTap = null;
          tapZoomed = now;
        } else lastTap = { t: now, x, y };
      }
    }
    drag = null;
    if (!pointers.size) canvas.classList.remove("dragging");
  };
  canvas.addEventListener("pointerup", pointerEnd);
  canvas.addEventListener("pointercancel", pointerEnd);
  // Mouse double-click; some phones also send one after a double tap, already handled.
  canvas.addEventListener("dblclick", (e) => {
    if (performance.now() - tapZoomed > 600) setZoom(state.zoom * 2, ...pos(e));
  });
  canvas.addEventListener("pointerleave", (e) => { if (e.pointerType === "mouse") { state.hover = null; schedule(); } });
  canvas.addEventListener("wheel", (e) => {
    e.preventDefault();
    setZoom(state.zoom * Math.pow(2, -wheelPx(e) / WHEEL_RATE), ...pos(e));
  }, { passive: false });
  window.addEventListener("keydown", (e) => {
    if (e.target.tagName === "INPUT" || state.view !== "detail") return;
    if (e.key === "1" || e.key === "b" || e.key === "B") setMode("blink");
    else if (e.key === "2") setMode("lr");
    else if (e.key === "3") setMode("sr");
    else if (e.key === "+" || e.key === "=") setZoom(state.zoom * 2);
    else if (e.key === "-") setZoom(state.zoom / 2);
  });
  window.addEventListener("resize", schedule);
}

let blinkTimer = null;
function setMode(mode) {
  state.mode = mode;
  clearInterval(blinkTimer);
  blinkTimer = null;
  if (mode === "blink") {
    state.blinkSr = true;               // start on POLISH
    blinkTimer = setInterval(() => {
      if (state.view !== "detail" || document.hidden) return;
      state.blinkSr = !state.blinkSr;
      schedule();
    }, BLINK_MS);
  }
  if (state.view === "detail") ensureModel();
  document.querySelectorAll("[data-mode]").forEach((b) => b.classList.toggle("on", b.dataset.mode === mode));
  schedule();
}

// A representative point of the current index: the median tile centre.
function medianTile() {
  const ras = index.tiles.map((t) => t.ra).sort((a, b) => a - b);
  const decs = index.tiles.map((t) => t.dec).sort((a, b) => a - b);
  return [ras[ras.length >> 1], decs[decs.length >> 1]];
}

async function main() {
  bindUi();
  setMode(state.mode);                  // starts the blink
  setView("map");
  const hash = new URLSearchParams(location.hash.slice(1));
  state.release = RELEASES[hash.get("rel")] ? hash.get("rel") : HOME[4];
  $("release").value = state.release;
  index = await loadIndex(state.release);
  const hasPos = hash.has("ra") && Number.isFinite(+hash.get("ra")) && Number.isFinite(+hash.get("dec"));
  const [ra, dec] = hasPos ? [+hash.get("ra"), +hash.get("dec")] : [HOME[1], HOME[2]];
  try {
    await loadMap();
  } catch (e) {                                  // no WebGL2 or Aladin unreachable: POLISH view only
    console.error("map unavailable", e);
    statusError = "";
    await enterDetail(ra, dec, hash.get("z") ? +hash.get("z") : 1);
    setStatus("Map unavailable here (needs WebGL2); showing the POLISH view only", true);
    return;
  }
  if (hasPos && hash.get("z")) {
    if (await enterDetail(ra, dec, +hash.get("z"))) return;
  }
  enterMap(ra, dec, hash.get("fov") ? +hash.get("fov") : HOME[3]);
}

// For checks from the console: the block cache and the model call.
window.polish = { state, blocks, map, worker, provider: () => providerName };

main().catch((e) => setStatus(String(e.message || e), true));
