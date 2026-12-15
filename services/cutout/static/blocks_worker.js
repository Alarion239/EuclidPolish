// POLISH viewer worker: everything per block happens here, off the page's thread,
// so the camera never waits on it. The page (viewer.js) only draws the bitmaps
// this worker sends and tells it, as the view moves, which blocks it wants. The
// model itself runs in a worker of this worker's (model_worker.js), so a model run
// (seconds on a CPU) never holds up fetching blocks and drawing their Euclid image.
//
//   page → worker   init      geometry, model file, base URL
//                   want      the blocks in view and the ring of blocks around it,
//                             each list nearest the view centre first
//                   style     colour scheme, white level, which image is shown
//                   model     load the model (on entering the POLISH view)
//                   gesture   a finger (or the wheel) is moving the view: no new model
//                             runs start until it ends, so the device's CPU or GPU is
//                             free to move the image
//                   away      the page shows the map (Aladin, WebGL): no new model runs either
//                   drop      blocks the page evicted
//                   export    a region's POLISH pixels for a FITS file: its blocks are
//                             fetched and super-resolved even out of view (after the view's)
//                   export-cancel
//   worker → page   block     a block's state: queued | fetching | lr | done | error,
//                             and whether its tile has no data there (empty: all 0/NaN)
//                   bitmap    a rendered block (Euclid "lr" or POLISH "sr")
//                   model     the model is running (provider) or failed
//                   status    an error to show
//                   export    progress (done of total blocks), then the region's POLISH
//                             pixels per band in ADU/s, or an error
//
// Order of work: the blocks in view are fetched first; once all of them show
// Euclid, the ring around the view is fetched too (Euclid only: a pan finds its
// next blocks ready). The model takes the blocks in view first, and the ring only
// once every block in view is super-resolved. A fetch for a block that left both
// lists is aborted.
//
// Geometry as in viewer.js: blocks of B×B tile pixels fetched with an M-pixel
// margin (N = B + 2M); the model (model_worker.js) turns a block's (4, N, N)
// electrons into its (4, 2B, 2B) SR.

"use strict";

const SCALE = 2;
// Display: asinh knee at 5σ of each band's MER noise (e⁻ per LR pixel); white
// points balanced like the console's "vivid" mode (poster galaxy levels).
const SIGMA = { VIS: 29.81, Y_E: 9.4, J_E: 9.9, H_E: 9.69 };
const WHITE_BALANCE = { VIS: 1.0, Y_E: 0.2088, J_E: 0.2929, H_E: 0.3799 };
// AB-balanced colour. Electrons → "VIS-equivalent electrons" (same AB flux) with
// the bands' electron zeropoints (BandConfig.sim_zeropoint_e), so a flat-spectrum
// source is white. The "vivid" balance above is white only at VIS−H ≈ +1.7 AB,
// redder than nearly every galaxy (Q1 median VIS−H ≈ +0.4 at VIS 24–27, +1.2 at
// VIS 18–22), so it shows almost everything blue.
const ZP_E = { VIS: 34.29662776165843, Y_E: 31.396441190651323, J_E: 31.616441190651326, H_E: 31.566441190651325 };
const TO_VIS_EQ = Object.fromEntries(Object.entries(ZP_E).map(([b, zp]) => [b, 10 ** (0.4 * (ZP_E.VIS - zp))]));
// Measured per-pixel MER noise (Q1, 2026-11-18): VIS 21.7, NISP 2.6–2.8 e⁻.
// Each channel gets the same asinh stretch in VIS-equivalent units (so the balance
// is AB at every level), as "vivid" does per channel: bright cores compress toward
// white instead of saturating into one hue. (A hue-preserving Lupton stretch of
// the mean was tried first: bright galaxies came out as flat orange blobs.)
const NOISE_E = { VIS: 21.7, Y_E: 2.6, J_E: 2.8, H_E: 2.7 };
const SIGMA_AB = Math.hypot(NOISE_E.VIS, Math.hypot(NOISE_E.Y_E * TO_VIS_EQ.Y_E, NOISE_E.J_E * TO_VIS_EQ.J_E) / 2,
                            NOISE_E.H_E * TO_VIS_EQ.H_E) / 3;
// Knee 600 VIS-equivalent e⁻ (~18σ of H, the noisiest channel at 33 e⁻): about
// vivid's NISP knees, whose near-linear stretch gives its contrast. A 5σ knee
// (~170) log-compresses every resolved galaxy into a flat, washed-out disc.
const KNEE_AB = 600;
// Black point at 1.5σ of the channel mean: without it the Euclid side's sky is a
// speckle of coloured noise.
const BLACK_AB = 1.5 * SIGMA_AB;
const FETCH_CONCURRENCY = 4;
const FETCH_TRIES = 3;          // a failed block is fetched again after 2 s, then 4 s
// Blocks handed to the model worker at once: one running, one waiting (its input is
// made while the other runs on the GPU).
const MODEL_INFLIGHT = 2;

let B = 256, M = 32, N = B + 2 * M;
let cfg = null;                  // init message: base, modelFile, selftestFile, ortDist, forceCpu
const blocks = new Map();        // key → block
let visible = [], ring = [], wanted = new Set();
let style = { colour: "colour", white: 3e5, first: "sr" }, styleKey = "";
let model = null, modelRequested = false, modelReady = false, modelFailed = false;
const inferring = new Map();     // key → block handed to the model worker, not back yet
let gesturing = false, away = false;   // no new model runs while either holds
let fetching = 0, rendering = false, retryTimer = null;

const url = (path) => new URL(path, cfg.base).href;
const post = (msg, transfer) => self.postMessage(msg, transfer || []);
const status = (text) => post({ type: "status", text });

function setState(b, s) {
  b.state = s;
  post({ type: "block", key: b.key, state: s, fromServer: !!b.fromServer, ms: b.ms, empty: !!b.empty });
}

self.onmessage = (ev) => {
  const m = ev.data;
  if (m.type === "init") {
    cfg = m; B = m.B; M = m.M; N = B + 2 * M;
  } else if (m.type === "gesture" || m.type === "away") {
    if (m.type === "gesture") gesturing = m.on; else away = m.on;
    if (model) model.postMessage({ type: "gesture", on: gesturing || away });
    if (!gesturing && !away) pump();
  } else if (m.type === "want") {
    onWant(m);
  } else if (m.type === "style") {
    style = { colour: m.colour, white: m.white, first: m.first };
    styleKey = `${m.colour}:${m.white}`;
    pump();
  } else if (m.type === "model") {
    ensureModel();
  } else if (m.type === "drop") {
    for (const key of m.keys) {
      const b = blocks.get(key);
      if (exportJob && exportJob.keys.includes(key)) { if (b) b.exportOnly = true; continue; }   // the export needs it
      if (b && b.ctrl) b.ctrl.abort();
      if (inferring.has(key)) model.postMessage({ type: "cancel", key });   // unless it already runs
      blocks.delete(key);
    }
  } else if (m.type === "export") {
    startExport(m);
  } else if (m.type === "export-cancel") {
    if (exportJob && exportJob.id === m.id) endExport();
  } else if (m.type === "levels") {
    // Brightness levels of VIS (e⁻ per LR pixel) over the blocks in view (every
    // 4th pixel), for the page's automatic white level: percentiles of the positive
    // values, and the sky's median and robust σ (1.4826 × MAD) of all data pixels
    // (blanks, exact 0, left out), so the page can keep a few bright stars from
    // darkening a sparse field.
    let n = 0;
    for (const k of m.keys) { const b = blocks.get(k); if (b && b.lr) n += Math.ceil(B * B / 4); }
    const all = new Float32Array(n);
    let na = 0;
    const vals = [];
    for (const k of m.keys) {
      const b = blocks.get(k);
      if (!b || !b.lr) continue;
      for (let p = 0; p < B * B; p += 4) {
        const v = b.lr[p];
        if (v > 0) vals.push(v);
        if (v === v && v !== 0) all[na++] = v;
      }
    }
    vals.sort((x, y) => x - y);
    const q = (f) => (vals.length ? vals[Math.min(vals.length - 1, Math.floor(f * vals.length))] : null);
    const sky = all.subarray(0, na).sort();
    const median = na ? sky[na >> 1] : null;
    let sigma = null;
    if (na) {
      for (let i = 0; i < na; i++) sky[i] = Math.abs(sky[i] - median);
      sky.sort();
      sigma = 1.4826 * sky[na >> 1];
    }
    post({ type: "levels", id: m.id, n: vals.length, q99: q(0.99), q999: q(0.999), q9999: q(0.9999), max: q(1), median, sigma });
  }
};

function newBlock(release, tileId, key, i, j) {
  const b = { key, release, tileId, i, j, state: "queued", lr: null, sr: null, input: null, drawn: {}, tries: 0 };
  blocks.set(key, b);
  return b;
}

function onWant(m) {
  const add = (e) => {
    const b = blocks.get(e.key) || newBlock(m.release, m.tileId, e.key, e.i, e.j);
    b.exportOnly = false;                    // the page has it now (and drops it when it evicts it)
    return e.key;
  };
  visible = m.visible.map(add);
  ring = m.ring.map(add);
  setWanted();
  // Downloads follow the camera: a block that left the view and its ring stops.
  for (const b of blocks.values()) if (b.state === "fetching" && !wanted.has(b.key)) b.ctrl.abort();
  pump();
}

// Every block in view shows Euclid (or can't): the ring's fetches may start.
function euclidDone() {
  return visible.every((k) => {
    const b = blocks.get(k);
    return !b || b.state === "error" || b.lr;
  });
}

// Every block in view is super-resolved (or can't be): the model may take the ring.
function fieldDone() {
  return visible.every((k) => {
    const b = blocks.get(k);
    return !b || b.state === "error" || b.sr || b.inferError || (modelFailed && b.lr);
  });
}

function setWanted() {
  wanted = new Set([...visible, ...ring, ...exportKeys()]);
}

function pump() {
  pumpFetches();
  pumpInfer();
  pumpRender();
  checkExport();
}

// ───────────────────────────────────── fetching ─────────────────────────────────────

function pumpFetches() {
  const now = performance.now();
  let soonest = Infinity;
  const lists = euclidDone() ? [visible, exportKeys(), ring] : [visible, exportKeys()];
  for (const list of lists) {
    for (const k of list) {
      if (fetching >= FETCH_CONCURRENCY) return;
      const b = blocks.get(k);
      if (!b || b.state !== "queued") continue;
      if (b.retryAt > now) { soonest = Math.min(soonest, b.retryAt); continue; }
      startFetch(b);
    }
  }
  if (soonest < Infinity && !retryTimer) {
    retryTimer = setTimeout(() => { retryTimer = null; pump(); }, soonest - now);
  }
}

function startFetch(b) {
  fetching++;
  b.ctrl = new AbortController();
  setState(b, "fetching");
  fetchBlock(b).catch((e) => {
    if (blocks.get(b.key) !== b) return;
    if (b.ctrl.signal.aborted) { setState(b, "queued"); return; }   // left the view: not a failure
    b.tries++;
    if (b.tries < FETCH_TRIES) {                 // a busy server or bucket: try again shortly
      b.retryAt = performance.now() + 2000 * b.tries;
      setState(b, "queued");
      return;
    }
    b.error = String(e.message || e);
    setState(b, "error");
    status(b.error);
  }).finally(() => { fetching--; b.ctrl = null; pump(); });
}

function decodeFrame(buf) {
  const dv = new DataView(buf);
  const magic = String.fromCharCode(...new Uint8Array(buf, 0, 4));
  if (magic !== "EPCT") throw new Error("bad cutout frame");
  const n = dv.getUint32(4, true);
  const meta = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 8, n)));
  const start = 8 + n + ((8 - ((8 + n) % 8)) % 8);
  return { meta, data: new Float32Array(buf, start, meta.bands.length * meta.h * meta.w) };
}

// Server-side SR cache (services/cutout/sr_cache.py): blocks other viewers
// fetched before are super-resolved on the server once and served from there.
let srInfo = null, serverModel = null;     // the cache's model id, when the server has a cache

async function fetchServerSr(b, x0, y0, signal) {
  if (!srInfo) {
    srInfo = fetch(url("v1/sr/info")).then((r) => (r.ok ? r.json() : null))
      .then((info) => { serverModel = info && info.enabled ? info.model : null; })
      .catch(() => { serverModel = null; });
  }
  await srInfo;
  if (!serverModel) return null;
  try {
    const resp = await fetch(url(`v1/sr?release=${b.release}&tile=${b.tileId}&x0=${x0}&y0=${y0}&m=${serverModel}`), { signal });
    return resp.ok ? decodeSr(await resp.arrayBuffer()) : null;
  } catch { return null; }
}

// The server's SR frame: JSON header, then bfloat16 bits (the top half of a float32).
function decodeSr(buf) {
  const dv = new DataView(buf);
  if (String.fromCharCode(...new Uint8Array(buf, 0, 4)) !== "EPSR") return null;
  const n = dv.getUint32(4, true);
  const meta = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 8, n)));
  const start = 8 + n + ((8 - ((8 + n) % 8)) % 8), count = meta.shape.reduce((a, c) => a * c, 1);
  if (count !== 4 * 4 * B * B) return null;
  const bits = new Uint16Array(buf, start, count), out = new Float32Array(count), u = new Uint32Array(out.buffer);
  for (let i = 0; i < count; i++) u[i] = bits[i] << 16;
  return out;
}

// NaN where the block's LR pixel is NaN, as superResolve does for its own output.
function maskSr(sr, e) {
  const s = 2 * B, hw = N * N;
  for (let b = 0; b < 4; b++)
    for (let r = 0; r < s; r++)
      for (let c = 0; c < s; c++)
        if (!Number.isFinite(e[b * hw + ((r >> 1) + M) * N + ((c >> 1) + M)])) sr[b * s * s + r * s + c] = NaN;
  return sr;
}

async function fetchBlock(b) {
  const x0 = b.i * B - M, y0 = b.j * B - M, signal = b.ctrl.signal;
  const cached = fetchServerSr(b, x0, y0, signal);          // in parallel with the cutout
  const resp = await fetch(url(`v1/cutout?release=${b.release}&tile=${b.tileId}&x0=${x0}&y0=${y0}&size=${N}`), { signal });
  if (!resp.ok) throw new Error(`cutout ${b.key}: ${resp.status} ${await resp.text()}`);
  const { meta, data } = decodeFrame(await resp.arrayBuffer());
  if (blocks.get(b.key) !== b) return;
  // Electrons, band-major (4, N, N).
  const e = new Float32Array(data.length);
  for (let c = 0; c < 4; c++) {
    const f = meta.bands[c].to_electrons, off = c * N * N;
    for (let p = 0; p < N * N; p++) e[off + p] = data[off + p] * f;
  }
  b.toE = meta.bands.map((band) => band.to_electrons);     // ADU/s → e⁻, per band (FITS export)
  b.lr = crop(e, N, 4, M, B);                              // Euclid can show already
  b.empty = b.lr.every((v) => !v);                         // no exposure here: all 0 (or NaN)
  b.waitServer = true;                                     // no inference until the cache answers
  setState(b, "lr");
  pumpRender();
  const sr = await cached;                                  // the server's SR, if it has one
  b.waitServer = false;
  if (blocks.get(b.key) !== b) return;
  if (sr) {
    b.sr = maskSr(sr, e);
    b.fromServer = true;
    setState(b, "done");
  } else b.input = e;
}

// (C, n, n) band-major → its (C, size, size) window starting at (off, off).
function crop(src, n, channels, off, size) {
  const out = new Float32Array(channels * size * size);
  for (let c = 0; c < channels; c++)
    for (let r = 0; r < size; r++) {
      const s = c * n * n + (r + off) * n + off;
      out.set(src.subarray(s, s + size), c * size * size + r * size);
    }
  return out;
}

// ──────────────────────────────── FITS export (POLISH) ────────────────────────────────
// The page asks for the POLISH pixels of a region (x0, y0, w, h in tile pixels). Its
// blocks are wanted like the view's (after them: the view stays responsive), kept
// while the page evicts them, super-resolved, and stitched; the result is in ADU/s,
// the archive's unit, per POLISH pixel. Blocks fetched only for the export go when
// it ends. One export at a time: a new one replaces the old.

let exportJob = null;            // {id, release, tileId, x0, y0, w, h, bands, keys, sent}

function exportKeys() { return exportJob ? exportJob.keys : []; }

function startExport(m) {
  if (exportJob) endExport();
  const keys = [];
  for (let j = Math.floor(m.y0 / B); j <= Math.floor((m.y0 + m.h - 1) / B); j++)
    for (let i = Math.floor(m.x0 / B); i <= Math.floor((m.x0 + m.w - 1) / B); i++) {
      const key = `${m.release}:${m.tileId}:${i}:${j}`;
      if (!blocks.has(key)) newBlock(m.release, m.tileId, key, i, j).exportOnly = true;
      keys.push(key);
    }
  exportJob = { ...m, keys, sent: "" };
  setWanted();
  pump();
}

function endExport() {
  const keys = exportJob.keys;
  exportJob = null;
  setWanted();
  for (const key of keys) {
    const b = blocks.get(key);
    if (!b || !b.exportOnly || wanted.has(key)) continue;
    if (b.ctrl) b.ctrl.abort();
    if (inferring.has(key)) model.postMessage({ type: "cancel", key });
    blocks.delete(key);
  }
}

// A block's export state: its SR, a failure, or still on its way.
function exportReady(b) { return !!(b && b.sr); }
function exportFailed(b) {
  if (!b) return "a block was lost";
  if (b.state === "error") return b.error || "a block could not be fetched";
  if (b.inferError) return "the model failed on a block";
  if (modelFailed && b.lr) return "the model could not load on this device";
  return null;
}

function checkExport() {
  const job = exportJob;
  if (!job) return;
  const failed = job.keys.map((k) => exportFailed(blocks.get(k))).find(Boolean);
  if (failed) {
    post({ type: "export", id: job.id, error: failed });
    endExport();
    return;
  }
  const done = job.keys.filter((k) => exportReady(blocks.get(k))).length;
  const progress = `${done}/${job.keys.length}`;
  if (done < job.keys.length) {
    if (progress !== job.sent) { job.sent = progress; post({ type: "export", id: job.id, done, total: job.keys.length }); }
    return;
  }
  const s = SCALE, nx = s * job.w, ny = s * job.h, ox = s * job.x0, oy = s * job.y0;
  const cube = stitch(job, "sr", ox, oy, nx, ny);
  const fromServer = job.keys.filter((k) => blocks.get(k).fromServer).length;
  // e⁻ → ADU/s with each block's own factor (one tile: the same factor everywhere).
  const toE = blocks.get(job.keys[0]).toE;
  const bands = job.bands.map((c) => {
    const plane = cube.subarray(c * nx * ny, (c + 1) * nx * ny), out = new Float32Array(nx * ny), f = 1 / toE[c];
    for (let p = 0; p < out.length; p++) out[p] = plane[p] * f;
    return out;
  });
  post({ type: "export", id: job.id, done: job.keys.length, total: job.keys.length, w: nx, h: ny,
         bands, bandIndex: job.bands, fromServer }, bands.map((b) => b.buffer));
  endExport();
}

// The (4, ny, nx) window at (ox, oy) of the blocks' Euclid ("lr", B×B per block) or
// POLISH ("sr", 2B×2B) pixels, NaN where a block is missing.
function stitch(m, kind, ox, oy, nx, ny) {
  const s = kind === "sr" ? SCALE : 1, side = B * s, out = new Float32Array(4 * nx * ny).fill(NaN);
  for (let j = Math.floor(oy / side); j <= Math.floor((oy + ny - 1) / side); j++)
    for (let i = Math.floor(ox / side); i <= Math.floor((ox + nx - 1) / side); i++) {
      const b = blocks.get(`${m.release}:${m.tileId}:${i}:${j}`), src = b && b[kind];
      if (!src) continue;
      const x0 = Math.max(ox, i * side), x1 = Math.min(ox + nx, (i + 1) * side);
      const y0 = Math.max(oy, j * side), y1 = Math.min(oy + ny, (j + 1) * side);
      for (let c = 0; c < 4; c++)
        for (let y = y0; y < y1; y++) {
          const from = c * side * side + (y - j * side) * side + (x0 - i * side);
          out.set(src.subarray(from, from + x1 - x0), c * nx * ny + (y - oy) * nx + (x0 - ox));
        }
    }
  return out;
}

// ───────────────────────────────────── the model ─────────────────────────────────────
// In model_worker.js. Blocks go to it one or two at a time, the ones in view first;
// none while a gesture moves the view.

function ensureModel() {
  if (modelRequested) return;
  modelRequested = true;
  model = new Worker("model_worker.js");
  model.onmessage = onModel;
  model.postMessage({ type: "init", B, M, base: cfg.base, modelFile: cfg.modelFile, selftestFile: cfg.selftestFile,
                      ortDist: cfg.ortDist, forceCpu: cfg.forceCpu, threads: cfg.threads });
  model.postMessage({ type: "load" });
  if (gesturing || away) model.postMessage({ type: "gesture", on: true });
}

function onModel(ev) {
  const m = ev.data;
  if (m.type === "model") {
    modelReady = true;
    post({ type: "model", provider: m.provider, deviceNote: m.deviceNote });
  } else if (m.type === "failed") {
    modelFailed = true;
    status(m.error);
  } else if (m.type === "status") {
    status(m.text);
  } else if (m.type === "result" || m.type === "error" || m.type === "cancelled") {
    let b = inferring.get(m.key);
    inferring.delete(m.key);
    if (blocks.get(m.key) !== b) b = null;            // dropped meanwhile
    if (b && m.type === "result") {
      b.sr = m.sr;
      b.ms = m.ms;
      setState(b, "done");
    } else if (b && m.type === "error") {
      b.inferError = true;
      status(`Model error: ${m.error}`);
    }
  }
  pump();
}

// Next block for the model: in view first, then (once the view is done) the ring.
function nextInfer() {
  for (const list of fieldDone() ? [visible, exportKeys(), ring] : [visible, exportKeys()])
    for (const k of list) {
      const b = blocks.get(k);
      if (b && b.input && !b.sr && !b.waitServer && !b.inferError && !inferring.has(k)) return b;
    }
  return null;
}

function pumpInfer() {
  if (!modelReady || gesturing || away) return;
  while (inferring.size < MODEL_INFLIGHT) {
    const b = nextInfer();
    if (!b) return;
    const e = b.input;
    b.input = null;                           // the SR is kept; its 1.6 MB input goes to the model
    inferring.set(b.key, b);
    model.postMessage({ type: "run", key: b.key, e }, [e.buffer]);
  }
}

// ──────────────────────────────────── rendering ────────────────────────────────────

const NO_DATA = 28;               // grey level of a pixel with no data (in the band shown)

function stretch(v, knee, white) {
  if (!(v > 0)) return 0;
  const t = Math.asinh(v / knee) / Math.asinh(white / knee);
  return t >= 1 ? 255 : (t * 255) | 0;
}

// (4, n, n) electrons → RGBA, rows flipped so north is up. `sb` turns values into
// e⁻ per LR-pixel area (4 for SR) so both sides share one brightness scale.
function renderBlock(data, n, sb) {
  const px = new Uint8ClampedArray(n * n * 4);
  const plane = n * n, W = style.white, colour = style.colour;
  const vis = data.subarray(0, plane), y = data.subarray(plane, 2 * plane),
        j = data.subarray(2 * plane, 3 * plane), hb = data.subarray(3 * plane, 4 * plane);
  const kV = 5 * SIGMA.VIS, kG = 5 * (SIGMA.Y_E + SIGMA.J_E) / 2, kR = 5 * SIGMA.H_E;
  const wG = W * (WHITE_BALANCE.Y_E + WHITE_BALANCE.J_E) / 2, wR = W * WHITE_BALANCE.H_E;
  const abNorm = Math.asinh((W - BLACK_AB) / KNEE_AB);
  // Single bands: the band's own 5σ knee and its "vivid" white point, so each
  // looks as it does inside the colour image.
  const BAND = { vis: [vis, "VIS"], y: [y, "Y_E"], j: [j, "J_E"], h: [hb, "H_E"] }[colour];
  const single = BAND && { d: BAND[0], knee: 5 * SIGMA[BAND[1]], white: W * WHITE_BALANCE[BAND[1]] };
  const f = (c) => (c > BLACK_AB ? Math.min(1, Math.asinh((c - BLACK_AB) / KNEE_AB) / abNorm) : 0);
  const ab = colour === "ab";
  // A band value that is NaN or exactly 0 is missing (DR1 blanks are exact zeros per
  // band). A missing colour channel takes the mean of the present ones, so the pixel
  // is neutral at the local brightness instead of a saturated magenta or cyan speck.
  // One band shown alone: a pixel without it is drawn as no data (NO_DATA), never
  // filled from the other bands, so a band's gaps show as gaps (DR1 has no NISP over
  // M82's core, where VIS is fine). POLISH's output is drawn as the model made it.
  for (let r = 0; r < n; r++) {
    const row = (n - 1 - r) * n;
    for (let col = 0; col < n; col++) {
      const p = row + col, o = (r * n + col) * 4;
      const v = vis[p], yv = y[p], jv = j[p], hv = hb[p];
      const hasV = v === v && v !== 0, hasY = yv === yv && yv !== 0, hasJ = jv === jv && jv !== 0, hasH = hv === hv && hv !== 0;
      px[o + 3] = 255;
      if (!(hasV || hasY || hasJ || hasH)) { px[o] = px[o + 1] = px[o + 2] = NO_DATA; continue; }
      if (single) {                                  // one band in grey: VIS, Y, J or H
        const b = single.d[p];
        px[o] = px[o + 1] = px[o + 2] = b === b && b !== 0 ? stretch(b * sb, single.knee, single.white) : NO_DATA;
        continue;
      }
      let R = -1, G = -1, Bl = -1;
      if (ab) {
        if (hasH) R = (f(hv * sb * TO_VIS_EQ.H_E) * 255) | 0;
        if (hasY || hasJ) {
          const g = hasY && hasJ ? (yv * TO_VIS_EQ.Y_E + jv * TO_VIS_EQ.J_E) * 0.5 : hasY ? yv * TO_VIS_EQ.Y_E : jv * TO_VIS_EQ.J_E;
          G = (f(g * sb) * 255) | 0;
        }
        if (hasV) Bl = (f(v * sb) * 255) | 0;
      } else {
        if (hasH) R = stretch(hv * sb, kR, wR);
        if (hasY || hasJ) G = stretch((hasY && hasJ ? (yv + jv) * 0.5 : hasY ? yv : jv) * sb, kG, wG);
        if (hasV) Bl = stretch(v * sb, kV, W);
      }
      if (R < 0 || G < 0 || Bl < 0) {
        let s = 0, k = 0;
        if (R >= 0) { s += R; k++; }
        if (G >= 0) { s += G; k++; }
        if (Bl >= 0) { s += Bl; k++; }
        const m = (s / k) | 0;
        if (R < 0) R = m;
        if (G < 0) G = m;
        if (Bl < 0) Bl = m;
      }
      px[o] = R; px[o + 1] = G; px[o + 2] = Bl;
    }
  }
  return new ImageData(px, n, n);
}

// Next image to (re)draw: the shown kind in view, the other kind in view, then the ring.
function nextRender() {
  const other = style.first === "lr" ? "sr" : "lr";
  for (const [list, which] of [[visible, style.first], [visible, other], [ring, style.first], [ring, other]])
    for (const k of list) {
      const b = blocks.get(k);
      if (b && b[which] && b.drawn[which] !== styleKey) return [b, which];
    }
  return null;
}

async function pumpRender() {
  if (rendering || !styleKey) return;
  rendering = true;
  try {
    for (let job = nextRender(); job; job = nextRender()) {
      const [b, which] = job, key = styleKey;
      const img = which === "lr" ? renderBlock(b.lr, B, 1) : renderBlock(b.sr, 2 * B, SCALE * SCALE);
      const bitmap = await createImageBitmap(img);
      b.drawn[which] = key;
      if (blocks.get(b.key) === b) post({ type: "bitmap", key: b.key, which, style: key, bitmap }, [bitmap]);
      else bitmap.close();
      await new Promise((r) => setTimeout(r, 0));          // let new wants / styles in between
    }
  } finally {
    rendering = false;
  }
}
