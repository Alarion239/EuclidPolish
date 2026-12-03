// POLISH viewer worker: everything per block happens here, off the page's thread,
// so the camera never waits on it. The page (viewer.js) only draws the bitmaps
// this worker sends and tells it, as the view moves, which blocks it wants.
//
//   page → worker   init      geometry, model file, base URL
//                   want      the blocks in view and the ring of blocks around it,
//                             each list nearest the view centre first
//                   style     colour scheme, white level, which image is shown
//                   model     load the model (on entering the POLISH view)
//                   drop      blocks the page evicted
//                   sed       four-band magnitudes of the source at a point (sed.js)
//   worker → page   block     a block's state: queued | fetching | lr | done | error,
//                             and whether its tile has no data there (empty: all 0/NaN)
//                   bitmap    a rendered block (Euclid "lr" or POLISH "sr")
//                   model     the model is running (provider) or failed
//                   status    an error to show
//                   sed       the source's centre, aperture and Euclid/POLISH magnitudes
//
// Order of work: the blocks in view are fetched and super-resolved first; only
// once every one of them is (the whole field is rendered) does the ring around
// the view get fetched and super-resolved, so a pan finds its next blocks ready.
// A fetch for a block that left both lists is aborted.
//
// Geometry and model as in viewer.js: blocks of B×B tile pixels fetched with an
// M-pixel margin (N = B + 2M); input (1, N, N, 32) = asinh(e⁻ / q) of the four
// bands at 8 knees, knee-major (k·4 + band); output (1, 2N, 2N, 4) e⁻ per 0.05″ pixel.

"use strict";

importScripts("sed.js");                // SED: the spectrum panel's photometry

const SCALE = 2;
const KNEES = [1e-3, 1e-2, 1e-1, 1, 10, 100, 1e3, 1e4];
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
// Self-test (scripts/viewer_selftest.py): a 24² patch of real data (sky, disk,
// core) with the model's output computed by ONNX Runtime on a CPU. Some mobile
// GPUs run the model through WebGPU but compute it wrongly (e.g. at reduced
// precision); a session that misses the reference falls back to the CPU.
const SELFTEST_SIZE = 24;
const SELFTEST_TOL = 0.02;       // max |y − ref| / (|ref| + 1 e⁻) per output value

let B = 256, M = 32, N = B + 2 * M;
let cfg = null;                  // init message: base, modelFile, selftestFile, ortDist, forceCpu
const blocks = new Map();        // key → block
let visible = [], ring = [], wanted = new Set();
let style = { colour: "colour", white: 3e5, first: "sr" }, styleKey = "";
let session = null, modelPromise = null, modelFailed = false;
let fetching = 0, inferring = false, rendering = false, retryTimer = null;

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
      if (b && b.ctrl) b.ctrl.abort();
      blocks.delete(key);
    }
  } else if (m.type === "sed") {
    sedPending = m;                        // only the latest point matters (hover)
    runSed();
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

function onWant(m) {
  const add = (e) => {
    if (!blocks.has(e.key)) {
      blocks.set(e.key, { key: e.key, release: m.release, tileId: m.tileId, i: e.i, j: e.j,
                          state: "queued", lr: null, sr: null, input: null, drawn: {}, tries: 0 });
    }
    return e.key;
  };
  visible = m.visible.map(add);
  ring = m.ring.map(add);
  wanted = new Set([...visible, ...ring]);
  // Downloads follow the camera: a block that left the view and its ring stops.
  for (const b of blocks.values()) if (b.state === "fetching" && !wanted.has(b.key)) b.ctrl.abort();
  pump();
}

// Every block in view is super-resolved (or can't be): the ring may start.
function fieldDone() {
  return visible.every((k) => {
    const b = blocks.get(k);
    return !b || b.state === "error" || b.sr || b.inferError || (modelFailed && b.lr);
  });
}

function pump() {
  pumpFetches();
  pumpInfer();
  pumpRender();
}

// ───────────────────────────────────── fetching ─────────────────────────────────────

function pumpFetches() {
  const now = performance.now();
  let soonest = Infinity;
  const lists = fieldDone() ? [visible, ring] : [visible];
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

// ──────────────────────────────── the spectrum panel ────────────────────────────────
// A window around the point, stitched from the cached blocks (Euclid: their kept
// B×B; POLISH: 2B×2B), measured by sed.js. Euclid needs its blocks within 6.5″ of the
// point (2″ aperture + 2″ sky ring + 2.5″ kernel); POLISH within its aperture + 4.5″,
// else it is left out (not super-resolved yet) and the page asks again when blocks finish.
const SED_N = 256;
let sedPending = null, sedBusy = false, sedKernels = null;

async function runSed() {
  if (sedBusy) return;
  sedBusy = true;
  try {
    while (sedPending) {
      const m = sedPending;
      sedPending = null;
      let res;
      try { res = await measureSed(m); } catch (e) { res = { error: String(e.message || e) }; }
      post({ type: "sed", id: m.id, ...res });
    }
  } finally { sedBusy = false; }
}

function stitch(m, kind, ox, oy, n) {
  const s = kind === "sr" ? SCALE : 1, side = B * s, out = new Float32Array(4 * n * n).fill(NaN);
  for (let j = Math.floor(oy / side); j <= Math.floor((oy + n - 1) / side); j++)
    for (let i = Math.floor(ox / side); i <= Math.floor((ox + n - 1) / side); i++) {
      const b = blocks.get(`${m.release}:${m.tileId}:${i}:${j}`), src = b && b[kind];
      if (!src) continue;
      const x0 = Math.max(ox, i * side), x1 = Math.min(ox + n, (i + 1) * side);
      const y0 = Math.max(oy, j * side), y1 = Math.min(oy + n, (j + 1) * side);
      for (let c = 0; c < 4; c++)
        for (let y = y0; y < y1; y++) {
          const from = c * side * side + (y - j * side) * side + (x0 - i * side);
          out.set(src.subarray(from, from + x1 - x0), c * n * n + (y - oy) * n + (x0 - ox));
        }
    }
  return out;
}
// Every block holding a pixel within `reach` of (x, y) has `kind` (grid of `side`).
function haveAround(m, kind, x, y, reach) {
  const side = B * (kind === "sr" ? SCALE : 1);
  for (let j = Math.floor((y - reach) / side); j <= Math.floor((y + reach) / side); j++)
    for (let i = Math.floor((x - reach) / side); i <= Math.floor((x + reach) / side); i++) {
      const b = blocks.get(`${m.release}:${m.tileId}:${i}:${j}`);
      if (!b || !b[kind]) return false;
    }
  return true;
}

async function measureSed(m) {
  if (!sedKernels) sedKernels = fetch(url("static/sed_kernels.json")).then((r) => r.json()).then(SED.decodeKernels);
  const K = await sedKernels;
  if (!haveAround(m, "lr", m.x, m.y, 65)) return { missing: true };
  const n = SED_N, ox = Math.floor(m.x) - n / 2, oy = Math.floor(m.y) - n / 2;
  const e = SED.measureEuclid(stitch(m, "lr", ox, oy, n), n, m.x - ox, m.y - oy, K, ZP_E, { radius: m.radius });
  if (!e) return { missing: true };
  const x = ox + e.u, y = oy + e.v;
  let polish = null;
  const rSr = (2 * e.radius) / 0.1, kh = K.hrSide >> 1;
  if (haveAround(m, "sr", 2 * x, 2 * y, rSr + 40 + kh)) {
    // The window holds the sky ring (2″ = 40 px beyond the aperture) a kernel's reach inside.
    const ns = rSr + 40 + kh + 2 > 128 ? 512 : 256;
    const sx = Math.floor(2 * x) - ns / 2, sy = Math.floor(2 * y) - ns / 2;
    polish = SED.measurePolish(stitch(m, "sr", sx, sy, ns), ns, 2 * x - sx, 2 * y - sy, e.radius, K, ZP_E);
  }
  return { x, y, radius: e.radius, snapped: e.snapped, euclid: e.bands, polish, nEmpty: e.nEmpty };
}

// ───────────────────────────────────── the model ─────────────────────────────────────

function ensureModel() {
  if (!modelPromise) {
    modelPromise = loadModel()
      .then(() => pump())
      .catch((e) => { modelPromise = null; modelFailed = true; status(String(e.message || e)); pump(); });
  }
  return modelPromise;
}

async function selfTest(sess) {
  const resp = await fetch(url(cfg.selftestFile));
  if (!resp.ok) throw new Error(`self-test data: ${resp.status}`);
  const buf = await resp.arrayBuffer(), S = SELFTEST_SIZE, nx = S * S * 32, ny = 4 * S * S * 4;
  const x = new Float32Array(buf, 0, nx).slice(), ref = new Float32Array(buf, nx * 4, ny);
  const res = await sess.run({ lr: new ort.Tensor("float32", x, [1, S, S, 32]) });
  const y = res[sess.outputNames[0]].data;
  if (y.length !== ny) return Infinity;
  let worst = 0;
  for (let i = 0; i < ny; i++) {
    const d = Math.abs(y[i] - ref[i]) / (Math.abs(ref[i]) + 1);
    if (!Number.isFinite(d)) return Infinity;
    if (d > worst) worst = d;
  }
  return worst;
}

async function loadModel() {
  if (typeof ort === "undefined") importScripts(`${cfg.ortDist}ort.all.min.js`);
  ort.env.wasm.wasmPaths = cfg.ortDist;
  ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(navigator.hardwareConcurrency || 4, 8) : 1;
  const tries = self.navigator.gpu && !cfg.forceCpu ? ["webgpu", "wasm"] : ["wasm"];
  const cpuName = `CPU (${ort.env.wasm.numThreads} thread${ort.env.wasm.numThreads > 1 ? "s" : ""})`;
  let deviceNote = "";
  for (const ep of tries) {
    let sess;
    try {
      sess = await ort.InferenceSession.create(url(cfg.modelFile), { executionProviders: [ep] });
    } catch (e) {
      console.warn(`ONNX Runtime ${ep} failed`, e);
      continue;
    }
    let err = NaN;
    try { err = await selfTest(sess); } catch (e) { console.warn("self-test could not run", e); }
    console.info(`POLISH self-test on ${ep}: max relative error ${err}`);
    if (ep === "webgpu" && !(err < SELFTEST_TOL)) {
      deviceNote = `WebGPU failed the model self-test here (error ${Number.isFinite(err) ? err.toPrecision(2) : err}); using the CPU`;
      console.warn(deviceNote);
      try { await sess.release(); } catch { /* already gone */ }
      continue;
    }
    if (ep === "wasm" && Number.isFinite(err) && !(err < SELFTEST_TOL)) {
      status(`The model computes wrongly on this device (self-test error ${err.toPrecision(2)})`);
    }
    session = sess;
    const provider = ep === "webgpu" ? "WebGPU" : cpuName;
    post({ type: "model", provider, deviceNote });
    return;
  }
  throw new Error("could not start the model (no WebGPU or WebAssembly)");
}

// Next block for the model: in view first, then the ring.
function nextInfer() {
  for (const list of [visible, ring])
    for (const k of list) {
      const b = blocks.get(k);
      if (b && b.input && !b.sr && !b.waitServer && !b.inferError) return b;
    }
  return null;
}

async function pumpInfer() {
  if (inferring || !session) return;
  const b = nextInfer();
  if (!b) return;
  inferring = true;
  try {
    const t0 = performance.now();
    const sr = await superResolve(b.input);
    if (blocks.get(b.key) === b) {
      b.sr = sr;
      b.input = null;                           // the SR is kept; its 1.6 MB input is not
      b.ms = performance.now() - t0;
      setState(b, "done");
    }
  } catch (e) {
    b.inferError = true;
    status(`Model error: ${e.message || e}`);
  } finally {
    inferring = false;
    pump();
  }
}

// (4, N, N) electrons → (4, 2B, 2B) electrons per SR pixel (NaN where the input is).
async function superResolve(e) {
  const hw = N * N, C = 32;
  const x = new Float32Array(hw * C);
  for (let p = 0; p < hw; p++) {
    for (let b = 0; b < 4; b++) {
      let v = e[b * hw + p];
      if (!Number.isFinite(v)) v = 0;
      for (let k = 0; k < 8; k++) x[p * C + k * 4 + b] = Math.asinh(v / KNEES[k]);
    }
  }
  const n2 = 2 * N;
  const res = await session.run({ lr: new ort.Tensor("float32", x, [1, N, N, C]) });
  const y = res[session.outputNames[0]].data;
  // NHWC (2N, 2N, 4) → band-major centre (4, 2B, 2B), masked where the LR pixel is NaN.
  const s = 2 * B, off = 2 * M, out = new Float32Array(4 * s * s);
  for (let r = 0; r < s; r++)
    for (let c = 0; c < s; c++) {
      const src = ((r + off) * n2 + (c + off)) * 4;
      const lrp = ((r >> 1) + M) * N + ((c >> 1) + M);
      for (let b = 0; b < 4; b++)
        out[b * s * s + r * s + c] = Number.isFinite(e[b * hw + lrp]) ? y[src + b] : NaN;
    }
  return out;
}

// ──────────────────────────────────── rendering ────────────────────────────────────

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
  // Each band's own stretch (as a single band), for a pixel whose chosen band is blank.
  const kY = 5 * SIGMA.Y_E, kJ = 5 * SIGMA.J_E, wY = W * WHITE_BALANCE.Y_E, wJ = W * WHITE_BALANCE.J_E;
  // A band value that is NaN or exactly 0 is missing (DR1 blanks are exact zeros per
  // band). A missing colour channel takes the mean of the present ones, so the pixel
  // is neutral at the local brightness instead of a saturated magenta or cyan speck.
  for (let r = 0; r < n; r++) {
    const row = (n - 1 - r) * n;
    for (let col = 0; col < n; col++) {
      const p = row + col, o = (r * n + col) * 4;
      const v = vis[p], yv = y[p], jv = j[p], hv = hb[p];
      const hasV = v === v && v !== 0, hasY = yv === yv && yv !== 0, hasJ = jv === jv && jv !== 0, hasH = hv === hv && hv !== 0;
      px[o + 3] = 255;
      if (!(hasV || hasY || hasJ || hasH)) { px[o] = px[o + 1] = px[o + 2] = 28; continue; }
      if (single) {                                  // one band in grey: VIS, Y, J or H
        const b = single.d[p];
        let g;
        if (b === b && b !== 0) g = stretch(b * sb, single.knee, single.white);
        else {
          let s = 0, k = 0;
          if (hasV) { s += stretch(v * sb, kV, W); k++; }
          if (hasY) { s += stretch(yv * sb, kY, wY); k++; }
          if (hasJ) { s += stretch(jv * sb, kJ, wJ); k++; }
          if (hasH) { s += stretch(hv * sb, kR, wR); k++; }
          g = (s / k) | 0;
        }
        px[o] = px[o + 1] = px[o + 2] = g;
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
