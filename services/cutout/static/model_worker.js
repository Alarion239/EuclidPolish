// POLISH viewer model worker: ONNX Runtime and everything around the model, in a
// worker of its own (started by blocks_worker.js). A model run on the CPU holds its
// thread for seconds; here it cannot hold up the block worker, which keeps fetching
// blocks and drawing Euclid while the model works.
//
//   blocks worker → here   init      base URL, model and self-test files, ORT location, geometry
//                          load      load the model (self-test on WebGPU, else the CPU)
//                          run       a block's electrons (4, N, N), band-major (transferred)
//                          cancel    drop a block not started yet (answered with cancelled)
//                          gesture   the view is moving: start no run until it stops
//   here → blocks worker   model     the model is running (provider, device note)
//                          failed    the model could not start
//                          status    a note to show (a model that computes wrongly here)
//                          result    a block's SR (4, 2B, 2B) e⁻ per SR pixel, NaN where the
//                                    input is (transferred), with the time it took
//                          error     a block the model failed on
//                          cancelled a block dropped before it ran
//
// Model as in viewer.js: input (1, N, N, 32) = asinh(e⁻ / q) of the four bands at 8
// knees, knee-major (k·4 + band), NaN → 0; output (1, 2N, 2N, 4) e⁻ per 0.05″ pixel.
// Runs one block at a time; while one runs on the GPU the next one's input is made.

"use strict";

const KNEES = [1e-3, 1e-2, 1e-1, 1, 10, 100, 1e3, 1e4];
// Self-test (scripts/viewer_selftest.py): a 24² patch of real data (sky, disk,
// core) with the model's output computed by ONNX Runtime on a CPU. Some mobile
// GPUs run the model through WebGPU but compute it wrongly (e.g. at reduced
// precision); a session that misses the reference falls back to the CPU.
const SELFTEST_SIZE = 24;
const SELFTEST_TOL = 0.02;       // max |y − ref| / (|ref| + 1 e⁻) per output value

let cfg = null, B = 256, M = 32, N = 320;
let session = null, loading = null;
const queue = [];                // [{key, e, x}] in order; x: the model input once made
let running = false, paused = false;

const url = (path) => new URL(path, cfg.base).href;
const post = (msg, transfer) => self.postMessage(msg, transfer || []);

self.onmessage = (ev) => {
  const m = ev.data;
  if (m.type === "init") {
    cfg = m; B = m.B; M = m.M; N = B + 2 * M;
  } else if (m.type === "load") {
    if (!loading) loading = load().catch((e) => { post({ type: "failed", error: String(e.message || e) }); });
  } else if (m.type === "run") {
    queue.push({ key: m.key, e: m.e, x: null });
    pump();
  } else if (m.type === "cancel") {
    const k = queue.findIndex((j) => j.key === m.key);
    if (k >= 0) { queue.splice(k, 1); post({ type: "cancelled", key: m.key }); }
  } else if (m.type === "gesture") {
    paused = m.on;
    pump();
  }
};

// CPU threads for the model: ONNX Runtime's own default, half the cores and at most
// 4. Every core (as before) leaves none for the page, its compositor and the block
// worker, so the image stutters while the model runs; on a phone the extra cores are
// the small ones and barely speed the model up. ?threads=N (cfg.threads) overrides.
function cpuThreads() {
  if (!self.crossOriginIsolated) return 1;
  if (cfg.threads > 0) return cfg.threads;
  return Math.max(1, Math.min(4, Math.ceil((navigator.hardwareConcurrency || 4) / 2)));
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

async function load() {
  if (typeof ort === "undefined") importScripts(`${cfg.ortDist}ort.all.min.js`);
  ort.env.wasm.wasmPaths = cfg.ortDist;
  ort.env.wasm.numThreads = cpuThreads();
  const tries = self.navigator.gpu && !cfg.forceCpu ? ["webgpu", "wasm"] : ["wasm"];
  const n = ort.env.wasm.numThreads, cpuName = `CPU (${n} thread${n > 1 ? "s" : ""})`;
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
      post({ type: "status", text: `The model computes wrongly on this device (self-test error ${err.toPrecision(2)})` });
    }
    session = sess;
    post({ type: "model", provider: ep === "webgpu" ? "WebGPU" : cpuName, deviceNote });
    pump();
    return;
  }
  throw new Error("could not start the model (no WebGPU or WebAssembly)");
}

// asinh(x) for the model input, to float32 precision and ~2× faster than Math.asinh
// over the knees: far from 0 it is ln 2|x| plus a short series, from one log per value.
const LN2 = Math.LN2, LNQ = KNEES.map((q) => Math.log(q));
// (4, N, N) electrons, band-major → (1, N, N, 32) model input, knee-major (k·4 + band).
function features(e, n) {
  const hw = n * n, x = new Float32Array(hw * 32);
  for (let b = 0; b < 4; b++) {
    const plane = b * hw;
    for (let p = 0; p < hw; p++) {
      let v = e[plane + p];
      if (!(v === v) || v === Infinity || v === -Infinity) v = 0;
      const o = p * 32 + b;
      if (v === 0) continue;                         // asinh(0) = 0: x is zero already
      const a = v < 0 ? -v : v, s = v < 0 ? -1 : 1, la = Math.log(a) + LN2;
      for (let k = 0; k < 8; k++) {
        const t = a / KNEES[k];
        let y;
        if (t > 64) {                                // ln 2t + 1/(4t²) − 3/(32t⁴): error < 1e-12
          const u = 1 / (t * t);
          y = la - LNQ[k] + u * (0.25 - 0.09375 * u);
        } else if (t < 1e-2) {                       // t − t³/6 + 3t⁵/40: error < 1e-15
          const t2 = t * t;
          y = t * (1 - t2 * (1 / 6 - 0.075 * t2));
        } else y = Math.asinh(t);
        x[o + k * 4] = s * y;
      }
    }
  }
  return x;
}

// NHWC (2N, 2N, 4) → band-major centre (4, 2B, 2B), NaN where the LR pixel is NaN.
function crop(y, e) {
  const s = 2 * B, off = 2 * M, n2 = 2 * N, hw = N * N, out = new Float32Array(4 * s * s);
  for (let r = 0; r < s; r++)
    for (let c = 0; c < s; c++) {
      const src = ((r + off) * n2 + (c + off)) * 4, lrp = ((r >> 1) + M) * N + ((c >> 1) + M);
      for (let b = 0; b < 4; b++) {
        const v = e[b * hw + lrp];
        out[b * s * s + r * s + c] = v === v && v !== Infinity && v !== -Infinity ? y[src + b] : NaN;
      }
    }
  return out;
}

async function pump() {
  if (running || paused || !session || !queue.length) return;
  running = true;
  const job = queue.shift();
  try {
    const t0 = performance.now();
    if (!job.x) job.x = features(job.e, N);
    const run = session.run({ lr: new ort.Tensor("float32", job.x, [1, N, N, 32]) });
    job.x = null;
    // On the GPU the run leaves this thread free: make the next block's input meanwhile.
    if (queue.length && !queue[0].x && !paused) queue[0].x = features(queue[0].e, N);
    const res = await run;
    const sr = crop(res[session.outputNames[0]].data, job.e);
    post({ type: "result", key: job.key, sr, ms: performance.now() - t0 }, [sr.buffer]);
  } catch (e) {
    post({ type: "error", key: job.key, error: String(e.message || e) });
  } finally {
    running = false;
    pump();
  }
}

// For tests (Node: tests/viewer_worker.test.mjs).
if (typeof module !== "undefined") module.exports = { features, KNEES };
