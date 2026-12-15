// Node test of the POLISH viewer's workers (services/cutout/static/blocks_worker.js and
// model_worker.js), run by tests/test_viewer_worker.py: `node tests/viewer_worker.test.mjs`.
//
// Each worker runs in a vm context with stand-ins for what a browser worker has (fetch,
// a nested Worker, ImageData, createImageBitmap, ONNX Runtime), small blocks (B = 16),
// and the messages driven by hand. Checked: the order of work that keeps the view
// responsive (Euclid for the ring around the view does not wait for the model; the
// model takes the view first, at most two blocks at a time; no new model run starts
// during a gesture; a dropped block's run is cancelled), and the model input
// (asinh(e⁻ / q) at the 8 knees) to float32 precision.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import vm from "node:vm";

const STATIC = new URL("../services/cutout/static/", import.meta.url);
const read = (f) => readFileSync(new URL(f, STATIC), "utf8");
const B = 16, M = 4, N = B + 2 * M;
const tick = () => new Promise((r) => setTimeout(r, 0));
async function settle(n = 40) { for (let k = 0; k < n; k++) await tick(); }

// ─────────────────────────────── the block worker ───────────────────────────────

// A cutout frame as the server sends it: "EPCT", JSON header, float32 (4, N, N);
// `edit` changes the values (band-major) before it is sent.
function frame(edit, toE = 1) {
  const meta = Buffer.from(JSON.stringify({ bands: [0, 1, 2, 3].map((c) => ({ to_electrons: toE * (c + 1) })), h: N, w: N }));
  const start = 8 + meta.length + ((8 - ((8 + meta.length) % 8)) % 8);
  const buf = new ArrayBuffer(start + 4 * 4 * N * N);
  new Uint8Array(buf).set(Buffer.from("EPCT"), 0);
  new DataView(buf).setUint32(4, meta.length, true);
  new Uint8Array(buf, 8, meta.length).set(meta);
  const d = new Float32Array(buf, start, 4 * N * N);
  for (let i = 0; i < d.length; i++) d[i] = 20 + (i % 13);
  if (edit) edit(d);
  return buf;
}

// edit: changes every cutout's values before they are sent; toE: band c's ADU/s → e⁻
// factor is toE·(c + 1).
function blockWorker({ edit, toE = 1 } = {}) {
  const page = [], model = { sent: [], worker: null }, fetched = [];
  const ctx = vm.createContext({
    console, performance, setTimeout, clearTimeout, URL, TextDecoder, AbortController,
    postMessage: (m) => page.push(m),
    importScripts: (...files) => { for (const f of files) vm.runInContext(read(f), ctx, { filename: f }); },
    fetch: async (u, opts = {}) => {
      if (opts.signal && opts.signal.aborted) throw new Error("aborted");
      fetched.push(String(u));
      if (String(u).includes("v1/sr/info")) return { ok: true, json: async () => ({ enabled: false }) };
      return { ok: true, status: 200, arrayBuffer: async () => frame(edit, toE) };
    },
    Worker: class { constructor(u) { model.url = u; model.worker = this; } postMessage(m) { model.sent.push(m); } },
    ImageData: class { constructor(data, w, h) { Object.assign(this, { data, width: w, height: h }); } },
    createImageBitmap: async (img) => ({ width: img.width, img, close() {} }),
  });
  ctx.self = ctx;
  vm.runInContext(read("blocks_worker.js"), ctx, { filename: "blocks_worker.js" });
  const send = (m) => ctx.onmessage({ data: m });
  const fromModel = (m) => model.worker.onmessage({ data: m });
  const runs = () => model.sent.filter((m) => m.type === "run").map((m) => m.key);
  const states = (key) => page.filter((m) => m.type === "block" && m.key === key).map((m) => m.state);
  const bitmaps = (key) => page.filter((m) => m.type === "bitmap" && m.key === key).map((m) => m.which);
  const result = (key) => fromModel({ type: "result", key, sr: new Float32Array(4 * 4 * B * B).fill(50), ms: 3 });
  return { page, model, fetched, send, fromModel, runs, states, bitmaps, result };
}

const K = (i, j) => `dr1:T:${i}:${j}`;
const at = (...ij) => ij.map(([i, j]) => ({ key: K(i, j), i, j }));

async function readyWorker(opts) {
  const w = blockWorker(opts);
  w.send({ type: "init", B, M, base: "http://polish.test/", modelFile: "m.onnx", selftestFile: "s.bin",
           ortDist: "http://cdn.test/ort/", forceCpu: false, threads: 0 });
  w.send({ type: "style", colour: "colour", white: 3e5, first: "sr" });
  w.send({ type: "model" });
  assert.equal(w.model.url, "model_worker.js", "the model runs in its own worker");
  assert.deepEqual(w.model.sent.map((m) => m.type), ["init", "load"]);
  w.fromModel({ type: "model", provider: "CPU (2 threads)", deviceNote: "" });
  assert.ok(w.page.some((m) => m.type === "model" && m.provider === "CPU (2 threads)"), "the provider reaches the page");
  return w;
}

// The ring around the view shows Euclid while the view is still waiting for the
// model; the model takes the view first, two blocks at a time, and the ring last.
{
  const w = await readyWorker();
  const view = at([0, 0], [1, 0], [0, 1], [1, 1]), ring = at([2, 0], [2, 1]);
  w.send({ type: "want", release: "dr1", tileId: "T", visible: view, ring });
  await settle();
  for (const { key } of [...view, ...ring]) {
    assert.ok(w.states(key).includes("lr"), `${key} shows Euclid`);
    assert.ok(w.bitmaps(key).includes("lr"), `${key}'s Euclid image is drawn`);
  }
  assert.deepEqual(w.runs(), [K(0, 0), K(1, 0)], "two blocks in view go to the model, nearest first");
  const run = w.model.sent.find((m) => m.type === "run");
  assert.equal(run.e.length, 4 * N * N, "the model gets the block's (4, N, N) electrons");

  w.result(K(0, 0));
  await settle();
  assert.deepEqual(w.runs(), [K(0, 0), K(1, 0), K(0, 1)], "a finished block frees a place for the next in view");
  assert.ok(w.states(K(0, 0)).includes("done") && w.bitmaps(K(0, 0)).includes("sr"), "its POLISH image is drawn");
  w.result(K(1, 0));
  await settle();
  assert.deepEqual(w.runs().slice(3), [K(1, 1)], "the ring waits while the view is not done");
  w.result(K(0, 1));
  w.result(K(1, 1));
  await settle();
  assert.deepEqual(w.runs().slice(4), [K(2, 0), K(2, 1)], "then the ring");
}

// No new model run starts during a gesture (fetching and Euclid go on); the model
// worker hears of it too, so a block already handed to it waits as well.
{
  const w = await readyWorker();
  w.send({ type: "gesture", on: true });
  assert.ok(w.model.sent.some((m) => m.type === "gesture" && m.on === true));
  w.send({ type: "want", release: "dr1", tileId: "T", visible: at([0, 0], [1, 0]), ring: [] });
  await settle();
  assert.ok(w.states(K(0, 0)).includes("lr") && w.bitmaps(K(1, 0)).includes("lr"), "Euclid during the gesture");
  assert.deepEqual(w.runs(), [], "no model run during the gesture");
  w.send({ type: "gesture", on: false });
  await settle();
  assert.ok(w.model.sent.some((m) => m.type === "gesture" && m.on === false));
  assert.deepEqual(w.runs(), [K(0, 0), K(1, 0)], "the model goes on after it");
}

// The map shown (away): no new model runs either, until the POLISH view is back; a
// model worker started meanwhile hears of it first thing.
{
  const w = blockWorker();
  w.send({ type: "init", B, M, base: "http://polish.test/", modelFile: "m.onnx", selftestFile: "s.bin", ortDist: "x/", forceCpu: true });
  w.send({ type: "style", colour: "colour", white: 3e5, first: "sr" });
  w.send({ type: "away", on: true });
  w.send({ type: "model" });
  assert.deepEqual(w.model.sent.map((m) => [m.type, m.on]), [["init", undefined], ["load", undefined], ["gesture", true]]);
  w.fromModel({ type: "model", provider: "CPU (2 threads)", deviceNote: "" });
  w.send({ type: "want", release: "dr1", tileId: "T", visible: at([0, 0]), ring: [] });
  await settle();
  assert.ok(w.states(K(0, 0)).includes("lr"));
  assert.deepEqual(w.runs(), [], "no model run while the map is shown");
  w.send({ type: "gesture", on: true });
  w.send({ type: "away", on: false });                  // back, but a finger is still down
  await settle();
  assert.deepEqual(w.runs(), []);
  assert.equal(w.model.sent.at(-1).on, true, "the model worker stays paused while either holds");
  w.send({ type: "gesture", on: false });
  await settle();
  assert.deepEqual(w.runs(), [K(0, 0)]);
}

// One band shown alone (here H): a pixel without it (DR1 blanks a band with exact
// zeros) is drawn as no data, grey 28, not filled from the other bands.
{
  const hole = 3 * N * N + (M + 2) * N + (M + 4);            // H, kept block's row 2, col 4
  const w = blockWorker({ edit: (d) => { d[hole] = 0; } });
  w.send({ type: "init", B, M, base: "http://polish.test/", modelFile: "m.onnx", selftestFile: "s.bin", ortDist: "x/", forceCpu: true });
  w.send({ type: "style", colour: "h", white: 3e5, first: "sr" });
  w.send({ type: "want", release: "dr1", tileId: "T", visible: at([0, 0]), ring: [] });
  await settle();
  const lr = w.page.filter((m) => m.type === "bitmap" && m.key === K(0, 0) && m.which === "lr").at(-1).bitmap.img;
  const grey = (r, c) => lr.data[((B - 1 - r) * lr.width + c) * 4];   // rows flipped: north up
  assert.equal(grey(2, 4), 28, "the blank H pixel is no data");
  assert.notEqual(grey(2, 5), 28);
}

// A block dropped (evicted) while it waits for the model: its run is cancelled and
// its place goes to the next block; a late answer for it is ignored.
{
  const w = await readyWorker();
  w.send({ type: "want", release: "dr1", tileId: "T", visible: at([0, 0], [1, 0], [0, 1]), ring: [] });
  await settle();
  assert.deepEqual(w.runs(), [K(0, 0), K(1, 0)]);
  w.send({ type: "want", release: "dr1", tileId: "T", visible: at([0, 0], [0, 1]), ring: [] });
  w.send({ type: "drop", keys: [K(1, 0)] });
  assert.ok(w.model.sent.some((m) => m.type === "cancel" && m.key === K(1, 0)), "the dropped block's run is cancelled");
  w.fromModel({ type: "cancelled", key: K(1, 0) });
  await settle();
  assert.deepEqual(w.runs(), [K(0, 0), K(1, 0), K(0, 1)], "its place goes to the next block");
  w.result(K(1, 0));                                    // already running when dropped: answered anyway
  await settle();
  assert.ok(!w.states(K(1, 0)).includes("done"), "an answer for a dropped block is ignored");
}

// A model that cannot start: Euclid everywhere, the error shown, nothing waits on it.
{
  const w = blockWorker();
  w.send({ type: "init", B, M, base: "http://polish.test/", modelFile: "m.onnx", selftestFile: "s.bin", ortDist: "x/", forceCpu: true });
  w.send({ type: "style", colour: "colour", white: 3e5, first: "sr" });
  w.send({ type: "model" });
  w.fromModel({ type: "failed", error: "no WebAssembly" });
  w.send({ type: "want", release: "dr1", tileId: "T", visible: at([0, 0]), ring: at([1, 0]) });
  await settle();
  assert.ok(w.page.some((m) => m.type === "status" && /WebAssembly/.test(m.text)));
  assert.ok(w.states(K(1, 0)).includes("lr"), "the ring still shows Euclid");
  assert.deepEqual(w.runs(), []);
}

// FITS export: the region's blocks are fetched and super-resolved even out of view
// (after the view's), kept when the page evicts them, and stitched into its POLISH
// pixels in ADU/s; blocks fetched only for it go when it ends.
{
  const w = await readyWorker({ toE: 2 });
  w.send({ type: "want", release: "dr1", tileId: "T", visible: at([0, 0]), ring: [] });
  await settle();
  // Columns 10..21 (blocks 0 and 1), rows 5..8, bands VIS and H.
  w.send({ type: "export", id: 7, release: "dr1", tileId: "T", x0: 10, y0: 5, w: 12, h: 4, bands: [0, 3] });
  await settle();
  assert.deepEqual(w.runs(), [K(0, 0), K(1, 0)], "the export's block out of view goes to the model after the view's");
  w.send({ type: "want", release: "dr1", tileId: "T", visible: at([0, 1]), ring: [] });   // the view moves on
  w.send({ type: "drop", keys: [K(0, 0)] });                                              // and the page evicts
  const sr = (i) => { const a = new Float32Array(4 * 4 * B * B); for (let c = 0; c < 4; c++) a.fill(100 * (i + 1) + c, c * 4 * B * B, (c + 1) * 4 * B * B); return a; };
  w.fromModel({ type: "result", key: K(0, 0), sr: sr(0), ms: 3 });
  await settle();
  const progress = w.page.filter((m) => m.type === "export");
  assert.deepEqual(progress.map((m) => [m.done, m.total]), [[0, 2], [1, 2]], "progress as blocks finish");
  w.fromModel({ type: "result", key: K(1, 0), sr: sr(1), ms: 3 });
  await settle();
  const res = w.page.filter((m) => m.type === "export").at(-1);
  assert.equal(res.w, 24); assert.equal(res.h, 8);
  assert.deepEqual(res.bandIndex, [0, 3]);
  const row = (b, y) => Array.from(res.bands[b].subarray(y * 24, (y + 1) * 24));
  // Block 0 holds SR columns 20..31 of the export (12 of them), block 1 the rest; e⁻ / (2·(c + 1)).
  assert.deepEqual(row(0, 0), [...Array(12).fill(100 / 2), ...Array(12).fill(200 / 2)]);
  assert.deepEqual(row(1, 7), [...Array(12).fill(103 / 8), ...Array(12).fill(203 / 8)]);
  assert.equal(res.fromServer, 0);
  // The export-only block is gone: wanting it again fetches it again.
  const before = w.fetched.filter((u) => u.includes("x0=12&")).length;
  w.send({ type: "want", release: "dr1", tileId: "T", visible: at([1, 0]), ring: [] });
  await settle();
  assert.equal(w.fetched.filter((u) => u.includes("x0=12&")).length, before + 1, "the export's own block was dropped after it");
}

// A cancelled export sends nothing more; a model that cannot run fails the export.
{
  const w = await readyWorker();
  w.send({ type: "export", id: 1, release: "dr1", tileId: "T", x0: 0, y0: 0, w: 4, h: 4, bands: [0] });
  await settle();
  w.send({ type: "export-cancel", id: 1 });
  w.result(K(0, 0));
  await settle();
  assert.ok(!w.page.some((m) => m.type === "export" && m.bands), "no result after a cancel");

  const f = blockWorker();
  f.send({ type: "init", B, M, base: "http://polish.test/", modelFile: "m.onnx", selftestFile: "s.bin", ortDist: "x/", forceCpu: true });
  f.send({ type: "style", colour: "colour", white: 3e5, first: "sr" });
  f.send({ type: "model" });
  f.fromModel({ type: "failed", error: "no WebAssembly" });
  f.send({ type: "export", id: 2, release: "dr1", tileId: "T", x0: 0, y0: 0, w: 4, h: 4, bands: [0] });
  await settle();
  assert.match(f.page.find((m) => m.type === "export" && m.error).error, /model/);
}

// ─────────────────────────────── the model worker ───────────────────────────────

function modelWorker({ hwc = 8, isolated = true } = {}) {
  const posted = [], blockRuns = [];
  const KN = 8, S = 24;                                  // the self-test patch (model_worker.js)
  const session = {
    outputNames: ["sr"],
    run: async (feeds) => {
      const [, h, w, c] = feeds.lr.dims;
      assert.equal(c, 32);
      if (h !== S) blockRuns.push(feeds.lr.data);
      await tick();
      return { sr: { data: new Float32Array(2 * h * 2 * w * 4).fill(h === S ? 0 : 7) } };
    },
    release: async () => {},
  };
  const module = { exports: {} };
  const ctx = vm.createContext({
    console: { ...console, info() {} }, performance, setTimeout, clearTimeout, URL, module,
    navigator: { hardwareConcurrency: hwc }, crossOriginIsolated: isolated,
    postMessage: (m) => posted.push(m),
    importScripts: () => { throw new Error("ort is given"); },
    fetch: async () => ({ ok: true, arrayBuffer: async () => new ArrayBuffer(4 * (S * S * KN * 4 + 4 * S * S * 4)) }),
    ort: {
      env: { wasm: {} },
      Tensor: class { constructor(type, data, dims) { Object.assign(this, { type, data, dims }); } },
      InferenceSession: { create: async () => session },
    },
  });
  ctx.self = ctx;
  vm.runInContext(read("model_worker.js"), ctx, { filename: "model_worker.js" });
  const send = (m) => ctx.onmessage({ data: m });
  return { ctx, posted, blockRuns, send, exports: module.exports };
}

// Model input to float32 precision: sign(v)·asinh(|v|/q) at every knee, knee-major;
// NaN and ±∞ as 0.
{
  const { features, KNEES } = modelWorker().exports;
  const n = 64, e = new Float32Array(4 * n * n);
  let seed = 3;
  const rand = () => ((seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648);
  for (let i = 0; i < e.length; i++) e[i] = (rand() < 0.5 ? -1 : 1) * 10 ** (rand() * 15 - 7);
  const special = [0, -0, NaN, Infinity, -Infinity, 1e-30, 1e30, 6.4e-2, 0.64, 1e-5, 1e-4, 1e-2, 1, 64, 640, 6.4e5];
  special.forEach((v, k) => { e[k] = v; e[n * n + k] = -v; });
  const x = features(e, n);
  assert.equal(x.length, n * n * 32);
  let worst = 0;
  for (let b = 0; b < 4; b++)
    for (let p = 0; p < n * n; p++) {
      const v = e[b * n * n + p], ok = Number.isFinite(v);
      for (let k = 0; k < 8; k++) {
        const got = x[p * 32 + k * 4 + b];
        const want = ok ? Math.fround(Math.sign(v) * Math.asinh(Math.abs(v) / KNEES[k])) : 0;
        if (want === 0) { assert.equal(got, 0, `asinh(${v} / ${KNEES[k]})`); continue; }
        const rel = Math.abs(got - want) / Math.abs(want);
        assert.ok(rel <= 1.2e-7, `asinh(${v} / ${KNEES[k]}): ${got} vs ${want}`);
        worst = Math.max(worst, rel);
      }
    }
}

// CPU threads: half the cores, at most 4, one without cross-origin isolation, or ?threads=N.
for (const [hwc, isolated, threads, want] of [[8, true, 0, 4], [4, true, 0, 2], [16, true, 0, 4], [2, true, 0, 1],
                                              [8, false, 0, 1], [8, true, 6, 6]]) {
  const w = modelWorker({ hwc, isolated });
  w.send({ type: "init", B, M, base: "http://polish.test/", modelFile: "m.onnx", selftestFile: "s.bin",
           ortDist: "x/", forceCpu: true, threads });
  w.send({ type: "load" });
  await settle();
  const m = w.posted.find((p) => p.type === "model");
  assert.ok(m, JSON.stringify(w.posted));
  assert.equal(m.provider, `CPU (${want} thread${want > 1 ? "s" : ""})`, `${hwc} cores, isolated ${isolated}, ?threads=${threads}`);
}

// Runs: none while paused for a gesture; cancel answers; SR cropped to (4, 2B, 2B),
// NaN where the block's LR pixel is. (B = 20 here: N must differ from the self-test's 24.)
{
  const B = 20, N = B + 2 * M;
  const w = modelWorker();
  w.send({ type: "init", B, M, base: "http://polish.test/", modelFile: "m.onnx", selftestFile: "s.bin", ortDist: "x/", forceCpu: true });
  w.send({ type: "load" });
  await settle();
  w.send({ type: "gesture", on: true });
  const e = () => { const a = new Float32Array(4 * N * N).fill(30); a[2 * N * N + (M + 3) * N + (M + 5)] = NaN; return a; };
  w.send({ type: "run", key: "a", e: e() });
  w.send({ type: "run", key: "b", e: e() });
  await settle();
  assert.equal(w.blockRuns.length, 0, "no run while paused");
  w.send({ type: "cancel", key: "b" });
  assert.ok(w.posted.some((p) => p.type === "cancelled" && p.key === "b"));
  w.send({ type: "cancel", key: "zz" });
  assert.ok(!w.posted.some((p) => p.type === "cancelled" && p.key === "zz"), "nothing to cancel: no answer");
  w.send({ type: "gesture", on: false });
  await settle();
  assert.equal(w.blockRuns.length, 1);
  const res = w.posted.filter((p) => p.type === "result");
  assert.deepEqual(res.map((r) => r.key), ["a"]);
  const sr = res[0].sr, s = 2 * B;
  assert.equal(sr.length, 4 * s * s);
  const nan = [];
  sr.forEach((v, i) => { if (v !== v) nan.push(i); else assert.equal(v, 7); });
  // LR pixel (row 3, col 5) of band 2 → its 2×2 SR pixels.
  assert.deepEqual(nan, [6, 7].flatMap((r) => [10, 11].map((c) => 2 * s * s + r * s + c)));
  assert.ok(res[0].ms >= 0);
}

console.log("viewer workers: ok");
