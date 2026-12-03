// Performance scenarios for the POLISH viewer: a real browser (Playwright's Chromium)
// on a phone or desktop profile drives the page with scripted touch gestures and
// measures how smoothly it moves and how fast blocks appear.
//
//   node scenarios.mjs --url http://127.0.0.1:9200/ [--profile phone|desktop] [--ep wasm|auto]
//        [--cpu 1] [--deps DIR] [--only open,pan-loading,...] [--json out.json] [--trace out.json]
//
// run.py starts the synthetic bucket (sky_bucket.py) and the cutout server and runs
// this; see README.md. --deps: a folder whose node_modules holds onnxruntime-web and
// aladin-lite at the page's versions, served in place of cdn.jsdelivr.net (for
// machines without access to it). --ep: the model on the CPU (WebAssembly, the default:
// a machine without a GPU only has a software WebGPU, far slower than any phone's) or
// whatever the page picks (auto).
//
// Measured over each gesture: frame intervals on the page thread (requestAnimationFrame;
// a dropped frame is one over 1.5 refresh periods), long tasks, the time spent in
// animation-frame callbacks (the page's draw), and the slowest input event. After a
// gesture into new sky: the time until every block in view shows Euclid, and POLISH.

import { existsSync, readFileSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { join } from "node:path";

// CommonJS resolution: finds a local or global (NODE_PATH) install of Playwright.
const { chromium, devices } = createRequire(import.meta.url)("playwright");

const args = Object.fromEntries(process.argv.slice(2).reduce((acc, a, i, all) => {
  if (a.startsWith("--")) acc.push([a.slice(2), all[i + 1] && !all[i + 1].startsWith("--") ? all[i + 1] : "1"]);
  return acc;
}, []));
const BASE = args.url || "http://127.0.0.1:9200/";
const EP = args.ep || "wasm";
const URL_ = EP === "auto" ? BASE : `${BASE}${BASE.includes("?") ? "&" : "?"}ep=${EP}`;
const PROFILE = args.profile || "phone";
const CPU = +(args.cpu || 1);
const ONLY = args.only ? args.only.split(",") : null;
const TIMEOUT = +(args.timeout || 180) * 1000;

// Galaxy S23 Ultra, Chrome at the default FHD+ resolution (1080 px wide: 384 CSS px).
const PROFILES = {
  phone: { ...devices["Galaxy S24"], viewport: { width: 384, height: 824 }, deviceScaleFactor: 2.8125,
           userAgent: devices["Galaxy S24"].userAgent.replace(/SM-S\w+/, "SM-S918B") },
  desktop: { viewport: { width: 1440, height: 900 }, deviceScaleFactor: 2, hasTouch: true },
};

// ───────────────────────────── metrics inside the page ─────────────────────────────
const COLLECT = () => {
  const p = (window.__perf = { frames: [], cb: [], longtasks: [], events: [] });
  // Every animation frame's timestamp, and how long the page's own frame callbacks take.
  const raf = window.requestAnimationFrame.bind(window);
  window.requestAnimationFrame = (fn) => raf((t) => {
    const t0 = performance.now();
    try { fn(t); } finally { p.cb.push([t0, performance.now() - t0]); }
  });
  const loop = (t) => { p.frames.push(t); raf(loop); };
  raf(loop);
  try {
    new PerformanceObserver((l) => { for (const e of l.getEntries()) p.longtasks.push([e.startTime, e.duration]); })
      .observe({ type: "longtask", buffered: true });
  } catch { /* not supported */ }
  try {
    new PerformanceObserver((l) => { for (const e of l.getEntries()) p.events.push([e.startTime, e.duration, e.name]); })
      .observe({ type: "event", durationThreshold: 16, buffered: true });
  } catch { /* not supported */ }
};

// ─────────────────────────────────── helpers ───────────────────────────────────
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const pct = (xs, q) => (xs.length ? [...xs].sort((a, b) => a - b)[Math.min(xs.length - 1, Math.floor(q * xs.length))] : 0);
const round = (x, d = 1) => Math.round(x * 10 ** d) / 10 ** d;

async function now(page) { return page.evaluate(() => performance.now()); }

// What happened on the page thread between t0 and t1 (performance.now() times).
async function window_(page, t0, t1) {
  const p = await page.evaluate(() => window.__perf);
  const frames = p.frames.filter((t) => t >= t0 && t <= t1);
  const iv = frames.slice(1).map((t, k) => t - frames[k]);
  const period = pct(iv, 0.1) || 16.7;          // the display's refresh period
  const inWin = ([s, d]) => s + d >= t0 && s <= t1;
  const lt = p.longtasks.filter(inWin), cb = p.cb.filter(inWin), ev = p.events.filter(inWin);
  const span = (t1 - t0) / 1000;
  return {
    seconds: round(span, 2),
    fps: round(iv.length / span),
    frame_p50_ms: round(pct(iv, 0.5)), frame_p95_ms: round(pct(iv, 0.95)), frame_max_ms: round(Math.max(0, ...iv)),
    dropped_pct: round(100 * iv.filter((d) => d > 1.5 * period).length / Math.max(1, iv.length)),
    longtask_ms: round(lt.reduce((s, [, d]) => s + d, 0)), longtask_max_ms: round(Math.max(0, ...lt.map(([, d]) => d))),
    draw_p95_ms: round(pct(cb.map(([, d]) => d), 0.95), 2), draw_max_ms: round(Math.max(0, ...cb.map(([, d]) => d)), 2),
    event_max_ms: round(Math.max(0, ...ev.map(([, d]) => d))),
  };
}

// The blocks in view: how many, and how many show Euclid / POLISH.
async function viewState(page) {
  return page.evaluate(() => {
    const p = window.polish;
    if (!p || p.state.view !== "detail" || !p.state.tile) return { view: p ? p.state.view : "none", n: 0, lr: 0, sr: 0, err: 0 };
    const v = p.inView();
    return { view: "detail", n: v.length, lr: v.filter((b) => b.bmp.lr).length, sr: v.filter((b) => b.bmp.sr).length,
             err: v.filter((b) => b.state === "error").length, provider: p.provider() };
  });
}

async function waitFor(page, what, test, timeout = TIMEOUT) {
  const t0 = Date.now();
  for (;;) {
    const s = await viewState(page);
    if (test(s)) return (Date.now() - t0) / 1000;
    if (Date.now() - t0 > timeout) throw new Error(`timed out waiting for ${what}: ${JSON.stringify(s)}`);
    await sleep(50);
  }
}
const allEuclid = (s) => s.n > 0 && s.lr + s.err >= s.n;
const allPolish = (s) => s.n > 0 && s.sr + s.err >= s.n;

// Touch gestures through the DevTools protocol (real touch → pointer events), at 60 Hz.
async function gesture(cdp, tracks, ms) {
  // tracks: one [x0, y0, x1, y1] per finger
  const at = (f) => tracks.map(([x0, y0, x1, y1], id) => ({ x: x0 + (x1 - x0) * f, y: y0 + (y1 - y0) * f, id }));
  await cdp.send("Input.dispatchTouchEvent", { type: "touchStart", touchPoints: at(0) });
  const steps = Math.max(2, Math.round(ms / 16.7)), t0 = Date.now();
  for (let k = 1; k <= steps; k++) {
    const wait = t0 + (k * ms) / steps - Date.now();
    if (wait > 0) await sleep(wait);
    await cdp.send("Input.dispatchTouchEvent", { type: "touchMove", touchPoints: at(k / steps) });
  }
  await cdp.send("Input.dispatchTouchEvent", { type: "touchEnd", touchPoints: [] });
}

const drag = (cdp, x0, y0, dx, dy, ms) => gesture(cdp, [[x0, y0, x0 + dx, y0 + dy]], ms);

// ─────────────────────────────────── scenarios ───────────────────────────────────
// Each gets a fresh page at the home view (NGC 6621, DR1) and returns its metrics.
const SCENARIOS = {
  // Opening the page: the first Euclid block, all of Euclid in view, all of POLISH.
  async open(page) {
    const first = await waitFor(page, "first Euclid block", (s) => s.lr > 0);
    const euclid = await waitFor(page, "Euclid in view", allEuclid);
    const polish = await waitFor(page, "POLISH in view", allPolish);
    const s = await viewState(page);
    return { blocks_in_view: s.n, provider: s.provider, first_euclid_s: round(first, 2),
             all_euclid_s: round(first + euclid, 2), all_polish_s: round(first + euclid + polish, 2) };
  },

  // Panning around while the page is still fetching and running the model.
  async "pan-loading"(page, cdp, vp) {
    await waitFor(page, "first Euclid block", (s) => s.lr > 0);
    const t0 = await now(page);
    const d = Math.round(vp.width * 0.6), cx = vp.width / 2, cy = vp.height / 2;
    for (const [dx, dy] of [[-d, 0], [0, -d], [d, 0], [0, d], [-d, 0], [0, -d], [d, 0], [0, d]]) {
      await drag(cdp, cx - dx / 2, cy - dy / 2, dx, dy, 500);
      await sleep(150);
    }
    return window_(page, t0, await now(page));
  },

  // Panning within sky that is already loaded (the view and the ring around it).
  async "pan-settled"(page, cdp, vp) {
    await waitFor(page, "POLISH in view", allPolish);
    await sleep(8000);                                // the ring around the view, too
    const t0 = await now(page);
    const d = Math.round(Math.min(vp.width, vp.height) * 0.3), cx = vp.width / 2, cy = vp.height / 2;
    for (const [dx, dy] of [[-d, 0], [d, 0], [0, -d], [0, d], [d, 0], [-d, 0], [0, d], [0, -d]]) {
      await drag(cdp, cx - dx / 2, cy - dy / 2, dx, dy, 400);
      await sleep(100);
    }
    return window_(page, t0, await now(page));
  },

  // Two-finger zoom in ×2 and back out, twice.
  async pinch(page, cdp, vp) {
    await waitFor(page, "POLISH in view", allPolish);
    const t0 = await now(page);
    const cx = vp.width / 2, cy = vp.height / 2, r = Math.min(vp.width, vp.height) * 0.15;
    for (let k = 0; k < 2; k++) {
      await gesture(cdp, [[cx - r, cy, cx - 2 * r, cy], [cx + r, cy, cx + 2 * r, cy]], 600);
      await sleep(150);
      await gesture(cdp, [[cx - 2 * r, cy, cx - r, cy], [cx + 2 * r, cy, cx + r, cy]], 600);
      await sleep(150);
    }
    return window_(page, t0, await now(page));
  },

  // Long swipes into new sky, then the wait for it: Euclid, then POLISH, in view.
  async explore(page, cdp, vp) {
    await waitFor(page, "POLISH in view", allPolish);
    const t0 = await now(page);
    const d = Math.round(vp.width * 0.8), cy = vp.height / 2;
    for (let k = 0; k < 4; k++) { await drag(cdp, vp.width * 0.9, cy, -d, 0, 350); await sleep(80); }
    const t1 = await now(page);
    const moving = await window_(page, t0, t1);
    const euclid = await waitFor(page, "Euclid in the new view", allEuclid);
    const t2 = await now(page);
    const polish = await waitFor(page, "POLISH in the new view", allPolish);
    const loading = await window_(page, t1, await now(page));
    return { ...moving, then_all_euclid_s: round(euclid, 2), then_all_polish_s: round(euclid + polish, 2),
             loading_fps: loading.fps, loading_dropped_pct: loading.dropped_pct, loading_longtask_ms: loading.longtask_ms,
             euclid_wait_frame_p95_ms: (await window_(page, t1, t2)).frame_p95_ms };
  },
};

// ───────────────────────────────────── run ─────────────────────────────────────
async function routeDeps(ctx, deps) {
  const types = { js: "text/javascript", mjs: "text/javascript", wasm: "application/wasm", json: "application/json", css: "text/css" };
  await ctx.route(/^https:\/\/cdn\.jsdelivr\.net\/npm\/(onnxruntime-web|aladin-lite)@[^/]+\/(.*)$/, (route) => {
    const [, pkg, rest] = route.request().url().match(/npm\/(onnxruntime-web|aladin-lite)@[^/]+\/([^?#]*)/);
    const file = join(deps, "node_modules", pkg, rest);
    if (!existsSync(file)) return route.fulfill({ status: 404 });
    route.fulfill({ status: 200, body: readFileSync(file),
                    headers: { "content-type": types[file.split(".").pop()] || "application/octet-stream",
                               "access-control-allow-origin": "*", "cross-origin-resource-policy": "cross-origin" } });
  });
}

async function main() {
  const browser = await chromium.launch();
  const results = { profile: PROFILE, cpu_throttle: CPU, ep: EP, url: URL_, scenarios: {} };
  const profile = PROFILES[PROFILE];
  for (const [name, run] of Object.entries(SCENARIOS)) {
    if (ONLY && !ONLY.includes(name)) continue;
    const ctx = await browser.newContext(profile);
    if (args.deps) await routeDeps(ctx, args.deps);
    // The map's sky surveys and other outside hosts: refused quickly instead of left hanging.
    await ctx.route((u) => !u.href.startsWith(new URL(URL_).origin) && !u.href.startsWith("https://cdn.jsdelivr.net/"),
                    (route) => route.abort());
    await ctx.addInitScript(COLLECT);
    const page = await ctx.newPage();
    // Each distinct page error once, except the map's sky surveys (their hosts are refused
    // above, so the map reports them missing; the POLISH view does not use them).
    const seen = new Set();
    page.on("pageerror", (e) => {
      const msg = String(e.message).split("\n")[0];
      if (/HiPS|CDS ID/.test(msg)) return;
      if (!seen.has(msg)) { seen.add(msg); console.error(`[${name}] page error: ${msg}`); }
    });
    const cdp = await ctx.newCDPSession(page);
    if (CPU > 1) await cdp.send("Emulation.setCPUThrottlingRate", { rate: CPU });
    if (args.trace && name === (ONLY || [name])[0]) await browser.startTracing(page, { path: args.trace, screenshots: false });
    const t = Date.now();
    try {
      await page.goto(URL_);
      results.scenarios[name] = await run(page, cdp, profile.viewport);
    } catch (e) {
      results.scenarios[name] = { error: String(e.message || e) };
    }
    if (args.trace && name === (ONLY || [name])[0]) await browser.stopTracing();
    results.scenarios[name].wall_s = round((Date.now() - t) / 1000);
    console.log(`${name}: ${JSON.stringify(results.scenarios[name])}`);
    await ctx.close();
  }
  await browser.close();
  if (args.json) writeFileSync(args.json, JSON.stringify(results, null, 2));
}

main().catch((e) => { console.error(e); process.exit(1); });
