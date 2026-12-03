// Node test of the spectrum panel's photometry (services/cutout/static/sed.js), run by
// tests/test_viewer_sed.py: `node tests/viewer_sed.test.mjs`.
//
// Synthetic Euclid windows with Gaussian PSFs (pixel-integrated), for which the exact
// matching kernel is a Gaussian of σ² = σ_H² − σ_b²: sources of known magnitudes in
// white or correlated noise, and the POLISH side as the true 0.05″ sky. The real
// ePSF kernels' accuracy is checked separately by scripts/viewer_sed_kernels.py.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

const src = readFileSync(new URL("../services/cutout/static/sed.js", import.meta.url), "utf8");
const sandbox = {};
new Function("self", "module", src)(sandbox, undefined);
const SED = sandbox.SED;

const ZP = { VIS: 34.29662776165843, Y_E: 31.396441190651323, J_E: 31.616441190651326, H_E: 31.566441190651325 };
const BANDS = ["VIS", "Y_E", "J_E", "H_E"];
const FWHM = { VIS: 0.17, Y_E: 0.36, J_E: 0.38, H_E: 0.41 };          // ″
const NOISE = { VIS: 21.7, Y_E: 2.6, J_E: 2.8, H_E: 2.7 };              // e⁻ per 0.1″ pixel
const sigPx = (b, pix) => FWHM[b] / 2.3548 / pix;
const N = 256, NS = 256;

// Seeded normal deviates.
let seed = 12345;
const rand = () => ((seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648);
const gauss = () => Math.sqrt(-2 * Math.log(rand() + 1e-12)) * Math.cos(2 * Math.PI * rand());

function erf(x) {             // Abramowitz–Stegun 7.1.26 (|error| < 1.5e-7)
  const s = Math.sign(x); x = Math.abs(x);
  const t = 1 / (1 + 0.3275911 * x);
  return s * (1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x));
}
// Fraction of a unit Gaussian (σ px, centre c) falling in pixel [i, i+1).
const cell = (i, c, s) => 0.5 * (erf((i + 1 - c) / (Math.SQRT2 * s)) - erf((i - c) / (Math.SQRT2 * s)));

// A source: point (re = 0) or exponential disk (half-light radius re ″), at (u, v) LR px.
// LR band b: profile ⊛ Gaussian PSF, pixel-integrated; returns e⁻ per pixel, total = flux.
function render(img, n, pix, u, v, flux, s, re) {
  if (!re) {
    const r = Math.ceil(6 * s) + 2, x0 = Math.floor(u) - r, y0 = Math.floor(v) - r;
    for (let y = y0; y <= y0 + 2 * r; y++) {
      const fy = cell(y, v, s);
      for (let x = x0; x <= x0 + 2 * r; x++) img[y * n + x] += flux * fy * cell(x, u, s);
    }
    return;
  }
  // Disk: sum of point sources on a fine grid (1/4 pixel), each blurred by the PSF.
  const h = re / 1.678 / pix, R = Math.ceil(8 * h), st = 0.25;
  let wsum = 0;
  const pts = [];
  for (let dy = -R; dy <= R; dy += st)
    for (let dx = -R; dx <= R; dx += st) {
      const w = Math.exp(-Math.hypot(dx, dy) / h);
      pts.push([dx, dy, w]); wsum += w;
    }
  for (const [dx, dy, w] of pts) render(img, n, pix, u + dx, v + dy, flux * w / wsum, s, 0);
}
const fluxOf = (b, m) => 10 ** (0.4 * (ZP[b] - m));

// Kernels for Gaussian PSFs: VIS/Y/J → H (point-sampled Gaussians, sum 1), H's PSF at
// 0.05″, and H's encircled energy in the LR convention (pixel-integrated Gaussian).
function gaussKernel(s, side) {
  const k = new Float32Array(side * side), h = side >> 1;
  let t = 0;
  for (let y = 0; y < side; y++) for (let x = 0; x < side; x++) t += (k[y * side + x] = Math.exp(-((x - h) ** 2 + (y - h) ** 2) / (2 * s * s)));
  for (let i = 0; i < k.length; i++) k[i] /= t;
  return k;
}
function pixelKernel(s, side) {           // pixel-integrated: right for a sub-pixel σ
  const k = new Float32Array(side * side), h = side >> 1;
  for (let y = 0; y < side; y++) for (let x = 0; x < side; x++) k[y * side + x] = cell(y, h + 0.5, s) * cell(x, h + 0.5, s);
  return k;
}
const K = { side: 51, hrSide: 101, kernels: {}, ee_r: [], ee_h: [] };
for (const b of ["VIS", "Y_E", "J_E"]) {
  const s = Math.sqrt(sigPx("H_E", 0.1) ** 2 - sigPx(b, 0.1) ** 2);
  K.kernels[b] = s < 1.2 ? pixelKernel(s, 51) : gaussKernel(s, 51);
}
K.psfHr = pixelKernel(sigPx("H_E", 0.05), 101);
{
  const img = new Float64Array(N * N);
  render(img, N, 0.1, 128.5, 128.5, 1, sigPx("H_E", 0.1), 0);
  for (let r = 0.1; r <= 3.0001; r += 0.05) {
    K.ee_r.push(+r.toFixed(3));
    let s = 0;
    for (const { q, w } of SED.aperture(128.5, 128.5, r / 0.1, N, 0)) s += w * img[q];
    K.ee_h.push(s);
  }
}

// Each band's light within 3″ (the panel's magnitudes are a point source's within 3″).
K.ee3 = {};
for (const b of BANDS) {
  const img = new Float64Array(N * N);
  render(img, N, 0.1, 128.5, 128.5, 1, sigPx(b, 0.1), 0);
  let s = 0;
  for (const { q, w } of SED.aperture(128.5, 128.5, 30, N, 0)) s += w * img[q];
  K.ee3[b] = s;
}
const in3 = (b, m) => m - 2.5 * Math.log10(K.ee3[b]);     // a star's magnitude within 3″

// A 4-band Euclid window: sources + noise (white, or 3×3-box correlated at the same σ).
function scene(sources, { correlated = false, noise = 1 } = {}) {
  const lr = new Float32Array(4 * N * N);
  BANDS.forEach((b, i) => {
    const img = new Float64Array(N * N);
    for (const S of sources) render(img, N, 0.1, S.u, S.v, fluxOf(b, S.mag[i]), sigPx(b, 0.1), S.re || 0);
    const nz = new Float64Array(N * N);
    for (let q = 0; q < N * N; q++) nz[q] = gauss();
    for (let y = 0; y < N; y++)
      for (let x = 0; x < N; x++) {
        let v = nz[y * N + x];
        if (correlated) {
          v = 0;
          for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) v += nz[((y + dy + N) % N) * N + ((x + dx + N) % N)];
          v /= 3;                                          // σ of a 3×3 mean of 9 is 1/3: back to 1
        }
        lr[i * N * N + y * N + x] = img[y * N + x] + noise * NOISE[b] * v;
      }
  });
  return lr;
}
// POLISH: the true sky at 0.05″ (a point is a tiny Gaussian), no noise.
function polishScene(sources, ox, oy) {
  const sr = new Float32Array(4 * NS * NS);
  BANDS.forEach((b, i) => {
    const img = new Float64Array(NS * NS);
    for (const S of sources) render(img, NS, 0.05, 2 * S.u - ox, 2 * S.v - oy, fluxOf(b, S.mag[i]), 0.3, S.re ? S.re / 0.5 * 0.5 : 0);
    for (let q = 0; q < NS * NS; q++) sr[i * NS * NS + q] = img[q];
  });
  return sr;
}

let failures = 0;
const check = (ok, msg) => { if (!ok) { failures++; console.error("FAIL " + msg); } };
const fmt = (x) => (x == null ? "—" : x.toFixed(3));

// 1. A bright isolated star: magnitudes and colours to 0.01, snapped onto it, r = 0.4″.
{
  const mags = [20.0, 19.6, 19.4, 19.3];
  const S = { u: 128.3, v: 127.8, mag: mags };
  const t0 = performance.now();
  const r = SED.measureEuclid(scene([S]), N, 130.2, 129.4, K, ZP);
  const ms = performance.now() - t0;
  check(Math.hypot(r.u - S.u, r.v - S.v) < 0.15, `star: centre ${r.u.toFixed(2)},${r.v.toFixed(2)} vs ${S.u},${S.v}`);
  check(r.radius === 0.4, `star: radius ${r.radius}`);
  r.bands.forEach((b, i) => check(Math.abs(b.mag - in3(BANDS[i], mags[i])) < 0.01, `star ${b.band}: ${fmt(b.mag)} vs ${mags[i]}`));
  console.log(`star: ${r.bands.map((b) => `${b.band} ${fmt(b.mag)}±${fmt(b.magErr)}`).join("  ")}  r=${r.radius}″  ${ms.toFixed(0)} ms, ${r.nEmpty} empty apertures`);
  const sr = polishScene([S], 2 * 128 - 128, 2 * 128 - 128);
  const t1 = performance.now();
  const p = SED.measurePolish(sr, NS, 2 * r.u - 128, 2 * r.v - 128, r.radius, K, ZP);
  console.log(`  POLISH (true sky): ${p.map((b) => `${b.band} ${fmt(b.mag)}`).join("  ")}  ${(performance.now() - t1).toFixed(0)} ms`);
  p.forEach((b, i) => check(Math.abs(b.mag - in3(BANDS[i], mags[i])) < 0.01, `star POLISH ${b.band}: ${fmt(b.mag)} vs ${mags[i]}`));
}

// 2. Errors are honest: faint stars (S/N ~10 in H) in correlated noise; pulls ~N(0, 1).
for (const correlated of [false, true]) {
  const mags = [24.2, 23.9, 23.7, 23.6], pulls = BANDS.map(() => []);
  for (let k = 0; k < 60; k++) {
    const S = { u: 128.5 + 0.37 * (k % 3), v: 128.5 - 0.29 * (k % 4), mag: mags };
    const r = SED.measureEuclid(scene([S], { correlated }), N, S.u, S.v, K, ZP, { radius: 0.5 });
    r.bands.forEach((b, i) => pulls[i].push((b.flux / r.ee - fluxOf(BANDS[i], mags[i])) / (b.err / r.ee)));   // fluxes: no 3″ factor
  }
  pulls.forEach((p, i) => {
    const m = p.reduce((a, c) => a + c, 0) / p.length, sd = Math.sqrt(p.reduce((a, c) => a + (c - m) ** 2, 0) / (p.length - 1));
    console.log(`${correlated ? "correlated" : "white"} noise ${BANDS[i]}: pull mean ${m.toFixed(2)} sd ${sd.toFixed(2)}`);
    check(Math.abs(m) < 0.6 && sd > 0.6 && sd < 1.5, `${correlated ? "correlated" : "white"} pulls ${BANDS[i]}: mean ${m.toFixed(2)} sd ${sd.toFixed(2)}`);
  });
}

// 3. An extended galaxy (exponential, r_e 0.5″): colours exact (same profile in every
// band), the radius about 2 r_e, and POLISH equal to Euclid.
{
  const mags = [21.0, 20.3, 20.0, 19.8];
  const S = { u: 128.5, v: 128.5, mag: mags, re: 0.5 };
  const r = SED.measureEuclid(scene([S], { noise: 0.2 }), N, 128.5, 128.5, K, ZP);
  const col = (i) => r.bands[i].mag - r.bands[3].mag;
  const dcol = (i) => mags[i] - mags[3] - 2.5 * Math.log10(K.ee3[BANDS[i]] / K.ee3.H_E);
  [0, 1, 2].forEach((i) => check(Math.abs(col(i) - dcol(i)) < 0.01, `disk ${BANDS[i]}−H ${fmt(col(i))} vs ${dcol(i).toFixed(3)}`));
  check(r.radius >= 0.85 && r.radius <= 1.2, `disk radius ${r.radius}`);
  const sr = polishScene([S], 128, 128);
  const p = SED.measurePolish(sr, NS, 2 * r.u - 128, 2 * r.v - 128, r.radius, K, ZP);
  p.forEach((b, i) => check(Math.abs(b.mag - r.bands[i].mag) < 0.02, `disk POLISH ${b.band} ${fmt(b.mag)} vs Euclid ${fmt(r.bands[i].mag)}`));
  console.log(`disk: r=${r.radius}″ Euclid ${r.bands.map((b) => fmt(b.mag)).join(" ")} | POLISH ${p.map((b) => fmt(b.mag)).join(" ")}`);
}

// 4. Blank pixels in Y inside the aperture: Y is left out, the others are not.
{
  const S = { u: 128.5, v: 128.5, mag: [21, 20.8, 20.7, 20.6] };
  const lr = scene([S]);
  for (let x = 129; x < 132; x++) lr[1 * N * N + 128 * N + x] = 0;
  const r = SED.measureEuclid(lr, N, 128.5, 128.5, K, ZP);
  check(r.bands[1].blank && r.bands[1].mag == null, "blank Y should be left out");
  check(!r.bands[0].blank && !r.bands[2].blank && !r.bands[3].blank, "other bands should stay");
}

// 5. Nothing there in VIS (a VIS dropout): an upper limit, no magnitude.
{
  const S = { u: 128.5, v: 128.5, mag: [99, 21.5, 21.2, 21.0] };
  const r = SED.measureEuclid(scene([S]), N, 128.5, 128.5, K, ZP, { radius: 0.5 });
  check(r.bands[0].mag == null && r.bands[0].limit > 25, `dropout VIS: mag ${r.bands[0].mag} limit ${fmt(r.bands[0].limit)}`);
  check(Math.abs(r.bands[3].mag - in3("H_E", 21.0)) < 0.03, `dropout H ${fmt(r.bands[3].mag)}`);
  console.log(`dropout: VIS > ${fmt(r.bands[0].limit)} (2σ), H ${fmt(r.bands[3].mag)}`);
}

// 6. Without matching, a 0.4″ VIS−H would be far too blue; matched it is right: guard
// against the kernels being skipped (a flat-spectrum star must give VIS−H = 0).
{
  const S = { u: 128.5, v: 128.5, mag: [20, 20, 20, 20] };
  const r = SED.measureEuclid(scene([S], { noise: 0.1 }), N, 128.5, 128.5, K, ZP, { radius: 0.4 });
  const want = 2.5 * Math.log10(K.ee3.H_E / K.ee3.VIS);    // flat spectrum, within 3″
  check(Math.abs(r.bands[0].mag - r.bands[3].mag - want) < 0.01, `flat star VIS−H ${fmt(r.bands[0].mag - r.bands[3].mag)} vs ${want.toFixed(3)}`);
}

assert.equal(failures, 0, `${failures} failure(s)`);
console.log("all passed");
