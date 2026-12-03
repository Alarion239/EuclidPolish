// Four-band photometry for the viewer's spectrum panel. Loaded by blocks_worker.js
// (importScripts) and by tests/sed_photometry.test.mjs (node); no DOM, no state
// beyond cached kernel transforms.
//
// What is measured. The VIS, Y, J and H magnitudes of the source at a point, in one
// circular aperture, at H's resolution:
//   * Euclid: VIS, Y and J are convolved with kernels that turn their PSFs into H's
//     (sed_kernels.json, scripts/viewer_sed_kernels.py); H is used as it is. NISP's
//     PSF is ~2.5× wider than VIS's, so without this a point source puts 82% of its
//     VIS light but 39% of its H light in a 0.3″ aperture and every colour comes out
//     ~0.8 mag too blue. Matched, every band puts the same share in the aperture, so
//     the colours are right for any source shape.
//   * POLISH: its 0.05″ output (deconvolved sky) is convolved with H's own PSF and
//     measured in the same aperture, so the two are the same quantity: a gap between
//     them is the model's doing, not the method's.
// Both are corrected as for a point source to the light within 3″ in each band,
// × EE_band(3″) / EE_H(r) (sed_kernels.json): for a star, its magnitude within 3″ (the
// PSFs' far wings beyond, 3–11%, are uncertain; see scripts/viewer_sed_kernels.py); for
// an extended source, its light in the aperture at H's resolution, corrected the same way.
//
// Sky: local, each matched band's σ-clipped median in a ring 1–2″ outside the aperture
// (a source on a galaxy's halo is measured above the halo; H's PSF puts <1% of a
// source's light there). Errors (Euclid only): the scatter of the same aperture, with
// its own ring, on empty sky across the window (median absolute deviation), so
// correlated noise, the matching kernel and the local sky are counted as they are,
// plus 0.02 mag for the PSF's variation over the sky
// (the viewer matches with the mean PSF; scripts/viewer_sed_kernels.py measured
// ≤0.02 mag at the 90th percentile for apertures from 0.4″). POLISH has no error
// bars: the model gives no uncertainty.
//
// Coordinates: in a window, pixel i spans [i, i+1); the SR (0.05″) grid is twice the
// LR (0.1″) grid. Arrays are band-major (VIS, Y_E, J_E, H_E), rows along +y.
(function (root) {
  "use strict";

  const BANDS = ["VIS", "Y_E", "J_E", "H_E"];
  const LR_ARCSEC = 0.1;
  const R_MIN = 0.4, R_MAX = 2.0;        // aperture radius limits (″)
  const SYS_MAG = 0.02;                  // PSF variation over the sky (see above)
  const SUB = 5;                         // aperture sub-sampling per pixel side
  const SNAP_PX = 3;                     // a source's peak is looked for within 0.3″
  const EXCLUDE_ARCSEC = 1.5;            // empty apertures keep this far beyond the aperture
  const RING_IN = 1.0, RING_OUT = 2.0;   // local sky ring, ″ beyond the aperture's edge
  const MAX_EMPTY = 200;
  const MIN_EMPTY = 12;                  // fewer empty apertures than this: error from the pixel σ

  // ─────────────────────────────── FFT (radix 2) ───────────────────────────────
  const plans = new Map();
  function plan(n) {
    let p = plans.get(n);
    if (p) return p;
    const bits = Math.log2(n), rev = new Uint32Array(n), cos = new Float64Array(n / 2), sin = new Float64Array(n / 2);
    if (bits % 1) throw new Error(`FFT size ${n} is not a power of 2`);
    for (let i = 0; i < n; i++) { let r = 0; for (let b = 0; b < bits; b++) r |= ((i >> b) & 1) << (bits - 1 - b); rev[i] = r; }
    for (let i = 0; i < n / 2; i++) { cos[i] = Math.cos(2 * Math.PI * i / n); sin[i] = Math.sin(2 * Math.PI * i / n); }
    p = { rev, cos, sin, re: new Float64Array(n), im: new Float64Array(n) };
    plans.set(n, p);
    return p;
  }
  function fft1(re, im, n, inverse, p) {
    for (let i = 0; i < n; i++) {
      const j = p.rev[i];
      if (j > i) { let t = re[i]; re[i] = re[j]; re[j] = t; t = im[i]; im[i] = im[j]; im[j] = t; }
    }
    const s = inverse ? 1 : -1;
    for (let size = 2; size <= n; size <<= 1) {
      const half = size >> 1, step = n / size;
      for (let start = 0; start < n; start += size)
        for (let k = 0; k < half; k++) {
          const c = p.cos[k * step], w = s * p.sin[k * step];
          const a = start + k, b = a + half;
          const tr = re[b] * c - im[b] * w, ti = re[b] * w + im[b] * c;
          re[b] = re[a] - tr; im[b] = im[a] - ti; re[a] += tr; im[a] += ti;
        }
    }
  }
  // In-place 2-D transform of n×n (re, im); the inverse is scaled by 1/n².
  function fft2(re, im, n, inverse) {
    const p = plan(n), r = p.re, i = p.im;
    for (let y = 0; y < n; y++) {
      const o = y * n;
      for (let x = 0; x < n; x++) { r[x] = re[o + x]; i[x] = im[o + x]; }
      fft1(r, i, n, inverse, p);
      for (let x = 0; x < n; x++) { re[o + x] = r[x]; im[o + x] = i[x]; }
    }
    for (let x = 0; x < n; x++) {
      for (let y = 0; y < n; y++) { r[y] = re[y * n + x]; i[y] = im[y * n + x]; }
      fft1(r, i, n, inverse, p);
      for (let y = 0; y < n; y++) { re[y * n + x] = r[y]; im[y * n + x] = i[y]; }
    }
    if (inverse) { const k = 1 / (n * n); for (let q = 0; q < n * n; q++) { re[q] *= k; im[q] *= k; } }
  }
  // A centred (side×side, odd) kernel's transform on an n×n grid, its centre at (0, 0).
  const kernelCache = new Map();
  function kernelFft(name, k, side, n) {
    const key = `${name}:${n}`;
    let f = kernelCache.get(key);
    if (f) return f;
    const re = new Float64Array(n * n), im = new Float64Array(n * n), h = side >> 1;
    for (let y = 0; y < side; y++)
      for (let x = 0; x < side; x++) re[((y - h + n) % n) * n + ((x - h + n) % n)] = k[y * side + x];
    fft2(re, im, n, false);
    f = { re, im };
    kernelCache.set(key, f);
    return f;
  }
  // Circular convolution of an n×n image with a kernel transform: exact (as a linear
  // convolution) for pixels at least the kernel's half-side from the window's edges.
  function convolve(img, kf, n) {
    const re = Float64Array.from(img), im = new Float64Array(n * n);
    fft2(re, im, n, false);
    for (let q = 0; q < n * n; q++) {
      const a = re[q], b = im[q], c = kf.re[q], d = kf.im[q];
      re[q] = a * c - b * d; im[q] = a * d + b * c;
    }
    fft2(re, im, n, true);
    return re;
  }

  // ─────────────────────────────── helpers ───────────────────────────────
  function median(a) {           // sorts a copy-free typed array in place
    a.sort();
    const n = a.length;
    return n ? (n % 2 ? a[(n - 1) >> 1] : 0.5 * (a[n / 2 - 1] + a[n / 2])) : NaN;
  }
  // σ-clipped (3σ, 3 rounds) median and robust σ of img over the pixels where use[q].
  function clippedSky(img, use, n) {
    let vals = [];
    for (let q = 0; q < n * n; q++) if (use[q]) vals.push(img[q]);
    let med = NaN, sig = NaN;
    for (let it = 0; it < 3 && vals.length > 20; it++) {
      med = median(Float64Array.from(vals));
      sig = 1.4826 * median(Float64Array.from(vals, (v) => Math.abs(v - med)));
      if (!(sig > 0)) break;
      const kept = vals.filter((v) => Math.abs(v - med) <= 3 * sig);
      if (kept.length === vals.length) break;
      vals = kept;
    }
    return { sky: med, sigma: sig, n: vals.length };
  }
  // Pixels overlapping a circle of radius r (pixels) at (u, v): [{q, w}] with w the
  // fraction of the pixel inside (SUB×SUB samples), null if it leaves the window.
  function aperture(u, v, r, n, margin) {
    const out = [], x0 = Math.floor(u - r), x1 = Math.floor(u + r), y0 = Math.floor(v - r), y1 = Math.floor(v + r);
    if (x0 < margin || y0 < margin || x1 >= n - margin || y1 >= n - margin) return null;
    const r2 = r * r;
    for (let y = y0; y <= y1; y++)
      for (let x = x0; x <= x1; x++) {
        let inside = 0;
        for (let sy = 0; sy < SUB; sy++) {
          const dy = y + (sy + 0.5) / SUB - v;
          for (let sx = 0; sx < SUB; sx++) { const dx = x + (sx + 0.5) / SUB - u; if (dx * dx + dy * dy <= r2) inside++; }
        }
        if (inside) out.push({ q: y * n + x, w: inside / (SUB * SUB) });
      }
    return out;
  }
  const apSum = (img, ap, sky) => { let s = 0; for (const { q, w } of ap) s += w * (img[q] - sky); return s; };
  // σ-clipped median of img in the ring rin ≤ d < rout around (u, v), skipping skip[q].
  function ringSky(img, n, u, v, rin, rout, skip) {
    const vals = [];
    for (let y = Math.max(0, Math.floor(v - rout)); y <= Math.min(n - 1, Math.floor(v + rout)); y++)
      for (let x = Math.max(0, Math.floor(u - rout)); x <= Math.min(n - 1, Math.floor(u + rout)); x++) {
        const d = Math.hypot(x + 0.5 - u, y + 0.5 - v), q = y * n + x;
        if (d >= rin && d < rout && !(skip && skip[q])) vals.push(img[q]);
      }
    let a = Float64Array.from(vals);
    for (let it = 0; it < 3 && a.length > 20; it++) {
      const m = median(Float64Array.from(a)), sg = 1.4826 * median(a.map((x) => Math.abs(x - m)));
      const kept = a.filter((x) => Math.abs(x - m) <= 3 * sg);
      if (!(sg > 0) || kept.length === a.length) return m;
      a = kept;
    }
    return a.length ? median(a) : NaN;
  }
  function eeAt(tab, r) {        // linear interpolation of H's encircled energy
    const R = tab.ee_r, E = tab.ee_h;
    if (r <= R[0]) return E[0];
    for (let i = 1; i < R.length; i++) if (r <= R[i]) return E[i - 1] + (E[i] - E[i - 1]) * (r - R[i - 1]) / (R[i] - R[i - 1]);
    return E[E.length - 1];
  }
  function decodeKernels(json) {
    const f32 = (b64) => {
      const bin = typeof atob === "function" ? atob(b64) : Buffer.from(b64, "base64").toString("binary");
      const bytes = new Uint8Array(bin.length);
      for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
      return new Float32Array(bytes.buffer);
    };
    return { side: json.side, hrSide: json.hr_side, ee_r: json.ee_r, ee_h: json.ee_h, ee3: json.ee3,
             kernels: Object.fromEntries(Object.entries(json.kernels).map(([b, s]) => [b, f32(s)])),
             psfHr: f32(json.psf_h_hr) };
  }
  const mag = (zp, f) => zp - 2.5 * Math.log10(f);

  // ─────────────────────────────── Euclid ───────────────────────────────
  // lr: (4, n, n) e⁻ per 0.1″ pixel, NaN or exactly 0 where a band has no data (or the
  // window has no block). (u, v): the point asked for, window LR coordinates.
  // Returns the source centre (u, v), the aperture radius (″) and per band the matched
  // aperture flux, its error, and the AB magnitude (or a 2σ upper limit).
  function measureEuclid(lr, n, u, v, K, zp, opts) {
    opts = opts || {};
    const plane = n * n, kh = K.side >> 1;
    const native = [], blank = [];
    for (let b = 0; b < 4; b++) {
      const img = new Float64Array(plane), bl = new Uint8Array(plane);
      for (let q = 0; q < plane; q++) {
        const x = lr[b * plane + q];
        if (x === x && x !== 0) img[q] = x; else bl[q] = 1;
      }
      native.push(img); blank.push(bl);
    }
    // For the matching blur only, blank pixels take the mean of their non-blank
    // neighbours (5×5, grown inward over a few passes): a blank pixel just outside the
    // aperture then barely moves the matched flux. A band with a blank pixel touching
    // the aperture itself is left out (below); nothing inside it is ever filled.
    const filled = native.map((img, b) => {
      const out = Float64Array.from(img), bl = Uint8Array.from(blank[b]);
      for (let pass = 0; pass < 4; pass++) {
        const fix = [];
        for (let q = 0; q < plane; q++) {
          if (!bl[q]) continue;
          const x = q % n, y = (q / n) | 0;
          let s = 0, c = 0;
          for (let dy = -2; dy <= 2; dy++)
            for (let dx = -2; dx <= 2; dx++) {
              const xx = x + dx, yy = y + dy;
              if (xx >= 0 && yy >= 0 && xx < n && yy < n && !bl[yy * n + xx]) { s += out[yy * n + xx]; c++; }
            }
          if (c) fix.push([q, s / c]);
        }
        if (!fix.length) break;
        for (const [q, val] of fix) { out[q] = val; bl[q] = 0; }
      }
      return out;
    });
    // Pixels the matched images are valid at (a kernel half-side in from the edges).
    const interior = (q) => { const x = q % n, y = (q / n) | 0; return x >= kh && y >= kh && x < n - kh && y < n - kh; };

    // 1. Snap to the brightest VIS 3×3 within 0.3″, if it is a 5σ source, and centroid it.
    const visUse = new Uint8Array(plane);
    for (let q = 0; q < plane; q++) visUse[q] = !blank[0][q] && interior(q) ? 1 : 0;
    const vs = clippedSky(native[0], visUse, n);
    let cu = u, cv = v, snapped = false;
    {
      const ix = Math.floor(u), iy = Math.floor(v);
      let best = -Infinity, bx = ix, by = iy;
      for (let y = iy - SNAP_PX; y <= iy + SNAP_PX; y++)
        for (let x = ix - SNAP_PX; x <= ix + SNAP_PX; x++) {
          if ((x - ix) ** 2 + (y - iy) ** 2 > SNAP_PX * SNAP_PX || x < 1 || y < 1 || x >= n - 1 || y >= n - 1) continue;
          let s = 0;
          for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) s += native[0][(y + dy) * n + x + dx] - vs.sky;
          if (s > best) { best = s; bx = x; by = y; }
        }
      if (best > 5 * 3 * vs.sigma) {
        let sw = 0, sx = 0, sy = 0;
        for (let dy = -1; dy <= 1; dy++)
          for (let dx = -1; dx <= 1; dx++) {
            const w = Math.max(0, native[0][(by + dy) * n + bx + dx] - vs.sky);
            sw += w; sx += w * dx; sy += w * dy;
          }
        cu = bx + 0.5 + (sw > 0 ? sx / sw : 0); cv = by + 0.5 + (sw > 0 ? sy / sw : 0);
        snapped = true;
      }
    }

    // 2. Aperture radius: twice VIS's half-light radius (of the light within 2″, above
    // the local background: the median at 2–3″, so a star on a galaxy is a star), 0.4–2″.
    let rArc = opts.radius;
    if (!rArc) {
      const ring = [];
      for (let y = Math.floor(cv - 30); y <= Math.floor(cv + 30); y++)
        for (let x = Math.floor(cu - 30); x <= Math.floor(cu + 30); x++) {
          if (x < 0 || y < 0 || x >= n || y >= n || blank[0][y * n + x]) continue;
          const d = Math.hypot(x + 0.5 - cu, y + 0.5 - cv);
          if (d >= 20 && d < 30) ring.push(native[0][y * n + x]);
        }
      const local = ring.length > 20 ? median(Float64Array.from(ring)) : vs.sky;
      const maxPx = R_MAX / LR_ARCSEC, cog = new Float64Array(maxPx + 1);
      for (let y = Math.floor(cv - maxPx); y <= Math.floor(cv + maxPx); y++)
        for (let x = Math.floor(cu - maxPx); x <= Math.floor(cu + maxPx); x++) {
          if (x < 0 || y < 0 || x >= n || y >= n) continue;
          const d = Math.hypot(x + 0.5 - cu, y + 0.5 - cv);
          if (d < maxPx && !blank[0][y * n + x]) cog[Math.floor(d) + 1] += native[0][y * n + x] - local;
        }
      for (let i = 1; i <= maxPx; i++) cog[i] += cog[i - 1];
      const total = cog[maxPx];
      let r50 = R_MIN / 2;
      if (total > 0) {
        for (let i = 1; i <= maxPx; i++)
          if (cog[i] >= 0.5 * total) {
            const f = (0.5 * total - cog[i - 1]) / Math.max(1e-12, cog[i] - cog[i - 1]);
            r50 = (i - 1 + f) * LR_ARCSEC;
            break;
          }
      }
      rArc = Math.min(R_MAX, Math.max(R_MIN, Math.round(2 * r50 / 0.05) * 0.05));
    }
    const rPx = rArc / LR_ARCSEC;
    const ap = aperture(cu, cv, rPx, n, kh);
    if (!ap) return null;
    const ee = eeAt(K, rArc);

    // 3. Match VIS, Y, J to H.
    const matched = [0, 1, 2].map((b) => convolve(filled[b], kernelFft(BANDS[b], K.kernels[BANDS[b]], K.side, n), n));
    matched.push(filled[3]);

    // 4. Sky per band (outside the source), and a mask of every source in the window.
    const excl = rPx + EXCLUDE_ARCSEC / LR_ARCSEC;
    const skyUse = new Uint8Array(plane);
    for (let q = 0; q < plane; q++) {
      const x = q % n, y = (q / n) | 0;
      skyUse[q] = interior(q) && Math.hypot(x + 0.5 - cu, y + 0.5 - cv) > excl &&
        !blank[0][q] && !blank[1][q] && !blank[2][q] && !blank[3][q] ? 1 : 0;
    }
    const sky = matched.map((img) => clippedSky(img, skyUse, n));
    // Sources: the four bands' significance summed and 3×3-smoothed, above 4σ of
    // itself. (A per-pixel cut would also mask the sky's own high fluctuations, and
    // the empty apertures would then under-measure the noise.)
    const sig = new Float64Array(plane), det = new Float64Array(plane);
    for (let q = 0; q < plane; q++) {
      let s = 0;
      for (let b = 0; b < 4; b++) s += (matched[b][q] - sky[b].sky) / sky[b].sigma;
      sig[q] = s;
    }
    for (let y = 1; y < n - 1; y++)
      for (let x = 1; x < n - 1; x++) {
        let s = 0;
        for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) s += sig[(y + dy) * n + x + dx];
        det[y * n + x] = s;
      }
    const ds = clippedSky(det, skyUse, n);
    const src = new Uint8Array(plane);
    for (let q = 0; q < plane; q++) {
      if (det[q] - ds.sky > 4 * ds.sigma) src[q] = 1;
      else for (let b = 0; b < 4; b++) if (blank[b][q]) { src[q] = 1; break; }
    }
    const near = new Uint8Array(plane);                    // dilated by 2 px
    for (let y = 0; y < n; y++)
      for (let x = 0; x < n; x++) {
        if (!src[y * n + x]) continue;
        for (let dy = -2; dy <= 2; dy++)
          for (let dx = -2; dx <= 2; dx++) {
            const xx = x + dx, yy = y + dy;
            if (xx >= 0 && yy >= 0 && xx < n && yy < n) near[yy * n + xx] = 1;
          }
      }

    // 5. Local sky of the source, and empty apertures on a grid (no source, no blank
    // pixel, away from the target), each with the mean of its own ring's unmasked pixels.
    const rin = rPx + RING_IN / LR_ARCSEC, rout = rPx + RING_OUT / LR_ARCSEC;
    const anyBlank = new Uint8Array(plane);
    for (let q = 0; q < plane; q++) anyBlank[q] = blank[0][q] | blank[1][q] | blank[2][q] | blank[3][q];
    const local = matched.map((img) => ringSky(img, n, cu, cv, rin, rout, anyBlank));
    const ring = [];
    for (let dy = -Math.ceil(rout); dy <= Math.ceil(rout); dy++)
      for (let dx = -Math.ceil(rout); dx <= Math.ceil(rout); dx++) {
        const d = Math.hypot(dx, dy);
        if (d >= rin && d < rout) ring.push(dy * n + dx);
      }
    // Where sources cover the window (a galaxy's halo), too few apertures are clean:
    // then they go anywhere off the target and its blanks, still each with its own
    // ring, so their scatter (a robust one) is the local confusion as well as the noise.
    const lo = kh + Math.ceil(rout) + 1, hi = n - kh - Math.ceil(rout) - 1;
    const emptyApertures = (crowded) => {
      // Crowded: half-overlapping, for enough of them (overlap correlates neighbours
      // but leaves each one's scatter as it is).
      let step = crowded ? Math.max(3, Math.ceil(rPx)) : Math.ceil(2 * rPx) + 1;
      while (((hi - lo) / step) ** 2 > MAX_EMPTY * 2) step++;
      const out = [[], [], [], []], skip = crowded ? anyBlank : near;
      for (let gy = lo; gy < hi; gy += step)
        for (let gx = lo; gx < hi; gx += step) {
          if (Math.hypot(gx + 0.5 - cu, gy + 0.5 - cv) < rPx + excl) continue;
          const a = aperture(gx + 0.5, gy + 0.5, rPx, n, kh);
          if (!a || a.some(({ q }) => skip[q])) continue;
          const c = gy * n + gx, sums = [0, 0, 0, 0];
          let cnt = 0;
          for (const o of ring) {
            if (skip[c + o]) continue;
            cnt++;
            for (let b = 0; b < 4; b++) sums[b] += matched[b][c + o];
          }
          if (cnt < 30) continue;
          for (let b = 0; b < 4; b++) out[b].push(apSum(matched[b], a, sums[b] / cnt));
          if (out[0].length >= MAX_EMPTY) return out;
        }
      return out;
    };
    let empties = emptyApertures(false), crowded = false;
    if (empties[0].length < MIN_EMPTY) { empties = emptyApertures(true); crowded = true; }
    let w2 = 0; for (const { w } of ap) w2 += w * w;

    // 6. Fluxes, errors, magnitudes. A band is left out when a blank pixel touches
    // the aperture.
    const bands = BANDS.map((name, b) => {
      const reach = rPx;
      let blanks = 0;
      for (let y = Math.floor(cv - reach); y <= Math.floor(cv + reach); y++)
        for (let x = Math.floor(cu - reach); x <= Math.floor(cu + reach); x++)
          if (x >= 0 && y >= 0 && x < n && y < n && blank[b][y * n + x] && Math.hypot(x + 0.5 - cu, y + 0.5 - cv) <= reach + 0.71) blanks++;
      const flux = apSum(matched[b], ap, local[b]);
      let err, errFrom;
      if (empties[b].length >= MIN_EMPTY) {
        const e = Float64Array.from(empties[b]), m = median(Float64Array.from(e));
        err = 1.4826 * median(e.map((x) => Math.abs(x - m)));
        errFrom = crowded ? "crowded" : "empty";
      } else {
        err = sky[b].sigma * Math.sqrt(w2) * 2;           // ~2× for correlated noise (rarely used)
        errFrom = "pixel";
      }
      const corr = (K.ee3 ? K.ee3[name] : 1) / ee;        // aperture flux → point source within 3″
      const out = { band: name, flux, err, errFrom, total: flux * corr, blank: blanks > 0, nBlank: blanks, sky: local[b] };
      if (blanks > 0 || !(err > 0) || !(flux === flux)) return out;
      const sn = flux / err;
      if (sn >= 2) {
        out.mag = mag(zp[name], flux * corr);
        out.magErr = Math.hypot(1.0857 / sn, SYS_MAG);
        out.sn = sn;
      } else {
        out.limit = mag(zp[name], 2 * err * corr);         // fainter than this (2σ)
        out.sn = sn;
      }
      return out;
    });
    return { u: cu, v: cv, snapped, radius: rArc, ee, bands, nEmpty: empties[0].length, crowded };
  }

  // ─────────────────────────────── POLISH ───────────────────────────────
  // sr: (4, ns, ns) e⁻ per 0.05″ pixel (NaN where the model has no output); (su, sv)
  // the source centre and rArc the aperture radius from measureEuclid, in this window's
  // SR coordinates. Each band is blurred with H's PSF and measured in the aperture.
  function measurePolish(sr, ns, su, sv, rArc, K, zp) {
    const plane = ns * ns, kh = K.hrSide >> 1, rPx = 2 * rArc / LR_ARCSEC;
    const ap = aperture(su, sv, rPx, ns, kh);
    if (!ap) return null;
    const ee = eeAt(K, rArc), kf = kernelFft("H_E@hr", K.psfHr, K.hrSide, ns);
    const rin = rPx + 2 * RING_IN / LR_ARCSEC, rout = rPx + 2 * RING_OUT / LR_ARCSEC;
    return BANDS.map((name, b) => {
      const img = new Float64Array(plane), nan = new Uint8Array(plane);
      for (let q = 0; q < plane; q++) { const x = sr[b * plane + q]; if (x === x) img[q] = x; else nan[q] = 1; }
      let nNan = 0; for (const { q } of ap) if (nan[q]) nNan++;
      if (nNan) return { band: name, blank: true, nBlank: nNan, of: ap.length };
      const blurred = convolve(img, kf, ns);
      const s = { sky: ringSky(blurred, ns, su, sv, rin, rout, nan) };
      const flux = apSum(blurred, ap, s.sky);
      const corr = (K.ee3 ? K.ee3[name] : 1) / ee;
      return { band: name, flux, total: flux * corr, sky: s.sky, mag: flux > 0 ? mag(zp[name], flux * corr) : null };
    });
  }

  const api = { BANDS, R_MIN, R_MAX, SYS_MAG, measureEuclid, measurePolish, decodeKernels, convolve, kernelFft, fft2, aperture };
  if (typeof module === "object" && module.exports) module.exports = api;
  else root.SED = api;
})(typeof self !== "undefined" ? self : globalThis);
