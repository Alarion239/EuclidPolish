/* The noise-unit view of Synthetic › Fields' two pixel charts (display only:
   the stored histograms and quantiles are unchanged). A value v of band b is
   drawn at asinh(v / σ_b), σ_b the real fields' median robust σ: linear inside
   the noise, logarithmic above it, so the noise and the bright tail are both
   readable. Pure; noiseAxis.test.ts. */
import type { Series } from "../../../charts/Plot";
import { bandColor } from "../../../colors";
import { formatNumber, superscript } from "../../../format";
import { logTicks, type Tick } from "../../../ticks";
import type { Band, FieldComparison } from "../api";
import { SAMPLE_LABEL, bandLabel, histogramSeries, quantileSeries, type Visible } from "./model";

export type Sigmas = Partial<Record<Band, number>>;

/** Each band's background noise: the real fields' median robust σ (the
 *  synthetic ones where the real side has none). */
export function bandSigmas(fields: FieldComparison): Sigmas {
  const out: Sigmas = {};
  for (const band of fields.bands) {
    const v = fields.summary.real[band]?.robust_std?.median || fields.summary.synthetic[band]?.robust_std?.median;
    if (v != null && Number.isFinite(v) && v > 0) out[band] = v;
  }
  return out;
}

export const toNoise = (v: number | null | undefined, sigma: number | undefined): number | null =>
  (v == null || !sigma || !Number.isFinite(v) ? null : Math.asinh(v / sigma));

/** "1.5σ" for a drawn position. */
export const noiseText = (position: number) => `${formatNumber(Math.sinh(position), { sig: 3 })}σ`;

const label = (k: number) => {
  if (k === 0) return "0";
  const m = Math.abs(k);
  return `${k < 0 ? "\u2212" : ""}${m >= 1000 ? `10${superscript(Math.round(Math.log10(m)))}` : m}σ`;
};

/** Ticks at 0 and ±1σ, ±3σ, ±10σ… inside the domain; a wide domain takes
 *  fewer, so the labels do not collide. */
export function noiseTicks([lo, hi]: readonly [number, number]): Tick[] {
  const magnitudes = hi - lo > 8 ? [1, 10, 100, 1e3, 1e5, 1e7] : [1, 3, 10, 100, 1e3, 1e4];
  const ticks = [...magnitudes.map((m) => -m).reverse(), 0, ...magnitudes]
    .map((k) => ({ v: Math.asinh(k), label: label(k) }))
    .filter((t) => t.v >= lo && t.v <= hi);
  if (ticks.length >= 3 || Math.sinh(lo) <= 0) return ticks;
  // A span far above the noise holds too few of those: 1-2-5 steps of σ.
  return logTicks([Math.sinh(lo), Math.sinh(hi)], { maxTicks: 6, format: (k) => `${formatNumber(k)}σ` })
    .map((t) => ({ v: Math.asinh(t.v), label: t.label }));
}

const marker = { synthetic: "filled", real: "diamond" } as const;

/** One point per stored bin that holds pixels, at the bin's center; the bin
 *  holding 0 e⁻ stays hidden, as in the linear view. The CSV is the linear
 *  view's (stored values). */
export function noiseHistogramSeries(fields: FieldComparison, v: Visible, sigmas: Sigmas): Series[] {
  const stored = histogramSeries(fields, v);
  let n = 0;
  return v.bands.flatMap((band) => {
    const h = fields.histograms[band];
    return v.samples.map((s): Series => ({
      x: h.x.map((x) => toNoise(x, sigmas[band]) ?? Number.NaN),
      y: h[s].map((y, i) => (i === h.zero_bin || !(y > 0) ? null : y)),
      csv: stored[n++], color: bandColor(band), mode: "scatter", marker: marker[s], width: 2.6,
      name: `${bandLabel(band)} · ${SAMPLE_LABEL[s]}`, key: `${band}:${s}`,
    }));
  });
}

/** The share of pixels in the first stored bin and its upper edge in e⁻: what
 *  the histogram cannot resolve. */
export function firstBin(fields: FieldComparison, band: Band): { edge: number; synthetic: number; real: number } | null {
  const h = fields.histograms[band];
  if (!h || h.x.length < 2) return null;
  return { edge: (h.x[0] + h.x[1]) / 2, synthetic: h.synthetic[0], real: h.real[0] };
}

/** Quantiles at evenly spaced positions (the 99th and 99.9th percentiles are
 *  apart), in noise units. */
export function noiseQuantileSeries(fields: FieldComparison, v: Visible, sigmas: Sigmas): Series[] {
  const stored = quantileSeries(fields, v);
  let n = 0;
  return v.bands.flatMap((band) => {
    const q = fields.quantiles[band];
    return v.samples.map((s): Series => ({
      x: q.q.map((_, i) => i), y: q[s].map((y) => toNoise(y, sigmas[band])), csv: stored[n++], color: bandColor(band),
      width: s === "synthetic" ? 2.6 : 2.3, dash: s === "synthetic" ? undefined : [10, 5], dots: true, marker: marker[s],
      name: `${bandLabel(band)} · ${SAMPLE_LABEL[s]}`, key: `${band}:${s}`,
    }));
  });
}

/** Synthetic − real at each percentile, per band: in noise units at evenly
 *  spaced positions, or in e⁻ at the percentiles. The CSV is the e⁻ one. */
export function quantileResidualSeries(fields: FieldComparison, v: Visible, sigmas: Sigmas | null): Series[] {
  return v.bands.map((band) => {
    const q = fields.quantiles[band];
    const difference = q.synthetic.map((y, i) => (y == null || q.real[i] == null ? null : y - q.real[i]!));
    const stored = { x: q.q, y: difference };
    const drawn = sigmas ? { x: q.q.map((_, i) => i), y: difference.map((d) => toNoise(d, sigmas[band])), csv: stored } : stored;
    return { ...drawn, color: bandColor(band), width: 2.2, dots: true, name: bandLabel(band), key: `${band}:synthetic` };
  });
}
