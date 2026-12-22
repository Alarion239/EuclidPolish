import { describe, expect, it } from "vitest";
import { seriesToCSV } from "../../../charts/plotModel";
import { pixelsPayload } from "../testFixtures";
import { histogramSeries, quantileSeries } from "./model";
import {
  bandSigmas, firstBin, noiseHistogramSeries, noiseQuantileSeries, noiseText, noiseTicks, quantileResidualSeries, toNoise,
} from "./noiseAxis";

const fields = pixelsPayload().comparison!.fields;
const all = { bands: fields.bands, samples: ["synthetic" as const, "real" as const] };
const sigmas = bandSigmas(fields);

describe("noise-unit axis of the pixel charts", () => {
  it("measures each band in the real fields' background σ", () => {
    expect(sigmas.VIS).toBe(fields.summary.real.VIS.robust_std.median);
    expect(toNoise(sigmas.VIS!, sigmas.VIS)).toBeCloseTo(Math.asinh(1), 12);
    expect(toNoise(1, undefined)).toBeNull();
    expect(noiseText(Math.asinh(10))).toBe("10σ");
  });

  it("labels the axis in σ, fewer ticks over a wide span", () => {
    expect(noiseTicks([-1, 2]).map((t) => t.label)).toEqual(["\u22121σ", "0", "1σ", "3σ"]);
    expect(noiseTicks([0, 13]).map((t) => t.label)).toEqual(["0", "1σ", "10σ", "100σ", "10³σ", "10⁵σ"]);
    // A span far above the noise still gets several labeled positions.
    expect(noiseTicks([Math.asinh(3000), Math.asinh(60000)]).map((t) => t.label)).toEqual(
      expect.arrayContaining(["5,000σ", "10,000σ", "20,000σ", "50,000σ"]));
  });

  it("leaves the stored numbers alone: positions move, values do not", () => {
    const h = fields.histograms.VIS;
    const [synthetic] = noiseHistogramSeries(fields, all, sigmas);
    expect(synthetic.x[1]).toBeCloseTo(Math.asinh(h.x[1] / sigmas.VIS!), 12);
    expect(synthetic.y.filter((y) => y != null)).toEqual(h.synthetic.filter((y, i) => y > 0 && i !== h.zero_bin));
    const quantiles = noiseQuantileSeries(fields, all, sigmas);
    expect(quantiles).toHaveLength(8);
    expect(quantiles[0].y[0]).toBeCloseTo(Math.asinh(fields.quantiles.VIS.synthetic[0] / sigmas.VIS!), 12);
    expect(firstBin(fields, "VIS")?.synthetic).toBe(h.synthetic[0]);
  });

  it("draws synthetic minus real at each percentile, in σ or in e⁻", () => {
    const q = fields.quantiles.VIS;
    expect(quantileResidualSeries(fields, all, null)[0].y[0]).toBeCloseTo(q.synthetic[0] - q.real[0], 12);
    expect(quantileResidualSeries(fields, all, sigmas)[0].y[0])
      .toBeCloseTo(Math.asinh((q.synthetic[0] - q.real[0]) / sigmas.VIS!), 12);
  });

  it("exports the stored values from both views: the CSV does not depend on the drawn axis", () => {
    expect(seriesToCSV(noiseHistogramSeries(fields, all, sigmas))).toBe(seriesToCSV(histogramSeries(fields, all)));
    expect(seriesToCSV(noiseQuantileSeries(fields, all, sigmas))).toBe(seriesToCSV(quantileSeries(fields, all)));
    const stored = seriesToCSV(quantileResidualSeries(fields, all, null));
    expect(seriesToCSV(quantileResidualSeries(fields, all, sigmas))).toBe(stored);
    expect(stored.split("\r\n")[1].split(",")[1]).toBe(String(fields.quantiles.VIS.q[0]));
  });
});
