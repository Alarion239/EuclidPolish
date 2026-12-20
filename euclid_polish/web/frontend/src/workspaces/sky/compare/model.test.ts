import { describe, expect, it } from "vitest";
import type { ExperimentRecord, TileRow } from "../results/api";
import {
  comparisonLabel, compareSentence, csvText, deltaMags, headline, headlineText, longCsv, pivotRows, pivotBest, setRefs, specColors,
} from "./model";

const RECORD: ExperimentRecord = {
  id: "20260927-203856-6cb6ad", label: "seed vs pruning", status: "done", created: "2026-09-27T20:38:56Z",
  tiles: ["poster/new4", "nexus/f200w-0000"], models: ["gate:p20", "production", "mean"],
  model_labels: { production: "Production · spatial gate", mean: "Mean of 30", "gate:p20": "Gate variant · p20" },
  summary: {
    production: { bands: ["VIS", "Y_E", "J_E", "H_E"], per_band: {
      VIS: { hole_pct: 15.23, flux_ratio: 0.967 }, Y_E: { hole_pct: 18.68, flux_ratio: 1.077 },
      J_E: { hole_pct: 20.19, flux_ratio: 1.303 }, H_E: { hole_pct: 17.5, flux_ratio: 1.429 },
    }, summary: { hole_pct_max: 20.19 } },
    mean: { bands: ["VIS"], per_band: { VIS: { hole_pct: 32.55, flux_ratio: 0.31 } }, summary: { hole_pct_max: 32.55 } },
    "gate:p20": { bands: ["VIS"], per_band: { VIS: { hole_pct: 14.0, flux_ratio: 1.0 } }, summary: {} },
  },
  results: {
    "poster/new4": { production: { state: "computed", metrics: { per_band: { VIS: { hole_pct: 9, flux_ratio: 0.5 } } } } },
  },
};

describe("pivot: models × bands for one metric", () => {
  it("puts the reference (production) first, then the older products; one column per band", () => {
    const rows = pivotRows(RECORD, "pooled", "hole_pct");
    expect(rows.map((r) => [r.spec, r.VIS, r.Y_E, r.J_E, r.H_E])).toEqual([
      ["production", 15.23, 18.68, 20.19, 17.5],
      ["mean", 32.55, null, null, null],
      ["gate:p20", 14.0, null, null, null],
    ]);
    expect(rows[0].label).toBe("Production · spatial gate");
    expect(pivotRows(RECORD, "poster/new4", "hole_pct").map((r) => [r.spec, r.VIS])).toEqual([["production", 9]]);
  });

  it("marks the best value per band by the metric's direction", () => {
    expect(pivotBest(pivotRows(RECORD, "pooled", "hole_pct"), "hole_pct")).toEqual({ VIS: "gate:p20", Y_E: "production", J_E: "production", H_E: "production" });
    // flux: closest to 1
    expect(pivotBest(pivotRows(RECORD, "pooled", "flux_ratio"), "flux_ratio").VIS).toBe("gate:p20");
  });
});

const UNI: ExperimentRecord = {
  id: "20261013-101010-aaaaaa", label: "universal vs production", status: "done",
  tiles: ["poster/new4"], models: ["universal:member_211", "mean", "universal:member_206", "production", "universal:member_209"],
  summary: {
    production: { per_band: { VIS: { hole_pct: 15 }, J_E: { hole_pct: 20 } } },
    mean: { per_band: { VIS: { hole_pct: 32 } } },
    "universal:member_206": { per_band: { VIS: { hole_pct: 12 }, H_E: { hole_pct: 13 } } },
    "universal:member_209": { per_band: { VIS: { hole_pct: 9.5 } } },
    "universal:member_211": { per_band: { VIS: { hole_pct: 4 }, Y_E: { hole_pct: 6.25 } } },
  },
};

describe("production against universal models", () => {
  it("puts the universal models right after production in the pivot", () => {
    expect(pivotRows(UNI, "pooled", "hole_pct").map((r) => r.spec)).toEqual([
      "production", "universal:member_206", "universal:member_209", "universal:member_211", "mean",
    ]);
  });

  it("gives every universal model its own colour on one ramp, the other models the categorical cycle", () => {
    const specs = ["production", ...Array.from({ length: 12 }, (_, i) => `universal:member_${206 + i}`), "mean", "gate:p20"];
    const colors = specColors(specs);
    const uni = specs.filter((s) => s.startsWith("universal:")).map((s) => colors[s]);
    expect(new Set(uni).size).toBe(12);                                   // no repeat past 8 models
    expect(uni.every((c) => /^#[0-9a-f]{6}$/.test(c))).toBe(true);
    // the others keep the colours they have without universal models in the run
    expect([colors.production, colors.mean, colors["gate:p20"]]).toEqual(Object.values(specColors(["production", "mean", "gate:p20"])));
    expect(uni).not.toContain(colors.production);
  });

  it("adds the best other model to the history headline", () => {
    expect(headline(UNI)).toEqual([
      { spec: "production", label: "production", holes: 20, band: "J" },
      { spec: "universal:member_211", label: "universal 211", holes: 6.25, band: "Y", of: 4 },
    ]);
    expect(headlineText(UNI)).toBe("production 20.0 % (J) · universal 211 6.3 % (Y), best of 4 others");
    // one other model: no "best of"
    const one = { summary: { production: UNI.summary!.production, "universal:member_206": UNI.summary!["universal:member_206"] } };
    expect(headlineText(one)).toBe("production 20.0 % (J) · universal 206 13.0 % (H)");
    // only universal models ran: the fewest holes, as before
    expect(headline({ summary: { "universal:member_206": UNI.summary!["universal:member_206"], "universal:member_209": UNI.summary!["universal:member_209"] } }))
      .toEqual([{ spec: "universal:member_209", label: "universal 209", holes: 9.5, band: "VIS", best: true }]);
  });

  it("compares production with the best other model in one sentence", () => {
    expect(compareSentence(UNI, "pooled")?.map((p) => p.text).join("")).toBe(
      "On 1 tile, production leaves holes in 20.0 % of the bright pixels of its worst band (J), against 6.3 % for universal 211 (Y), the best of 4 other models.");
  });
});

describe("Δm per model vs LR", () => {
  it("reads each model's flux ratio of one band (pooled or one tile) as a magnitude, warning beyond 0.1", () => {
    const d = deltaMags(RECORD, "pooled", "VIS");
    expect(d.map((m) => [m.spec, m.dm != null ? Number(m.dm.toFixed(2)) : null, m.warn])).toEqual([
      ["production", 0.04, false], ["mean", 1.27, true], ["gate:p20", 0, false],
    ]);
    expect(deltaMags(RECORD, "poster/new4", "VIS").map((m) => [m.spec, Number(m.dm?.toFixed(2))])).toEqual([["production", 0.75]]);
    expect(deltaMags(RECORD, "pooled", "J_E").map((m) => m.spec)).toEqual(["production"]);
  });
});

describe("history headline", () => {
  it("names the worst-band holes of production and of the best other model, an older product too", () => {
    expect(headline(RECORD)).toEqual([
      { spec: "production", label: "production", holes: 20.19, band: "J" },
      { spec: "gate:p20", label: "gate p20", holes: 14, band: "VIS", of: 2 },
    ]);
  });

  it("falls back to the model with the fewest holes when production did not run", () => {
    expect(headline({ summary: { "gate:p20": RECORD.summary!["gate:p20"], "gate:x": { per_band: { VIS: { hole_pct: 30 } } } } }))
      .toEqual([{ spec: "gate:p20", label: "gate p20", holes: 14, band: "VIS", best: true }]);
    expect(headlineText(RECORD)).toBe("production 20.2 % (J) · gate p20 14.0 % (VIS), best of 2 others");
    expect(headlineText({ summary: {} })).toBe("");
  });

  it("labels a comparison by its label and date", () => {
    expect(comparisonLabel(RECORD)).toBe("seed vs pruning · 2026-09-27");
    expect(comparisonLabel({ id: "20260927-024251-0fb0c1" })).toBe("20260927-024251-0fb0c1");
  });
});

describe("the page's one sentence", () => {
  it("compares production's worst-band holes with the best other model's", () => {
    expect(compareSentence(RECORD, "pooled")?.map((p) => p.text).join("")).toBe(
      "On 2 tiles, production leaves holes in 20.2 % of the bright pixels of its worst band (J), against 14.0 % for gate p20 (VIS), the best of 2 other models.");
    const pieces = compareSentence(RECORD, "pooled")!;
    expect(pieces.filter((p) => p.num).map((p) => [p.text, !!p.warn])).toEqual([["2", false], ["20.2 %", true], ["14.0 %", false]]);
  });

  it("per tile, names the tile; without production, the model with the fewest holes", () => {
    expect(compareSentence(RECORD, "poster/new4")?.map((p) => p.text).join("")).toBe(
      "On poster/new4, production leaves holes in 9.0 % of the bright pixels of its worst band (VIS).");
    const onlyGate: ExperimentRecord = { ...RECORD, summary: { "gate:p20": RECORD.summary!["gate:p20"] }, models: ["gate:p20"] };
    expect(compareSentence(onlyGate, "pooled")?.map((p) => p.text).join("")).toBe(
      "On 2 tiles, gate p20 leaves holes in 14.0 % of the bright pixels of its worst band (VIS).");
    expect(compareSentence({ ...RECORD, summary: {}, results: {} }, "pooled")).toBeNull();
  });
});

describe("long-form CSV", () => {
  it("writes one row per model × band with every metric (RFC 4180, formulas defused)", () => {
    const csv = longCsv(RECORD, "pooled").split("\n");
    expect(csv[0].split(",").slice(0, 4)).toEqual(["model", "label", "band", "Hole %"]);
    expect(csv).toHaveLength(1 + 4 + 1 + 1);
    expect(csv[1].startsWith("production,Production · spatial gate,VIS,15.23,")).toBe(true);
    expect(csvText([["=cmd", "a,b", 'say "hi"', null]])).toBe(`'=cmd,"a,b","say ""hi""",`);
  });
});

describe("new comparison target sets", () => {
  const tile = (ref: string, models: string[] = [], extras: Record<string, unknown> = {}): TileRow => {
    const [source, id] = ref.split("/");
    return { source, id, ref, label: ref, ra: 1, dec: 2, extras, models: Object.fromEntries(models.map((m) => [m, { state: "current" }])) };
  };
  it("collects the refs of a set: the NEXUS tiles of the selection, lens candidates, galaxies", () => {
    const evals = [tile("eval/l1", [], { kind: "lens", grade: "A" }), tile("eval/g1", [], { kind: "galaxy", grade: "gal" })];
    expect(setRefs("nexus", { selection: ["nexus/f200w-0001", "poster/p", "nexus/f200w-0002"], evals, posters: [] })).toEqual(["nexus/f200w-0001", "nexus/f200w-0002"]);
    expect(setRefs("lenses", { selection: [], evals, posters: [] })).toEqual(["eval/l1"]);
    expect(setRefs("galaxies", { selection: [], evals, posters: [] })).toEqual(["eval/g1"]);
    expect(setRefs("poster", { selection: [], evals, posters: [tile("poster/target_181255", ["production"])] })).toEqual(["poster/target_181255"]);
    expect(setRefs("poster", { selection: [], evals, posters: [] })).toEqual([]);
  });
});
