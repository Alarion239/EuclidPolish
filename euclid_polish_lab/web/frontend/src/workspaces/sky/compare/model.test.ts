import { describe, expect, it } from "vitest";
import { formatDate } from "../../../format";
import type { ExperimentRecord, TileRow } from "../results/api";
import {
  cachedSpecs, comparisonLabel, compareSentence, sentenceWords, csvText, deltaMags, headline, headlineText, longCsv, pivotRows, pivotBest, setRefs, specColors,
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

  it("bolds no best value when one model ran", () => {
    expect(pivotBest(pivotRows(RECORD, "poster/new4", "hole_pct"), "hole_pct")).toEqual({});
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
    // the others keep the colors they have without universal models in the run
    expect([colors.production, colors.mean, colors["gate:p20"]]).toEqual(Object.values(specColors(["production", "mean", "gate:p20"])));
    expect(uni).not.toContain(colors.production);
  });

  it("adds the best other model to the history headline", () => {
    expect(headline(UNI)).toEqual([
      { spec: "production", label: "production", holes: 20, band: "J" },
      { spec: "universal:member_211", label: "211", holes: 6.25, band: "Y", of: 4 },
    ]);
    expect(headlineText(UNI)).toBe("production 20.0 % (J) · 211 6.3 % (Y), best of 4 others");
    // one other model: no "best of"
    const one = { summary: { production: UNI.summary!.production, "universal:member_206": UNI.summary!["universal:member_206"] } };
    expect(headlineText(one)).toBe("production 20.0 % (J) · 206 13.0 % (H)");
    // only other models ran: the fewest holes, as before
    expect(headline({ summary: { "universal:member_206": UNI.summary!["universal:member_206"], "universal:member_209": UNI.summary!["universal:member_209"] } }))
      .toEqual([{ spec: "universal:member_209", label: "209", holes: 9.5, band: "VIS", best: true }]);
  });

  it("compares production with the best other model in one sentence", () => {
    expect(sentenceWords(compareSentence(UNI, "pooled")!)).toBe(
      "On 1 tile, production leaves holes in 20.0 % of the bright pixels of its worst band (J), against 6.3 % for EuclidPOLISH 211 (Y), the best of 4 other models.");
  });

  it("has no 'best of' and no 'the fewest' when there is one other model or none", () => {
    const only = (...specs: string[]) => ({
      ...UNI, models: specs, results: {}, summary: Object.fromEntries(specs.map((s) => [s, UNI.summary![s]])),
    });
    expect(sentenceWords(compareSentence(only("production", "universal:member_206"), "pooled")!)).not.toMatch(/best of|other model/);
    expect(headlineText(only("universal:member_206"))).toBe("206 13.0 % (H)");
    expect(headlineText(only("universal:member_206", "universal:member_209"))).toBe("209 9.5 % (VIS), the fewest");
  });

  it("says which production a run scored: the earlier one by its model, the current one as production", () => {
    const at = (current: boolean | null) => ({
      ...UNI, resolved: { production: { model_id: "member_257", current_production: current } },
    });
    expect(sentenceWords(compareSentence(at(false), "pooled")!))
      .toMatch(/^On 1 tile, EuclidPOLISH 257 \(production then\) leaves holes in 20.0 %/);
    expect(sentenceWords(compareSentence(at(true), "pooled")!)).toContain("EuclidPOLISH 257 (production) leaves");
    expect(sentenceWords(compareSentence(at(null), "pooled")!)).toContain("(production at the run)");
    expect(headlineText(at(false))).toBe("257 (production then) 20.0 % (J) · 211 6.3 % (Y), best of 4 others");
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
      { spec: "production", label: "spatial gate", badge: "production at the run", holes: 20.19, band: "J" },
      { spec: "gate:p20", label: "gate p20", holes: 14, band: "VIS", of: 2 },
    ]);
  });

  it("falls back to the model with the fewest holes when production did not run", () => {
    expect(headline({ summary: { "gate:p20": RECORD.summary!["gate:p20"], "gate:x": { per_band: { VIS: { hole_pct: 30 } } } } }))
      .toEqual([{ spec: "gate:p20", label: "gate p20", holes: 14, band: "VIS", best: true }]);
    expect(headlineText(RECORD)).toBe("spatial gate (production at the run) 20.2 % (J) · gate p20 14.0 % (VIS), best of 2 others");
    expect(headlineText({ summary: {} })).toBe("");
  });

  it("labels a comparison by its label and date", () => {
    expect(comparisonLabel(RECORD)).toBe(`seed vs pruning · ${formatDate(RECORD.created!)}`);
    expect(comparisonLabel({ id: "20260927-024251-0fb0c1" })).toBe("20260927-024251-0fb0c1");
  });

  it("says what an unnamed run ran: the models, the tiles and the local date", () => {
    expect(comparisonLabel({
      id: "x", created: "2026-10-30T12:00:00Z", tiles: ["nexus/a", "nexus/b"],
      models: ["production", "universal:member_249", "milestone:member_257@4000000", "milestone:member_257@8000000"],
      resolved: { production: { model_id: "member_257", current_production: false } },
    })).toBe(`257 (production then), 249, 257 @ 4M +1 · 2 tiles · ${formatDate("2026-10-30T12:00:00Z")}`);
  });
});

describe("the page's one sentence", () => {
  it("compares production's worst-band holes with the best other model's", () => {
    expect(sentenceWords(compareSentence(RECORD, "pooled")!)).toBe(
      "On 2 tiles, spatial gate (production at the run) leaves holes in 20.2 % of the bright pixels of its worst band (J), against 14.0 % for gate p20 (VIS), the best of 2 other models.");
    const pieces = compareSentence(RECORD, "pooled")!;
    expect(pieces.filter((p) => p.num).map((p) => [p.text, !!p.warn])).toEqual([["2", false], ["20.2 %", true], ["14.0 %", false]]);
  });

  it("per tile, names the tile; without production, the model with the fewest holes", () => {
    expect(sentenceWords(compareSentence(RECORD, "poster/new4")!)).toBe(
      "On poster/new4, spatial gate (production at the run) leaves holes in 9.0 % of the bright pixels of its worst band (VIS).");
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

describe("cached outputs", () => {
  const record = { fingerprints: { production: "aa", mean: "mm" }, results: {} };
  it("keeps the specs the viewer has a tier for, unless a later run replaced the SR", () => {
    const saved = { production: { fingerprint: "bb" }, mean: { fingerprint: "mm" } };
    expect(cachedSpecs(record, "nexus/a", ["production", "mean"], ["lr", "m:mean"], undefined)).toEqual(["mean"]);
    expect(cachedSpecs(record, "nexus/a", ["production", "mean"], ["lr", "m:production", "m:mean"], saved)).toEqual(["mean"]);
    expect(cachedSpecs(record, "nexus/a", ["production"], ["lr"], undefined)).toEqual([]);
    // nothing known about the tile: every model is offered
    expect(cachedSpecs(record, "nexus/a", ["production"], undefined, undefined)).toEqual(["production"]);
  });
});
