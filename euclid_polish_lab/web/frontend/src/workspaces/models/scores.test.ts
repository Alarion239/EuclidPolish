/* Models › Scores' table rows and caveats (scores.ts). */
import { describe, expect, it } from "vitest";
import { bestPerBand, caveats, noiseVersion, rankNote, scoreCommand, scoreRows } from "./scores";
import { payload, score, urow } from "./testing/universalFixture";
import { shapeRows } from "./universal";

const unscored = [
  { spec: "milestone:member_211@200000", model_id: "member_211", step: 200_000, final: false },
  { spec: "milestone:member_270@100000", model_id: "member_270", step: 100_000, final: true },
];

describe("noise version", () => {
  it("reads the version of a noise model's id", () => {
    expect(noiseVersion("q1-correlated-median-v6")).toBe("v6");
    expect(noiseVersion("empirical-v5")).toBe("v5");
    expect(noiseVersion(null)).toBeNull();
  });
});

describe("caveats", () => {
  it("blocks a ranking when the fields are older than a prior or the noise models differ", () => {
    expect(caveats(payload()).blocked).toBe(false);
    const old = caveats(payload({ test_fields: { generated_at: "2026-10-21T12:00:00Z", predates: ["stellar prior"] } }));
    expect(old).toMatchObject({ blocked: true, predates: ["stellar prior"], noises: [] });
    expect(old.date).toContain("2026");
    const mixed = caveats(payload({ models: [urow(211, { noise_model: "a-v5" }), urow(210, { noise_model: "a-v6" })] }));
    expect(mixed).toMatchObject({ blocked: true, noises: ["v5", "v6"] });
    // an unscored model's noise does not count
    expect(caveats(payload({ models: [urow(211, { noise_model: "a-v5" }), urow(210, { noise_model: "a-v6", score: null })] })).blocked)
      .toBe(false);
  });
});

describe("table rows", () => {
  const data = payload({ unscored });

  it("lists the models, then each run's last unscored milestone, or every one", () => {
    const shaped = shapeRows(data, { metric: "mean" });
    const final = scoreRows(data, shaped, false);
    expect(final.filter((r) => !r.model).map((r) => r.spec)).toEqual(["milestone:member_270@100000"]);
    expect(final).toHaveLength(data.models.length + 1);
    const all = scoreRows(data, shaped, true);
    expect(all.filter((r) => !r.model).map((r) => [r.number, r.step, r.final])).toEqual([[211, 200_000, false], [270, 100_000, true]]);
    expect(all.at(-1)).toMatchObject({ mean: null, vsProduction: null, noise: null, bands: [] });
  });

  it("takes each column's best from the current scores only", () => {
    const p = payload({ models: [urow(1, { score: score(60) }), urow(2, { score: score(65, { stale: true }) }), urow(3, { score: score(61) })] });
    const best = bestPerBand(scoreRows(p, shapeRows(p, { metric: "mean" }), false));
    expect(best.get(-1)).toBeCloseTo(61, 6);
  });
});

describe("scoring a milestone", () => {
  it("is a command that starts no poster comparison: no console job does it", () => {
    expect(scoreCommand("member_270")).toBe("python scripts/process_milestones.py --member member_270 --no-poster");
  });
});

describe("why scores do not rank", () => {
  it("says it when nothing records when the test fields were made", () => {
    const why = caveats(payload({ test_fields: { generated_at: null, predates: [] } }));
    expect(why.blocked).toBe(true);
    expect(rankNote(why)).toBe("Differences here do not rank the models: nothing says when the test fields were made, so they may be older than the priors.");
    expect(rankNote(caveats(payload({ test_fields: { generated_at: "2026-10-21T00:00:00Z", predates: [] } })))).toBeNull();
  });
});
