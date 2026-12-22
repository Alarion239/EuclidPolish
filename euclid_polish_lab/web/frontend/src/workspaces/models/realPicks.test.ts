/* Which Sky › Compare run gives a model its real-field facts: a run of the
 * model's own spec, or a run of `production` that the server resolved to this
 * model. Never a run that scored another model, and "earlier fit" only for a
 * run of this model with another fingerprint. */
import { describe, expect, it } from "vitest";
import type { ExperimentSummary } from "./api";
import { newestRun, realPicks, type RealDetail } from "./realPicks";

const agg = (vis: number, y: number, j: number, h: number, r: number) => ({
  n_tiles: 2, per_band: { VIS: { hole_pct: vis }, Y_E: { hole_pct: y }, J_E: { hole_pct: j }, H_E: { hole_pct: h } },
  summary: { hole_pct_mean: (vis + y + j + h) / 4, hole_pct_max: Math.max(vis, y, j, h), median_R: r },
});
const made = (id: string | null) => ({ production: { model_id: id, current_production: false } });
const EXPS: ExperimentSummary[] = [
  { id: "e3", created: "2026-10-13T09:00:00Z", label: "poster", resolved: made("member_257"),
    summary: { production: agg(17, 18, 22, 20, 1.1), "universal:member_211": agg(3, 4, 5, 6, 1.02) } },
  { id: "e2", created: "2026-10-12T09:00:00Z", label: "nexus",
    summary: { "universal:member_211": agg(9, 9, 9, 9, 0.9), "universal:member_210": agg(7, 8, 9, 10, 0.95) } },
  { id: "e1", created: "2026-10-11T09:00:00Z", summary: { "universal:member_210": agg(1, 1, 1, 1, 1) } },
];
const spec = (n: number) => `universal:member_${n}`;
const CATALOG = { models: [211, 210, 257, 279].map((n) => ({ spec: spec(n), fingerprint: `u${n}` })) };
const details = (entries: Record<string, Record<string, string>>) =>
  new Map<string, RealDetail>(Object.entries(entries).map(([id, fingerprints]) => [id, { id, fingerprints }]));
const DETAILS = details({
  e3: { production: "u257", "universal:member_211": "old" },
  e2: { "universal:member_211": "u211", "universal:member_210": "older" },
  e1: { "universal:member_210": "oldest" },
});

describe("real fields", () => {
  it("waits for the newest run's record, and keeps asking for every record it walked", () => {
    const { picks, ids } = realPicks([spec(211), spec(210), spec(999)], EXPS, new Map(), CATALOG);
    expect(picks.get(spec(211))).toEqual({ state: "loading" });
    expect(picks.get(spec(999))).toEqual({ state: "none" });
    expect(ids).toEqual(["e3", "e2"]);
  });

  it("takes the newest run that scored THIS model; an earlier checkpoint is only named", () => {
    const { picks, ids } = realPicks([spec(211), spec(210)], EXPS, DETAILS, CATALOG);
    const p211 = picks.get(spec(211));
    expect(p211).toMatchObject({ state: "current", expId: "e2" });
    if (p211?.state === "current") expect([p211.bench.worst?.pct, p211.bench.medianR]).toEqual([9, 0.9]);
    expect(picks.get(spec(210))).toMatchObject({ state: "earlier", expId: "e2" });
    expect(ids).toEqual(["e3", "e2", "e1"]);
    expect(realPicks([spec(211)], EXPS, DETAILS, null).picks.get(spec(211))).toEqual({ state: "loading" });
  });

  it("credits a run of production to the model it resolved to, and to no other", () => {
    const { picks } = realPicks([spec(257), spec(279)], EXPS, DETAILS, CATALOG);
    const p257 = picks.get(spec(257));
    expect(p257).toMatchObject({ state: "current", expId: "e3" });
    if (p257?.state === "current") expect(p257.bench.worst?.pct).toBe(22);
    // no run scored 279, whatever `production` was in them: not "earlier fit"
    expect(picks.get(spec(279))).toEqual({ state: "none" });
  });

  it("credits nobody with a production run whose model no file names", () => {
    const unnamed = [{ ...EXPS[0], resolved: made(null) }, { ...EXPS[0], id: "e9", resolved: undefined }];
    expect(realPicks([spec(257)], unnamed, DETAILS, CATALOG).picks.get(spec(257))).toEqual({ state: "none" });
  });

  it("says it cannot tell which checkpoint a run scored rather than calling it earlier", () => {
    expect(realPicks([spec(211)], EXPS, DETAILS, "failed").picks.get(spec(211))).toMatchObject({ state: "unknown", why: "catalog" });
    const bare = details({ e3: {}, e2: {} });
    expect(realPicks([spec(211)], EXPS, bare, CATALOG).picks.get(spec(211))).toMatchObject({ state: "unknown", why: "fingerprint" });
    const none = realPicks([spec(257)], EXPS, new Map(), CATALOG, undefined, new Set(["e3"]));
    expect(none.picks.get(spec(257))).toMatchObject({ state: "unknown", why: "record" });
  });

  it("names the newest run with results, whose tiles a new comparison can take", () => {
    expect(newestRun([...EXPS, { id: "e4", created: "2026-10-14T00:00:00Z" }])?.id).toBe("e3");
    expect(newestRun([])).toBeNull();
  });
});
