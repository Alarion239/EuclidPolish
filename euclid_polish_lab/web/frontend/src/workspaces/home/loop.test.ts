// @vitest-environment node
import { describe, expect, it } from "vitest";
import { clusterKnown, homeThumbs, loopStages, runningItems, type LoopPayload, type PlatesSlice } from "./loop";

const NOW = Date.parse("2026-09-27T12:00:00Z");
const DAY = 86_400_000;
const iso = (daysAgo: number) => new Date(NOW - daysAgo * DAY).toISOString();

const PLATES: PlatesSlice = { runs: [{ tag: "prod-0926", updated: iso(1), renders: [
  { band: "VIS", model: "production", model_label: "Production · Universal 279", model_fingerprint: "p1", created: iso(1), sheet: "s.png", tiles: [] },
] }] };

describe("the Loop strip", () => {
  it("shows the staleness service's stages as they are", () => {
    const stages = [{ id: "priors" as const, label: "Priors", state: "current" as const, reason: "galaxies v15", to: "/synthetic/status" }];
    const payload: LoopPayload = { computed_at: iso(0), ttl_s: 60, stages, counts: {}, errors: {} };
    expect(loopStages(payload)).toBe(stages);
  });

  it("reads 'checking' while the service loads and 'not checked' when it failed, never 'current'", () => {
    const loading = loopStages(null);
    expect(loading.map((s) => s.label)).toEqual(["Priors", "Records", "Models", "Production", "Real SR", "Figures"]);
    expect(loading.find((s) => s.id === "production")?.to).toBe("/models/universal");
    expect(loading.every((s) => s.state === "loading" && s.reason === "checking")).toBe(true);
    const failed = loopStages(undefined, true);
    expect(failed.every((s) => s.state === "unknown" && s.reason === "not checked")).toBe(true);
    expect(failed.find((s) => s.id === "real-sr")?.to).toBe("/sky/targets");
    expect(loopStages({ computed_at: iso(0), ttl_s: 60, stages: [], counts: {}, errors: {} }).every((s) => s.state === "loading")).toBe(true);
  });
});

describe("running now", () => {
  const slurm = [{ jobid: "1", state: "RUNNING", params_json: JSON.stringify({ member_names: "member_199,member_200,member_201" }) }];
  const local = [{ job_id: "a", label: "job a", status: "running" }];

  it("knows about cluster jobs only when the queue answered", () => {
    expect(clusterKnown({ status: null, offline: false, answered: false, error: false })).toBe("checking");
    expect(clusterKnown({ status: { ssh_connected: false }, offline: false, answered: true, error: false })).toBe("unknown");
    expect(clusterKnown({ status: { ssh_connected: true }, offline: false, answered: false, error: false })).toBe("checking");
    expect(clusterKnown({ status: { ssh_connected: true }, offline: false, answered: true, error: true })).toBe("unknown");
    expect(clusterKnown({ status: { ssh_connected: true }, offline: false, answered: true, error: false })).toBe("known");
  });

  it("lists no SLURM row it cannot vouch for", () => {
    expect(runningItems({ local, slurm, cluster: "known" })).toEqual(["models 199–201 on FASRC", "job a on this laptop"]);
    expect(runningItems({ local, slurm, cluster: "unknown" })).toEqual(["job a on this laptop"]);
  });
});

describe("the thumbnail strip", () => {
  it("shows the newest real SR crops, then the newest plates, at most six, all cached", () => {
    const crops = Array.from({ length: 6 }, (_, i) => ({
      id: `vr-${i}`, label: `crop ${i}`, regime: "real", created_utc: iso(i), recipes: ["sr:VIS_H"], logical_tiers: ["sr"],
      source: { collection: "real", object: { ref: `nexus/f200w-00${40 + i}` } },
    }));
    const synthetic = { id: "vr-s", label: "syn", regime: "synthetic", created_utc: iso(0), recipes: [], logical_tiers: [], source: { collection: "sky" } };
    const thumbs = homeThumbs({ results: [synthetic, ...crops], plates: PLATES, poster: { ok: true, available: true, png: { size: 1, mtime: 5, pulled_at: iso(4) }, fits: null } });
    expect(thumbs.map((t) => t.kind)).toEqual(["crop", "crop", "crop", "crop", "plate", "plate"]);
    expect(thumbs[0]).toMatchObject({ label: "crop 0", src: "/viewer/results/vr-0/panel.png?size=240", to: "/sky/targets?inspect=realtile%3Anexus%2Ff200w-0040" });
    expect(thumbs[4]).toMatchObject({ label: "NEXUS comparison", src: "/api/figures/nexus-plates/prod-0926/s.png?thumb=320", to: "/figures/plates?plate=nexus&run=prod-0926" });
    expect(thumbs[5]).toMatchObject({ label: "Synthetic poster scene", src: "/poster/result/cutout.png?v=5", to: "/figures/plates?plate=poster" });
    expect(homeThumbs({ results: [], plates: { runs: [] }, poster: null })).toEqual([]);
  });

  it("puts the newest cached production SRs of real tiles first; saved crops fill the room left", () => {
    const tile = (id: string, state: string, daysAgo: number) => ({
      ref: `nexus/${id}`, source: "nexus", id, source_label: "NEXUS × Euclid tiles", state, created: iso(daysAgo),
      thumb: `/api/figures/real-sr/nexus/${id}.jpg`,
    });
    const crop = { id: "vr-0", label: "crop 0", regime: "real", created_utc: iso(0), source: { collection: "real", object: { ref: "poster/g1" } } };
    const realSr = { total: 2, items: [tile("f200w-0400", "stale", 1), tile("f200w-0350", "current", 2)] };
    const thumbs = homeThumbs({ realSr, results: [crop], plates: PLATES, poster: null });
    expect(thumbs.map((t) => t.kind)).toEqual(["tile", "tile", "crop", "plate"]);
    expect(thumbs[0]).toMatchObject({
      label: "f200w-0400", sub: "NEXUS · stale", to: "/sky/targets?inspect=realtile%3Anexus%2Ff200w-0400",
      src: `/api/figures/real-sr/nexus/f200w-0400.jpg?v=${encodeURIComponent(iso(1))}`,
    });
    expect(thumbs[1].sub).toBe("NEXUS");
    const many = { total: 9, items: Array.from({ length: 9 }, (_, i) => tile(`f200w-0${100 + i}`, "current", i)) };
    expect(homeThumbs({ realSr: many, results: [crop], plates: PLATES, poster: null }).map((t) => t.kind))
      .toEqual(["tile", "tile", "tile", "tile", "tile", "plate"]);
  });
});
