/* A model's real-field facts, from the newest Sky › Compare run that scored
   it: a run of its own spec, or a run of `production` that the server resolved
   to this model (`resolved.<spec>.model_id`). A run that scored another model
   says nothing about this one. No React, no DOM. */
import type { ExperimentSummary } from "./api";
import { benchmarkExperiment, type Bench } from "./model";

export type RealDetail = { id: string; fingerprints?: Record<string, string | null> | null };
type Catalog = { models: readonly { spec: string; fingerprint?: string | null }[] };

/** `current`: the run scored the checkpoint the model has now. `earlier`: it
 *  scored another checkpoint of this model. `unknown`: it cannot be told which
 *  (`why`). `none`: no run is known to have scored the model. */
export type RealPick =
  | { state: "current"; expId: string; created?: string; label?: string; tileSet: string; bench: Bench }
  | { state: "earlier"; expId: string; created?: string; label?: string }
  | { state: "unknown"; why: "catalog" | "record" | "fingerprint"; expId: string; created?: string }
  | { state: "loading" }
  | { state: "none" };

/** How many of a model's newest runs are checked for a current score. */
export const REAL_WALK = 3;

const hasSummary = (e: ExperimentSummary) => !!e.summary && Object.keys(e.summary).length > 0;
const byNewest = (exps: readonly ExperimentSummary[] | null | undefined) =>
  [...(exps ?? [])].filter(hasSummary).sort((a, b) => String(b.created ?? "").localeCompare(String(a.created ?? "")));

/** The newest run with results. */
export const newestRun = (exps: readonly ExperimentSummary[] | null | undefined): ExperimentSummary | null =>
  byNewest(exps)[0] ?? null;

/** The key under which run `e` scored `spec`: the spec itself, or `production`
 *  when that resolved to the spec's model. */
function keyOf(e: ExperimentSummary, spec: string): string | null {
  if (spec in (e.summary ?? {})) return spec;
  const member = /^universal:(member_\d+)$/.exec(spec)?.[1];
  return member && "production" in (e.summary ?? {}) && e.resolved?.production?.model_id === member ? "production" : null;
}

/** Each spec's real facts (`picks`) and the run records the walk reads (`ids`:
 *  every record it needs, loaded or not, so keep fetching all of them). Per
 *  spec, its runs newest first, at most `walk`: the first whose recorded
 *  fingerprint is the catalog's wins; a record not in yet stops the walk
 *  ("loading"); one that could not be read (`failed`) is skipped. `catalog`:
 *  null while it loads, "failed" when it could not be read. */
export function realPicks(specs: readonly string[], exps: readonly ExperimentSummary[] | null | undefined,
  details: ReadonlyMap<string, RealDetail>, catalog: Catalog | "failed" | null | undefined, walk = REAL_WALK,
  failed: ReadonlySet<string> = new Set()): { picks: Map<string, RealPick>; ids: string[] } {
  const sorted = byNewest(exps);
  const current = catalog && catalog !== "failed" ? new Map(catalog.models.map((m) => [m.spec, m.fingerprint ?? null])) : null;
  const picks = new Map<string, RealPick>();
  const ids = new Set<string>();
  for (const spec of specs) {
    const runs = sorted.flatMap((e) => { const key = keyOf(e, spec); return key ? [{ e, key }] : []; }).slice(0, Math.max(1, walk));
    let pick: RealPick | null = null;
    let earlier: RealPick | null = null;
    let unknown: RealPick | null = null;
    for (const { e, key } of runs) {
      ids.add(e.id);
      const why = (w: "catalog" | "record" | "fingerprint"): RealPick => ({ state: "unknown", why: w, expId: e.id, created: e.created });
      if (catalog === "failed") { unknown ??= why("catalog"); continue; }
      if (failed.has(e.id)) { unknown ??= why("record"); continue; }
      const d = details.get(e.id);
      if (!d || !current) { pick = { state: "loading" }; break; }
      const ran = d.fingerprints?.[key];
      const now = current.get(spec);
      if (!ran || !now) { unknown ??= why("fingerprint"); continue; }
      const bench = ran === now ? benchmarkExperiment([e], e.id) : null;
      const b = bench?.bySpec.get(key);
      if (bench && b) { pick = { state: "current", expId: e.id, created: e.created, label: e.label, tileSet: bench.tileSet, bench: b }; break; }
      earlier ??= { state: "earlier", expId: e.id, created: e.created, label: e.label };
    }
    picks.set(spec, pick ?? unknown ?? earlier ?? { state: "none" });
  }
  return { picks, ids: [...ids] };
}
