/* Pure logic of the Scores table and its lead sentence (scores.test.ts): the
   rows — the models and the milestones without a score —, the reasons the
   scores cannot rank the models (test fields older than the priors, different
   noise models), the best value per band and the scoring command. No React,
   no DOM. */
import type { UniversalPayload } from "./api";
import { memberNumber } from "./model";
import type { ShapedRow } from "./universal";

/** "…-median-v6" → "v6" (null when the name carries no version). */
export function noiseVersion(model: string | null | undefined): string | null {
  return /(?:^|-)(v\d+)$/.exec(model ?? "")?.[1] ?? null;
}

export type Caveats = {
  /** What the test fields are older than ("galaxy model", "stellar prior"). */
  predates: string[];
  /** The noise versions of the scored models, when they differ (else empty). */
  noises: string[];
  /** The day the test fields were made, or null. */
  date: string | null;
  /** True when nothing says when the test fields were made. */
  undated: boolean;
  /** True when the scores must not rank the models against each other. */
  blocked: boolean;
};

export function caveats(data: Pick<UniversalPayload, "test_fields" | "models">): Caveats {
  const undated = !!data.test_fields && data.test_fields.generated_at == null
    && data.models.some((m) => m.score?.mean != null);
  const predates = data.test_fields?.predates ?? [];
  const seen = new Set<string>();
  for (const m of data.models) {
    const v = m.score?.mean != null ? noiseVersion(m.noise_model) : null;
    if (v) seen.add(v);
  }
  const noises = seen.size > 1 ? [...seen].sort((a, b) => a.localeCompare(b, undefined, { numeric: true })) : [];
  return {
    predates, noises, undated, date: data.test_fields?.generated_at?.slice(0, 10) ?? null,
    blocked: predates.length > 0 || noises.length > 0 || undated,
  };
}

/** "the galaxy model and the stellar prior". */
export const andList = (items: readonly string[]) => items.map((p) => `the ${p}`).join(items.length > 2 ? ", " : " and ");

/** Why the scores cannot rank the models, in words (null when they can). */
export function reasonsText(why: Caveats, fields = "the test fields"): string | null {
  const reasons = [
    why.predates.length ? `${fields} are older than ${andList(why.predates)}` : null,
    why.noises.length ? `the models were trained on different noise (${why.noises.join(", ")})` : null,
    why.undated ? "nothing says when the test fields were made, so they may be older than the priors" : null,
  ].filter(Boolean);
  return reasons.length ? reasons.join(", and ") : null;
}

/** The line that stands beside every difference of two scores that do not
 *  rank the models (null when they do). */
export function rankNote(why: Caveats): string | null {
  const reasons = reasonsText(why);
  return reasons ? `Differences here do not rank the models: ${reasons}.` : null;
}

/** One row of the Scores table: a model, or a milestone without a score. */
export type ScoreRow = {
  key: string; spec: string; name: string; number: number; step: number | null;
  model: ShapedRow | null;
  /** A milestone's: the last step pulled for its model. */
  final: boolean;
  mean: number | null; bands: (number | null)[]; vsProduction: number | null; noise: string | null;
  stale: boolean;
};

const numberOf = (name: string) => Number(memberNumber(name) ?? NaN);

/** The models, then the unscored milestones (`all`: every one, else each
 *  model's last step). */
export function scoreRows(data: Pick<UniversalPayload, "unscored">, models: readonly ShapedRow[], all: boolean): ScoreRow[] {
  const rows = models.map((m): ScoreRow => ({
    key: m.name, spec: m.spec, name: m.name, number: numberOf(m.name), step: m.stepsDone, model: m, final: false,
    mean: m.mean, bands: m.bandValues, vsProduction: m.vsProduction, noise: noiseVersion(m.noise_model), stale: m.stale,
  }));
  const bare = (data.unscored ?? []).filter((u) => all || u.final).map((u): ScoreRow => ({
    key: u.spec, spec: u.spec, name: u.model_id, number: numberOf(u.model_id), step: u.step, model: null, final: u.final,
    mean: null, bands: [], vsProduction: null, noise: null, stale: false,
  }));
  return [...rows, ...bare];
}

/** The highest current value of the mean (-1) and of each band (0…3). */
export function bestPerBand(rows: readonly ScoreRow[]): Map<number, number> {
  const best = new Map<number, number>();
  for (const r of rows) {
    if (r.stale) continue;
    [r.mean, ...r.bands].forEach((v, i) => {
      if (v != null && v > (best.get(i - 1) ?? -Infinity)) best.set(i - 1, v);
    });
  }
  return best;
}

/** The command that pulls, scores and measures a run's milestones (no job of
 *  the console does); `--no-poster` keeps it from also starting the poster
 *  comparison. */
export const scoreCommand = (name: string) => `python scripts/process_milestones.py --member ${name} --no-poster`;
/** What that command does, said wherever it is offered. */
export const SCORE_COMMAND_DOES = "pulls the run's milestones from FASRC, scores them and measures their JWST resolution";
