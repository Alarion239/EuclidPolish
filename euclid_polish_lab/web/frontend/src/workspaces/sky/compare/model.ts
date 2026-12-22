/* Sky › Compare, pure logic (unit-tested in model.test.ts): the pivot of one
 * metric (models × VIS/Y/J/H), each model's color, the Δm of each model
 * against the LR, the history's headline result, the long-form CSV and the
 * New-comparison target sets. No React, no fetch. */
import { categorical, viridis } from "../../../colors";
import { formatCount, formatDate } from "../../../format";
import { BANDS, type ExperimentRecord, type ExperimentSummary, type Metrics, type TileRow } from "../results/api";
import {
  bandLabel, deltaMagWarn, fluxDeltaMag, formatMetric, isUniversalSpec, METRIC_BY_KEY, METRICS, metricRows, metricsFor, num,
  recordSpecs, sortSpecs, worstHoles, type MetricKey,
} from "../results/model";
import { runModelName, type RunBadge, type RunRecord } from "../results/names";

export type PivotRow = { spec: string; label: string } & Record<(typeof BANDS)[number], number | null>;

/** One metric as models × bands (models in the order of sortSpecs: production —
 *  the reference — first, then the universal models). */
export function pivotRows(record: ExperimentRecord, scope: string, metric: MetricKey): PivotRow[] {
  const out: PivotRow[] = [];
  for (const spec of recordSpecs(record)) {
    const perBand = metricsFor(record, scope, spec)?.per_band;
    if (!perBand) continue;
    const row = { spec, label: record.model_labels?.[spec] ?? spec } as PivotRow;
    for (const b of BANDS) row[b] = num(perBand[b]?.[metric]);
    out.push(row);
  }
  return out;
}

/** The best model per band for the metric's direction (none for counts). */
export function pivotBest(rows: readonly PivotRow[], metric: MetricKey): Partial<Record<(typeof BANDS)[number], string>> {
  const better = METRIC_BY_KEY[metric]?.better;
  const out: Partial<Record<(typeof BANDS)[number], string>> = {};
  if (!better || rows.length < 2) return out;               // one model is not "the best" of anything
  const score = (v: number) => (better === "lower" ? v : better === "higher" ? -v : Math.abs(v - 1));
  for (const b of BANDS) {
    let best: { spec: string; s: number } | null = null;
    for (const r of rows) {
      const v = r[b];
      if (v == null) continue;
      const s = score(v);
      if (!best || s < best.s) best = { spec: r.spec, s };
    }
    if (best) out[b] = best.spec;
  }
  return out;
}

export type DeltaMag = { spec: string; label: string; ratio: number; dm: number | null; warn: boolean };

/** Each model's total flux against the LR in one band (pooled or one tile):
 *  Δm = −2.5 log10(SR/LR), warned beyond 0.1 mag. Models without the band are left out. */
export function deltaMags(record: ExperimentRecord, scope: string, band: string): DeltaMag[] {
  const out: DeltaMag[] = [];
  for (const spec of recordSpecs(record)) {
    const ratio = num(metricsFor(record, scope, spec)?.per_band?.[band]?.flux_ratio);
    if (ratio == null) continue;
    const dm = fluxDeltaMag(ratio);
    out.push({ spec, label: record.model_labels?.[spec] ?? spec, ratio, dm, warn: deltaMagWarn(dm) });
  }
  return out;
}

/* ── one color per model ──────────────────────────────────────────────── */

/** Each spec's color, in the record's model order (sortSpecs): the
 *  categorical cycle for production, milestones and older products (counted
 *  among themselves, so adding universal models changes none of theirs), and
 *  ONE viridis ramp over the universal models — a dozen of them against
 *  production stay apart, where the 8-colour cycle would repeat. */
export function specColors(specs: readonly string[]): Record<string, string> {
  const sorted = sortSpecs(specs);
  const n = sorted.filter(isUniversalSpec).length;
  const out: Record<string, string> = {};
  let cat = 0, ramp = 0;
  for (const spec of sorted) {
    if (isUniversalSpec(spec)) out[spec] = viridis(n > 1 ? 0.1 + (0.8 * ramp++) / (n - 1) : 0.5);
    else out[spec] = categorical(cat++);
  }
  return out;
}

/* ── the history's headline ────────────────────────────────────────────── */

/** A model's worst-band holes; `best` = the fewest of every model that ran
 *  (production did not), `of` = the best of that many other models. */
export type Headline = { spec: string; label: string; badge?: RunBadge; holes: number; band: string; best?: boolean; of?: number };

const worstOf = (spec: string, m: Metrics | null | undefined, record: RunRecord): Headline | null => {
  const w = worstHoles(m);
  if (!w) return null;
  const { name, badge } = runModelName(record, spec, "short");
  return { spec, label: name, ...(badge ? { badge } : {}), holes: w.holes, band: bandLabel(w.band || "VIS") };
};

const fewest = (hs: readonly Headline[]): Headline | null =>
  hs.reduce<Headline | null>((a, b) => (!a || b.holes < a.holes ? b : a), null);

/** The history's headline result: the worst-band hole % of production, then
 *  the other model with the fewest holes (`of` = out of how many, when several
 *  ran); when production did not run, the model with the fewest
 *  holes (`best`). */
export function headline(record: Pick<ExperimentSummary, "summary" | "resolved">): Headline[] {
  const summary = record.summary ?? {};
  const scored = sortSpecs(Object.keys(summary)).map((spec) => worstOf(spec, summary[spec], record)).filter((h): h is Headline => !!h);
  const production = scored.find((h) => h.spec === "production");
  const others = scored.filter((h) => h !== production);
  const top = fewest(others);
  // "the fewest" and "best of" need more than one to choose from
  if (!production) return top ? [others.length > 1 ? { ...top, best: true } : top] : [];
  if (!top) return [production];
  return [production, others.length > 1 ? { ...top, of: others.length } : top];
}

/** The headline as one cell: "257 (production then) 20.2 % (J) · 211 6.3 % (Y),
 *  best of 3 others". */
export function headlineText(record: Pick<ExperimentSummary, "summary" | "resolved">): string {
  const suffix = (h: Headline) => (h.best ? ", the fewest" : h.of ? `, best of ${h.of} others` : "");
  return headline(record)
    .map((h) => `${h.label}${h.badge ? ` (${h.badge})` : ""} ${formatMetric("hole_pct", h.holes)} % (${h.band})${suffix(h)}`)
    .join(" · ");
}

/** A piece of the page's sentence: text, a number, a glossary word, or the
 *  badge that stands beside a model's name. */
export type SentencePiece = { text: string; num?: boolean; warn?: boolean; term?: "holes"; badge?: RunBadge };

/** The sentence as plain text (a badge in brackets). */
export const sentenceWords = (pieces: readonly SentencePiece[]): string =>
  pieces.map((p) => (p.badge ? `(${p.text})` : p.text)).join("");

/** The page's one sentence for the scope (pooled over the tiles, or one
 *  tile): production's worst-band holes against the best other model's;
 *  without production, the model with the fewest holes. Null when nothing is scored in the scope. */
export function compareSentence(record: ExperimentRecord, scope: string): SentencePiece[] | null {
  const scored = recordSpecs(record)
    .map((spec) => worstOf(spec, metricsFor(record, scope, spec), record))
    .filter((h): h is Headline => !!h);
  if (!scored.length) return null;
  const prod = scored.find((h) => h.spec === "production");
  const subject = prod ?? scored.reduce((a, b) => (b.holes < a.holes ? b : a));
  const others = scored.filter((h) => h.spec !== subject.spec);
  const against = prod ? fewest(others) : null;
  const pct = (v: number) => `${formatMetric("hole_pct", v)} %`;
  const t = (text: string): SentencePiece => ({ text });
  const out: SentencePiece[] = [];
  const nTiles = record.tiles?.length ?? 0;
  if (scope === "pooled") out.push(t("On "), { text: formatCount(nTiles), num: true }, t(` tile${nTiles === 1 ? "" : "s"}, `));
  else out.push(t(`On ${scope}, `));
  // the sentence has room for the whole name; the badge says which production
  const longName = (h: Headline): SentencePiece[] => {
    const { name, badge } = runModelName(record, h.spec);
    return badge ? [t(`${name} `), { text: badge, badge }] : [t(name)];
  };
  out.push(...longName(subject), t(" leaves "), { text: "holes", term: "holes" }, t(" in "),
    { text: pct(subject.holes), num: true, warn: !!against && subject.holes > against.holes });
  out.push(t(` of the bright pixels of its worst band (${subject.band})`));
  if (against) {
    out.push(t(", against "), { text: pct(against.holes), num: true }, t(" for "), ...longName(against), t(` (${against.band})`));
    if (others.length > 1) out.push(t(`, the best of ${others.length} other models`));
  }
  out.push(t("."));
  return out;
}

/** "seed vs pruning · 2026-09-27"; an unnamed run says what it ran:
 *  "257 (production then), 249, 257 @ 4M +2 · 100 tiles · 2026-10-30". */
export function comparisonLabel(
  e: Pick<ExperimentSummary, "id" | "label" | "created" | "models" | "tiles" | "resolved">,
): string {
  const date = e.created ? formatDate(e.created) : "";
  if (e.label) return date ? `${e.label} · ${date}` : e.label;
  const specs = sortSpecs(e.models ?? []);
  if (!specs.length) return e.id;
  const names = specs.slice(0, 3).map((s) => runModelName(e, s, "short").text).join(", ");
  const more = specs.length > 3 ? ` +${specs.length - 3}` : "";
  const n = e.tiles?.length ?? 0;
  return [`${names}${more}`, n ? `${formatCount(n)} tile${n === 1 ? "" : "s"}` : "", date].filter(Boolean).join(" · ");
}

/* ── cached outputs ────────────────────────────────────────────────────── */

/** Which of a run's models still have their SR of a tile. `tiers` are the
 *  viewer's tiers of that tile (undefined = not known: every model is
 *  offered); `saved` is the tile's listed outputs, to tell an SR a later run
 *  replaced (another checkpoint) from this run's. */
export function cachedSpecs(
  record: Pick<ExperimentRecord, "fingerprints" | "results">, ref: string, specs: readonly string[],
  tiers: readonly string[] | undefined, saved: TileRow["models"],
): string[] {
  if (!tiers) return [...specs];
  return specs.filter((spec) => {
    if (!tiers.includes(`m:${spec}`)) return false;
    const ran = record.results?.[ref]?.[spec]?.fingerprint ?? record.fingerprints?.[spec];
    const now = saved?.[spec]?.fingerprint;
    return !ran || !now || ran === now;
  });
}

/* ── the long-form CSV (every metric of every model × band) ────────────── */

/** RFC 4180 cells; a text cell that a spreadsheet would run as a formula
 *  (= + - @) is prefixed with ' (the kit DataTable's rule). */
export function csvText(rows: readonly (readonly (string | number | null | undefined)[])[]): string {
  const cell = (v: string | number | null | undefined): string => {
    if (v == null) return "";
    if (typeof v === "number") return Number.isFinite(v) ? String(v) : "";
    let s = v;
    if (/^[=+\-@]/.test(s)) s = `'${s}`;
    return /[",\n\r]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
  };
  return rows.map((r) => r.map(cell).join(",")).join("\n");
}

export function longCsv(record: ExperimentRecord, scope: string): string {
  const head = ["model", "label", "band", ...METRICS.map((m) => m.label)];
  const body = metricRows(record, scope).map((r) => [
    r.spec, r.label, r.band, ...METRICS.map((m) => num(r[m.key])),
  ]);
  return csvText([head, ...body]);
}

/* ── New comparison: target sets ───────────────────────────────────────── */

export type CompareSetId = "poster" | "nexus" | "lenses" | "galaxies";

/** A set's tile refs: the poster galaxy, the NEXUS tiles of the shared tile
 *  selection, every lens candidate or Q1 galaxy of the evaluation store. */
export function setRefs(set: CompareSetId, from: {
  selection: readonly string[]; evals: readonly TileRow[]; posters: readonly TileRow[];
}): string[] {
  if (set === "poster") return from.posters.map((t) => t.ref);
  if (set === "nexus") return from.selection.filter((r) => r.startsWith("nexus/"));
  const kind = set === "lenses" ? "lens" : "galaxy";
  return from.evals.filter((t) => t.extras?.kind === kind).map((t) => t.ref);
}
