/* Synthetic › Status and the realism verdicts shared by the ingredient tabs
   (pure; statusModel.test.ts): each row's one verdict number with its unit,
   the page's conclusion and next step, what the records were made with, the last field statistics
   (a stale cache keeps its result, flagged) and the realized background
   noise per band. No React, no fetch. */
import type { Tone } from "../../ui";
import { formatCount, formatNumber, formatRelative } from "../../format";
import type {
  Band, Comparison, FieldComparison, GalaxyPayload, OverviewItem, OverviewPayload, PixelsPayload, StarPayload,
} from "./api";
import type { Cluster } from "./jobs";
import { generatedDensity } from "./stars/model";

export type Verdict = { text: string; tone?: Tone };

/** The payloads a verdict may read (each optional: a row shows what it has). */
export type VerdictContext = {
  galaxies?: GalaxyPayload | null;
  stars?: StarPayload | null;
  pixels?: PixelsPayload | null;
};

/** Relative difference that turns a synthetic-vs-reference number warn-toned. */
export const TOLERANCE = { density: 0.05, noise: 0.1, power: 0.25 } as const;

const num = (v: unknown): number | null => (typeof v === "number" && Number.isFinite(v) ? v : null);
const sig3 = (v: number) => formatNumber(v, { sig: 3 });
const pct = (fraction: number) => `${Math.round(100 * fraction)}%`;
const bandShort = (band: string) => band.replace(/_E$/, "");
/** A signed display number with the typographic minus ("−0.15"), as the console writes negatives. */
export const minus = (text: string) => text.replace(/^-/, "\u2212");
/** "a–b" for a range of two-decimal values, one number when they agree. */
const range2 = (values: readonly number[]) => {
  const lo = Math.min(...values).toFixed(2), hi = Math.max(...values).toFixed(2);
  return lo === hi ? lo : `${lo}–${hi}`;
};
/** "Y", "Y and H", "Y, J and H". */
const bandList = (bands: readonly string[]) => listText(bands.map(bandShort));

/** "generated 5.03 vs prior 5.08 stars arcmin⁻²", warn-toned outside the tolerance. */
function versus(generated: number | null, prior: number | null, unit: string): Verdict | null {
  if (prior == null) return null;
  if (generated == null) return { text: `prior ${sig3(prior)} ${unit}` };
  const off = prior > 0 ? Math.abs(generated / prior - 1) > TOLERANCE.density : false;
  return { text: `generated ${sig3(generated)} vs prior ${sig3(prior)} ${unit}`, tone: off ? "warn" : undefined };
}

/** Generated vs prior galaxy surface density over the prior's whole range. */
export function galaxyDensities(galaxies: GalaxyPayload | null | undefined): { generated: number | null; prior: number | null } {
  const synthetic = galaxies?.sources.synthetic;
  const generated = synthetic?.available && synthetic.rows != null && synthetic.area_arcmin2
    ? synthetic.rows / synthetic.area_arcmin2 : null;
  return { generated, prior: num(galaxies?.calibration.candidate?.generation.surface_density_arcmin2) };
}

/** The last field statistics: the current cache, else the one built at an
 *  older schema (`stale`), else none. A current-schema cache is stale too
 *  when its inputs changed (the availability says so). */
export function lastComparison(p: PixelsPayload | null | undefined): { comparison: Comparison | null; stale: boolean } {
  if (!p) return { comparison: null, stale: false };
  if (p.comparison) return { comparison: p.comparison, stale: !p.availability.comparison_cache?.fresh };
  return { comparison: p.previous ?? null, stale: !!p.previous };
}

export type BandNoise = { band: Band; synthetic: number; real: number; ratio: number };

/** Realized background noise per band: the median over fields of the robust
 *  σ (1.4826 × MAD) of the synthetic and real LR, and their ratio. */
export function backgroundNoise(fields: FieldComparison): BandNoise[] {
  return fields.bands.flatMap((band) => {
    const synthetic = num(fields.summary.synthetic[band]?.robust_std?.median);
    const real = num(fields.summary.real[band]?.robust_std?.median);
    return synthetic != null && real != null && real > 0 ? [{ band, synthetic, real, ratio: synthetic / real }] : [];
  });
}

/** "VIS 1.00 · Y 0.88 · J 0.95 · H 0.86": the ratio per band (synthetic ÷ real). */
export const noiseRatiosText = (rows: readonly BandNoise[]) =>
  rows.map((r) => `${bandShort(r.band)} ${r.ratio.toFixed(2)}`).join(" · ");

/** Worst |ratio − 1| of the realized noise is outside the tolerance. */
export const noiseOff = (rows: readonly BandNoise[]) => rows.some((r) => Math.abs(r.ratio - 1) > TOLERANCE.noise);

/** The realized-noise verdict over every band: "1.00" when one band, else the
 *  range with the worst band named ("0.86–1.00, H worst"), warn-toned when any
 *  band is outside the tolerance; null without rows. */
export function noiseVerdict(rows: readonly BandNoise[]): Verdict | null {
  if (!rows.length) return null;
  const worst = rows.reduce((a, b) => (Math.abs(b.ratio - 1) > Math.abs(a.ratio - 1) ? b : a));
  const span = range2(rows.map((r) => r.ratio));
  const off = noiseOff(rows);
  const text = rows.length === 1 ? `${span} (${bandShort(worst.band)})` : off ? `${span}, ${bandShort(worst.band)} worst` : `${span} in every band`;
  return { text, tone: off ? "warn" : undefined };
}

export type ScaleScore = { band: Band; overlap: number; power: number; powerOff: boolean };

/** The power ratio (synthetic ÷ real) is outside the tolerance. */
export const powerOff = (ratio: number) => Math.abs(ratio - 1) > TOLERANCE.power;

/** The per-band scale-spectrum scores (medians), VIS first, and the bands
 *  whose power ratio is off (in band order); null without any score. */
export function scaleVerdict(fields: FieldComparison): { vis: ScaleScore | null; scores: ScaleScore[]; off: ScaleScore[] } | null {
  const scores = fields.bands.flatMap((band): ScaleScore[] => {
    const s = fields.scale_similarity[band];
    const overlap = num(s?.overlap?.median), power = num(s?.variance_ratio?.median);
    return overlap != null && power != null ? [{ band, overlap, power, powerOff: powerOff(power) }] : [];
  });
  if (!scores.length) return null;
  const off = scores.filter((s) => s.powerOff);
  return { vis: scores.find((s) => s.band === "VIS") ?? null, scores, off };
}

/** One Status row's verdict: a number with its unit, or null. */
export function rowVerdict(item: OverviewItem, ctx: VerdictContext = {}, now = Date.now()): Verdict | null {
  const f = item.facts;
  switch (item.id) {
    case "galaxy-model": {
      const d = galaxyDensities(ctx.galaxies);
      return versus(d.generated, d.prior ?? num(f.surface_density_arcmin2), "galaxies arcmin⁻²");
    }
    case "star-prior": {
      const c = ctx.stars?.distribution?.density_comparison;
      return versus(c ? generatedDensity(c) : null, num(c?.model_density_arcmin2) ?? num(f.density_arcmin2), "stars arcmin⁻²");
    }
    case "noise-model": {
      const last = lastComparison(ctx.pixels);
      const rows = last.comparison ? backgroundNoise(last.comparison.fields) : [];
      const v = noiseVerdict(rows);
      if (v) return { text: `background σ syn/real ${v.text}${last.stale ? " (last result)" : ""}`, tone: v.tone };
      const positions = num(f.positions);
      return positions ? { text: `${formatCount(positions)} measured Q1 positions` } : null;
    }
    case "psf": {
      const empirical = (f.empirical as string[] | undefined) ?? [];
      const fallback = (f.gaussian_fallback as string[] | undefined) ?? [];
      const uncached = (f.not_cached as string[] | undefined) ?? [];
      const total = empirical.length + fallback.length + uncached.length;
      if (!total) return null;
      if (fallback.length) return { text: `Gaussian fallback in ${fallback.join(", ")}`, tone: "warn" };
      if (!uncached.length) return { text: `empirical in ${total} of ${total} bands` };
      return { text: empirical.length ? `empirical in ${empirical.join(", ")}; ${uncached.join(", ")} not synced here` : "not synced here" };
    }
    case "tng-radii": {
      const valid = num(f.valid_count), expected = num(f.expected_count);
      if (valid == null || expected == null) return null;
      return { text: `${formatCount(valid)} of ${formatCount(expected)} radii valid`, tone: valid < expected ? "warn" : undefined };
    }
    case "saturation": {
      const base = num(f.base_probability), bright = num(f.bright_probability);
      const ramp = f.ramp_well_ratios as number[] | undefined;
      if (base == null || bright == null || !ramp || ramp.length !== 2) return null;
      return { text: `blackout ${pct(base)} → ${pct(bright)} of cores from ${formatNumber(ramp[0])}× to ${formatNumber(ramp[1])}× the well` };
    }
    case "training-catalog": {
      const all = num(f.population_fields_with_training), shown = num(f.population_fields);
      return f.cached && all != null && shown != null && all > shown ? { text: `${formatCount(all - shown)} training fields` } : null;
    }
    case "galaxy-plots": {
      const at = f.built_at;
      return typeof at === "string" && at ? { text: `built ${formatRelative(at, now)}` } : null;
    }
    case "comparison-cache": {
      const last = lastComparison(ctx.pixels);
      const v = last.comparison ? scaleVerdict(last.comparison.fields) : null;
      if (!v) return null;
      const text = v.off.length
        ? `power syn/real ${range2(v.off.map((s) => s.power))} in ${bandList(v.off.map((s) => s.band))}`
        : v.vis ? `VIS overlap ${v.vis.overlap.toFixed(2)}, power within ${pct(TOLERANCE.power)} in every band` : null;
      return text ? { text: `${text}${last.stale ? " (last result)" : ""}`, tone: v.off.length ? "warn" : undefined } : null;
    }
    default:
      return null;
  }
}

/** The ingredients `synthetic_generate` refuses to run without. */
const GATE_IDS = new Set(["galaxy-model", "star-prior"]);
/** Rows that only feed the realism checks, whatever group the server put them in. */
const CHECK_IDS = new Set(["training-catalog"]);

/** The Status groups: what must be ready before a generation, what changes what
 *  is drawn, and what only the realism checks read. */
export function statusGroups(items: readonly OverviewItem[]): { gate: OverviewItem[]; drawn: OverviewItem[]; checks: OverviewItem[] } {
  const checks = (i: OverviewItem) => i.group === "diagnostic" || CHECK_IDS.has(i.id);
  return {
    gate: items.filter((i) => GATE_IDS.has(i.id)),
    drawn: items.filter((i) => !GATE_IDS.has(i.id) && !checks(i)),
    checks: items.filter((i) => !GATE_IDS.has(i.id) && checks(i)),
  };
}

/** The ingredient's own state in one word, beside its dot. */
export function stateWord(item: OverviewItem): string {
  if (item.state === "ok") return "ready";
  if (item.state === "bad") return "blocking";
  if (item.state === "unknown") return "unknown";
  return item.group === "diagnostic" ? "out of date" : "check";
}

export type RecordsCell = { text: string; tone: Tone; tip: string };

/** What the local records were made with, for one ingredient's row. */
export function recordsCell(item: OverviewItem): RecordsCell {
  const tick = item.records;
  if (tick) {
    const text = tick.state === "current" ? "built with it" : tick.state === "predates" ? "older" : "not checked";
    const tone: Tone = tick.state === "current" ? "good" : tick.state === "predates" ? "warn" : "neutral";
    return { text, tone, tip: tick.detail };
  }
  const used = item.facts.records_psf_kinds as Record<string, string> | null | undefined;
  if (item.id === "psf" && used && Object.keys(used).length) {
    const gauss = Object.entries(used).filter(([, k]) => k !== "empirical").map(([b]) => b);
    return gauss.length
      ? { text: `Gaussian PSF in ${gauss.join(", ")}`, tone: "warn", tip: "The generation run of the local records used the Gaussian fallback there." }
      : { text: "empirical ePSFs", tone: "good", tip: "The generation run of the local records used empirical ePSFs in every band." };
  }
  return { text: "not recorded", tone: "neutral", tip: "The records do not say which version of this they were made with." };
}

/** How a lead sentence names each ingredient. */
const INGREDIENT_WORDS: Record<string, string> = {
  "galaxy-model": "galaxy model", "star-prior": "stellar prior", "noise-model": "noise model", psf: "PSF",
  "tng-radii": "TNG radii", saturation: "saturation rule",
};
const ingredientWords = (i: OverviewItem) => INGREDIENT_WORDS[i.id] ?? i.label;

/** The Status page's conclusion and next step. `generate` says what the
 *  generation is for: "needed" (no records, or older ones), "optional", or
 *  "blocked". */
export type StatusLead = { conclusion: string; tone: Tone; next: string; generate: "needed" | "optional" | "blocked" };

export function statusLead(data: OverviewPayload, cluster: Cluster, now = Date.now()): StatusLead {
  const first = cluster === "on" ? "" : cluster === "off" ? "connect to FASRC, then " : "check the FASRC connection, then ";
  const step = (text: string) => `Next: ${first}${text}.`;
  if (!data.gate.ready) {
    const n = data.gate.blockers.length;
    return {
      conclusion: `Generation is blocked: ${n} ingredient${n === 1 ? " is" : "s are"} not ready.`, tone: "bad",
      next: "Next: fix what is listed below.", generate: "blocked",
    };
  }
  const at = data.records?.generated_at;
  if (!at) {
    return {
      conclusion: "Ready to generate. This machine holds no records yet.", tone: "warn",
      next: step("generate the validate and test records on FASRC"), generate: "needed",
    };
  }
  const age = formatRelative(at, now);
  const older = data.items.filter((i) => i.records?.state === "predates");
  if (older.length) {
    return {
      conclusion: `Your local records were generated ${age} and miss the current ${listText(older.map(ingredientWords))}.`,
      tone: "warn", next: step("regenerate them on FASRC"), generate: "needed",
    };
  }
  const unchecked = data.items.filter((i) => i.records?.state === "unknown");
  const caveat = unchecked.length ? ` The ${listText(unchecked.map(ingredientWords))} could not be checked.` : "";
  return {
    conclusion: `Your local records were generated ${age}; no ingredient is known to be newer.${caveat}`,
    tone: unchecked.length ? "neutral" : "good", next: "Nothing has to be regenerated.", generate: "optional",
  };
}

/** "the stellar prior and the noise model" style list of row labels. */
export function listText(labels: readonly string[]): string {
  if (labels.length <= 1) return labels.join("");
  return `${labels.slice(0, -1).join(", ")} and ${labels[labels.length - 1]}`;
}
