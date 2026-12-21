/* What Models › Train says before a submit (pure; tested in
   trainSummary.test.ts): the facts of each new or continued model from the
   preview's resolved settings, what differs from the recipe or a past job,
   where the run goes and for how long, and whether the resources are ones the
   partition accepts. Nothing here changes what is submitted. */
import type { Fact } from "../../ui";
import { modelName, modelOfSpec, stepText } from "../shared/modelName";
import type { Recommendation } from "../shared/resourceAdviceModel";
import { validateResources, type Step } from "../runs/steps/stepForm";
import { settingLabel, type Resources, type SettingField } from "./trainModel";

/* ── the preview ───────────────────────────────────────────────────────── */

export type PreviewModel = {
  name: string;
  /** False: a continued model nothing records; only what the run decides. */
  known: boolean;
  network: string | null;
  values: Record<string, string>;
  recorded: string[];
};
export type DiffRow = { setting: string; before: string | null; after: string; config: boolean; models: number[] };
export type Comparison = { against: "recipe" | "own" | "job"; job: string | null; rows: DiffRow[]; unknown: number[] };
export type TestLimits = { max_seconds: number; cpus_per_gpu: number };
export type Preview = {
  ok: boolean; mode: string; member_names: string[]; count: number;
  array: { tasks: number; max_parallel: number } | null;
  command: string[]; command_text: string; base_seed: string | number | null; star_prior: boolean;
  params?: Record<string, unknown>;
  models?: PreviewModel[]; comparison?: Comparison; overridden?: string[]; unread?: string[];
  test_limits?: TestLimits | null;
};

/* ── names ─────────────────────────────────────────────────────────────── */

export const nameOf = (name: string, kind: string | null): string => modelName(name, "long", { polish: kind === "POLISH" });

/** "EuclidPOLISH 280", "EuclidPOLISH 280, 281" or "EuclidPOLISH 280–283". */
export function namesOf(names: readonly string[], kind: string | null): string {
  if (names.length === 1) return nameOf(names[0], kind);
  const numbers = names.map((n) => modelOfSpec(n)?.number);
  if (numbers.some((n) => n == null)) return names.join(", ");
  const first = numbers[0]!, range = numbers.every((n, i) => n === first + i);
  const rest = range && names.length > 2 ? `–${numbers[numbers.length - 1]}` : `, ${numbers.slice(1).join(", ")}`;
  return `${nameOf(names[0], kind)}${rest}`;
}

/* ── values in words ───────────────────────────────────────────────────── */

const STEP_SETTINGS: ReadonlySet<string> = new Set(["steps", "extra_steps", "target_steps"]);

export function valueWords(name: string, text: string, fields: readonly SettingField[]): string {
  if (text === "") return "none";
  const field = fields.find((f) => f.name === name);
  if (field?.type === "bool" || name === "plateau_lr_enabled") return text === "1" ? "on" : "off";
  if (STEP_SETTINGS.has(name) && Number.isFinite(Number(text))) return stepText(Number(text));
  if (name === "loss") return text.toUpperCase();
  return text;
}

const off = (v: string | undefined) => v === undefined || v === "" || v === "off" || Number(v) === 0;

function kneeWords(v: Record<string, string>): string | null {
  const knees = (v.asinh_knees ?? "").split(",").filter(Boolean).map(Number);
  if (knees.length > 1) {
    const learned = v.learn_output_knee === "1" ? `, learned output knee from ${v.output_knee || "the default"}` : "";
    return `${knees.length} knees from ${Math.min(...knees)} to ${Math.max(...knees)} e⁻${learned}`;
  }
  return v.asinh_knee ? `knee ${v.asinh_knee} e⁻` : null;
}

/** The settings of one model, one row each. `run` says how long (continue). */
export function modelFacts(model: PreviewModel, fields: readonly SettingField[], length: string | null): Fact[] {
  const v = model.values;
  const weights = fields.filter((f) => f.group === "penalties" && f.unset === "0");
  const penalties = weights.filter((f) => !off(v[f.name])).map((f) => `${settingLabel(f.name).toLowerCase()} ${v[f.name]}`);
  const network = [model.network, v.num_res_blocks && `${v.num_res_blocks} blocks`, kneeWords(v),
    v.icnr !== undefined && `ICNR ${v.icnr === "1" ? "on" : "off"}`].filter(Boolean).join(", ");
  const loss = v.loss ? `${v.loss.toUpperCase()}${off(v.loss_floor) ? "" : `, floor ${v.loss_floor}`}` : "";
  const steps = [length ?? (v.steps && `${valueWords("steps", v.steps, fields)} steps`),
    v.batch_size && `batch ${v.batch_size}`].filter(Boolean).join(", ");
  return [
    !model.known && { label: "Settings", value: "No record of how this model was trained: it keeps its own." },
    network && { label: "Network", value: network },
    loss && { label: "Loss", value: loss },
    model.known && weights.length > 0 && { label: "Penalties", value: penalties.join(", ") || "none" },
    steps && { label: "Steps", value: steps },
  ].filter(Boolean) as Fact[];
}

/** The data options that are on, and the learning-rate schedule. */
export function dataFacts(model: PreviewModel, fields: readonly SettingField[]): Fact[] {
  const v = model.values;
  const data = fields.filter((f) => (f.group === "observation" || f.group === "scene") && f.name !== "forward_onthefly");
  // The PSF distribution and the saturation are System › Config's, so they are no field of the form.
  const names = [...["psf_warp_prob", "psf_warp_alpha_max", "psf_warp_sigma", "saturation_mask_prob"], ...data.map((f) => f.name)];
  const on = names.filter((n) => !off(v[n])).map((n) => `${settingLabel(n)} ${valueWords(n, v[n], fields)}`);
  if (v.forward_onthefly !== undefined) on.unshift(v.forward_onthefly === "1" ? "Live forward model" : "Stored records");
  const schedule = [
    v.lr_peak && `peak LR ${v.lr_peak}`, v.lr_final && `cosine to ${v.lr_final}`,
    v.lr_warmup_steps && `warmup ${valueWords("steps", v.lr_warmup_steps, fields)} steps`,
    v.plateau_lr_enabled !== undefined && `plateau guard ${v.plateau_lr_enabled === "1" ? "on" : "off"}`,
  ].filter(Boolean).join(", ");
  return [
    on.length > 0 && { label: "Data options", value: on.join(" · ") },
    schedule && { label: "Schedule", value: schedule.charAt(0).toUpperCase() + schedule.slice(1) },
  ].filter(Boolean) as Fact[];
}

export type ModelGroup = { names: string[]; model: PreviewModel };

/** Models with the same settings, together. */
export function groupModels(models: readonly PreviewModel[]): ModelGroup[] {
  const groups = new Map<string, ModelGroup>();
  for (const m of models) {
    const key = JSON.stringify([m.known, m.network, m.values]);
    const found = groups.get(key);
    if (found) found.names.push(m.name);
    else groups.set(key, { names: [m.name], model: m });
  }
  return [...groups.values()];
}

/** The length of a continued run, in words. */
export function continueLength(params: Record<string, string>): string | null {
  if (params.mode !== "continue") return null;
  if (params.continue_basis === "target") return params.target_steps ? `up to step ${stepText(Number(params.target_steps))}` : null;
  return params.extra_steps ? `${stepText(Number(params.extra_steps))} more steps` : null;
}

/* ── how it differs ────────────────────────────────────────────────────── */

export const comparedWith = (c: Pick<Comparison, "against" | "job">): string =>
  c.against === "job" ? `Compared with job ${c.job}` : c.against === "own" ? "Compared with how the models were trained" : "Compared with the recipe";

export const sameAs = (c: Pick<Comparison, "against" | "job">): string =>
  c.against === "job" ? `Identical to job ${c.job} except the seed.`
    : c.against === "own" ? "The same settings as the models were trained with." : "Same as the recipe.";

/** One row per difference, "label: before → after", naming the models when
 *  not all of them differ. */
export function diffFacts(c: Comparison, models: readonly PreviewModel[], fields: readonly SettingField[]): Fact[] {
  return c.rows.map((row) => {
    const some = row.models.length < models.length
      ? namesOf(row.models.map((i) => models[i].name), models[row.models[0]]?.network ?? null) : "";
    const notes = [row.config && "from System › Config", some].filter(Boolean).join(", ");
    const before = row.before === null ? "not recorded" : valueWords(row.setting, row.before, fields);
    return { label: settingLabel(row.setting), value: `${before} → ${valueWords(row.setting, row.after, fields)}${notes ? ` (${notes})` : ""}` };
  });
}

/** What a clone asks of the cluster that its job did not. */
export function resourceDiffs(
  job: { partition?: string | null; req_cpus?: number | null; req_memory?: string | null; req_time_limit?: string | null },
  now: Resources, partition: string,
): Fact[] {
  const rows: [string, string | null | undefined, string][] = [
    ["Partition", job.partition, partition], ["CPUs per model", job.req_cpus ? String(job.req_cpus) : null, now.n_cpus],
    ["Memory per model", job.req_memory, now.memory], ["Time limit per model", job.req_time_limit, now.time_limit],
  ];
  return rows.filter(([, before, after]) => !!before && before !== after)
    .map(([label, before, after]) => ({ label, value: `${before} → ${after}` }));
}

/* ── where and how long ────────────────────────────────────────────────── */

/** Seconds of `SS`, `MM:SS`, `HH:MM:SS` or `D-HH:MM:SS`, as the server reads a
 *  time limit; null for anything else. */
export function durationSeconds(text: string): number | null {
  const [clock, days] = text.trim().split("-").reverse();
  const parts = clock.split(":").map(Number);
  if (!clock || parts.length > 3 || [...parts, Number(days ?? 0)].some((n) => !Number.isFinite(n))) return null;
  const [h, m, s] = [...Array(3 - parts.length).fill(0), ...parts];
  return Number(days ?? 0) * 86400 + h * 3600 + m * 60 + s;
}

export const TEST_LIMIT_S = 12 * 3600;
export const TEST_LIMIT_TEXT = "12:00:00";

/** The errors of the resource fields: the step's rules, and the test
 *  partition's 12 h. */
export function resourceErrors(step: Step, r: Resources, onTest: boolean): Partial<Record<keyof Resources, string>> {
  const out: Partial<Record<string, string>> = validateResources(step, { ...r, n_gpus: "1" });
  if (onTest && !out.time_limit && (durationSeconds(r.time_limit) ?? 0) > TEST_LIMIT_S) {
    out.time_limit = `the test partition allows at most ${TEST_LIMIT_TEXT}`;
  }
  return out;
}

/** A time limit nobody typed (from the step or a past job), within the test
 *  partition's 12 h there. */
export const fitTime = (r: Resources, onTest: boolean): Resources =>
  (onTest && (durationSeconds(r.time_limit) ?? 0) > TEST_LIMIT_S ? { ...r, time_limit: TEST_LIMIT_TEXT } : r);

const hours = (h: number): string => (h >= 10 ? String(Math.round(h)) : h >= 1 ? h.toFixed(1) : `${Math.max(1, Math.round(h * 60))} min`);
const hoursText = (h: number): string => (h >= 1 ? `${hours(h)} h` : hours(h));

export type Estimate = {
  /** "About 4.7 h per model, 2 models, 9.4 GPU-hours, billed". */
  line: string;
  /** Set when the run would not fit in the time limit. */
  over: string | null;
};

/** The expected duration and GPU-hours, from the advisor's measured rate. */
export function estimate(rec: Recommendation | null, run: { count: number; billed: boolean; timeLimit: string; measuredOn?: string | null }): Estimate {
  const models = `${run.count} model${run.count === 1 ? "" : "s"}`;
  const cost = run.billed ? "billed" : "free";
  const rate = rec?.basis?.rate_s_per_unit, units = rec?.basis?.units;
  if (!rate || !units) return { line: `Duration not estimated, ${models}, ${cost}`, over: null };
  const each = (rate * units) / 3600;
  const elsewhere = run.measuredOn ? ` (rate measured on ${run.measuredOn})` : "";
  const limit = durationSeconds(run.timeLimit);
  return {
    line: `About ${hoursText(each)} per model, ${models}, ${(each * run.count).toFixed(1)} GPU-hours, ${cost}${elsewhere}`,
    over: limit !== null && each * 3600 > limit
      ? `Longer than the time limit of ${run.timeLimit}: the run would stop there and could be continued.` : null,
  };
}
