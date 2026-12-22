/* The Train tab's form model (pure; tested in trainModel.test.ts). The fields
   of the training settings and the recipes of POLISH and EuclidPOLISH come
   from the server (the `task_params` of the ensemble_train step and
   /ensemble/train/recipes.json), so there is no list of settings, defaults or
   rules here: a bad value is refused by the preview in the words of the
   recipe. Every value is the text a form posts. Settings of the network, the
   loss and the penalties belong to one model and travel in `member_spec`; the
   others hold for the job. The values System › Config owns are not among the
   fields, and the step fills them in. */
import type { TaskParam } from "../runs/steps/stepForm";
import { FIELD_BY_NAME } from "../system/configFields";
import type { KneeInfo, MemberRow, TrainingJob, UniversalRow } from "./api";
import { stepText } from "../shared/modelName";
import { isTruthy, kneeText, memberName } from "./model";
import { kneeWords } from "./universal";

export type TrainMode = "add" | "continue" | "fork";
export const POLISH = "POLISH";
export const EUCLID_POLISH = "EuclidPOLISH";
export const MODEL_KINDS = [POLISH, EUCLID_POLISH] as const;
export type ModelKind = (typeof MODEL_KINDS)[number];

export type Values = Record<string, string>;
/** A task param of the step that is a training setting. */
export type SettingField = TaskParam & {
  group: string; unset: string;
  /** A continued model keeps the value it was trained with. */
  kept: boolean;
  /** A setting of the whole run: a continued model takes it from its own
   *  record unless the form gives it. */
  run_wide: boolean;
  /** The text is a comma list. */
  list: boolean;
};
export type Recipe = {
  /** The settings that each model has of its own. */
  settings: string[];
  /** What tells the network apart in a `member_spec` entry. */
  fixed: Record<string, unknown>;
  /** The text of every field. */
  values: Values;
};
export type TrainSchema = { fields: SettingField[]; recipes: Record<ModelKind, Recipe> };

/** One new model. `kind` is null for a cloned fork whose source's network is
 *  not known: its values are then all that the job recorded. */
export type ModelRow = { kind: ModelKind | null; values: Values; seed: string };

export type TrainForm = {
  mode: TrainMode;
  rows: ModelRow[];
  /** The settings that hold for the job. */
  run: Values;
  forkFrom: string;
  forkTrack: "psnr" | "loss";
  members: string[];
  continueBasis: "extra" | "target";
  extraSteps: string;
  targetSteps: string;
  baseSeed: string;
  arrayMaxParallel: string;
};

/** Groups of settings that belong to one model. */
const MODEL_GROUPS: ReadonlySet<string> = new Set(["network", "loss", "penalties"]);

export const settingFields = (params: readonly TaskParam[] | undefined): SettingField[] =>
  (params ?? []).filter((p): p is SettingField => "group" in p);

const pick = (names: readonly string[], values: Values): Values => Object.fromEntries(names.map((n) => [n, values[n] ?? ""]));

/** The job-wide fields of a mode. A continued model keeps its own settings,
 *  so there only those of the run are offered; a switch of its whole run is
 *  not, because a switch cannot be left to the model. */
export const runFields = (schema: TrainSchema, mode: TrainMode): SettingField[] =>
  schema.fields.filter((f) => !MODEL_GROUPS.has(f.group)
    && (mode !== "continue" || (!f.kept && f.name !== "steps" && !(f.run_wide && f.type === "bool"))));

/** The fields of one model: those of its recipe, and what a cloned job set
 *  for this model alone. A fork takes its network from the checkpoint. */
export const rowFields = (schema: TrainSchema, row: ModelRow, mode: TrainMode): SettingField[] =>
  schema.fields.filter((f) => f.name in row.values && (mode !== "fork" || f.group !== "network"));

export const newRow = (schema: TrainSchema, kind: ModelKind): ModelRow => {
  const { settings, values } = schema.recipes[kind];
  return { kind, values: pick(settings, values), seed: "" };
};

const recipeRun = (schema: TrainSchema, kind: ModelKind): Values =>
  pick(runFields(schema, "add").map((f) => f.name), schema.recipes[kind].values);

export const defaultForm = (schema: TrainSchema, kind: ModelKind = EUCLID_POLISH): TrainForm => ({
  mode: "add", rows: [newRow(schema, kind)], run: recipeRun(schema, kind), forkFrom: "", forkTrack: "psnr",
  members: [], continueBasis: "extra", extraSteps: "", targetSteps: "", baseSeed: "", arrayMaxParallel: "4",
});

/** What a blank setting of the whole run of a continued model stands for. */
export const OWN_RUN = "the model's own";

/** A field as the form of a mode shows it: blank, a setting of the whole run
 *  of a continued model is that of the model's own run. */
export const shownField = (f: SettingField, mode: TrainMode): SettingField =>
  (mode === "continue" && f.run_wide ? { ...f, default: null, unset: OWN_RUN } : f);

/** The job-wide values of a mode: a continued model starts with the settings
 *  of its own run (blank), any other job with those of the recipe of `kind`
 *  where they are blank. */
export function runValues(schema: TrainSchema, run: Values, mode: TrainMode, kind: ModelKind): Values {
  const recipe = recipeRun(schema, kind), out = { ...run };
  for (const f of schema.fields) {
    if (f.run_wide && f.name in recipe) out[f.name] = mode === "continue" ? "" : (out[f.name] ?? "").trim() || recipe[f.name];
  }
  return out;
}

/** The form in another mode. */
export const withMode = (schema: TrainSchema, f: TrainForm, mode: TrainMode): TrainForm =>
  ({ ...f, mode, run: runValues(schema, f.run, mode, f.rows[0]?.kind ?? EUCLID_POLISH) });

/** Another network for the rows that `pickRow` names, with its recipe. Once
 *  all models are of one kind, the job-wide values that still stood as in the
 *  other recipe follow. A cloned row without a network only gets its name: it
 *  and the job keep what was recorded. */
export function setKind(schema: TrainSchema, form: TrainForm, kind: ModelKind, pickRow: (i: number) => boolean = () => true): TrainForm {
  const other = new Set(schema.recipes[kind === POLISH ? EUCLID_POLISH : POLISH].settings);
  const own = new Set(schema.recipes[kind].settings);
  const named = (r: ModelRow): ModelRow =>
    ({ ...r, kind, values: Object.fromEntries(Object.entries(r.values).filter(([name]) => own.has(name) || !other.has(name))) });
  const rows = form.rows.map((r, i) => {
    if (!pickRow(i) || r.kind === kind) return r;
    return r.kind ? { ...newRow(schema, kind), seed: r.seed } : named(r);
  });
  if (form.rows.some((r) => r.kind === null) || !rows.every((r) => r.kind === kind)) return { ...form, rows };
  const before = recipeRun(schema, kind === POLISH ? EUCLID_POLISH : POLISH), after = recipeRun(schema, kind);
  const run = Object.fromEntries(Object.entries(form.run).map(([k, v]) => [k, v === before[k] ? after[k] : v]));
  return { ...form, rows, run };
}

/* ── the POST body ─────────────────────────────────────────────────────── */

/** Text as the value a `member_spec` entry holds. Text that is no number
 *  stays text, so that the server can name it. */
function specValue(field: SettingField, text: string): unknown {
  const number = (t: string) => (t.trim() !== "" && Number.isFinite(Number(t)) ? Number(t) : t.trim());
  if (field.type === "bool") return text === "1";
  if (field.type === "int" || field.type === "float") return number(text);
  if (!field.list) return text.trim();
  return text.split(",").filter((t) => t.trim()).map((t) => (t.includes(":") ? t.split(":").map(number) : number(t)));
}

/** The positional `member_spec`: one entry per row, blank fields left out. */
export function buildSpec(schema: TrainSchema, rows: readonly ModelRow[], mode: TrainMode): Record<string, unknown>[] {
  const inherited = new Set(mode === "fork" ? schema.fields.filter((f) => f.group === "network").map((f) => f.name) : []);
  return rows.map((row) => {
    const fixed = row.kind ? schema.recipes[row.kind].fixed : {};
    const entry = Object.fromEntries(Object.entries(fixed).filter(([name]) => !inherited.has(name)));
    for (const f of rowFields(schema, row, mode)) if (row.values[f.name].trim() !== "") entry[f.name] = specValue(f, row.values[f.name]);
    if (row.seed.trim() !== "") entry.seed = Number.isFinite(Number(row.seed)) ? Number(row.seed) : row.seed.trim();
    return entry;
  });
}

/** The form → the POST body of `/ensemble/train/preview` and
 *  `/api/fasrc/steps/ensemble_train/submit` (task params only). */
export function buildParams(schema: TrainSchema, f: TrainForm): Record<string, string> {
  const run: Record<string, string> = {};
  for (const { name } of runFields(schema, f.mode)) if ((f.run[name] ?? "").trim() !== "") run[name] = f.run[name].trim();
  if (f.baseSeed.trim()) run.base_seed = f.baseSeed.trim();
  run.array_max_parallel = f.arrayMaxParallel;
  if (f.mode === "continue") {
    return {
      mode: "continue", members: f.members.join(","), continue_basis: f.continueBasis,
      ...(f.continueBasis === "target" ? { target_steps: f.targetSteps } : { extra_steps: f.extraSteps }), ...run,
    };
  }
  return {
    mode: f.mode, count: String(f.rows.length), ...run, member_spec: JSON.stringify(buildSpec(schema, f.rows, f.mode)),
    ...(f.mode === "fork" ? { fork_from: f.forkFrom, fork_track: f.forkTrack } : {}),
  };
}

/** Whether a model has the real-sky term of its recipe but not the file it
 *  reads: no recipe can know where the real cutouts lie. */
export const lacksRealCutouts = (row: ModelRow): boolean =>
  Number(row.values.real_equivariance || 0) > 0 && !(row.values.real_equivariance_tiles ?? "").trim();

/** What still has to be picked before there is a command to ask for.
 *  `sourceKnown`: the network of the model to fork from is known. */
export function missing(f: TrainForm, sourceKnown: boolean): string | null {
  if (f.mode === "continue") {
    if (!f.members.length) return "pick at least one model to continue";
    return (f.continueBasis === "target" ? f.targetSteps : f.extraSteps).trim() ? null : "say how many steps to train";
  }
  if (f.mode === "fork" && !f.forkFrom) return "pick the model to fork from";
  if (f.mode === "fork" && !sourceKnown) {
    return `The network of ${f.forkFrom} is not known: no model and no job of this machine records it. Pick another source.`;
  }
  if (f.rows.some((r) => r.kind === null)) return "pick the network of each model";
  const without = f.rows.flatMap((r, i) => (lacksRealCutouts(r) ? [`#${i + 1}`] : []));
  return without.length
    ? `The recipe has the real-sky term: give the file with the real cutouts of ${without.join(", ")} (real equivariance tiles, under Penalties), or clear the five real equivariance fields to train without the term`
    : null;
}

/* ── past jobs ─────────────────────────────────────────────────────────── */

const str = (v: unknown, fallback = "") => (v == null || v === "" ? fallback : String(v));

/** A recorded value as the text of its field. */
function fieldText(field: SettingField, value: unknown): string {
  if (field.type === "bool") return isTruthy(value) ? "1" : "0";
  if (Array.isArray(value)) return value.map((v) => (Array.isArray(v) ? v.join(":") : String(v))).join(",");
  const text = str(value);
  // A word that is no choice any more gives way to the default.
  return field.choices && !field.choices.includes(text) ? "" : text;
}

type Entry = Record<string, unknown>;

/** The settings each new model of a job was given: its `member_spec` entry. */
function jobEntries(job: TrainingJob): Entry[] {
  const p = job.params ?? {};
  let spec: unknown = p.member_spec;
  if (typeof spec === "string") { try { spec = JSON.parse(spec); } catch { spec = null; } }
  const entries = Array.isArray(spec) ? spec.map((e) => (e && typeof e === "object" ? (e as Entry) : {})) : [];
  return entries.length ? entries : Array.from({ length: Number(p.count) || job.member_names.length || 1 }, () => ({}));
}

const kneeCount = (value: unknown): number => (Array.isArray(value) ? value : str(value).split(",").filter(Boolean)).length;
const kindOf = (entry: Entry, params: Entry): ModelKind => (kneeCount(entry.asinh_knees ?? params.asinh_knees) > 1 ? EUCLID_POLISH : POLISH);

/** The network of a model as the newest job that created it recorded it
 *  (`jobs` newest first); a fork has the network of its source. Null when no
 *  job tells, or for a network that can no longer be trained. */
export function recordedKind(jobs: readonly TrainingJob[], name: string): ModelKind | null {
  const i = jobs.findIndex((j) => j.mode !== "continue" && j.member_names.includes(name));
  if (i < 0) return null;
  const job = jobs[i], p = job.params ?? {};
  if (job.mode === "fork") return recordedKind(jobs.slice(i + 1), memberName(str(p.fork_from)) ?? "");
  const entry = jobEntries(job)[job.member_names.indexOf(name)] ?? {};
  const kind = kindOf(entry, p);
  return kind === EUCLID_POLISH && !isTruthy(entry.learn_output_knee ?? p.learn_output_knee) ? null : kind;
}

/** A past ensemble_train job → a form (clone / "Repeat last batch"). What the
 *  job left open stays open, and the program's default holds. Seeds and model
 *  names are never cloned. `forkKind` is the network of the fork's source,
 *  null when it is not known: the rows then keep the settings of both recipes. */
export function formFromJob(schema: TrainSchema, job: TrainingJob, forkKind: ModelKind | null = null): TrainForm {
  const p = job.params ?? {};
  const base = defaultForm(schema);
  const mode: TrainMode = job.mode === "continue" || job.mode === "fork" ? job.mode : "add";
  const rows = jobEntries(job).map((entry): ModelRow => {
    const kind = mode === "fork" ? forkKind : kindOf(entry, p);
    const own = new Set((kind ? [kind] : MODEL_KINDS).flatMap((k) => schema.recipes[k].settings));
    const fields = schema.fields.filter((f) => own.has(f.name) || (f.name in entry && !MODEL_GROUPS.has(f.group)));
    return { kind, values: Object.fromEntries(fields.map((f) => [f.name, fieldText(f, entry[f.name] ?? p[f.name])])), seed: "" };
  });
  return {
    ...base, mode,
    rows: mode === "continue" ? base.rows : rows,
    run: Object.fromEntries(runFields(schema, "add").map((f) => [f.name, f.name in p ? fieldText(f, p[f.name]) : f.type === "bool" ? fieldText(f, f.default) : ""])),
    forkFrom: str(p.fork_from),
    forkTrack: p.fork_track === "loss" ? "loss" : "psnr",
    members: mode === "continue" ? job.member_names : [],
    continueBasis: p.continue_basis === "target" ? "target" : "extra",
    extraSteps: str(p.extra_steps, base.extraSteps),
    targetSteps: str(p.target_steps, base.targetSteps),
    arrayMaxParallel: str(p.array_max_parallel, base.arrayMaxParallel),
  };
}

/** The newest ensemble_train job that ADDED models (the "last batch"). */
export const lastBatch = (jobs: readonly TrainingJob[]): TrainingJob | null =>
  jobs.find((j) => j.mode === "add" && j.member_names.length > 0) ?? null;

/** "add 2 models · EuclidPOLISH, POLISH at 3000 e⁻ · 70k steps": a job in one line. */
export function recipeSummary(job: TrainingJob): string {
  const p = job.params ?? {};
  if (job.mode === "continue") {
    return `continue ${job.member_names.length} · ${p.continue_basis === "target" ? `to ${str(p.target_steps)}` : `+${str(p.extra_steps)}`}`;
  }
  const entries = jobEntries(job);
  const words = entries.map((e) => {
    if (kindOf(e, p) === EUCLID_POLISH) return EUCLID_POLISH;
    const knee = e.asinh_knee ?? p.asinh_knee;
    return knee != null && knee !== "" ? `${POLISH} at ${String(knee)} e⁻` : POLISH;
  });
  const kinds = job.mode === "fork" ? [`from ${str(p.fork_from, "?")}`] : [...new Set(words)];
  const steps = Number(p.steps) >= 1000 ? `${Number(p.steps) / 1000}k steps` : p.steps ? `${String(p.steps)} steps` : "";
  return [`${job.mode} ${entries.length} model${entries.length === 1 ? "" : "s"}`, kinds.join(", "), steps].filter(Boolean).join(" · ");
}

/* ── resources ─────────────────────────────────────────────────────────── */

/** SLURM resources per model. */
export type Resources = { n_cpus: string; memory: string; time_limit: string };
export type StepResources = { n_cpus: number; memory: string; time_limit: string };

export const stepResources = (d: StepResources): Resources => ({ n_cpus: String(d.n_cpus), memory: d.memory, time_limit: d.time_limit });

/** Jobs of the same kind as a form mode: a continue job runs models a few
 *  thousand steps further; add and fork train whole new models. */
const sameKind = (jobMode: string | null | undefined, mode: TrainMode) =>
  mode === "continue" ? jobMode === "continue" : jobMode !== "continue" && jobMode !== null;

/** The resources a fresh Train form starts from: the newest COMPLETED
 *  training job OF THE SAME KIND as the form's mode (what worked last time;
 *  `from` names it), else the defaults of the step. A short continue job's
 *  hour never becomes the time limit of the next new batch, nor does the
 *  limit of a batch that trained fewer than `steps`. */
export function defaultResources(jobs: readonly TrainingJob[], mode: TrainMode, step: StepResources, steps: number): Resources & { from: string | null } {
  const base = stepResources(step);
  const done = jobs.find((j) => j.state === "COMPLETED" && sameKind(j.mode, mode) && (j.req_cpus || j.req_time_limit));
  if (!done) return { ...base, from: null };
  return {
    n_cpus: done.req_cpus ? String(done.req_cpus) : base.n_cpus,
    memory: done.req_memory || base.memory,
    time_limit: (mode !== "continue" && steps > Number(done.params.steps)) || !done.req_time_limit ? base.time_limit : done.req_time_limit,
    from: done.jobid,
  };
}

/* ── the models a run can start from ───────────────────────────────────── */

/** A network that Continue and Fork can start from. */
export type StartModel = {
  name: string; kind: ModelKind; target_steps: number | null;
  /** It stopped short of its target. */
  timeout: boolean;
  /** Its loss, when the source of the row records one. */
  loss: string | null;
  /** Its network as the advisor is asked about it: residual blocks and, for
   *  several knees, their list. */
  blocks: number | null;
  knees: string | null;
  /** The last step it trained, and the step of its scored best checkpoint (a
   *  continue run resumes from there), where they are known. */
  trained: number | null; served: number | null;
  /** Steps (Continue only) and recipe, in a few words. */
  steps: string; recipe: string;
};

/** The network of a model; null for one that can no longer be trained (one
 *  output per knee, or a fixed output knee). */
function networkOf(m: KneeInfo): ModelKind | null {
  if ((m.asinh_knees?.length ?? 0) > 1) return m.learned_output_knee ? EUCLID_POLISH : null;
  return POLISH;
}

/** "620k / 1M" steps done of the target. */
const progressText = (step: number | null | undefined, target: number | null | undefined): string =>
  (step == null ? "—" : target ? `${stepText(step)} / ${stepText(target)}` : stepText(step));

/** The networks here that a run can start from, newest first: the universal
 *  models and the active networks that are not universal. */
export function startModels(rows: readonly MemberRow[], universal: readonly UniversalRow[],
  knees = "multi"): StartModel[] {
  const fromRow = (m: MemberRow): StartModel[] => {
    const kind = networkOf(m);
    return kind ? [{
      name: m.name, kind, target_steps: m.target_steps ?? null, timeout: m.timeout, loss: m.loss,
      blocks: m.blocks ?? null, knees: kind === EUCLID_POLISH ? m.asinh_knees!.join(",") : null,
      trained: m.step ?? null, served: null,
      steps: progressText(m.step, m.target_steps), recipe: `${kind} · ${kneeText(m).text}`,
    }] : [];
  };
  const fromUniversal = (u: UniversalRow): StartModel => ({
    name: u.name, kind: EUCLID_POLISH, target_steps: u.target_steps ?? null, loss: null,
    timeout: u.steps != null && u.target_steps != null && u.steps < u.target_steps,
    // A stale score names the checkpoint of its own time.
    trained: u.steps ?? null, served: u.score && !u.score.stale ? u.served_step ?? null : null,
    steps: progressText(u.steps, u.target_steps), blocks: u.num_res_blocks ?? null, knees: knees,
    recipe: [u.num_res_blocks != null && `${u.num_res_blocks} blocks`, `${kneeWords(u)} knee`].filter(Boolean).join(" · "),
  });
  return [...universal.filter((u) => u.fingerprint != null && u.knee === "learned").map(fromUniversal), ...rows.flatMap(fromRow)]
    .sort((a, b) => Number(b.name.replace(/\D/g, "")) - Number(a.name.replace(/\D/g, "")));
}

/** The network the picked models share, as params for the advisor; null when
 *  they differ or one does not say its depth. */
export function pickedNetwork(starts: readonly StartModel[], picked: readonly string[]): Record<string, string> | null {
  const models = picked.map((n) => starts.find((m) => m.name === n));
  if (!models.length || !models.every((m) => m && m.blocks != null)) return null;
  const seen = new Set(models.map((m) => `${m!.blocks}|${m!.knees ? "multi" : "single"}`));
  if (seen.size !== 1) return null;
  const { blocks, knees } = models[0]!;
  return { num_res_blocks: String(blocks), ...(knees ? { asinh_knees: knees } : {}) };
}

/** Continue TIMEOUT models: run the picked ones up to their
 *  recorded target (the largest among them), not a fixed +N steps that
 *  leaves one short and runs another past it. Null when none has a target. */
export function continueTarget(rows: readonly { name: string; target_steps?: number | null }[], picked: readonly string[]): number | null {
  const set = new Set(picked);
  const ts = rows.filter((r) => set.has(r.name) && r.target_steps != null && r.target_steps > 0).map((r) => r.target_steps as number);
  return ts.length ? Math.max(...ts) : null;
}

/* ── words ─────────────────────────────────────────────────────────────── */

const WORDS: Record<string, string> = { hr: "HR", psf: "PSF", fwhm: "FWHM", nisp: "NISP", icnr: "ICNR", xla: "XLA", num: "", res: "residual", onthefly: "on the fly" };

/** The name of a setting: System › Config's for the ones it owns (one table
 *  for both pages), else `hr_crop_size` → "HR crop size", `num_res_blocks` →
 *  "Residual blocks". */
export function settingLabel(name: string): string {
  if (FIELD_BY_NAME[name]) return FIELD_BY_NAME[name].label;
  const words = name.split("_").map((w) => WORDS[w] ?? w).join(" ").trim();
  return words.charAt(0).toUpperCase() + words.slice(1);
}

/** The value a field has in a run, in words; null when it is off or unset. */
export function settingText(field: SettingField, text: string): string | null {
  const value = text.trim() || field.unset;
  if (field.type === "bool") return value === "1" ? "on" : null;
  return value === "" || value === "off" || Number(value) === 0 ? null : value;
}
