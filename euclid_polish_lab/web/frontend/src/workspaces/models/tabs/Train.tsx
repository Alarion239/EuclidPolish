/* Models › Train (`/models/train`): submit an ensemble_train SLURM job.
   From the top: the "Running batch" strip (the live SLURM ensemble_train
   jobs, the feed Runs › Live reads; nothing when none runs); the bar — Add /
   Continue / Fork, Repeat last batch, Clone a past job, Recipe reset; the
   models, one row each (POLISH or EuclidPOLISH, then its own settings), or the
   Continue picker (TIMEOUT models one click away), or the Fork source; the
   data options (the values System › Config owns read-only with an edit link —
   the form never sends them, so the step fills them from Config — and the
   recipe's own, editable for one batch); the schedule; Resources (CPUs,
   memory, time; under them the resource advisor's "Recommended from N past
   runs" for the built params, applied only by its Apply, per model = per array
   task); the live command preview (POST /ensemble/train/preview: the model
   names the submit allocates, the exact argv, or why the submit would be
   refused; a read-only exemption, nothing reaches FASRC); and the confirmed
   submit, whose label repeats the count ("Submit 4 models to SLURM"). The
   fields and the recipes come from the server (trainModel.ts).
   URL: ?mode=, ?members= (continue), ?member= (fork), ?from=<jobid>
   (clone). */
import { useEffect, useMemo, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { ApiError, apiPost } from "../../../api/client";
import { useResource } from "../../../api/query";
import { openInspector } from "../../../app/inspector";
import { usePageActions } from "../../../app/palette";
import { useFasrcStatus } from "../../../app/status";
import { useUrlState } from "../../../hooks/useUrlState";
import {
  Badge, Button, Callout, Caption, Card, CardBody, CardHead, CopyButton, FactsList, Field, Input,
  NumberField, Page, Segmented, Select, Skeleton, Switch, Toolbar, ToolbarGroup, ToolbarSeparator, ToolbarSpacer, Tooltip, confirm, toast,
} from "../../../ui";
import { url, useMembers, useTrainingJobs, useUniversal, type TrainingJob } from "../api";
import { CONFIG_FORWARD_KEYS, changedConfigKnobs, forwardModelFacts, isTruthy, knobsChangedText, lrScheduleText, memberName, memberNumber, submitLabel } from "../model";
import {
  MODEL_KINDS, buildParams, continueTarget, defaultForm, defaultResources, formFromJob, lastBatch, missing, newRow,
  recipeSummary, recordedKind, runFields, runValues, setKind, settingFields, settingLabel, settingText, shownField, startModels, stepResources,
  withMode,
  type ModelKind, type ModelRow, type Resources, type StartModel, type TrainForm, type TrainMode, type TrainSchema, type Values,
} from "../trainModel";
import { ContinuePicker, ModelRowEditor, RunningBatch, SettingFields } from "../trainParts";
import { useStepsStatus, type Step } from "../../runs/steps/StepCard";
import { ResourceAdvice } from "../../shared/ResourceAdvice";
import type { AdviceField } from "../../shared/resourceAdviceModel";
import "../models.css";

const NO_JOBS: TrainingJob[] = [];

type Preview = { ok: boolean; mode: string; member_names: string[]; count: number; array: { tasks: number; max_parallel: number } | null;
  command: string[]; command_text: string; base_seed: string | number | null; star_prior: boolean };
type TrainStep = Step & { test_partition?: string | null };
type ConfigPayload = { config?: Record<string, unknown>; defaults?: Record<string, unknown>; used_by?: Record<string, string[]> };

const CONFIG_PATH = "/system/config";
/** The resources this form edits (the GPU count is fixed per model). */
const ADVICE_FIELDS: readonly AdviceField[] = ["n_cpus", "memory", "time_limit"];

/** What the resources were seeded for: continue jobs, or new batches (add,
 *  fork) of some length. */
const resKind = (f: TrainForm): string => (f.mode === "continue" ? "continue" : `new ${f.run.steps}`);

/** The Train tab. Other pages hand models over in the URL (?members= to
 *  continue, ?member= to fork); the form reads them when it mounts, so a new
 *  handover remounts it. A mode switch made inside the form keeps its edits. */
export default function Train() {
  const [urlMembers] = useUrlState("members", "");
  const [urlMember] = useUrlState("member", "");
  const members = useMembers();
  const universal = useUniversal();
  const jobs = useTrainingJobs();
  // An imported run without recorded settings has nothing to clone or to seed from.
  const recorded = useMemo(() => jobs.data?.jobs.filter((j) => j.mode !== null) ?? NO_JOBS, [jobs.data]);
  const steps = useStepsStatus();
  const recipes = useResource<{ recipes: TrainSchema["recipes"] }>(url.trainRecipes(), [], { ttl: Infinity });
  // Both lists, so that a target is never read from half of the models.
  const starts = useMemo(() => (members.loading || universal.loading ? null : startModels(members.data?.members ?? [], universal.data?.models ?? [])),
    [members.loading, members.data, universal.loading, universal.data]);
  const step = steps.data?.steps.find((s) => s.step_id === "ensemble_train");
  const schema = useMemo(() => (step && recipes.data ? { fields: settingFields(step.task_params), recipes: recipes.data.recipes } : null), [step, recipes.data]);
  const error = steps.error ?? recipes.error;
  return (
    <Page className="mdl-page">
      <RunningBatch />
      {schema && step && starts && !jobs.loading
        ? <TrainPage key={`${urlMembers}|${urlMember}`} schema={schema} step={step} starts={starts} jobs={recorded} reloadJobs={jobs.reload} urlMembers={urlMembers} urlMember={urlMember} />
        : error ? <Callout tone="bad" title="The training form cannot be read">{String(error)}</Callout> : <Skeleton height={240} />}
    </Page>
  );
}

/** The network of a model to fork from: as the models here tell it, else as
 *  the job that trained it recorded it. */
const sourceKind = (starts: readonly StartModel[], jobs: readonly TrainingJob[], name: string): ModelKind | null =>
  starts.find((m) => m.name === name)?.kind ?? recordedKind(jobs, name);

/** The form as the URL asks for it. Models handed over to continue run up to
 *  their recorded target (the largest among them), not a fixed +20k. */
function urlForm(schema: TrainSchema, starts: readonly StartModel[], jobs: readonly TrainingJob[], mode: TrainMode, urlMembers: string, urlMember: string): TrainForm {
  const form: TrainForm = withMode(schema, defaultForm(schema), mode);
  if (urlMembers) form.members = urlMembers.split(",").map((n) => memberName(n)).filter((n): n is string => !!n);
  const target = mode === "continue" ? continueTarget(starts, form.members) : null;
  if (target) { form.continueBasis = "target"; form.targetSteps = String(target); }
  form.forkFrom = (urlMember && memberName(urlMember)) || "";
  const kind = sourceKind(starts, jobs, form.forkFrom);
  return mode === "fork" && kind ? setKind(schema, form, kind) : form;
}

function TrainPage({ schema, step, starts, jobs, reloadJobs, urlMembers, urlMember }: {
  schema: TrainSchema; step: TrainStep; starts: StartModel[]; jobs: TrainingJob[]; reloadJobs: () => void; urlMembers: string; urlMember: string;
}) {
  const config = useResource<ConfigPayload>(url.config(), [], { ttl: 60_000 });
  const fasrc = useFasrcStatus().data;
  const [urlMode, setUrlMode] = useUrlState<TrainMode>("mode", "add");
  const [from, setFrom] = useUrlState("from", "");
  const [form, setForm] = useState<TrainForm>(() => urlForm(schema, starts, jobs, urlMode, urlMembers, urlMember));
  /** The cloned job and what it trained with that is gone. */
  const [gone, setGone] = useState<{ jobid: string; settings: string[] } | null>(null);
  const [override, setOverride] = useState(false);
  const [testRun, setTestRun] = useState(false);
  const [res, setRes] = useState<Resources | null>(null);
  /** Where the resources came from: a job id, null = the step's defaults. */
  const [resFrom, setResFrom] = useState<string | null>(null);
  /** What the resources were seeded for; null once the user owns them. */
  const [resSeed, setResSeed] = useState<string | null>(null);
  const [preview, setPreview] = useState<Preview | null>(null);
  const [previewError, setPreviewError] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const [submitted, setSubmitted] = useState<{ jobid?: string; queued?: boolean } | null>(null);
  const cloned = useRef<string | null>(null);

  // Resources start from the last finished batch of the same kind, else from
  // the step's defaults; another mode or length re-seeds until they are edited.
  const seed = resKind(form);
  useEffect(() => {
    if (res && (resSeed == null || resSeed === seed)) return;
    const { from: source, ...d } = defaultResources(jobs, form.mode, step.defaults, Number(form.run.steps));
    setRes(d);
    setResFrom(source);
    setResSeed(seed);
  }, [jobs, res, resSeed, seed, step.defaults, form.mode, form.run.steps]);
  const ownRes = (r: Resources) => { setRes(r); setResSeed(null); };

  const patch = (p: Partial<TrainForm>) => setForm((f) => ({ ...f, ...p }));
  const setRun = (p: Values) => setForm((f) => ({ ...f, run: { ...f.run, ...p } }));
  const setRow = (i: number, p: Partial<ModelRow>) => setForm((f) => ({ ...f, rows: f.rows.map((r, j) => (j === i ? { ...r, ...p } : r)) }));
  const forkKind = sourceKind(starts, jobs, form.forkFrom);
  const setMode = (m: TrainMode) => {
    setForm((f) => (m === "fork" && forkKind ? setKind(schema, withMode(schema, f, m), forkKind) : withMode(schema, f, m)));
    setUrlMode(m);
  };
  const setForkFrom = (name: string) => {
    const kind = sourceKind(starts, jobs, name);
    setForm((f) => (kind ? setKind(schema, { ...f, forkFrom: name }, kind) : { ...f, forkFrom: name }));
  };
  const addRow = (kind: ModelKind) => patch({ rows: [...form.rows, newRow(schema, kind)] });
  const reset = () => {
    setForm((f) => withMode(schema, defaultForm(schema, f.rows[0]?.kind ?? undefined), f.mode));
    setFrom(""); ownRes(stepResources(step.defaults)); setResFrom(null); setOverride(false); setGone(null);
  };

  const clone = (job: TrainingJob) => {
    const f = formFromJob(schema, job, sourceKind(starts, jobs, memberName(String(job.params?.fork_from ?? "")) ?? ""));
    setForm(f);
    setGone(job.retired?.length ? { jobid: job.jobid, settings: job.retired } : null);
    setUrlMode(f.mode);
    setFrom(job.jobid);
    if (job.req_time_limit || job.req_memory || job.req_cpus) {
      setResSeed(null);
      setRes((r) => {
        const base = r ?? stepResources(step.defaults);
        return { n_cpus: job.req_cpus ? String(job.req_cpus) : base.n_cpus, memory: job.req_memory || base.memory, time_limit: job.req_time_limit || base.time_limit };
      });
      setResFrom(job.jobid);
    }
    toast.info(`Cloned job ${job.jobid}`, { description: recipeSummary(job) });
  };
  // ?from=<jobid> deep link
  useEffect(() => {
    if (!from || cloned.current === from) return;
    const job = jobs.find((j) => j.jobid === from);
    if (job) { cloned.current = from; clone(job); }
  }, [from, jobs]); // eslint-disable-line react-hooks/exhaustive-deps

  const params = useMemo(() => buildParams(schema, form), [schema, form]);
  const toPick = missing(form, forkKind != null);
  const body = JSON.stringify(params);
  useEffect(() => {
    if (toPick) { setPreview(null); setPreviewError(null); return; }
    const ctl = new AbortController();
    const t = window.setTimeout(() => {
      apiPost<Preview>("/ensemble/train/preview", params)
        .then((p) => { if (!ctl.signal.aborted) { setPreview(p); setPreviewError(null); } })
        .catch((e) => { if (!ctl.signal.aborted) { setPreview(null); setPreviewError(e instanceof ApiError ? e.message : String(e)); } });
    }, 350);
    return () => { ctl.abort(); window.clearTimeout(t); };
  }, [body, toPick]); // eslint-disable-line react-hooks/exhaustive-deps

  const offline = fasrc ? !fasrc.ssh_connected : true;
  // A test run goes to the step's test partition (gpu_test: free, a MIG slice
  // of an A100, ≤ 12 h; the server books enough slices for the CPUs).
  const partition = (testRun && step.test_partition) || step.defaults.partition;
  const count = form.mode === "continue" ? form.members.length : form.rows.length;
  const label = submitLabel(form.mode, count);
  async function submit() {
    if (!preview || !res) return;
    const what = form.mode === "continue"
      ? `Continue ${form.members.length} model(s)`
      : `${form.rows.length} ${form.mode === "fork" ? "fork" : "new"} model(s): ${preview.member_names.join(", ")}`;
    const ok = await confirm({ title: `${label}?`, message: `${what} · per model ${res.n_cpus} CPUs, ${res.memory}, ${res.time_limit} on ${partition}. It queues locally when another job is active.`, confirmLabel: "Submit" });
    if (!ok) return;
    setSubmitting(true);
    try {
      const r = await apiPost<{ ok?: boolean; jobid?: string; slurm_id?: string; queued?: boolean; error?: string }>(
        "/api/fasrc/steps/ensemble_train/submit",
        { ...params, partition, n_cpus: res.n_cpus, n_gpus: String(step.fixed_gpus ?? 1),
          memory: res.memory, time_limit: res.time_limit, confirm: "yes" });
      if (r.error || r.ok === false) throw new Error(r.error ?? "refused");
      const jobid = r.jobid ?? r.slurm_id;
      setSubmitted({ jobid, queued: r.queued });
      if (jobid) toast.success(`Submitted SLURM job ${jobid}`, { action: { label: "Monitor", onClick: () => openInspector({ kind: "job", id: `slurm/${jobid}` }) } });
      else toast.success(r.queued ? "Queued behind the active FASRC job" : "Submitted");
      reloadJobs();
    } catch (e) {
      toast.error("Submit failed", { description: e instanceof Error ? e.message : String(e) });
    } finally { setSubmitting(false); }
  }

  const last = lastBatch(jobs);
  usePageActions([
    { id: "train-last", label: "Train: repeat the last batch recipe", group: "Train", disabled: !last, run: () => last && clone(last) },
    { id: "train-recipe", label: "Train: reset to the recipe", group: "Train", run: reset },
    ...MODEL_KINDS.map((kind) => ({ id: `train-add-${kind}`, label: `Train: add a model, ${kind}`, group: "Train", disabled: form.mode !== "add", run: () => addRow(kind) })),
    { id: "train-submit", label: `Train: ${label}`, group: "Train", disabled: offline || !preview, run: () => void submit() },
  ]);

  const jobOptions = jobs.slice(0, 40).map((j) => ({
    value: j.jobid, label: `${j.jobid} · ${j.submitted_at?.slice(0, 10) ?? ""} · ${recipeSummary(j)}`, hint: j.state ?? "",
  }));
  const kind = form.rows[0].kind;
  // A continued model starts with the settings of its own run: a blank there is no change.
  const recipe = kind ? runValues(schema, schema.recipes[kind].values, form.mode, kind) : form.run;
  const fields = runFields(schema, form.mode);
  const dataFields = fields.filter((f) => f.group === "observation" || f.group === "scene");
  const cfg = config.data?.config;
  const forwardConfig = forwardModelFacts(cfg);
  const schedule = lrScheduleText(cfg);
  // The plateau settings do nothing while Config has the guard off.
  const scheduleFields = fields.filter((f) => !dataFields.includes(f) && (!f.name.startsWith("plateau_") || isTruthy(cfg?.plateau_lr_enabled)));
  const forwardKeys = CONFIG_FORWARD_KEYS.map((k) => k.key);
  const forwardChanged = knobsChangedText(changedConfigKnobs(config.data, "ensemble_train", { only: forwardKeys }));
  const scheduleChanged = knobsChangedText(changedConfigKnobs(config.data, "ensemble_train", { except: forwardKeys }));
  const editLink = (changed: string | null, what: string) => (
    <Button size="sm" variant="ghost" asChild>
      <Link to={CONFIG_PATH} title={`The ${what} values live in System › Config`}>{changed ? `${changed} · Edit` : "Edit in System › Config"}</Link>
    </Button>
  );
  // A source that only the job log knows is on FASRC alone.
  const sources = !form.forkFrom || starts.some((m) => m.name === form.forkFrom) ? starts
    : [{ name: form.forkFrom, recipe: `${forkKind ?? "unknown network"} · not on this machine` }, ...starts];
  const recipeFacts = dataFields.flatMap((f) => {
    const value = settingText(f, form.run[f.name] ?? "");
    return value ? [{ label: settingLabel(f.name), value }] : [];
  });
  return (
    <>
      <Toolbar label="Train controls">
        <Segmented<TrainMode> size="sm" aria-label="Train mode" value={form.mode} onChange={setMode}
          options={[{ value: "add", label: "Add" }, { value: "continue", label: "Continue" }, { value: "fork", label: "Fork" }]} />
        <ToolbarSeparator />
        <Tooltip content={last ? recipeSummary(last) : "No past batch in the job log"}>
          <span><Button size="sm" disabled={!last} onClick={() => last && clone(last)}>Repeat last batch</Button></span>
        </Tooltip>
        <ToolbarGroup label="Clone">
          <Select searchable size="sm" aria-label="Clone a past job" value={from} placeholder="a past job…"
            onChange={(id) => { const j = jobs.find((x) => x.jobid === id); if (j) clone(j); }} options={jobOptions} />
        </ToolbarGroup>
        <ToolbarSpacer />
        <Button size="sm" variant="ghost" icon="reset" onClick={reset}>Recipe</Button>
      </Toolbar>
      {form.mode === "continue" ? (
        <Card>
          <CardHead title="Continue models" sub="each model becomes one task of a capped job array" />
          <CardBody>
            <div className="mdl-form mdl-form--gap">
              <Field label="Continue by"><Select value={form.continueBasis} onChange={(v) => patch({ continueBasis: v as TrainForm["continueBasis"] })}
                options={[{ value: "extra", label: "extra steps" }, { value: "target", label: "up to step N" }]} /></Field>
              {form.continueBasis === "target"
                ? <NumberField label="Up to step" value={form.targetSteps} onChange={(v) => patch({ targetSteps: v })} min={1000} step={1000}
                    hint="models already at N are skipped" />
                : <NumberField label="Extra steps" value={form.extraSteps} onChange={(v) => patch({ extraSteps: v })} min={1000} step={1000} />}
            </div>
            <ContinuePicker rows={starts} picked={form.members} onChange={(v) => patch({ members: v })} />
          </CardBody>
        </Card>
      ) : (
        <Card>
          <CardHead title={form.mode === "fork" ? "Fork into new models" : "New models"}
            sub={form.mode === "fork" ? "the network and its weights come from an existing model" : "one row per model"}
            right={<div className="mdl-row">
              {(form.mode === "add" ? MODEL_KINDS : MODEL_KINDS.filter((k) => k === kind)).map((k) => <Button key={k} size="sm" icon="plus" onClick={() => addRow(k)}>{k}</Button>)}
            </div>} />
          <CardBody>
            {form.mode === "fork" && (
              <div className="mdl-form mdl-form--gap">
                <Field label="Fork from">
                  <Select searchable value={form.forkFrom} onChange={setForkFrom} placeholder="pick a model"
                    options={sources.map((m) => ({ value: m.name, label: `#${memberNumber(m.name)}`, hint: m.recipe }))} />
                </Field>
                <Field label="Track"><Select value={form.forkTrack} onChange={(v) => patch({ forkTrack: v as TrainForm["forkTrack"] })}
                  options={[{ value: "psnr", label: "PSNR-best" }, { value: "loss", label: "loss-best" }]} /></Field>
              </div>
            )}
            <div className="mdl-spec">
              {form.rows.map((r, i) => (
                <ModelRowEditor key={i} schema={schema} row={r} i={i} mode={form.mode} fixedKind={form.mode === "fork" && !!form.forkFrom}
                  onKind={(k) => setForm((f) => setKind(schema, f, k, (j) => j === i))} onChange={(p) => setRow(i, p)} canRemove={form.rows.length > 1}
                  onRemove={() => patch({ rows: form.rows.filter((_, j) => j !== i) })}
                  onDuplicate={() => patch({ rows: [...form.rows.slice(0, i + 1), { ...r, seed: "" }, ...form.rows.slice(i + 1)] })} />
              ))}
            </div>
          </CardBody>
        </Card>
      )}
      <div className="mdl-grid">
        <Card>
          <CardHead title="Data options" right={editLink(forwardChanged, "forward-model")} />
          <CardBody>
            <div className="mdl-stack mdl-stack--tight">
              {forwardConfig.length > 0
                ? <FactsList title="From System › Config" facts={forwardConfig} />
                : <p className="mdl-note">{config.loading ? "Reading System › Config…" : "System › Config is not readable; the step uses its defaults."}</p>}
              {override
                ? <div className="mdl-form"><SettingFields fields={dataFields} values={form.run} recipe={recipe} onChange={setRun} /></div>
                : <FactsList title="For this batch" facts={recipeFacts} />}
              <Switch size="sm" checked={override} onChange={setOverride}>Change the data options of this batch</Switch>
            </div>
          </CardBody>
        </Card>
        <Card>
          <CardHead title="Schedule" right={scheduleChanged && form.mode !== "continue" ? editLink(scheduleChanged, "LR schedule") : undefined} />
          <CardBody>
            <div className="mdl-form">
              <SettingFields fields={scheduleFields.map((f) => shownField(f, form.mode))} values={form.run} recipe={recipe} onChange={setRun} />
              <NumberField label="Models at once" value={form.arrayMaxParallel} onChange={(v) => patch({ arrayMaxParallel: v })} min={1} />
              <Field label="Base seed"><Input inputMode="numeric" value={form.baseSeed} onChange={(v) => patch({ baseSeed: v })} placeholder="drawn at submit" /></Field>
            </div>
            {form.mode === "continue" && <Caption>A continued model keeps the other settings it was trained with. A blank field, the learning rate and the plateau guard are those of its own run.</Caption>}
            {schedule && form.mode !== "continue" && <Caption>{schedule}, from <Link to={CONFIG_PATH}>System › Config</Link>.</Caption>}
          </CardBody>
        </Card>
        <Card>
          <CardHead title="Resources" sub={`${partition} partition · ${step.fixed_gpus ?? 1} GPU per model`} />
          <CardBody>
            {res && (
              <div className="mdl-stack mdl-stack--tight">
                <div className="mdl-form">
                  <NumberField label="CPUs / model" value={res.n_cpus} onChange={(v) => ownRes({ ...res, n_cpus: v })} min={1}
                    hint={resFrom ? `As job ${resFrom} (the last finished ${form.mode === "continue" ? "continue job" : "new batch"})` : "The defaults of the step"} />
                  <Field label="Memory / model"><Input value={res.memory} onChange={(v) => ownRes({ ...res, memory: v })} /></Field>
                  <Field label="Time limit / model"><Input value={res.time_limit} onChange={(v) => ownRes({ ...res, time_limit: v })} /></Field>
                </div>
                {step.test_partition && (
                  <Switch size="sm" checked={testRun} onChange={setTestRun}>
                    Test run on {step.test_partition} (free; a MIG slice of an A100, at most 12 h)
                  </Switch>
                )}
                <ResourceAdvice stepId="ensemble_train" params={params} fields={ADVICE_FIELDS} perTask="model"
                  resources={{ n_cpus: res.n_cpus, n_gpus: String(step.fixed_gpus ?? 1), memory: res.memory, time_limit: res.time_limit }}
                  onApply={(r) => ownRes({ n_cpus: r.n_cpus, memory: r.memory, time_limit: r.time_limit })} />
              </div>
            )}
          </CardBody>
        </Card>
      </div>
      <Card>
        <CardHead title="Command" sub="what the submit runs, built locally; nothing reaches FASRC until Submit" />
        <CardBody>
          <div className="mdl-stack mdl-stack--tight">
            {gone && <Callout tone="warn" title={`Job ${gone.jobid} used settings that are gone`}>
              The clone leaves them out: <span className="mdl-mono">{gone.settings.join(", ")}</span>
            </Callout>}
            {previewError && <Callout tone="bad" title="The submit would be refused"><span className="mdl-mono">{previewError}</span></Callout>}
            {preview && <>
              <div className="mdl-row">
                <span className="mdl-muted">{preview.mode === "continue" ? "Continues" : "New models"}</span>
                <div className="mdl-names">{preview.member_names.map((n) => <Badge key={n} tone={preview.mode === "continue" ? undefined : "accent"}>{n}</Badge>)}</div>
                {preview.array && <span className="mdl-faint">array of {preview.array.tasks}, {preview.array.max_parallel} at once</span>}
                <span className="mdl-faint">seed {preview.base_seed ?? "drawn at submit"}</span>
              </div>
              <div className="mdl-row mdl-row--top">
                <pre className="mdl-cmd" aria-label="Final command">{preview.command_text}</pre>
                <CopyButton value={preview.command_text} label="Copy the command" />
              </div>
            </>}
            <div className="mdl-row">
              <Button variant="primary" icon="server" loading={submitting} disabled={offline || !preview || !res}
                onClick={() => void submit()}>{label}</Button>
              {toPick && <span className="mdl-warn">{toPick}</span>}
              {offline && <span className="mdl-warn">FASRC offline{fasrc?.last_error ? `: ${fasrc.last_error}` : ""}</span>}
              {submitted?.jobid && <Button size="sm" variant="ghost" onClick={() => openInspector({ kind: "job", id: `slurm/${submitted.jobid}` })}>Monitor job {submitted.jobid}</Button>}
              {submitted?.queued && <Badge tone="info">queued locally</Badge>}
            </div>
          </div>
        </CardBody>
      </Card>
    </>
  );
}
