/* Models › Train (`/models/train`): the one place where training is set up.
   It reads, in order: what to train (Add / Continue / Fork, one row per new
   model, or the models to continue), its data options and schedule (folded;
   the values System › Config owns are read-only here and never sent), how it
   differs from the recipe or from the cloned job, where and for how long (the
   free test partition unless a billed one is chosen; trainWhere.tsx), and
   beside them "What will be submitted" (trainReview.tsx): each model's
   resolved settings from the preview, the expected duration and GPU-hours,
   the raw command folded, and the confirmed submit. Above them the "Running
   batch" strip; on the tab's line Repeat last batch, Clone and Reset.
   The preview (POST /ensemble/train/preview) is built locally: nothing
   reaches FASRC before Submit. The fields and the recipes come from the
   server (trainModel.ts).
   A new model's number is a forecast ("next free number, probably 280") while
   FASRC is offline or the job log is old or lacks the newest model, which the
   missing-runs callout also says. No duration is shown before the run's length
   is stated; the advisor is told a continue run's network from the model list.
   URL: ?mode=, ?members= (continue), ?member= (fork), ?from=<jobid> (clone),
   ?cpus=, ?memory=, ?time_limit= (resources a link asks for; ?mem=, ?time=
   too). */
import { useEffect, useMemo, useRef, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { ApiError, apiPost } from "../../../api/client";
import { useResource } from "../../../api/query";
import { openInspector } from "../../../app/inspector";
import { usePageActions } from "../../../app/palette";
import { useFasrcStatus } from "../../../app/status";
import { WorkspaceActions } from "../../../app/workspace";
import { useUrlState } from "../../../hooks/useUrlState";
import {
  Badge, Button, Callout, Caption, Card, CardBody, CardHead, Details, FactsList, Field, Input,
  NumberField, Page, Segmented, Select, Skeleton, Switch, Tooltip, confirm, toast,
} from "../../../ui";
import { Term } from "../../../ui/Term";
import { url, useMembers, useModelCatalog, useTrainingJobs, useUniversal, type TrainingJob } from "../api";
import { historyUrl, type HistoryResp } from "../../runs/api";
import { missingRuns } from "../../runs/historyModel";
import { MissingRunsCallout, useImportRuns } from "../../runs/ImportRuns";
import { CONFIG_FORWARD_KEYS, changedConfigKnobs, forwardModelFacts, isTruthy, lrScheduleText, memberName, submitLabel } from "../model";
import {
  MODEL_KINDS, buildParams, continueTarget, defaultForm, formFromJob, lastBatch, missing, newRow,
  pickedNetwork, recipeSummary, recordedKind, runFields, runValues, setKind, settingFields, settingLabel, settingText, shownField, startModels,
  stepResources, withMode,
  type ModelKind, type ModelRow, type StartModel, type TrainForm, type TrainMode, type TrainSchema, type Values,
} from "../trainModel";
import { FinishedNote, TrainsNote, stepsToTarget } from "../trainContinue";
import { ContinuePicker, ModelRowEditor, RunningBatch, SettingFields } from "../trainParts";
import { ConfirmBody, DiffCard, SubmitCard, whereFacts } from "../trainReview";
import { estimate, nameOf, resourceDiffs, type CloneRun, type Preview } from "../trainSummary";
import { WhereCard, useTrainResources, type TrainStep } from "../trainWhere";
import { useStepsStatus } from "../../runs/steps/StepCard";
import type { Recommendation } from "../../shared/resourceAdviceModel";
import "../models.css";
import "../train.css";

const NO_JOBS: TrainingJob[] = [];
/** A job log older than this says nothing about the newest model numbers (as Home reads it). */
const LOG_OLD_MS = 2 * 86_400_000;

type ConfigPayload = { config?: Record<string, unknown>; defaults?: Record<string, unknown>; used_by?: Record<string, string[]> };

const CONFIG_PATH = "/system/config";

const changedText = (keys: readonly string[]): string | null =>
  (keys.length ? `${keys.length} setting${keys.length === 1 ? "" : "s"} changed` : null);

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
  const knees = recipes.data?.recipes.EuclidPOLISH?.values.asinh_knees;
  const starts = useMemo(() => (members.loading || universal.loading
    ? null : startModels(members.data?.members ?? [], universal.data?.models ?? [], knees || undefined)),
  [members.loading, members.data, universal.loading, universal.data, knees]);
  const names = useMemo(() => [...(members.data?.members ?? []), ...(universal.data?.models ?? [])].map((m) => m.name),
    [members.data, universal.data]);
  const step = steps.data?.steps.find((s) => s.step_id === "ensemble_train");
  const schema = useMemo(() => (step && recipes.data ? { fields: settingFields(step.task_params), recipes: recipes.data.recipes } : null), [step, recipes.data]);
  const error = steps.error ?? recipes.error;
  // Without one of the two lists there are no models to start from.
  const modelsError = (members.data ? null : members.error) ?? (universal.data ? null : universal.error);
  const reloadModels = () => { members.reload(); universal.reload(); };
  return (
    <Page className="mdl-page trn-page">
      <RunningBatch />
      {schema && step && starts && !jobs.loading
        ? <TrainPage key={`${urlMembers}|${urlMember}`} schema={schema} step={step} starts={starts} names={names} jobs={recorded}
            jobsError={jobs.data ? null : jobs.error} modelsError={modelsError} reloadModels={reloadModels}
            reloadJobs={jobs.reload} urlMembers={urlMembers} urlMember={urlMember} />
        : error ? <Callout tone="bad" title="The training form cannot be read">{String(error)}</Callout> : <Skeleton height={240} />}
    </Page>
  );
}

/** The network of a model to fork from: as the models here tell it, else as
 *  the job that trained it recorded it. */
const sourceKind = (starts: readonly StartModel[], jobs: readonly TrainingJob[], name: string): ModelKind | null =>
  starts.find((m) => m.name === name)?.kind ?? recordedKind(jobs, name);

/** The models among `picked` that stopped short of their target. */
const stopped = (starts: readonly StartModel[], picked: readonly string[]) =>
  picked.filter((n) => starts.some((m) => m.name === n && m.timeout));

/** The form as the URL asks for it. Models that stopped short run up to their
 *  recorded target (the largest among them); for finished ones the number of
 *  steps is left for the user to type. */
function urlForm(schema: TrainSchema, starts: readonly StartModel[], jobs: readonly TrainingJob[], mode: TrainMode, urlMembers: string, urlMember: string): TrainForm {
  const form: TrainForm = withMode(schema, defaultForm(schema), mode);
  if (urlMembers) form.members = urlMembers.split(",").map((n) => memberName(n)).filter((n): n is string => !!n);
  const target = mode === "continue" ? continueTarget(starts, stopped(starts, form.members)) : null;
  if (target) { form.continueBasis = "target"; form.targetSteps = String(target); }
  form.forkFrom = (urlMember && memberName(urlMember)) || "";
  const kind = sourceKind(starts, jobs, form.forkFrom);
  return mode === "fork" && kind ? setKind(schema, form, kind) : form;
}

function TrainPage({ schema, step, starts, names, jobs, reloadJobs, jobsError, modelsError, reloadModels, urlMembers, urlMember }: {
  schema: TrainSchema; step: TrainStep; starts: StartModel[]; names: string[]; jobs: TrainingJob[];
  reloadJobs: () => void; urlMembers: string; urlMember: string;
  jobsError: ApiError | null; modelsError: ApiError | null; reloadModels: () => void;
}) {
  const config = useResource<ConfigPayload>(url.config(), [], { ttl: 60_000 });
  const fasrc = useFasrcStatus().data;
  const production = useModelCatalog().data?.production?.name ?? null;
  const history = useResource<HistoryResp>(historyUrl(), [], { ttl: 30_000 });
  const importing = useImportRuns();
  const [, setSearch] = useSearchParams();
  const [urlMode, setUrlMode] = useUrlState<TrainMode>("mode", "add");
  const [from, setFrom] = useUrlState("from", "");
  const [form, setForm] = useState<TrainForm>(() => urlForm(schema, starts, jobs, urlMode, urlMembers, urlMember));
  /** The cloned job as a form: fields that differ from it are marked. */
  const [baseline, setBaseline] = useState<TrainForm | null>(null);
  /** The cloned job and what it trained with that is gone. */
  const [gone, setGone] = useState<{ jobid: string; settings: string[] } | null>(null);
  const [override, setOverride] = useState(false);
  const resources = useTrainResources({ step, jobs, mode: form.mode, steps: form.run.steps });
  const { res, partition, onTest } = resources;
  const [advice, setAdvice] = useState<Recommendation | null>(null);
  const [preview, setPreview] = useState<Preview | null>(null);
  const [previewError, setPreviewError] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const [submitted, setSubmitted] = useState<{ jobid?: string; queued?: boolean } | null>(null);
  const cloned = useRef<string | null>(null);

  const patch = (p: Partial<TrainForm>) => setForm((f) => ({ ...f, ...p }));
  const setRun = (p: Values) => setForm((f) => ({ ...f, run: { ...f.run, ...p } }));
  const setRow = (i: number, p: Partial<ModelRow>) => setForm((f) => ({ ...f, rows: f.rows.map((r, j) => (j === i ? { ...r, ...p } : r)) }));
  const forkKind = sourceKind(starts, jobs, form.forkFrom);
  /** From Continue to a fork of one of its models: the address names it, so a reload keeps it. */
  const forkInstead = (name: string) => setSearch((old) => {
    const next = new URLSearchParams(old);
    next.delete("members");
    next.set("mode", "fork");
    next.set("member", name);
    return next;
  });
  const setMode = (m: TrainMode) => {
    setForm((f) => (m === "fork" && forkKind ? setKind(schema, withMode(schema, f, m), forkKind) : withMode(schema, f, m)));
    setUrlMode(m);
  };
  const setForkFrom = (name: string) => {
    const kind = sourceKind(starts, jobs, name);
    setForm((f) => (kind ? setKind(schema, { ...f, forkFrom: name }, kind) : { ...f, forkFrom: name }));
  };
  /** Picking a model that stopped short fills in its target, unless a number was typed. */
  const pickMembers = (members: string[]) => {
    const target = continueTarget(starts, stopped(starts, members));
    setForm((f) => (target && !f.extraSteps && !f.targetSteps
      ? { ...f, members, continueBasis: "target", targetSteps: String(target) } : { ...f, members }));
  };
  const addRow = (kind: ModelKind) => patch({ rows: [...form.rows, newRow(schema, kind)] });
  const reset = () => {
    setForm((f) => withMode(schema, defaultForm(schema, f.rows[0]?.kind ?? undefined), f.mode));
    setFrom(""); setBaseline(null); setOverride(false); setGone(null);
    resources.dropLinked(); resources.take(stepResources(step.defaults), null);
  };

  const clone = (job: TrainingJob) => {
    const f = formFromJob(schema, job, sourceKind(starts, jobs, memberName(String(job.params?.fork_from ?? "")) ?? ""));
    setForm(f);
    setBaseline(f);
    setGone(job.retired?.length ? { jobid: job.jobid, settings: job.retired } : null);
    setUrlMode(f.mode);
    setFrom(job.jobid);
    if (job.req_time_limit || job.req_memory || job.req_cpus) {
      resources.take({
        ...(job.req_cpus ? { n_cpus: String(job.req_cpus) } : {}), ...(job.req_memory ? { memory: job.req_memory } : {}),
        ...(job.req_time_limit ? { time_limit: job.req_time_limit } : {}),
      }, job.jobid);
    }
    toast.info(`Cloned job ${job.jobid}`, { description: job.summary ?? recipeSummary(job) });
  };
  /** A clone picked here forgets the resources a link asked for. */
  const pickClone = (job: TrainingJob) => { resources.dropLinked(); cloned.current = job.jobid; clone(job); };
  // ?from=<jobid> deep link
  useEffect(() => {
    if (!from || cloned.current === from) return;
    const job = jobs.find((j) => j.jobid === from);
    if (job) { cloned.current = from; clone(job); }
  }, [from, jobs]); // eslint-disable-line react-hooks/exhaustive-deps

  const fromJob = from ? jobs.find((j) => j.jobid === from) ?? null : null;
  const params = useMemo(() => buildParams(schema, form), [schema, form]);
  const toPick = missing(form, forkKind != null);
  const request = JSON.stringify(fromJob ? { ...params, compare_to: fromJob.jobid } : params);
  useEffect(() => {
    if (toPick) { setPreview(null); setPreviewError(null); return; }
    const ctl = new AbortController();
    const t = window.setTimeout(() => {
      apiPost<Preview>("/ensemble/train/preview", JSON.parse(request) as Record<string, string>)
        .then((p) => { if (!ctl.signal.aborted) { setPreview(p); setPreviewError(null); } })
        .catch((e) => { if (!ctl.signal.aborted) { setPreview(null); setPreviewError(e instanceof ApiError ? e.message : String(e)); } });
    }, 350);
    return () => { ctl.abort(); window.clearTimeout(t); };
  }, [request, toPick]);

  // A continue request names no network: the advisor is told the picked models' one.
  const network = form.mode === "continue" ? pickedNetwork(starts, form.members) : {};
  // "Up to step N" says no length: each model trains from its own checkpoint.
  const target = form.mode === "continue" && form.continueBasis === "target" ? Number(form.targetSteps) || 0 : 0;
  const trains = target ? stepsToTarget(starts, form.members, target, preview) : [];
  const work = trains.length && trains.every((n) => n != null) ? (trains as number[]).filter((n) => n > 0) : null;
  const { target_steps: _target, ...untargeted } = params;
  const planned = work?.length ? { ...untargeted, continue_basis: "extra", extra_steps: String(Math.max(...work)) } : params;
  const advised = { ...planned, ...network, ...(fromJob ? { cloned_job: fromJob.jobid } : {}) };
  const noAdvice = toPick ? "Advice from past runs appears once the run is complete."
    : network ? null : "No advice from past runs: the picked models do not share one network.";

  const missed = useMemo(() => (history.data ? missingRuns(history.data.rows, names) : null), [history.data, names]);
  const logTime = Date.parse(history.data?.log_updated_at ?? "");
  // A number can be trusted only when the cluster answers and the log knows the newest model.
  const unsure = !fasrc?.ssh_connected || !!missed || !(Date.now() - logTime < LOG_OLD_MS);

  const offline = fasrc ? !fasrc.ssh_connected : true;
  const count = form.mode === "continue" ? form.members.length : form.rows.length;
  const label = submitLabel(form.mode, count);
  const invalid = Object.keys(resources.errors).length > 0;
  /** The job the address clones could not be read: what stands is the recipe, not that job. */
  const unread = !!from && !fromJob && !!jobsError;
  const waiting = work && !work.length ? "Nothing to train: every picked model is past that step" : !toPick ? null : toPick === "say how many steps to train" ? "Duration shown once the steps are given"
    : form.mode === "continue" ? "Duration shown once models are picked" : "Duration shown once the run is complete";
  const expected = estimate(noAdvice ? null : advice, {
    count: work ? work.length : count, work, billed: !onTest, timeLimit: res?.time_limit ?? "", measuredOn: advice?.measured_on, waiting,
    clone: cloneRun(fromJob, preview, partition, step.defaults.partition),
  });
  const where = whereFacts(preview, {
    partition, billed: !onTest, count, resources: res ? `${res.n_cpus} CPUs, ${res.memory}, ${res.time_limit}` : "",
  });
  const fields = runFields(schema, form.mode);
  async function submit() {
    if (!preview || !res || invalid || unread) return;
    const ok = await confirm({
      title: `${label}?`, confirmLabel: "Submit",
      message: <ConfirmBody preview={preview} fields={schema.fields} estimate={expected} where={where} unsure={unsure} />,
    });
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
    { id: "train-last", label: "Train: repeat the last batch recipe", group: "Train", disabled: !last, run: () => last && pickClone(last) },
    { id: "train-recipe", label: "Train: reset to the recipe", group: "Train", run: reset },
    ...MODEL_KINDS.map((kind) => ({ id: `train-add-${kind}`, label: `Train: add a model, ${kind}`, group: "Train", disabled: form.mode !== "add", run: () => addRow(kind) })),
    { id: "train-submit", label: `Train: ${label}`, group: "Train", disabled: offline || !preview || invalid || unread, run: () => void submit() },
  ]);

  const lastHint = last ? `${last.summary ?? recipeSummary(last)}${last.submitted_at ? `, submitted ${last.submitted_at.slice(0, 10)}` : ""}` : "";
  const jobOptions = jobs.slice(0, 40).map((j) => ({
    value: j.jobid, label: `${j.summary ?? recipeSummary(j)} · ${j.submitted_at?.slice(0, 10) ?? ""} · #${j.jobid}`, hint: j.state ?? "",
  }));
  const kind = form.rows[0].kind;
  // A continued model starts with the settings of its own run: a blank there is no change.
  const recipe = baseline ? baseline.run
    : kind ? runValues(schema, schema.recipes[kind].values, form.mode, kind) : form.run;
  const dataFields = fields.filter((f) => f.group === "observation" || f.group === "scene");
  const cfg = config.data?.config;
  const forwardConfig = forwardModelFacts(cfg);
  const schedule = lrScheduleText(cfg);
  // The plateau settings do nothing while Config has the guard off.
  const scheduleFields = fields.filter((f) => !dataFields.includes(f) && (!f.name.startsWith("plateau_") || isTruthy(cfg?.plateau_lr_enabled)));
  const forwardKeys = CONFIG_FORWARD_KEYS.map((k) => k.key);
  const forwardChanged = changedText(changedConfigKnobs(config.data, "ensemble_train", { only: forwardKeys }));
  const scheduleChanged = changedText(changedConfigKnobs(config.data, "ensemble_train", { except: forwardKeys }));
  const editLink = (changed: string | null, what: string) => (
    <Button size="sm" variant="ghost" asChild>
      <Link to={CONFIG_PATH} title={`The ${what} values live in System › Config`}>{changed ? `${changed} · Edit` : "Edit in System › Config"}</Link>
    </Button>
  );
  // A source that only the job log knows is on FASRC alone.
  const sources = !form.forkFrom || starts.some((m) => m.name === form.forkFrom) ? starts
    : [{ name: form.forkFrom, kind: forkKind, recipe: `${forkKind ?? "unknown network"} · not on this machine` }, ...starts];
  const recipeFacts = dataFields.flatMap((f) => {
    const value = settingText(f, form.run[f.name] ?? "");
    return value ? [{ label: settingLabel(f.name), value }] : [];
  });
  return (
    <>
      <WorkspaceActions>
        <Tooltip content={last ? lastHint : jobsError ? "Could not read the past jobs" : "No past batch in the job log"}>
          <span><Button size="sm" disabled={!last} onClick={() => last && pickClone(last)}>Repeat last batch</Button></span>
        </Tooltip>
        <Select searchable size="sm" className="trn-clone" aria-label="Clone a past job" value={from} placeholder="Clone a past job…"
          onChange={(id) => { const j = jobs.find((x) => x.jobid === id); if (j) pickClone(j); }} options={jobOptions} />
        <Button size="sm" variant="ghost" icon="reset" onClick={reset}>Reset to recipe</Button>
      </WorkspaceActions>
      {missed && (
        <MissingRunsCallout missing={missed} connected={!offline} busy={importing.job.busy} onImport={() => void importing.run()} />
      )}
      {jobsError && (
        <Callout tone="bad" title="Could not read the past jobs" action={<Button size="sm" onClick={reloadJobs}>Retry</Button>}>
          {jobsError.message}{from ? ` The form shows the recipe, not job ${from}, so it cannot be submitted.` : ""}
        </Callout>
      )}
      {from && !fromJob && !jobsError && (
        <Callout tone="warn" title={`Job ${from} cannot be cloned`} onDismiss={() => setFrom("")}>
          It is not in the job log with its settings: the form shows the recipe.
        </Callout>
      )}
      <div className="trn-grid">
        <div className="mdl-stack">
          <Card aria-label="What to train">
            <CardHead title="What to train" sub={<>
              {form.mode === "continue" ? "each model is one task of a job array; one continued to a new target is not one-shot"
                : form.mode === "fork" ? "the network and its weights come from an existing model, so it is not one-shot"
                  : "one row per new model; one-shot: random weights, one run, every setting fixed at the start"}
              {" · "}<Term id="euclidpolish" /> or <Term id="polish" />
            </>} right={<Segmented<TrainMode> size="sm" aria-label="Train mode" value={form.mode} onChange={setMode}
              options={[{ value: "add", label: "Add" }, { value: "continue", label: "Continue" }, { value: "fork", label: "Fork" }]} />} />
            <CardBody>
              {form.mode !== "add" && modelsError ? (
                <Callout tone="bad" title="Could not load the models" action={<Button size="sm" onClick={reloadModels}>Retry</Button>}>
                  {modelsError.message}
                </Callout>
              ) : null}
              {form.mode === "continue" ? !modelsError && (
                <>
                  <FinishedNote starts={starts} jobs={jobs} picked={form.members} preview={preview} onFork={() => forkInstead(form.members[0])} />
                  <div className="mdl-form mdl-form--gap">
                    <Field label="Continue by"><Select value={form.continueBasis} onChange={(v) => patch({ continueBasis: v as TrainForm["continueBasis"] })}
                      options={[{ value: "extra", label: "extra steps" }, { value: "target", label: "up to step N" }]} /></Field>
                    {form.continueBasis === "target"
                      ? <NumberField label="Up to step" value={form.targetSteps} onChange={(v) => patch({ targetSteps: v })} min={1000} step={1000}
                          hint="models whose checkpoint is at N or later are skipped" />
                      : <NumberField label="Extra steps" value={form.extraSteps} onChange={(v) => patch({ extraSteps: v })} min={1000} step={1000} />}
                  </div>
                  {target > 0 && <TrainsNote starts={starts} picked={form.members} target={target} preview={preview} />}
                  <ContinuePicker rows={starts} picked={form.members} production={production} preview={preview} onChange={pickMembers} />
                </>
              ) : (
                <>
                  {form.mode === "fork" && !modelsError && (
                    <div className="mdl-form mdl-form--gap">
                      <Field label="Fork from">
                        <Select searchable value={form.forkFrom} onChange={setForkFrom} placeholder="pick a model"
                          options={sources.map((m) => ({
                            value: m.name, label: nameOf(m.name, m.kind), hint: `${m.name === production ? "production · " : ""}${m.recipe}`,
                          }))} />
                      </Field>
                      <Field label="Track"><Select value={form.forkTrack} onChange={(v) => patch({ forkTrack: v as TrainForm["forkTrack"] })}
                        options={[{ value: "psnr", label: "PSNR-best" }, { value: "loss", label: "loss-best" }]} /></Field>
                    </div>
                  )}
                  <div className="mdl-spec">
                    {form.rows.map((r, i) => (
                      <ModelRowEditor key={i} schema={schema} row={r} i={i} mode={form.mode} fixedKind={form.mode === "fork" && !!form.forkFrom}
                        baseline={baseline?.rows[i]?.values}
                        onKind={(k) => setForm((f) => setKind(schema, f, k, (j) => j === i))} onChange={(p) => setRow(i, p)} canRemove={form.rows.length > 1}
                        onRemove={() => patch({ rows: form.rows.filter((_, j) => j !== i) })}
                        onDuplicate={() => patch({ rows: [...form.rows.slice(0, i + 1), { ...r, seed: "" }, ...form.rows.slice(i + 1)] })} />
                    ))}
                  </div>
                  <div className="mdl-row">
                    {(form.mode === "add" ? MODEL_KINDS : MODEL_KINDS.filter((k) => k === kind)).map((k) =>
                      <Button key={k} size="sm" variant="ghost" icon="plus" onClick={() => addRow(k)}>Add {k}</Button>)}
                  </div>
                </>
              )}
            </CardBody>
          </Card>
          <Card aria-label="Data options and schedule">
            <CardBody>
              <Details className="trn-options" summary="Data options and schedule">
                <section className="mdl-stack mdl-stack--tight">
                  <div>{editLink(forwardChanged, "forward-model")}</div>
                  {forwardConfig.length > 0
                    ? <FactsList title="From System › Config" facts={forwardConfig} />
                    : <p className="mdl-note">{config.loading ? "Reading System › Config…" : "System › Config is not readable; the step uses its defaults."}</p>}
                  {override
                    ? <div className="mdl-form"><SettingFields fields={dataFields} values={form.run} recipe={recipe} onChange={setRun} /></div>
                    : <FactsList title="For this batch" facts={recipeFacts} />}
                  <Switch size="sm" checked={override} onChange={setOverride}>Change the data options of this batch</Switch>
                </section>
                <section className="mdl-stack mdl-stack--tight">
                  {scheduleChanged && form.mode !== "continue" && <div>{editLink(scheduleChanged, "LR schedule")}</div>}
                  <div className="mdl-form">
                    <SettingFields fields={scheduleFields.map((f) => shownField(f, form.mode))} values={form.run} recipe={recipe} onChange={setRun} />
                    <NumberField label="Models at once" value={form.arrayMaxParallel} onChange={(v) => patch({ arrayMaxParallel: v })} min={1} />
                    <Field label="Base seed"><Input inputMode="numeric" value={form.baseSeed} onChange={(v) => patch({ baseSeed: v })} placeholder="drawn at submit" /></Field>
                  </div>
                  {form.mode === "continue" && <Caption>A continued model keeps the other settings it was trained with. A blank field, the learning rate and the plateau guard are those of its own run.</Caption>}
                  {schedule && form.mode !== "continue" && <Caption>{schedule}, from <Link to={CONFIG_PATH}>System › Config</Link>.</Caption>}
                </section>
              </Details>
            </CardBody>
          </Card>
          <DiffCard preview={preview} fields={schema.fields} unsure={unsure}
            resources={fromJob && res ? resourceDiffs(fromJob, res, partition) : []}
            note={gone && <Callout tone="warn" title={`Job ${gone.jobid} used settings that are gone`}>
              The clone leaves them out: <span className="mdl-mono">{gone.settings.join(", ")}</span>
            </Callout>} />
          <WhereCard step={step} resources={resources} mode={form.mode} params={advised} noAdvice={noAdvice}
            limits={preview?.test_limits} onAdvice={setAdvice} />
        </div>
        <div className="trn-side">
          <SubmitCard preview={preview} error={previewError} fields={schema.fields} estimate={expected} where={where} production={production}
            unsure={unsure}
            foot={<>
              <Button variant="primary" icon="server" loading={submitting} disabled={offline || !preview || !res || invalid || unread}
                onClick={() => void submit()}>{label}</Button>
              {toPick && <span className="mdl-warn">{toPick}</span>}
              {invalid && <span className="mdl-warn">fix the highlighted resources</span>}
              {offline && <span className="mdl-warn">FASRC offline{fasrc?.last_error ? `: ${fasrc.last_error}` : ""}</span>}
              {submitted?.jobid && <Button size="sm" variant="ghost" onClick={() => openInspector({ kind: "job", id: `slurm/${submitted.jobid}` })}>Monitor job {submitted.jobid}</Button>}
              {submitted?.queued && <Badge tone="info">queued locally</Badge>}
            </>} />
        </div>
      </div>
    </>
  );
}

/** What the cloned job took, when the run has its plan (same length and
 *  batch). A finished job's time counts where the planned GPU is no faster. */
function cloneRun(job: TrainingJob | null, preview: Preview | null, partition: string, billed: string): CloneRun | null {
  if (!job?.elapsed_seconds || !preview?.params || preview.mode !== job.mode) return null;
  const keys = preview.mode === "continue" ? ["continue_basis", "extra_steps", "target_steps", "batch_size"] : ["steps", "batch_size"];
  if (keys.some((k) => String(preview.params![k] ?? "") !== String(job.params[k] ?? ""))) return null;
  const timeout = job.state === "TIMEOUT";
  const counts = timeout || (job.state === "COMPLETED" && (job.partition === billed || job.partition === partition));
  return counts ? { jobid: job.jobid, seconds: job.elapsed_seconds, timeout } : null;
}
