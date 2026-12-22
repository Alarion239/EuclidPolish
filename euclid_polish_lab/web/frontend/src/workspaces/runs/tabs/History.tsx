/* Runs › History (`/runs/history`): every run that has ended or is on
 * record — the FASRC job ledger (works offline) and this server's finished
 * local jobs — in ONE table, filtered by source, time, step, state and
 * campaign (the jobs a tracking campaign logged). Above it, the age of the job
 * log and, when the newest model has no run on record, the offer to import the
 * runs submitted from a shell. Each row has labeled Clone and Logs buttons;
 * the selected run opens beside the table (../RunCard). The "Log files" source lists the run logs on FASRC, CLI submissions too.
 * URL: `src` (all | slurm | local | files), `since` (24h | 7d), `step`, `state`, `campaign`
 * (+ `logged=1`: the jobs that campaign logged, with their commit), `model`
 * (a model number: the runs whose params name it),
 * `run` (a SLURM job id, `local:<id>` or `log:<name>`), `logs=1`, the
 * table's `h.q` / `h.sort`, the log viewer's `task/lkind/lpage/follow/lq`
 * and the log-file pages' `rp`. The earlier `hstep` / `hstate` keys are
 * read once as `step` / `state`. */
import { useEffect, useMemo, useRef } from "react";
import { Link } from "react-router-dom";
import { WorkspaceActions } from "../../../app/workspace";
import { useJob, useJobsFeed } from "../../../api/jobs";
import { invalidate, useResource } from "../../../api/query";
import { usePageActions } from "../../../app/palette";
import { useFasrcStatus } from "../../../app/status";
import { formatBytes, formatCount, formatDateTime, formatDuration, formatRelative } from "../../../format";
import { useUrlState } from "../../../hooks/useUrlState";
import {
  Badge, Button, Callout, Caption, Card, CardBody, CardHead, DataTable, EmptyState, IconButton, JobProgress,
  Menu, Page, Segmented, Select, Skeleton, Toolbar, ToolbarGroup, Tooltip, confirm, toast,
  type DataColumn,
} from "../../../ui";
import {
  TRACKING_STATE_URL, campaignJobIdsUrl, historyUrl, runsUrl, type CampaignChoices,
  type CampaignJobIds, type HistoryResp, type RunRow, type RunsResp,
} from "../api";
import { TrackedJobs } from "../../notebook/TrackedJobs";
import { ConnectionBar } from "../Connection";
import { hasRunLogs } from "../fasrcLogs";
import { SINCE, cloneHref, endedText, logAge, missingRuns, parseSince, sinceItems, type Since } from "../historyModel";
import { MissingRunsCallout, useImportRuns } from "../ImportRuns";
import { LocalJobCard } from "../LocalJob";
import { LogViewer, runTarget } from "../LogViewer";
import {
  cpuUsage, formatMemory, gpuUsage, hasGpu, historyItems, jobStateTone, memoryUsage, modelLabel, modelNumbers,
  paramsSummary, revealBelowFold, rowParams, type HistoryItem, type HistoryRow,
} from "../model";
import { CliBadge, RunCard, pct } from "../RunCard";
import { useStepsStatus } from "../steps/StepCard";
import "../runs.css";

type Source = "all" | "slurm" | "local" | "files";
const SOURCES: Source[] = ["all", "slurm", "local", "files"];
const SOURCE_LABEL: Record<Source, string> = { all: "All", slurm: "SLURM", local: "This laptop", files: "Log files on FASRC" };
const parseSource = (raw: string): Source | undefined => ((SOURCES as string[]).includes(raw) ? raw as Source : undefined);

const LOCAL_DONE: Record<string, string> = { DONE: "COMPLETED" };

/** The Params cell: a training run's resolved summary (its run-wide params say
 *  what a model may override), any other step's params. */
const paramsText = (row: HistoryRow | undefined): string =>
  !row ? "" : row.step_id === "ensemble_train" ? row.summary ?? "" : paramsSummary(rowParams(row));

/** The run logs on FASRC (console and CLI submissions), page by page. */
function LogFiles({ fasrcConnected, offlineTitle, onOpen, active }: {
  fasrcConnected: boolean; offlineTitle: string; onOpen: (run: RunRow) => void; active: string | null;
}) {
  const [page, setPage] = useUrlState("rp", 0);
  const runs = useResource<RunsResp>(fasrcConnected ? runsUrl(page) : null, [page, fasrcConnected], { ttl: 30_000 });
  const columns = useMemo<DataColumn<RunRow>[]>(() => [
    { id: "state", header: "State", width: 104, accessor: (r) => r.state ?? "",
      cell: (r) => (r.state ? <Badge size="sm" tone={jobStateTone(r.state)}>{r.state}</Badge> : <span className="runs-dim">CLI</span>) },
    { id: "label", header: "Run", accessor: (r) => r.label ?? r.name,
      cell: (r) => <span className="runs-cell2"><span>{r.label ?? r.name}</span>
        <span className="runs-dim runs-small mono">{r.jobid ? `#${r.jobid}` : r.name}{r.tasks?.length ? ` · ${r.tasks.length} array tasks` : ""}</span></span> },
    { id: "size", header: "Log size", numeric: true, width: 96, accessor: (r) => (r.out_size ?? 0) + (r.err_size ?? 0),
      cell: (r) => formatBytes((r.out_size ?? 0) + (r.err_size ?? 0)) },
    { id: "mtime", header: "Updated", width: 104, accessor: (r) => r.mtime ?? 0,
      cell: (r) => <span className="runs-dim runs-small" title={formatDateTime(r.mtime)}>{formatRelative(r.mtime)}</span> },
  ], []);
  if (!fasrcConnected) {
    return <Callout tone="warn" title={offlineTitle} action={<ConnectionBar />}>The run logs live on FASRC; connect to browse them.</Callout>;
  }
  const d = runs.data;
  return (
    <>
      {runs.error && !d && <Callout tone="bad" title="Could not list the run logs">{runs.error.message}</Callout>}
      <DataTable rows={d?.runs ?? []} columns={columns} rowKey={(r) => r.name} aria-label="Run logs on FASRC"
        loading={runs.loading && !d} height={620} exportName="fasrc-run-logs" activeKey={active}
        onRowClick={(r) => { if (hasRunLogs(r)) onOpen(r); }}
        empty="No run logs found." filterPlaceholder="Filter the runs on this page…"
        toolbar={<>
          <IconButton size="sm" icon="chevronLeft" label="Newer runs" disabled={page === 0} onClick={() => setPage(Math.max(0, page - 1))} />
          <span className="mono runs-small runs-dim">page {page + 1}{d ? ` of ${Math.max(1, Math.ceil(d.total_runs / d.page_size))}` : ""}</span>
          <IconButton size="sm" icon="chevronRight" label="Older runs" disabled={!d?.has_older} onClick={() => setPage(page + 1)} />
        </>} />
    </>
  );
}

export default function History() {
  const [source, setSource] = useUrlState<Source>("src", "all", { parse: parseSource });
  const [step, setStep] = useUrlState("step", "");
  const [state, setState] = useUrlState("state", "");
  const [campaign, setCampaign] = useUrlState("campaign", "");
  const [model, setModel] = useUrlState("model", "");
  const [run, setRun] = useUrlState("run", "", { replace: false });
  const [logs, setLogs] = useUrlState("logs", false);
  const [logged, setLogged] = useUrlState("logged", false);
  const [since, setSince] = useUrlState<Since>("since", "", { parse: parseSince });
  const [oldStep, setOldStep] = useUrlState("hstep", "");
  const [oldState, setOldState] = useUrlState("hstate", "");
  // An earlier link carries these keys: read them once.
  useEffect(() => {
    if (oldStep) { if (!step) setStep(oldStep); setOldStep(""); }
    if (oldState) { if (!state) setState(oldState); setOldState(""); }
  }, [oldStep, oldState, step, state, setStep, setState, setOldStep, setOldState]);

  const fasrc = useFasrcStatus();
  const fasrcConnected = !!fasrc.data?.ssh_connected;
  const offlineTitle = fasrc.data ? "FASRC offline" : fasrc.error ? "Could not read the FASRC status" : "Checking the FASRC connection";
  const feed = useJobsFeed({ slurm: false });
  const steps = useStepsStatus();
  const res = useResource<HistoryResp>(historyUrl({ step, state }), [step, state], { ttl: 20_000 });
  const camps = useResource<CampaignChoices>(TRACKING_STATE_URL, [], { ttl: 60_000 });
  const campIds = useResource<CampaignJobIds>(campaign ? campaignJobIdsUrl(campaign) : null, [campaign], { ttl: 60_000 });
  const reconcile = useJob("fasrc:accounting");
  const importing = useImportRuns();
  // The whole log and the local models: is the newest one on record?
  const whole = useResource<HistoryResp>(historyUrl(), [], { ttl: 60_000 });
  const models = useResource<{ models?: { name: string }[] }>("/ensemble/universal.json", [], { ttl: 60_000 });
  const missing = useMemo(() => (whole.data ? missingRuns(whole.data.rows, (models.data?.models ?? []).map((m) => m.name)) : null),
    [whole.data, models.data]);
  const d = res.data;
  /** The log could not be read: nothing is known of the runs, so nothing is counted or called empty. */
  const unread = !!res.error && !d;

  const needsGpu = useMemo(() => new Map((steps.data?.steps ?? []).map((s) => [s.step_id, s.needs_gpu])), [steps.data]);
  const gpuStep = (r: HistoryRow | undefined) => !!r && (needsGpu.get(String(r.step_id ?? "")) ?? hasGpu(r));

  const all = useMemo(() => {
    let local = feed.jobs;
    if (step) local = local.filter((j) => j.kind === step);
    if (state) local = state === "unresolved" ? [] : local.filter((j) => (LOCAL_DONE[j.status.toUpperCase()] ?? j.status.toUpperCase()) === state);
    let items = historyItems(d?.rows ?? [], local);
    if (model) items = items.filter((i) => i.row && modelNumbers(rowParams(i.row)).includes(model));
    if (campaign) {
      const ids = new Set(campIds.data?.jobids ?? []);
      items = items.filter((i) => i.source === "slurm" && ids.has(i.id));
    }
    return sinceItems(items, since);
  }, [feed.jobs, d, step, state, campaign, campIds.data, model, since]);
  const modelOptions = useMemo(() => {
    const numbers = new Set((d?.rows ?? []).flatMap((r) => modelNumbers(rowParams(r))));
    if (model) numbers.add(model);
    return [{ value: "", label: "All models" },
      ...[...numbers].sort((a, b) => Number(b) - Number(a)).map((n) => ({ value: n, label: modelLabel(n, d?.rows ?? []) }))];
  }, [d, model]);
  // What the campaign logged but the ledger lacks (a job the ledger never
  // recorded, or one beyond its newest 2000 rows): counted, and listed with its
  // logged commit and params on demand, so no logged job goes missing.
  const campaignGap = useMemo(() => {
    if (!campaign || !campIds.data || !d) return null;
    const ledger = new Set(d.rows.map((r) => String(r.jobid)));
    const ids = campIds.data.jobids;
    return { logged: ids.length, missing: step || state ? null : ids.filter((id) => !ledger.has(String(id))).length };
  }, [campaign, campIds.data, d, step, state]);
  const campaignName = campaign === "current" ? camps.data?.active?.title ?? "The active campaign"
    : campaign === "unassigned" ? "No campaign" : camps.data?.archived.find((a) => a._dir === campaign)?.title ?? campaign;
  const counts = useMemo(() => ({
    all: all.length, slurm: all.filter((i) => i.source === "slurm").length, local: all.filter((i) => i.source === "local").length,
  }), [all]);
  const rows = useMemo(() => (source === "all" || source === "files" ? all : all.filter((i) => i.source === source)), [all, source]);
  const showGpu = rows.some((i) => gpuStep(i.row));

  const selected = run && !run.startsWith("log:") ? all.find((i) => i.key === run) ?? null : null;
  const localId = run.startsWith("local:") ? run.slice("local:".length) : "";
  // A SLURM run named in the URL but filtered out (or beyond the page) is
  // still looked up in the ledger by its id.
  const lookup = useResource<HistoryResp>(run && !selected && !localId && !run.startsWith("log:")
    ? historyUrl({ q: run, limit: 20 }) : null, [run], { ttl: 60_000 });
  const slurmRow = selected?.row ?? lookup.data?.rows.find((r) => String(r.jobid) === run) ?? null;
  const filesRuns = useResource<RunsResp>(run.startsWith("log:") && fasrcConnected ? runsUrl(0) : null, [run], { ttl: 30_000 });
  const fileRun = run.startsWith("log:") ? filesRuns.data?.runs.find((r) => r.name === run.slice(4)) ?? null : null;

  async function runReconcile(scope: "unresolved" | "all") {
    if (scope === "all" && !(await confirm({ title: "Re-pull accounting for every finished job?",
      message: "One sacct + Jobstats query per job over SSH; this can take several minutes. Runs as a cancellable job.",
      confirmLabel: "Re-pull all" }))) return;
    await reconcile.run("/api/fasrc/refresh-accounting", { scope }, {
      onDone: (j) => {
        void invalidate("/api/fasrc/history");
        void invalidate("/api/fasrc/steps/");
        const r = j.result as { updated?: number; total?: number; resolved?: Record<string, string> } | null;
        if (j.status === "done") {
          const n = Object.keys(r?.resolved ?? {}).length;
          toast.success(scope === "unresolved" ? `Resolved ${n} of ${r?.total ?? 0} job state${(r?.total ?? 0) === 1 ? "" : "s"}` : `Re-recorded ${r?.updated ?? 0} jobs`);
        }
      },
    });
  }
  usePageActions([
    { id: "history-import", label: "Import runs from FASRC…", group: "Runs", keywords: ["sacct", "cli", "shell"],
      disabled: !fasrcConnected || importing.job.busy, run: () => void importing.run() },
    { id: "history-reconcile", label: "Reconcile unresolved SLURM job states", group: "Runs", keywords: ["sacct", "unknown"],
      disabled: !fasrcConnected || reconcile.busy, run: () => void runReconcile("unresolved") },
    { id: "history-failed", label: "Show failed runs", group: "Runs", run: () => setState("FAILED") },
    { id: "history-train", label: "Show the training runs", group: "Runs", keywords: ["ensemble_train"], run: () => setStep("ensemble_train") },
  ]);

  const stepOptions = useMemo(() => [{ value: "", label: "All steps" },
    ...Object.entries(d?.facets.steps ?? {}).sort((a, b) => b[1] - a[1]).map(([s, n]) => ({ value: s, label: `${s} (${n})` }))],
  [d?.facets.steps]);
  const stateOptions = useMemo(() => [{ value: "", label: "All states" },
    { value: "unresolved", label: d ? `Unresolved (${d.unresolved})` : "Unresolved" },
    ...Object.entries(d?.facets.states ?? {}).sort((a, b) => b[1] - a[1]).map(([s, n]) => ({ value: s, label: `${s} (${n})` }))],
  [d]);
  const campaignOptions = useMemo(() => {
    const c = camps.data;
    return [{ value: "", label: "All campaigns" },
      ...(c?.active ? [{ value: "current", label: `${c.active.title} (active${unread ? "" : `, ${c.jobs_count}`})` }] : []),
      { value: "unassigned", label: c && !unread ? `Unassigned (${c.unassigned_count})` : "Unassigned" },
      ...(c?.archived ?? []).map((a) => ({ value: a._dir, label: a.title })),
      ...(campaign && c && campaign !== "current" && campaign !== "unassigned" && !c.archived.some((a) => a._dir === campaign)
        ? [{ value: campaign, label: campaign }] : []),
    ];
  }, [camps.data, campaign, unread]);

  const openRun = (item: HistoryItem, withLogs: boolean) => { setRun(item.key); setLogs(withLogs); };
  // A narrow page stacks the run's card under the table: bring it into view.
  const sideRef = useRef<HTMLElement>(null);
  // The card of a run named in the URL mounts when its row arrives, but stands
  // below the fold only once the table above it has its rows: reveal it once
  // per run (and log view), when both are on the page.
  const revealed = useRef("");
  const ready = !!run && (run.startsWith("log:") ? !!fileRun : (!!slurmRow || !!localId) && (!!d || !!res.error));
  useEffect(() => {
    const key = `${run}|${logs}`;
    if (!run) { revealed.current = ""; return; }
    if (!ready || revealed.current === key) return;
    revealed.current = key;
    requestAnimationFrame(() => revealBelowFold(sideRef.current));
  }, [run, logs, ready]);
  const columns = useMemo<DataColumn<HistoryItem>[]>(() => [
    /* The Run cell names the run and its id; when it ended stands beside it,
       so Step, Submitted and Params are hidden (the column menu shows them). */
    { id: "label", header: "Run", width: 320, accessor: (i) => `${i.label} ${i.id} ${i.step}`,
      cell: (i) => (
        <span className="runs-cell2">
          <span className="runs-name" title={i.label}>{i.label}</span>
          <span className="runs-dim runs-small mono">
            {i.row?.source === "cluster" && <><CliBadge />{" "}</>}
            {[i.source === "local" ? "this laptop" : `#${i.id}`, i.step].filter(Boolean).join(" · ")}
          </span>
        </span>
      ) },
    { id: "ended", header: "Ended", width: 112, accessor: (i) => i.ended ?? i.submitted ?? 0,
      cell: (i) => { const w = endedText(i); return <span className="runs-small" title={w.title}>{w.text}</span>; } },
    { id: "submitted", header: "Submitted", width: 132, hidden: true, accessor: (i) => i.submitted ?? 0,
      cell: (i) => <span className="mono runs-small" title={formatDateTime(i.submitted)}>{formatDateTime(i.submitted)}</span> },
    { id: "step", header: "Step", width: 150, hidden: true, cell: (i) => <code className="mono runs-small">{i.step || "—"}</code> },
    { id: "state", header: "State", width: 140,
      cell: (i) => {
        const r = i.row;
        const tip = !r ? `local job: ${i.state.toLowerCase()}` : r.state ? `sacct: ${r.state}${r.db_state ? ` · DB: ${r.db_state}` : ""}` : `no sacct verdict yet · DB: ${r.db_state ?? "—"}`;
        return <Tooltip content={tip}><span tabIndex={0}><Badge size="sm" tone={jobStateTone(LOCAL_DONE[i.state] ?? i.state)}>{i.state}</Badge></span></Tooltip>;
      } },
    { id: "elapsed", header: "Elapsed", numeric: true, width: 84, priority: 2, accessor: (i) => i.elapsed, cell: (i) => formatDuration(i.elapsed) },
    { id: "cpu", header: "CPU used", numeric: true, width: 92, priority: 3, accessor: (i) => (i.row ? cpuUsage(i.row).pct : null),
      cell: (i) => { if (!i.row) return ""; const u = cpuUsage(i.row); return <span className="mono runs-small" title={`peak ${pct(u.pct)} · mean ${pct(u.mean)}`}>{u.used == null ? "—" : u.used.toFixed(1)} / {u.requested ?? "—"}</span>; } },
    { id: "mem", header: "Memory", numeric: true, width: 110, priority: 3, accessor: (i) => (i.row ? memoryUsage(i.row).pct : null),
      cell: (i) => { if (!i.row) return ""; const u = memoryUsage(i.row); return <span className="mono runs-small">{formatMemory(u.used)} / {formatMemory(u.requested)}</span>; } },
    ...(showGpu ? [{ id: "gpu", header: "GPU", numeric: true, width: 110, priority: 2,
      accessor: (i: HistoryItem) => (i.row && gpuStep(i.row) ? gpuUsage(i.row).mean : null),
      cell: (i: HistoryItem) => { if (!i.row || !gpuStep(i.row)) return ""; const g = gpuUsage(i.row); return <span className="mono runs-small">{pct(g.mean)} · mem {pct(g.memPct)}</span>; } }] : []),
    { id: "params", header: "Params", width: 200, priority: 1, hidden: true, accessor: (i) => paramsText(i.row),
      cell: (i) => { const t = paramsText(i.row); return <span className="mono runs-small runs-ellipsis" title={t}>{t || "—"}</span>; } },
    { id: "actions", header: "", sortable: false, filterable: false, csv: false, hideable: false, width: 136,
      cell: (i) => (
        <span className="runs-row-actions">
          {i.source === "slurm" && i.step && i.row?.settings_recorded !== false && (
            <Button asChild size="sm" variant="ghost">
              <Link aria-label={`Clone run ${i.id}`} to={cloneHref(i.step, i.id)}>Clone</Link>
            </Button>
          )}
          <Button size="sm" variant="ghost" aria-label={`Logs of ${i.label}`} onClick={() => openRun(i, true)}>Logs</Button>
        </span>
      ) },
  // eslint-disable-next-line react-hooks/exhaustive-deps
  ], [showGpu, needsGpu]);

  const side = source === "files" ? (fileRun ? (
    <Card>
      <CardHead title={<span className="runs-side__title">{fileRun.label ?? fileRun.name}</span>}
        sub={<span className="mono">{fileRun.jobid ? `#${fileRun.jobid}` : fileRun.name}</span>}
        right={<IconButton size="sm" icon="close" label="Close" onClick={() => setRun("")} />} />
      <CardBody><LogViewer key={fileRun.name} target={runTarget(fileRun)} /></CardBody>
    </Card>
  ) : null) : localId ? (
    <LocalJobCard key={localId} id={localId} stored={feed.jobs.find((j) => j.job_id === localId)} />
  ) : slurmRow ? (
    <RunCard key={slurmRow.jobid} row={slurmRow} logs={logs} onLogs={setLogs} gpuStep={gpuStep(slurmRow)}
      fasrcConnected={fasrcConnected} offlineTitle={offlineTitle} />
  ) : run && !run.startsWith("log:") && (lookup.loading || res.loading) ? <Skeleton lines={5} />
    : run && !run.startsWith("log:") ? <Callout tone="warn" title={`Run ${run} is not in the job ledger`} onDismiss={() => setRun("")}>
      Look for it under the log files on FASRC.
    </Callout> : null;

  return (
    <Page className="runs-page">
      <WorkspaceActions>
        {source !== "files" && (
          <Tooltip content={fasrcConnected ? "Re-pull sacct for the jobs without a final verdict (blank, UNKNOWN, DONE, or a stale RUNNING / PENDING)" : "Needs FASRC"}>
            <span>
              <Button size="sm" icon="reset" loading={reconcile.busy} disabled={!fasrcConnected || !d?.unresolved}
                onClick={() => void runReconcile("unresolved")}>
                Reconcile{d?.unresolved ? ` ${d.unresolved}` : ""}
              </Button>
            </span>
          </Tooltip>
        )}
        <Menu label="More history actions" trigger={<IconButton size="sm" icon="more" label="More history actions" />} items={[
          { label: "Import runs from FASRC…", disabled: !fasrcConnected || importing.job.busy, onSelect: () => void importing.run() },
          { label: "Re-pull accounting for every job", disabled: !fasrcConnected || reconcile.busy, onSelect: () => void runReconcile("all") },
          { label: "Reload", onSelect: () => { res.reload(); feed.refresh(); } },
        ]} />
      </WorkspaceActions>
      <Toolbar label="Run history filters">
        <ToolbarGroup label="Source" hideLabel>
          <Segmented<Source> size="sm" value={source} onChange={(v) => { setSource(v); if (v === "files" || run.startsWith("log:")) setRun(""); }}
            aria-label="Source" options={SOURCES.map((s) => ({
              value: s, label: s !== "files" && d ? `${SOURCE_LABEL[s]} · ${counts[s as "all" | "slurm" | "local"]}` : SOURCE_LABEL[s],
            }))} />
        </ToolbarGroup>
        {source !== "files" && <>
          <ToolbarGroup label="Since" hideLabel>
            <Segmented<Since> size="sm" value={since} onChange={setSince} options={SINCE} aria-label="Since" />
          </ToolbarGroup>
          <Select size="sm" value={step} onChange={setStep} options={stepOptions} aria-label="Step" />
          <Select size="sm" value={state} onChange={setState} options={stateOptions} aria-label="State" />
          <Select size="sm" value={campaign} onChange={setCampaign} options={campaignOptions} aria-label="Campaign" />
          <Select size="sm" value={model} onChange={setModel} options={modelOptions} aria-label="Model" />
        </>}
      </Toolbar>
      {(reconcile.job || reconcile.error) && <JobProgress job={reconcile.job} error={reconcile.error} />}
      {(importing.job.job || importing.job.error) && <JobProgress job={importing.job.job} error={importing.job.error} />}
      {source !== "files" && missing && (
        <MissingRunsCallout missing={missing} connected={fasrcConnected} busy={importing.job.busy} onImport={() => void importing.run()} />
      )}
      {source !== "files" && d && (
        <p className="runs-age">
          {logAge(d.log_updated_at, d.unknown_end)}.
          {!!d.unknown_end && state !== "unresolved" && <> <Button size="sm" variant="ghost" onClick={() => setState("unresolved")}>Show them</Button></>}
        </p>
      )}
      {res.staleError && d && source !== "files" && (
        <Callout tone="warn" dense title="Could not read the job log again">These rows are from the last answer: {res.staleError.message}</Callout>
      )}
      {unread && source !== "files" && (
        <Callout tone="bad" title="Could not read the run history" action={<Button size="sm" onClick={res.reload}>Retry</Button>}>
          {res.error!.message}
        </Callout>
      )}
      {campaign && campIds.error && <Callout tone="warn" title="Could not read the campaign's jobs">{campIds.error.message}</Callout>}
      {campaignGap && source !== "files" && (
        <div className="runs-row">
          <Caption>
            {campaign === "unassigned" ? "Unassigned jobs" : `“${campaignName}”`}: {formatCount(campaignGap.logged)} logged job{campaignGap.logged === 1 ? "" : "s"}
            {campaignGap.missing ? `, ${formatCount(campaignGap.missing)} not in the ledger` : ""}.
          </Caption>
          {campaignGap.logged > 0 && (
            <Button size="sm" variant="ghost" onClick={() => setLogged(!logged)}>{logged ? "Hide the logged jobs" : "Show the logged jobs"}</Button>
          )}
        </div>
      )}
      <div className="runs-split">
        <div className="runs-split__main">
          {source === "files" ? (
            <LogFiles fasrcConnected={fasrcConnected} offlineTitle={offlineTitle} active={run.startsWith("log:") ? run.slice(4) : null}
              onOpen={(r) => setRun(`log:${r.name}`)} />
          ) : (
            <DataTable rows={rows} columns={columns} rowKey={(i) => i.key} aria-label="Run history"
              loading={res.loading && !d} urlKey="h" exportName="run-history" height={640} activeKey={run || null}
              countText={null /* the Source chips carry the counts */}
              defaultSort={[{ id: "ended", desc: true }]}
              onRowClick={(i) => openRun(i, logs)}
              empty={<EmptyState compact icon="table"
                title={unread ? "Runs unknown" : step || state || campaign || model || since ? "No run matches the filters" : "No runs recorded yet"} />}
              filterPlaceholder="Filter: text, state:FAILED, step:euclid_query…" />
          )}
          {campaign && logged && source !== "files" && (
            <Card>
              <CardHead title="Jobs the campaign logged" sub="Logged time, the commit at submission and the params, as the campaign recorded them" />
              <CardBody><TrackedJobs campaign={campaign} compact /></CardBody>
            </Card>
          )}
        </div>
        {side && <aside className="runs-split__side" aria-label="Selected run" ref={sideRef}>{side}</aside>}
      </div>
    </Page>
  );
}
