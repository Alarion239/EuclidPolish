/* Job tray: the top-bar button with the running count and a popover
 * listing local jobs (`/api/jobs?summary=1`) and live SLURM jobs
 * (`/api/fasrc/current-submission`) from the ONE shared jobs feed
 * (`useJobsFeed`). Rows show progress and ETA, cancel (SLURM cancels ask
 * first), and open the full log in the inspector (`job:local/<id>`,
 * `job:slurm/<jobid>`). FASRC offline (the C4 503) is shown as "offline" with
 * the Connect button, never as an error: the cluster's jobs are unknown then. `useJobToasts` (mounted by the shell) toasts every job
 * this session saw running when it finishes, fails or is cancelled;
 * `useSlurmToasts` does the same for SLURM jobs that leave the live list.
 */
import { useEffect, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { apiGet } from "../api/client";
import {
  JOBS_FEED_KEY, cancelJob, cancelSlurmJob, isTerminal, refreshJobsFeed, useJobsFeed, useJobsStore,
  type Job, type SlurmFeed, type SlurmJob,
} from "../api/jobs";
import type { LiveRow } from "../api/squeue";
import { queryClient, useServerHealth } from "../api/query";
import { formatDuration, formatRelative } from "../format";
import {
  Badge, Button, Icon, IconButton, Popover, ProgressBar, confirm, toast, type Tone,
} from "../ui";
import { FasrcConnectButton } from "./fasrcConnection";
import { openInspector } from "./inspector";
import { pagePath } from "./nav";
import { useShellUi } from "./shellStore";

const STATUS_TONE: Record<string, Tone> = {
  running: "info", done: "good", failed: "bad", cancelled: "warn",
};

const SLURM_TONE: Record<string, Tone> = {
  RUNNING: "info", PENDING: "warn", COMPLETED: "good", FAILED: "bad", CANCELLED: "warn", TIMEOUT: "bad",
};

/** Seconds since the epoch → a relative time ("3 min ago"). */
const ago = (epochSeconds: number | null | undefined) =>
  (epochSeconds ? formatRelative(epochSeconds * 1000) : "—");

export function JobRow({ job, onOpen }: { job: Job; onOpen?: () => void }) {
  const [busy, setBusy] = useState(false);
  const running = job.status === "running";
  const p = job.progress;
  const determinate = !!p && p.total > 0;
  const canCancel = running && job.cancellable !== false && !job.cancel_requested;
  const cancel = async () => {
    setBusy(true);
    const r = await cancelJob(job.job_id);
    setBusy(false);
    if (!r.ok) toast.error(`Could not cancel “${job.label}”`, { description: r.error ?? "refused" });
  };
  const open = () => {
    openInspector({ kind: "job", id: `local/${job.job_id}` });
    onOpen?.();
  };
  return (
    <li className="jobrow" data-status={job.status}>
      <div className="jobrow__head">
        <Badge tone={STATUS_TONE[job.status]} dot size="sm">
          {running && job.cancel_requested ? "cancelling…" : job.status}
        </Badge>
        <button type="button" className="jobrow__label" onClick={open} title="Open the log in the inspector">
          {job.label}
        </button>
        {canCancel && (
          <IconButton icon="stop" size="sm" label={`Cancel ${job.label}`} loading={busy} onClick={cancel} />
        )}
      </div>
      <div className="jobrow__meta mono">
        {job.kind && <span>{job.kind}</span>}
        <span>{running ? `started ${ago(job.started)}` : `${job.status} ${ago(job.finished ?? job.started)}`}</span>
        <span>{formatDuration(job.duration)}</span>
        {running && p?.eta_seconds != null && <span>ETA {formatDuration(p.eta_seconds)}</span>}
      </div>
      {running && (
        <ProgressBar value={determinate ? p.pct : null} max={100}
          aria-label={`${job.label} progress`}
          label={determinate ? `${p.label ? `${p.label} · ` : ""}${p.current}/${p.total}` : undefined} />
      )}
      {job.status === "failed" && job.error && (
        <div className="jobrow__err mono">{job.error.split("\n")[0]}</div>
      )}
    </li>
  );
}

export function SlurmRow({ job, onOpen }: { job: SlurmJob; onOpen?: () => void }) {
  const [busy, setBusy] = useState(false);
  const live = job.state === "RUNNING" || job.state === "PENDING";
  // The job's latest Reporter step, folded server-side from its .events
  // stream(s) (an array: its tasks' share done, in one task's steps); null
  // until it reports one.
  const total = Number(job.progress_total ?? 0);
  const step = Number(job.progress_step ?? 0);
  const cancel = async () => {
    const ok = await confirm({
      title: `Cancel SLURM job ${job.jobid}?`,
      message: `${job.label ?? job.step_id ?? "This job"} will be stopped with scancel on FASRC.`,
      tone: "danger", confirmLabel: "Cancel job", cancelLabel: "Keep running",
    });
    if (!ok) return;
    setBusy(true);
    const r = await cancelSlurmJob(job.jobid);
    setBusy(false);
    if (!r.ok) toast.error(`Could not cancel SLURM job ${job.jobid}`, { description: r.error ?? "refused" });
    else toast.info(`Cancel sent to SLURM job ${job.jobid}`);
  };
  const open = () => {
    openInspector({ kind: "job", id: `slurm/${job.jobid}` });
    onOpen?.();
  };
  return (
    <li className="jobrow" data-status={job.state}>
      <div className="jobrow__head">
        <Badge tone={SLURM_TONE[job.state]} dot size="sm">{job.state}</Badge>
        <button type="button" className="jobrow__label" onClick={open} title="Open in the inspector">
          {job.label ?? job.step_id ?? `job ${job.jobid}`}
        </button>
        {live && <IconButton icon="stop" size="sm" label={`Cancel SLURM job ${job.jobid}`} loading={busy} onClick={cancel} />}
      </div>
      <div className="jobrow__meta mono">
        <span>#{job.jobid}</span>
        {job.step_id && <span>{job.step_id}</span>}
        {job.time && <span>{job.time}{job.time_limit ? ` / ${job.time_limit}` : ""}</span>}
        {job.state === "PENDING" && job.reason && <span>{job.reason}</span>}
      </div>
      {job.state === "RUNNING" && total > 0 && (
        <ProgressBar value={(100 * step) / total} max={100} label={`${step}/${total}`}
          aria-label={`SLURM job ${job.jobid} progress`} />
      )}
    </li>
  );
}

/** A job submitted from a shell: what squeue says, with no monitor here. */
function CliRow({ job }: { job: LiveRow }) {
  return (
    <li className="jobrow" data-status={job.state}>
      <div className="jobrow__head">
        <Badge tone={SLURM_TONE[job.state]} dot size="sm">{job.state}</Badge>
        <span className="jobrow__label">{job.label ?? `job ${job.jobid}`}</span>
        <Badge size="sm" tone="neutral">CLI</Badge>
      </div>
      <div className="jobrow__meta mono">
        <span>#{job.jobid}</span>
        {job.time && <span>{job.time}{job.time_limit ? ` / ${job.time_limit}` : ""}</span>}
        {job.state === "PENDING" && job.reason && <span>{job.reason}</span>}
      </div>
    </li>
  );
}

/** Local jobs, running first then the newest finished (`limit` rows). */
export function orderJobs(jobs: Job[], limit = Infinity): Job[] {
  const running = jobs.filter((j) => j.status === "running");
  const done = jobs.filter((j) => j.status !== "running");
  return [...running, ...done].slice(0, limit);
}

export function JobList({ jobs, limit, onOpen, empty }: {
  jobs: Job[]; limit?: number; onOpen?: () => void; empty?: string;
}) {
  const shown = orderJobs(jobs, limit);
  if (!shown.length) return <p className="jobtray__empty">{empty ?? "No local jobs yet."}</p>;
  return <ul className="joblist">{shown.map((j) => <JobRow key={j.job_id} job={j} onOpen={onOpen} />)}</ul>;
}

export function JobTrayPanel({ onClose }: { onClose?: () => void }) {
  const feed = useJobsFeed();
  const health = useServerHealth();
  const LIMIT = 8;
  const hidden = Math.max(0, feed.jobs.length - LIMIT);
  return (
    <div className="jobtray" aria-label="Jobs" data-stale={health.down || undefined}>
      {health.down && (
        <p className="jobtray__stale" role="note">
          The local server is not responding, so these are the job states it last sent
          {health.lastOkAt ? ` (${formatRelative(health.lastOkAt)})` : ""}. They update when it answers again.
        </p>
      )}
      <section className="jobtray__sec">
        <header className="jobtray__head">
          <h3>Local jobs</h3>
          {feed.running.length > 0 && <Badge tone="info" size="sm">{feed.running.length} running</Badge>}
          <span className="jobtray__spacer" />
          <IconButton icon="reset" size="sm" label="Refresh jobs" onClick={() => { void refreshJobsFeed(); }} />
        </header>
        {feed.error && !feed.jobs.length
          ? <p className="jobtray__empty">Could not list jobs: {feed.error.message}</p>
          : <JobList jobs={feed.jobs} limit={LIMIT} onOpen={onClose} />}
        {hidden > 0 && (
          <p className="jobtray__more">
            {hidden} older job{hidden === 1 ? "" : "s"} in{" "}
            <Link to={pagePath("runs", { tab: "live" })} onClick={onClose}>Runs › Live</Link>
          </p>
        )}
      </section>
      <section className="jobtray__sec">
        <header className="jobtray__head">
          <h3>SLURM</h3>
          {feed.fasrcOffline
            ? <Badge size="sm" tone="warn" dot>FASRC offline</Badge>
            : feed.slurmStale ? <Badge size="sm" tone="warn">Stale</Badge> : null}
        </header>
        {feed.fasrcOffline ? (
          <>
            <p className="jobtray__empty">Cluster jobs are unknown while FASRC is offline.</p>
            <div className="jobtray__connect">
              <FasrcConnectButton />
              <Link to={pagePath("system", { tab: "connections" })} onClick={onClose}>Connection settings</Link>
            </div>
          </>
        ) : feed.slurmError ? (
          <p className="jobtray__empty">Could not read SLURM jobs: {feed.slurmError.message}</p>
        ) : (
          <>
            {feed.slurm.length + feed.cli.length > 0 && (
              <ul className="joblist">
                {feed.slurm.map((j) => <SlurmRow key={j.jobid} job={j} onOpen={onClose} />)}
                {feed.cli.map((j) => <CliRow key={j.jobid} job={j} />)}
              </ul>
            )}
            {feed.squeueError ? (
              <p className="jobtray__empty">
                {feed.slurm.length ? "Jobs submitted from a shell unknown." : "No console jobs; jobs submitted from a shell unknown."}
              </p>
            ) : feed.slurm.length + feed.cli.length === 0 && <p className="jobtray__empty">No live SLURM jobs.</p>}
          </>
        )}
      </section>
      <footer className="jobtray__foot">
        <Button asChild size="sm" variant="ghost"><Link to={pagePath("runs", { tab: "live" })} onClick={onClose}>All running</Link></Button>
        <Button asChild size="sm" variant="ghost"><Link to={pagePath("runs", { tab: "history" })} onClick={onClose}>Run history</Link></Button>
      </footer>
    </div>
  );
}

/** The top-bar button (running count) + its popover. */
export function JobTray() {
  const open = useShellUi((s) => s.tray);
  const setOpen = (v: boolean) => useShellUi.getState().setOpen("tray", v);
  const feed = useJobsFeed();
  const stale = useServerHealth().down;
  const n = feed.runningCount;
  const label = n ? `Jobs: ${n} running` : "Jobs";
  return (
    <Popover open={open} onOpenChange={setOpen} align="end" label="Jobs" width={400}
      className="jobtray__pop"
      trigger={(
        <button type="button" className="topbar__btn" data-active={n > 0 || undefined} data-stale={stale || undefined}
          aria-label={stale ? `${label} when the server last answered` : label}
          title={stale ? "Jobs (last known — the server is not responding)" : "Jobs"}>
          <Icon name="activity" />
          {n > 0 && <span className="topbar__count" aria-hidden="true">{n}</span>}
        </button>
      )}>
      <JobTrayPanel onClose={() => setOpen(false)} />
    </Popover>
  );
}

/** Toast every local job this session saw running when it ends. */
export function useJobToasts(): void {
  const jobs = useJobsStore((s) => s.jobs);
  const seen = useRef<Record<string, string>>({});
  useEffect(() => {
    const before = seen.current;
    const now: Record<string, string> = {};
    for (const j of Object.values(jobs)) {
      now[j.job_id] = j.status;
      if (before[j.job_id] !== "running" || !isTerminal(j.status)) continue;
      const action = {
        label: "Log",
        onClick: () => openInspector({ kind: "job", id: `local/${j.job_id}` }),
      };
      if (j.status === "done") {
        toast.success(j.label, { description: `finished in ${formatDuration(j.duration)}`, action });
      } else if (j.status === "failed") {
        toast.error(j.label, { description: (j.error ?? "failed").split("\n")[0], action, duration: 10_000 });
      } else {
        toast.warning(`${j.label} cancelled`, { action });
      }
    }
    seen.current = now;
  }, [jobs]);
}

/* ── SLURM completion toasts ─────────────────────────────────────────────── */

const SLURM_FEED_QUERY = JSON.stringify([...JOBS_FEED_KEY, "slurm"]);
/** SLURM's terminal job states (long names and squeue's short codes); every
 *  other state — PENDING, RUNNING, COMPLETING, CONFIGURING, SUSPENDED,
 *  REQUEUED, RESIZING, STOPPED… — is still live. */
const TERMINAL_STATES = new Set([
  "COMPLETED", "FAILED", "TIMEOUT", "OUT_OF_MEMORY", "NODE_FAIL", "BOOT_FAIL", "DEADLINE",
  "CANCELLED", "PREEMPTED", "REVOKED", "SPECIAL_EXIT",
  "CD", "F", "TO", "OOM", "NF", "BF", "DL", "CA", "PR", "RV", "SE",
]);

/** True while a SLURM job in `state` has not reached a terminal state. */
export function isLiveSlurmState(state: string | null | undefined): boolean {
  const s = (state ?? "").trim().toUpperCase().split(/[\s+]/)[0];
  if (!s) return true;
  return !TERMINAL_STATES.has(s);
}

const SHORT_STATES: Record<string, string> = {
  CD: "COMPLETED", F: "FAILED", TO: "TIMEOUT", OOM: "OUT_OF_MEMORY", NF: "NODE_FAIL", BF: "BOOT_FAIL",
  DL: "DEADLINE", CA: "CANCELLED", PR: "PREEMPTED", RV: "REVOKED", SE: "SPECIAL_EXIT",
};

/** Upper-case long form of a SLURM state ("cd" → "COMPLETED", "CANCELLED by 123" kept). */
export function normalizeSlurmState(state: string | null | undefined): string {
  const s = (state ?? "").trim().toUpperCase();
  return SHORT_STATES[s] ?? s;
}

/** Diff two SLURM snapshots: the jobs live in `prev` that are no longer live
 *  in `now` (gone from the list, or listed with a terminal state). */
export function finishedSlurmJobs(prev: ReadonlyMap<string, SlurmJob> | null, now: readonly SlurmJob[]): SlurmJob[] {
  if (!prev) return [];
  const byId = new Map(now.map((j) => [j.jobid, j]));
  const out: SlurmJob[] = [];
  for (const j of prev.values()) {
    const cur = byId.get(j.jobid);
    if (!cur) out.push(j);
    else if (!isLiveSlurmState(cur.state)) out.push(cur);
  }
  return out;
}

type SlurmEnd = { state?: string | null };

/** Toast one SLURM job that left the live list, with its final state from the
 *  job DB (`/api/fasrc/jobs/<id>/status`) when the reconcile has recorded it. */
export async function announceSlurmEnd(job: SlurmJob): Promise<void> {
  const name = job.label ?? job.step_id ?? `job ${job.jobid}`;
  let state: string | null = null;
  try {
    state = (await apiGet<SlurmEnd>(`/api/fasrc/jobs/${encodeURIComponent(job.jobid)}/status`)).state ?? null;
  } catch { /* the toast still says it left the queue */ }
  // The live list may already carry the terminal state (e.g. COMPLETED in the
  // squeue grace window) when the job DB has not recorded it yet.
  if (!state && !isLiveSlurmState(job.state)) state = job.state;
  const action = { label: "Open", onClick: () => openInspector({ kind: "job", id: `slurm/${job.jobid}` }) };
  const title = `SLURM ${job.jobid} · ${name}`;
  const s = normalizeSlurmState(state);
  if (s === "COMPLETED") toast.success(title, { description: "completed", action });
  else if (["FAILED", "TIMEOUT", "OUT_OF_MEMORY", "NODE_FAIL", "BOOT_FAIL", "DEADLINE"].includes(s)) {
    toast.error(title, { description: s.toLowerCase().replace(/_/g, " "), action, duration: 12_000 });
  } else if (s.startsWith("CANCELLED")) toast.warning(title, { description: "cancelled", action });
  else toast.info(title, { description: "left the SLURM queue", action });
}

/** Toast every SLURM job this session saw live when it leaves the live list.
 *  Reads the shared SLURM feed's successful snapshots from the query cache
 *  (the top bar's job tray keeps that feed polling); offline or "stale"
 *  snapshots are skipped so a slow login node never reads as a finish. */
export function useSlurmToasts(): void {
  useEffect(() => {
    let prev: Map<string, SlurmJob> | null = null;
    return queryClient.getQueryCache().subscribe((event) => {
      if (event.type !== "updated" || event.action.type !== "success") return;
      if (JSON.stringify(event.query.queryKey) !== SLURM_FEED_QUERY) return;
      const feed = event.query.state.data as SlurmFeed | undefined;
      if (!feed || feed.offline || feed.stale) return;
      for (const job of finishedSlurmJobs(prev, feed.jobs)) void announceSlurmEnd(job);
      prev = new Map(feed.jobs.filter((j) => isLiveSlurmState(j.state)).map((j) => [j.jobid, j]));
    });
  }, []);
}
