/* The user's `squeue` beside the console's jobs: a job submitted from a shell
   is in squeue only. Home, the job tray and Runs › Live show the same list. */

/** One row of `GET /api/fasrc/queue` (the user's `squeue`, `-r`: array tasks
 *  one per row; `reason` is the nodelist of a running job, `%R`). */
export type SqueueRow = {
  jobid: string; name?: string; state?: string; time?: string; time_limit?: string; nodes?: string; reason?: string;
  start_time?: string;
};

/** A Live-table row: a console-submitted job of the jobs feed, or (`cli`) a
 *  job of `$USER` that squeue lists but the local job DB does not know. */
export type LiveRow = {
  jobid: string; state: string; label?: string | null; step_id?: string | null; submitted_at?: number | null;
  reason?: string | null; nodes?: string | null; time?: string | null; time_limit?: string | null;
  start_time?: string | null; cli?: boolean;
  [key: string]: unknown;
};

const parentJobid = (jobid: string): string => jobid.split("_")[0];

/** The feed's jobs, then every squeue row whose job (or array parent) the
 *  feed lacks — the jobs submitted from the CLI, marked `cli`. */
export function mergeCliJobs(feed: readonly LiveRow[], squeue: readonly SqueueRow[] | null | undefined): LiveRow[] {
  const known = new Set(feed.map((j) => parentJobid(String(j.jobid))));
  const cli: LiveRow[] = [];
  for (const r of squeue ?? []) {
    if (!r.jobid || known.has(parentJobid(r.jobid))) continue;
    const state = (r.state || "UNKNOWN").toUpperCase();
    cli.push({
      jobid: r.jobid, state, label: r.name || null, step_id: null, cli: true,
      time: r.time || null, time_limit: r.time_limit || null,
      reason: state === "PENDING" ? r.reason || null : null,
      nodes: state === "PENDING" ? null : r.reason || null,
      start_time: r.start_time && r.start_time !== "N/A" ? r.start_time : null,
    });
  }
  return [...feed, ...cli];
}
