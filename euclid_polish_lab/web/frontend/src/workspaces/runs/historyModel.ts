/* What Runs › History, the run card and Home's last runs say about ended
 * runs: which ones ended, how old the job log is, what failed, what to repeat
 * with, and whether the log has caught up with the newest model. Pure;
 * historyModel.test.ts. */
import { pagePath } from "../../app/nav";
import { formatCount, formatDateTime, formatRelative } from "../../format";
import {
  isLiveState, memoryMegabytes, modelNumbers, rowParams, type HistoryItem, type HistoryRow,
} from "./model";

const FAILED = new Set(["FAILED", "TIMEOUT", "OUT_OF_MEMORY", "NODE_FAIL", "BOOT_FAIL"]);
const DONE = new Set(["COMPLETED", "DONE"]);

export const isFailedState = (state: string): boolean => FAILED.has(state.toUpperCase());

/** Ended with a known outcome: not running or queued, and not one of the runs
 *  whose end the job log never heard of. */
export const hasEnded = (i: HistoryItem): boolean =>
  !isLiveState(i.state) && !["UNKNOWN", "NO_SACCT", ""].includes(i.state.toUpperCase());

/** A run that stopped without completing. */
export const didNotComplete = (state: string): boolean => {
  const s = state.toUpperCase().split(" ")[0];
  return !DONE.has(s) && !isLiveState(s);
};

/** The newest `newest` ended runs, failures first, at most `shown` of them. */
export function lastEnded(items: readonly HistoryItem[], { newest = 8, shown = 5 } = {}): HistoryItem[] {
  const at = (i: HistoryItem) => i.ended ?? i.submitted ?? 0;
  return items.filter(hasEnded)
    .sort((a, b) => at(b) - at(a))
    .slice(0, newest)
    .sort((a, b) => Number(isFailedState(b.state)) - Number(isFailedState(a.state)) || at(b) - at(a))
    .slice(0, shown);
}

/** "Job log last updated 2 mo ago · 11 runs with unknown end state". */
export function logAge(updatedAt: string | null | undefined, unknownEnd: number | undefined, now = Date.now()): string {
  const age = updatedAt ? `Job log last updated ${formatRelative(updatedAt, now)}` : "The job log has never been brought up to date";
  const n = unknownEnd ?? 0;
  return n ? `${age} · ${formatCount(n)} run${n === 1 ? "" : "s"} with unknown end state` : age;
}

/* ── since ─────────────────────────────────────────────────────────────── */

export type Since = "" | "24h" | "7d";
export const SINCE: { value: Since; label: string }[] = [
  { value: "24h", label: "24 h" }, { value: "7d", label: "7 d" }, { value: "", label: "All" },
];
export const parseSince = (raw: string): Since | undefined => (raw === "24h" || raw === "7d" ? raw : undefined);

/** Runs that ended (else were submitted) inside the window. */
export function sinceItems(items: HistoryItem[], since: Since, now = Date.now()): HistoryItem[] {
  if (!since) return items;
  const from = now / 1000 - (since === "24h" ? 86_400 : 7 * 86_400);
  return items.filter((i) => (i.ended ?? i.submitted ?? 0) >= from);
}

/** The Ended cell: when it ended, else when it was submitted. */
export function endedText(i: HistoryItem, now = Date.now()): { text: string; title: string } {
  if (i.ended != null) return { text: formatRelative(i.ended, now), title: `Ended ${formatDateTime(i.ended)}` };
  if (i.submitted == null) return { text: "—", title: "No time recorded" };
  return { text: `sent ${formatRelative(i.submitted, now)}`, title: `Submitted ${formatDateTime(i.submitted)}; no end time recorded` };
}

/* ── repeat with one resource changed ──────────────────────────────────── */

const seconds = (limit: string): number | null => {
  const m = /^(?:(\d+)-)?(\d+):(\d+)(?::(\d+))?$/.exec(limit.trim());
  if (!m) return null;
  return Number(m[1] ?? 0) * 86_400 + Number(m[2]) * 3600 + Number(m[3]) * 60 + Number(m[4] ?? 0);
};

export type Repeat = { resource: "memory" | "time_limit"; value: string; label: string };

/** For a run that ran out of memory or time: half as much memory again, or a
 *  time limit 1.4 times as long (whole hours). */
export function repeatWith(row: HistoryRow, state: string): Repeat | null {
  const s = state.toUpperCase();
  if (s === "OUT_OF_MEMORY") {
    const mb = memoryMegabytes(row.req_memory) ?? memoryMegabytes(row.alloc_memory_mb);
    if (!mb) return null;
    const value = `${Math.ceil((mb * 1.5) / 1024)}G`;
    return { resource: "memory", value, label: `Repeat with ${value}` };
  }
  if (s === "TIMEOUT") {
    const limit = seconds(String(row.req_time_limit ?? ""));
    if (!limit) return null;
    const hours = Math.ceil((limit * 1.4) / 3600);
    return { resource: "time_limit", value: `${hours}:00:00`, label: `Repeat with ${hours} h` };
  }
  return null;
}

/** Models › Train reads a linked resource as `mem` or `time`. */
const TRAIN_KEY: Record<Repeat["resource"], string> = { memory: "mem", time_limit: "time" };

export const repeatPath = (jobid: string, r: Repeat): string =>
  `${trainCloneHref(jobid)}&${new URLSearchParams({ [TRAIN_KEY[r.resource]]: r.value }).toString()}`;

/* ── clone ─────────────────────────────────────────────────────────────── */

/** Models › Train on the settings of a training job. */
export const trainCloneHref = (jobid: string): string => `/models/train?${new URLSearchParams({ from: jobid }).toString()}`;

/** Where a run's Clone goes: training is set up on Models › Train, every
 *  other step on Runs › Steps. */
export const cloneHref = (step: string, jobid: string): string => (step === "ensemble_train" ? trainCloneHref(jobid)
  : `${pagePath("runs", { tab: "steps" })}?${new URLSearchParams({ step, clone: jobid }).toString()}`);

/* ── is the newest model on record? ────────────────────────────────────── */

export type MissingRuns = { model: number; lastSubmitted: string | null };

/** The newest local model when no run of the job log made it: runs submitted
 *  from a shell are missing. `rows` is the whole log, `models` the local
 *  models' names. */
export function missingRuns(rows: readonly HistoryRow[], models: readonly string[]): MissingRuns | null {
  const numbers = models.map((n) => /^member_0*(\d+)$/.exec(n)?.[1]).filter(Boolean).map(Number);
  if (!numbers.length) return null;
  const newest = Math.max(...numbers);
  const recorded = new Set(rows.flatMap((r) => modelNumbers(rowParams(r))).map(Number));
  // A run's summary names models whose params were never recorded (imports).
  if (recorded.has(newest) || rows.some((r) => new RegExp(`(POLISH|Model|model)s? [0-9, –]*\\b${newest}\\b`).test(r.summary ?? ""))) return null;
  const lastSubmitted = rows.map((r) => String(r.submitted_at ?? "")).sort().pop() || null;
  return { model: newest, lastSubmitted };
}
