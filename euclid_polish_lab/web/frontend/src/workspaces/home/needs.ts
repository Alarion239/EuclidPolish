/* "Needs you": one row per problem, with what it costs and a link that names
 * the action, ordered by how much it matters (blocks work, wrong numbers,
 * outdated display). Home lists the rows and the rail badge counts them, so
 * the two never disagree. The rows come from the Loop stages that carry a
 * severity, the health checks no stage covers, and the FASRC connection. A
 * check or source that could not be read is a row of its own, first, so an
 * empty list only ever means that everything was checked.
 * `needsRows` and `uncheckedSources` are pure (needs.test.ts). */
import { useResource } from "../../api/query";
import { useFasrcStatus, useSystemAlerts, type HealthCheck, type SystemAlerts } from "../../app/status";
import type { LoopPayload, Stage } from "./loop";

/** The backend staleness service (helpers/system_alerts.py). */
export const LOOP_URL = "/api/system/loop";

export type Severity = "unchecked" | "blocks" | "soon" | "numbers" | "display";
export const SEVERITY_WORD: Record<Severity, string> = {
  unchecked: "Not checked", blocks: "Blocks work", soon: "Low space", numbers: "Wrong numbers", display: "Outdated",
};
const ORDER: Record<Severity, number> = { unchecked: 0, blocks: 1, soon: 2, numbers: 3, display: 4 };

export type Need = {
  id: string; severity: Severity; tone: "bad" | "warn"; problem: string; consequence: string;
  /** The words of the link, and where it goes. `log`: a button that opens the
   *  notebook entry instead. */
  action: string; to: string; log?: boolean;
  /** A button that runs the checks again (no link). */
  retry?: boolean;
};

/** The server's model labels in the console's words. */
export const plainWords = (text: string): string => text
  .replace(/\bUniversal (\d+)/g, "EuclidPOLISH $1")
  .replace(/\buniversal (models?)\b/gi, "$1");

/** Lower-case a leading capital, but not that of an acronym ("FASRC"). */
const lower = (s: string) => (/^[A-Z](?![A-Z])/.test(s) ? s[0].toLowerCase() + s.slice(1) : s);
const sentence = (s: string) => s.split(/(?<=\.)\s/)[0];

function consequence(stage: Stage): string {
  switch (stage.id) {
    case "priors": return stage.state === "blocked" ? "New records cannot be generated." : "The synthetic sky may differ from Euclid's.";
    case "records": return "Training and test scenes do not follow today's priors and noise.";
    case "models": return stage.state === "unknown" ? "Runs submitted or ended since then may be missing here." : "They are not scored or compared here.";
    case "production": return "Evaluations on real tiles run the production model.";
    case "real-sr": return "Those images are not what production makes now.";
    default: return "The figures show earlier results.";
  }
}

const stageNeed = (s: Stage, severity: Severity): Need => ({
  id: s.id, severity, tone: severity === "blocks" ? "bad" : "warn",
  problem: `${s.label}: ${lower(plainWords(s.reason))}`, consequence: consequence(s),
  action: s.action_label ?? "Open…", to: s.to,
});

/** A health check's stage (the check is not repeated when its stage is listed). */
const STAGE_OF_CHECK: Record<string, string> = { "real-sr": "real-sr", production: "production", "records-noise": "records" };

const shortDay = (iso: unknown) => (typeof iso === "string" && /^\d{4}-\d{2}-\d{2}/.test(iso) ? iso.slice(5, 10) : null);

function checkNeed(c: HealthCheck): Need {
  const tone = c.state === "bad" ? "bad" as const : "warn" as const;
  if (c.id === "disk") {
    const free = /^([\d.]+\s*\w+) free/.exec(c.title)?.[1];
    return { id: "disk", severity: tone === "bad" ? "blocks" : "soon", tone, problem: free ? `Disk: ${free} free` : "Low disk",
      consequence: sentence(c.detail ?? "Jobs that write files can fail."), action: "Free disk space…", to: "/system/storage" };
  }
  if (c.id === "tracking") {
    const unlogged = Array.isArray(c.facts?.unlogged) ? (c.facts!.unlogged as { label?: string }[]) : [];
    const day = shortDay(c.facts?.last_entry);
    const n = unlogged.length;
    return { id: "tracking", severity: "display", tone,
      problem: day ? `No notebook entry since ${day}` : "Results are not in the notebook",
      consequence: n ? `${n} result${n === 1 ? " is" : "s are"} missing from the lab record.` : "The lab record is behind.",
      action: "Write the entry…", to: "/notebook/log", log: true };
  }
  return { id: c.id, severity: c.state === "bad" ? "numbers" : "display", tone, problem: plainWords(c.title),
    consequence: sentence(plainWords(c.detail ?? "")), action: "Open…", to: c.to ?? "/system/status" };
}

const and = (parts: readonly string[]) =>
  (parts.length < 3 ? parts.join(" and ") : `${parts.slice(0, -1).join(", ")} and ${parts[parts.length - 1]}`);

/** What could not be read, in words: a whole answer that failed (also a
 *  refresh that failed over an older answer), a health check that raised, and
 *  the sources the Loop could not read. Empty when everything was checked. */
export function uncheckedSources({ alerts, alertsFailed, loop, loopFailed, fasrcFailed }: {
  alerts: SystemAlerts | null | undefined; alertsFailed: boolean;
  loop: { errors?: Record<string, string> } | null | undefined; loopFailed: boolean; fasrcFailed: boolean;
}): string[] {
  const out: string[] = [];
  if (alertsFailed) out.push("the health checks");
  else {
    const raised = (alerts?.checks ?? []).filter((c) => c.state === "unknown" && / check failed$/.test(c.title));
    out.push(...raised.map((c) => c.label.toLowerCase()));
  }
  if (loopFailed) out.push("the Loop");
  else {
    const sources = Object.keys(loop?.errors ?? {}).filter((k) => !(alertsFailed && k === "alerts"));
    if (sources.length) out.push(`the Loop's ${and(sources)}`);
  }
  if (fasrcFailed) out.push("the FASRC connection");
  return out;
}

const uncheckedNeed = (what: readonly string[]): Need => ({
  id: "unchecked", severity: "unchecked", tone: "warn", problem: `Not checked: ${and(what)}`,
  consequence: "Problems there are not listed here.", action: "Check again", to: "/system/status", retry: true,
});

/** The rows, most serious first. */
export function needsRows({ stages, alerts, fasrc, unchecked = [] }: {
  stages: readonly Stage[] | null | undefined;
  alerts: SystemAlerts | null | undefined;
  fasrc: { ssh_connected: boolean } | null | undefined;
  unchecked?: readonly string[];
}): Need[] {
  const rows: Need[] = [];
  for (const s of stages ?? []) if (s.severity) rows.push(stageNeed(s, s.severity));
  const listed = new Set(rows.map((r) => r.id));
  for (const c of alerts?.alerts ?? []) if (!listed.has(STAGE_OF_CHECK[c.id] ?? c.id)) rows.push(checkNeed(c));
  if (fasrc && !fasrc.ssh_connected) {
    // A log that is old is the same problem: one row for both.
    const i = rows.findIndex((r) => r.id === "models" && (stages ?? []).some((s) => s.id === "models" && s.state === "unknown"));
    const stale = i >= 0 ? (stages ?? []).find((s) => s.id === "models")! : null;
    const row: Need = stale
      ? { id: "fasrc", severity: "display", tone: "warn", problem: `FASRC not connected: ${lower(stale.reason.replace(/^FASRC /, ""))}`,
        consequence: "Cluster jobs are unknown, and runs since then are missing here.", action: "Connect and import runs…", to: "/runs/history" }
      : { id: "fasrc", severity: "display", tone: "warn", problem: "FASRC not connected",
        consequence: "Cluster jobs and new cluster results are unknown.", action: "Connect to FASRC…", to: "/system/connections" };
    if (stale) rows[i] = row; else rows.push(row);
  }
  if (unchecked.length) rows.push(uncheckedNeed(unchecked));
  return rows.map((r, i) => ({ r, i })).sort((a, b) => ORDER[a.r.severity] - ORDER[b.r.severity] || a.i - b.i).map((x) => x.r);
}

/** The shared resources behind the rows. */
export function useNeeds() {
  const alerts = useSystemAlerts();
  const loop = useResource<LoopPayload>(LOOP_URL, [], { ttl: 60_000, poll: 120_000 });
  const fasrc = useFasrcStatus();
  const unchecked = uncheckedSources({
    alerts: alerts.data, alertsFailed: !!(alerts.error || alerts.staleError),
    loop: loop.data, loopFailed: !!(loop.error || loop.staleError),
    fasrcFailed: !!(fasrc.error || fasrc.staleError),
  });
  const rows = needsRows({ stages: loop.data?.stages, alerts: alerts.data, fasrc: fasrc.data, unchecked });
  /** True until the checks and the FASRC status have answered or failed. */
  const checking = loop.loading || alerts.loading || fasrc.loading;
  return { rows, alerts, loop, fasrc, checking, failed: unchecked.length > 0 };
}

/** The rail badge for Home: the number of rows and the worst tone. */
export function needsBadge(rows: readonly Need[]): { count: number; tone: "bad" | "warn"; label: string } | null {
  const n = rows.length;
  if (!n) return null;
  return {
    count: n, tone: rows.some((r) => r.tone === "bad" || r.severity === "blocks") ? "bad" : "warn",
    label: `${n} thing${n === 1 ? " needs" : "s need"} you: ${rows.map((r) => r.problem).join("; ")}`,
  };
}
