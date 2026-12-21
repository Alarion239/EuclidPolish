/* "Needs you": one row per problem, with what it costs and a link that names
 * the action, ordered by how much it matters (blocks work, wrong numbers,
 * outdated display). Home lists the rows and the rail badge counts them, so
 * the two never disagree. The rows come from the Loop stages that carry a
 * severity, the health checks no stage covers, and the FASRC connection.
 * `needsRows` is pure (needs.test.ts). */
import { useResource } from "../../api/query";
import { useFasrcStatus, useSystemAlerts, type HealthCheck, type SystemAlerts } from "../../app/status";
import type { LoopPayload, Stage } from "./loop";

/** The backend staleness service (helpers/system_alerts.py). */
export const LOOP_URL = "/api/system/loop";

export type Severity = "blocks" | "numbers" | "display";
export const SEVERITY_WORD: Record<Severity, string> = { blocks: "Blocks work", numbers: "Wrong numbers", display: "Outdated" };
const ORDER: Record<Severity, number> = { blocks: 0, numbers: 1, display: 2 };

export type Need = {
  id: string; severity: Severity; tone: "bad" | "warn"; problem: string; consequence: string;
  /** The words of the link, and where it goes. `log`: a button that opens the
   *  notebook entry instead. */
  action: string; to: string; log?: boolean;
};

/** The server's model labels in the console's words. */
export const plainWords = (text: string): string => text
  .replace(/\bUniversal (\d+)/g, "EuclidPOLISH $1")
  .replace(/\buniversal (models?)\b/gi, "$1");

const lower = (s: string) => (s ? s[0].toLowerCase() + s.slice(1) : s);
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
    return { id: "disk", severity: "blocks", tone, problem: free ? `Disk: ${free} free` : "Low disk",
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

/** The rows, most serious first. */
export function needsRows({ stages, alerts, fasrc }: {
  stages: readonly Stage[] | null | undefined;
  alerts: SystemAlerts | null | undefined;
  fasrc: { ssh_connected: boolean } | null | undefined;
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
  return rows.map((r, i) => ({ r, i })).sort((a, b) => ORDER[a.r.severity] - ORDER[b.r.severity] || a.i - b.i).map((x) => x.r);
}

/** The shared resources behind the rows. */
export function useNeeds() {
  const alerts = useSystemAlerts();
  const loop = useResource<LoopPayload>(LOOP_URL, [], { ttl: 60_000, poll: 120_000 });
  const fasrc = useFasrcStatus();
  const rows = needsRows({ stages: loop.data?.stages, alerts: alerts.data, fasrc: fasrc.data });
  return { rows, alerts, loop, fasrc };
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
