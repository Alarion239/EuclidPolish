// @vitest-environment node
import { describe, expect, it } from "vitest";
import type { SystemAlerts } from "../../app/status";
import type { Stage } from "./loop";
import { needsBadge, needsRows, plainWords, uncheckedSources } from "./needs";

type Check = SystemAlerts["checks"][number];
const alerts = (...checks: Partial<Check>[]) => ({ checks, alerts: checks, computed_at: "", ttl_s: 30, counts: {} }) as unknown as SystemAlerts;
const stage = (id: Stage["id"], label: string, state: Stage["state"], reason: string, severity: Stage["severity"], action: string | null = null): Stage =>
  ({ id, label, state, reason, severity, action_label: action, to: `/x/${id}` });

const STAGES = [
  stage("records", "Records", "stale", "predate the galaxy model", "numbers", "Regenerate the records…"),
  stage("models", "Models", "unknown", "FASRC runs not read since 29 Oct", "display", "Import the runs from FASRC…"),
  stage("production", "Production", "current", "Universal 279", null),
  stage("real-sr", "Real SR", "stale", "445 stale", "display", "Re-run 445 tiles…"),
];
const DISK = { id: "disk", state: "warn" as const, title: "15.7 GiB free on the data disk (97 % used)",
  detail: "Experiments refuse to start when fewer than 5.0 GiB would stay free. More." };
const REAL = { id: "real-sr", state: "warn" as const, title: "445 real SR products are stale" };

describe("needsRows", () => {
  it("has one row per problem, most serious first, each naming its action", () => {
    const rows = needsRows({ stages: STAGES, alerts: alerts(DISK, REAL), fasrc: { ssh_connected: true } });
    expect(rows.map((r) => [r.id, r.severity, r.action])).toEqual([
      ["disk", "soon", "Free disk space…"],
      ["records", "numbers", "Regenerate the records…"],
      ["models", "display", "Import the runs from FASRC…"],
      ["real-sr", "display", "Re-run 445 tiles…"],
    ]);
    expect(rows[0]).toMatchObject({ problem: "Disk: 15.7 GiB free", to: "/system/storage",
      consequence: "Experiments refuse to start when fewer than 5.0 GiB would stay free." });
  });

  it("says FASRC offline and an old job log in one row", () => {
    const rows = needsRows({ stages: STAGES, alerts: null, fasrc: { ssh_connected: false } });
    const fasrc = rows.filter((r) => r.id === "fasrc" || r.id === "models");
    expect(fasrc).toHaveLength(1);
    expect(fasrc[0]).toMatchObject({ problem: "FASRC not connected: runs not read since 29 Oct", to: "/runs/history" });
  });

  it("is empty when all is well, and counts for the rail badge", () => {
    expect(needsRows({ stages: [STAGES[2]], alerts: alerts(), fasrc: { ssh_connected: true } })).toEqual([]);
    expect(needsBadge([])).toBeNull();
    const rows = needsRows({ stages: null, alerts: alerts(DISK), fasrc: { ssh_connected: false } });
    expect(needsBadge(rows)).toMatchObject({ count: 2, tone: "warn" });
  });

  it("says a warned disk is low, not blocking, and names both limits", () => {
    const rows = needsRows({ stages: [], alerts: alerts({ ...DISK, detail:
      "Experiments refuse to start when fewer than 5.0 GiB would stay free; the member-SR cache stops writing below 9.0 GiB." }),
    fasrc: { ssh_connected: true } });
    expect(rows[0]).toMatchObject({ severity: "soon", tone: "warn" });
    expect(rows[0].consequence).toContain("9.0 GiB");
    expect(needsBadge(rows)).toMatchObject({ tone: "warn" });
    expect(needsRows({ stages: [], alerts: alerts({ ...DISK, state: "bad" }), fasrc: null })[0])
      .toMatchObject({ severity: "blocks", tone: "bad" });
  });

  it("orders low space after what blocks work and before the rest", () => {
    const blocked = stage("priors", "Priors", "blocked", "blocked", "blocks", "Fix…");
    expect(needsRows({ stages: [...STAGES, blocked], alerts: alerts(DISK), fasrc: { ssh_connected: true } }).map((r) => r.id))
      .toEqual(["priors", "disk", "records", "models", "real-sr"]);
  });

  it("keeps an acronym that starts a server reason", () => {
    const rows = needsRows({ stages: STAGES, alerts: null, fasrc: { ssh_connected: true } });
    expect(rows.find((r) => r.id === "models")?.problem).toBe("Models: FASRC runs not read since 29 Oct");
  });

  it("puts what could not be checked first and counts it in the badge", () => {
    const rows = needsRows({ stages: [STAGES[3]], alerts: null, fasrc: null, unchecked: ["the health checks"] });
    expect(rows.map((r) => r.id)).toEqual(["unchecked", "real-sr"]);
    expect(rows[0]).toMatchObject({ problem: "Not checked: the health checks", severity: "unchecked", retry: true });
    expect(needsBadge(rows)).toMatchObject({ count: 2 });
  });

  it("names every failed check and source", () => {
    const failed = alerts({ id: "disk", label: "Disk space", state: "unknown", title: "Disk space: check failed" });
    expect(uncheckedSources({ alerts: null, alertsFailed: true, loop: null, loopFailed: true, fasrcFailed: true }))
      .toEqual(["the health checks", "the Loop", "the FASRC connection"]);
    expect(uncheckedSources({ alerts: failed, alertsFailed: false, loop: { errors: { jobs: "x", plates: "y" } }, loopFailed: false, fasrcFailed: false }))
      .toEqual(["disk space", "the Loop's jobs and plates"]);
    expect(uncheckedSources({ alerts: alerts(), alertsFailed: false, loop: { errors: {} }, loopFailed: false, fasrcFailed: false })).toEqual([]);
  });

  it("uses the console's words for the server's model labels", () => {
    expect(plainWords("Universal 279")).toBe("EuclidPOLISH 279");
    expect(plainWords("2 universal models")).toBe("2 models");
  });
});
