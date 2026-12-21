// @vitest-environment node
import { describe, expect, it } from "vitest";
import type { SystemAlerts } from "../../app/status";
import type { Stage } from "./loop";
import { needsBadge, needsRows, plainWords } from "./needs";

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
      ["disk", "blocks", "Free disk space…"],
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
    expect(needsBadge(rows)).toMatchObject({ count: 2, tone: "bad" });
  });

  it("uses the console's words for the server's model labels", () => {
    expect(plainWords("Universal 279")).toBe("EuclidPOLISH 279");
    expect(plainWords("2 universal models")).toBe("2 models");
  });
});
