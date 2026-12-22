import { describe, expect, it } from "vitest";
import { endedText, lastEnded, logAge, missingRuns, repeatPath, repeatWith, sinceItems } from "./historyModel";
import { historyItems, jobLabel, type HistoryRow } from "./model";

const NOW = Date.parse("2026-12-21T12:00:00Z");
const row = (jobid: string, state: string, ended: string, extra: Partial<HistoryRow> = {}): HistoryRow =>
  ({ jobid, state, submitted_at: ended, ended_at: ended, step_id: "ensemble_train", ...extra });

describe("the ended runs", () => {
  const items = historyItems([
    row("1", "COMPLETED", "2026-12-21T10:00:00Z"), row("2", "FAILED", "2026-12-20T10:00:00Z"),
    row("3", "RUNNING", "2026-12-21T11:00:00Z"), row("4", "COMPLETED", "2026-10-01T10:00:00Z"),
  ], []);

  it("lists failures first and leaves unfinished runs out", () => {
    expect(lastEnded(items).map((i) => i.id)).toEqual(["2", "1", "4"]);
  });

  it("keeps the runs inside the window", () => {
    expect(sinceItems(items, "24h", NOW).map((i) => i.id)).toEqual(["3", "1"]);
    expect(sinceItems(items, "", NOW)).toHaveLength(4);
  });

  it("says when a run ended, else when it was submitted", () => {
    expect(endedText(items.find((i) => i.id === "1")!, NOW).text).toBe("2 h ago");
    expect(endedText(items.find((i) => i.id === "3")!, NOW).text).toMatch(/^sent /);
  });
});

describe("the job log", () => {
  it("says its age and the runs without a known end", () => {
    expect(logAge("2026-12-21T10:00:00Z", 11, NOW)).toBe("Job log last updated 2 h ago · 11 runs with unknown end state");
    expect(logAge(null, 0, NOW)).toBe("The job log has never been brought up to date");
  });

  it("misses runs when no record made the newest model", () => {
    const rows = [row("1", "COMPLETED", "2026-10-28T00:00:00Z", { params: { mode: "add", member_names: "member_258" } })];
    expect(missingRuns(rows, ["member_258", "member_279"])).toEqual({ model: 279, lastSubmitted: "2026-10-28T00:00:00Z" });
    expect(missingRuns(rows, ["member_258"])).toBeNull();
    expect(missingRuns([row("2", "COMPLETED", "", { summary: "EuclidPOLISH 279 · 200k steps" })], ["member_279"])).toBeNull();
  });
});

describe("repeating a run that ran out", () => {
  it("asks for half as much memory again, or a longer limit", () => {
    const oom = repeatWith({ jobid: "7", req_memory: "32G" }, "OUT_OF_MEMORY")!;
    expect(oom.label).toBe("Repeat with 48G");
    expect(repeatPath("7", oom)).toBe("/models/train?from=7&mem=48G");
    expect(repeatPath("7", { resource: "time_limit", value: "10:00:00", label: "" }))
      .toBe("/models/train?from=7&time=10%3A00%3A00");
    expect(repeatWith({ jobid: "8", req_time_limit: "7:00:00" }, "TIMEOUT")).toMatchObject({ label: "Repeat with 10 h", value: "10:00:00" });
    expect(repeatWith({ jobid: "9", req_memory: "32G" }, "FAILED")).toBeNull();
  });

  it("names a row by the server's summary", () => {
    expect(jobLabel({ summary: "EuclidPOLISH 258 · 200k steps", step_id: "ensemble_train" })).toBe("EuclidPOLISH 258 · 200k steps");
  });
});
