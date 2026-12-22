/* Home against a mocked Flask: the production verdict, the runs (running,
 * ended, unknown when offline), the "Needs you" rows, the compact Loop strip,
 * the cached thumbnails, and that opening the page only reads. */
import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { QueryClientProvider } from "@tanstack/react-query";
import type { ReactElement } from "react";
import { MemoryRouter, useLocation } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { useJobsStore, type Job } from "../../api/jobs";
import { queryClient } from "../../api/query";
import { useInspector } from "../../state/inspector";
import { resetConfirm } from "../../ui";
import Dashboard from "./Dashboard";

type Reply = { status?: number; body: unknown };
let routes: Record<string, (form: Record<string, string>) => Reply>;
let calls: { url: string; method: string; form: Record<string, string> }[];

const DAY = 86_400_000;
const ago = (days: number) => new Date(Date.now() - days * DAY).toISOString();
const job = (id: string, patch: Partial<Job> = {}): Job => ({
  job_id: id, label: `job ${id}`, kind: "k", status: "done", started: 1_790_000_000, finished: 1_790_000_060,
  duration: 60, error: null, log: null, log_truncated: false, cancellable: false, cancel_requested: false,
  result: null, progress: { current: 0, total: 0, pct: 0, label: "" }, ...patch,
});

type CheckRow = { id: string; label: string; state: string; title: string; detail?: string | null; to?: string | null; facts?: Record<string, unknown> };
const CHECKS: CheckRow[] = [
  { id: "disk", label: "Disk space", state: "ok", title: "200.0 GiB free on the data disk (56 % used)", to: "/system/storage" },
  { id: "real-sr", label: "Real SR products", state: "warn", title: "449 real SR products are stale", detail: "NEXUS tiles 445, Poster runs 4",
    to: "/sky/targets", facts: { current: 0, stale: 449, missing: 101 } },
  { id: "production", label: "Production model", state: "ok", title: "Production is Universal 257",
    facts: { model: "universal:member_257", label: "Universal 257" } },
  { id: "records-noise", label: "Records noise model", state: "unknown", title: "Noise model of the local records unverified" },
  { id: "tracking", label: "Tracking log", state: "ok", title: "Tracking log up to date", facts: { last_entry: ago(0.1), unlogged: [] } },
];
const alertsOf = (checks: CheckRow[]) => ({
  computed_at: new Date().toISOString(), ttl_s: 30, counts: { bad: 0, warn: 0, ok: 0, unknown: 0 },
  checks, alerts: checks.filter((c) => c.state === "warn" || c.state === "bad"),
});
const patchCheck = (id: string, patch: Partial<CheckRow>) => CHECKS.map((c) => (c.id === id ? { ...c, ...patch } : c));

const OVERVIEW = {
  gate: { ready: true, blockers: [] }, records: { generated_at: ago(2) },
  items: [
    { id: "galaxy-model", label: "Galaxies", state: "ok", title: "Galaxy model active", group: "generation", to: "/synthetic/galaxies",
      facts: { version: 15 }, records: { state: "current" } },
    { id: "star-prior", label: "Stars", state: "ok", title: "Stellar prior active", group: "generation", to: "/synthetic/stars", records: { state: "current" } },
    { id: "noise-model", label: "Noise", state: "ok", title: "Noise model v5", group: "generation", to: "/synthetic/noise",
      facts: { noise_model: "euclid-q1-mer-noise-levels-dithered-bilinear-v5" }, records: { state: "unknown" } },
    { id: "galaxy-plots", label: "Galaxy plots", state: "ok", title: "Galaxy plots current", group: "diagnostic", facts: { present: true, stale: false } },
  ],
};

const EXPERIMENTS = { experiments: [
  { id: "e-new", created: ago(1), label: "seed vs pruning on real tiles", status: "done",
    summary: { production: { n_tiles: 9, per_band: { VIS: { hole_pct: 12.5 }, Y_E: { hole_pct: 15.2 }, J_E: { hole_pct: 20.19 }, H_E: { hole_pct: 17.5 } } } } },
] };

const LEDGER = { ok: true, total: 3, offset: 0, limit: 40, unresolved: 2, unknown_end: 2, log_updated_at: ago(54),
  facets: { steps: {}, states: {} }, rows: [
    { jobid: "31", step_id: "synthetic_generate", state_display: "COMPLETED", submitted_at: ago(55), ended_at: ago(55), summary: "Generate records" },
    { jobid: "30", step_id: "ensemble_train", state_display: "OUT_OF_MEMORY", submitted_at: ago(56), ended_at: ago(56),
      summary: "EuclidPOLISH 258 · 200k steps", failure: "Out of memory: used 32 of 32 GB" },
    { jobid: "29", step_id: "ensemble_train", state_display: "UNKNOWN", submitted_at: ago(99), summary: "EuclidPOLISH 250" },
  ] };

const PLATES = { root: "output/nexus_comparisons", runs: [{ tag: "prod-0926", updated: ago(1), files: [], renders: [
  { band: "VIS", model: "production", model_label: "Production · Universal 257", model_fingerprint: "u257", created: ago(1), sheet: "nexus_tiles_VIS.png", tiles: [] },
] }] };

/** GET /ensemble/universal.json: production (257) with its own score. */
const UNIVERSAL = {
  production_model: "member_257", production: { integrated: [57.01, 67.01, 64.04, 63.22], mean: 62.82, stale: false, model: "member_257" },
  production_comparable: true, test_fields: { generated_at: ago(30), predates: [] as string[] },
  models: [{ name: "member_257", score: { mean: 62.82, stale: false, scored_at: ago(0.125) } },
    { name: "member_258", score: { mean: 60.34, stale: false, scored_at: ago(2) } }],
};

const formOf = (body: BodyInit | null | undefined): Record<string, string> => {
  const out: Record<string, string> = {};
  if (body instanceof FormData) body.forEach((v, k) => { out[k] = String(v); });
  return out;
};

const stage = (id: string, label: string, state: string, reason: string, to: string, detail: string | null = null,
  severity: string | null = null, action_label: string | null = null) => ({ id, label, state, reason, detail, to, severity, action_label });
/** The healthy verdicts of GET /api/system/loop (only Real SR stale). */
const LOOP_OK = () => ({ computed_at: new Date().toISOString(), ttl_s: 60, counts: {}, errors: {}, stages: [
  stage("priors", "Priors", "current", "galaxies v15 · stars · noise v5", "/synthetic/status"),
  stage("records", "Records", "current", "built 2 d ago, after the priors", "/synthetic/records"),
  stage("models", "Models", "current", "2 universal models", "/models/universal"),
  stage("production", "Production", "current", "Universal 257", "/models/universal"),
  stage("real-sr", "Real SR", "stale", "449 stale", "/sky/targets?state=stale", null, "display", "Re-run 449 tiles…"),
  stage("figures", "Figures", "current", "made with this fit", "/figures/plates"),
] });

beforeEach(() => {
  calls = [];
  routes = {
    "GET /api/system/loop": () => ({ body: LOOP_OK() }),
    "GET /api/fasrc/status": () => ({ body: { ssh_connected: true, last_error: null } }),
    "GET /api/jobs?summary=1": () => ({ body: [job("a", { status: "running", cancellable: true }), job("b")] }),
    "GET /api/fasrc/current-submission": () => ({ status: 503, body: { ok: false, error: "FASRC not connected", code: "fasrc_offline" } }),
    "GET /api/fasrc/queue": () => ({ body: { ok: true, rows: [] } }),
    "GET /api/models": () => ({ body: {
      production_kind: "universal",
      production: { kind: "universal", spec: "universal:member_257", name: "member_257", label: "Universal 257", available: true, reason: null },
      models: [{ spec: "production", kind: "production", available: true, reason: null, fingerprint: "u257",
        label: "Production · Universal 257", details: { universal: true, model_spec: "universal:member_257", member: "member_257" } }],
    } }),
    "GET /ensemble/universal.json": () => ({ body: UNIVERSAL }),
    "GET /api/system/alerts": () => ({ body: alertsOf(CHECKS) }),
    "GET /api/experiments": () => ({ body: EXPERIMENTS }),
    "GET /api/experiments/e-new": () => ({ body: { id: "e-new", fingerprints: { production: "u257" } } }),
    "GET /api/fasrc/history?limit=40": () => ({ body: LEDGER }),
    "GET /api/realism/overview": () => ({ body: OVERVIEW }),
    "GET /ensemble/training-jobs.json": () => ({ body: { jobs: [] } }),
    "GET /api/figures/nexus-plates": () => ({ body: PLATES }),
    "GET /api/figures/real-sr": () => ({ body: { total: 1, items: [{ ref: "tile/ra1_dec2", source: "tile", id: "ra1_dec2",
      source_label: "Cached 25.6″ tiles", state: "current", created: null, thumb: "/api/figures/real-sr/tile/ra1_dec2.jpg" }] } }),
    "GET /viewer/results": () => ({ body: { results: [
      { id: "vr-aaaaaaaaaaaaaaaaaaaaaaaa", label: "Poster galaxy core", regime: "real", created_utc: ago(0.2),
        source: { collection: "real", params: { source: "poster" }, object: { id: "g1", ref: "poster/g1" } } },
      { id: "vr-cccccccccccccccccccccccc", label: "synthetic lens 7", regime: "synthetic", created_utc: ago(0.1), source: { collection: "sky" } },
    ] } }),
    "GET /poster/result/status": () => ({ body: { ok: true, available: false, png: null, fits: null } }),
  };
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL, init: RequestInit = {}) => {
    const url = String(input);
    const method = init.method ?? "GET";
    const form = formOf(init.body);
    calls.push({ url, method, form });
    const r = routes[`${method} ${url}`]?.(form) ?? { status: 404, body: { ok: false, error: `no route ${url}` } };
    return new Response(JSON.stringify(r.body), { status: r.status ?? 200 });
  }));
  queryClient.clear();
  useJobsStore.getState().reset();
  useInspector.getState().reset();
});
afterEach(() => { act(() => resetConfirm()); queryClient.clear(); });

function LocationProbe() {
  const loc = useLocation();
  return <output data-testid="loc">{loc.pathname + loc.search}</output>;
}

const show = (el: ReactElement) => render(
  <QueryClientProvider client={queryClient}>
    <MemoryRouter future={{ v7_startTransition: true, v7_relativeSplatPath: true }}>{el}<LocationProbe /></MemoryRouter>
  </QueryClientProvider>,
);
const location = () => new URL(screen.getByTestId("loc").textContent ?? "", "http://x");

const chip = (label: string) => screen.getByRole("link", { name: new RegExp(`^${label}: `) });
const chipAt = async (label: string, state: string) => waitFor(() => {
  const el = chip(label);
  expect(el.getAttribute("data-state")).toBe(state);
  return el;
}, { timeout: 4000 });

const lead = () => document.querySelector(".home__lead") as HTMLElement;
const leadText = async (match: RegExp) => waitFor(() => {
  const t = lead()?.textContent ?? "";
  if (!match.test(t)) throw new Error(`verdict not yet: ${t}`);
  return t;
}, { timeout: 4000 });
const runsRegion = () => screen.findByRole("region", { name: "Runs" });
const needs = () => screen.findByRole("list", { name: "Problems, most serious first" });

describe("Home · the production verdict", () => {
  it("states production's score, that it is the best, and its real holes", async () => {
    show(<Dashboard />);
    const text = await leadText(/holes reach/);
    expect(text).toContain("EuclidPOLISH 257 production scores 62.82\u00a0dB integrated PSNR on the test fields.");
    expect(text).toContain("It is the best of 2 scored models.");
    expect(text).toContain("holes reach 20% in J, its worst band");
    expect(await leadText(/Scored/)).toContain("Scored 3 h ago");
    expect(calls.some((c) => /\/ensemble\/(overview|knee-psnr|members|status)|\/api\/system\/production/.test(c.url))).toBe(false);
  });

  it("names a model that scores higher, and ranks nothing on fields that predate the priors", async () => {
    routes["GET /ensemble/universal.json"] = () => ({ body: { ...UNIVERSAL, models: [UNIVERSAL.models[0],
      { name: "member_258", score: { mean: 64.3, stale: false, scored_at: ago(2) } }] } });
    const view = show(<Dashboard />);
    expect(await leadText(/higher/)).toContain("EuclidPOLISH 258 scores 1.48\u00a0dB higher on the same fields.");
    view.unmount();
    queryClient.clear();
    routes["GET /ensemble/universal.json"] = () => ({ body: { ...UNIVERSAL, test_fields: { generated_at: ago(30), predates: ["galaxy model"] } } });
    show(<Dashboard />);
    const text = await leadText(/not ranked/);
    expect(text).toContain("The models are not ranked: the test fields predate the galaxy model.");
    expect(text).not.toMatch(/higher|best of/);
  });

  it("opens the comparison on the last run's tiles when production has no real benchmark", async () => {
    routes["GET /api/experiments/e-new"] = () => ({ body: { id: "e-new", fingerprints: { production: "u238" } } });
    show(<Dashboard />);
    await leadText(/No real benchmark for EuclidPOLISH 257/);
    expect(within(lead()).getByRole("link", { name: "Score it on real tiles" }).getAttribute("href")).toBe("/sky/compare?new=1&like=e-new");
  });

  it("reads well on a checkout with nothing on it", async () => {
    routes["GET /api/models"] = () => ({ body: { production: null, models: [] } });
    routes["GET /ensemble/universal.json"] = () => ({ body: { models: [], production: null, production_model: null } });
    routes["GET /api/experiments"] = () => ({ body: { experiments: [] } });
    routes["GET /api/jobs?summary=1"] = () => ({ body: [] });
    routes["GET /api/fasrc/history?limit=40"] = () => ({ body: { ...LEDGER, rows: [], log_updated_at: null, unknown_end: 0 } });
    show(<Dashboard />);
    expect(await leadText(/No production model yet/)).toContain("Set up a training run");
    const runs = await runsRegion();
    await waitFor(() => expect(runs.textContent).toContain("No ended run is on record yet."));
    expect(runs.textContent).toContain("The job log has never been brought up to date.");
  });
});

describe("Home · runs", () => {
  it("says what runs, on FASRC and locally", async () => {
    routes["GET /api/fasrc/current-submission"] = () => ({ body: { ok: true, live: [
      { jobid: "4242", state: "RUNNING", label: "Train models", step_id: "ensemble_train", progress_step: 10500, progress_total: 70000,
        gpu_util_mean: 78, params_json: JSON.stringify({ member_names: "member_199,member_200,member_201,member_202" }) },
    ] } });
    show(<Dashboard />);
    const runs = await runsRegion();
    await waitFor(() => expect(runs.textContent).toContain("Running now: models 199–202 on FASRC · 15% · GPU 78%; job a on this laptop."));
  });

  it("says nothing runs only when the SLURM queue answered", async () => {
    routes["GET /api/jobs?summary=1"] = () => ({ body: [] });
    routes["GET /api/fasrc/current-submission"] = () => ({ body: { ok: true, live: [] } });
    const view = show(<Dashboard />);
    const runs = await runsRegion();
    await waitFor(() => expect(runs.textContent).toContain("Nothing running."));
    view.unmount();
    queryClient.clear();
    useJobsStore.getState().reset();
    routes["GET /api/fasrc/status"] = () => ({ body: { ssh_connected: false, last_error: "timed out" } });
    routes["GET /api/fasrc/current-submission"] = () => ({ status: 503, body: { ok: false, error: "FASRC not connected", code: "fasrc_offline" } });
    show(<Dashboard />);
    const offline = await runsRegion();
    await waitFor(() => expect(offline.textContent).toContain("No local jobs. Cluster jobs unknown: FASRC offline."));
    expect(offline.textContent).not.toContain("Nothing running");
    expect(within(offline).getByRole("button", { name: "Connect" })).toBeTruthy();
  });

  it("lists the ended runs, failures first with their cause, then the age of the log", async () => {
    routes["GET /api/jobs?summary=1"] = () => ({ body: [] });
    show(<Dashboard />);
    const list = await screen.findByRole("list", { name: "Last ended runs" });
    const rows = within(list).getAllByRole("listitem");
    expect(rows.map((r) => within(r).getByRole("link").getAttribute("href"))).toEqual(["/runs/history?run=30", "/runs/history?run=31"]);
    expect(rows[0].textContent).toContain("Out of memory: used 32 of 32 GB");
    expect((await runsRegion()).textContent).toContain("2 runs with unknown end state");
  });
});

describe("Home · needs you", () => {
  it("lists one row per problem, most serious first, each a link naming the action", async () => {
    routes["GET /api/system/alerts"] = () => ({ body: alertsOf(patchCheck("disk", { state: "warn", title: "20.0 GiB free on the data disk (96 % used)" })) });
    show(<Dashboard />);
    const list = await needs();
    await waitFor(() => expect(within(list).getAllByRole("listitem")).toHaveLength(2));
    expect(within(list).getAllByRole("link").map((a) => [a.textContent, a.getAttribute("href")])).toEqual([
      ["Free disk space…", "/system/storage"], ["Re-run 449 tiles…", "/sky/targets?state=stale"],
    ]);
  });

  it("opens Notebook › Log prefilled from the unlogged results, appending nothing", async () => {
    routes["GET /api/system/alerts"] = () => ({ body: alertsOf(patchCheck("tracking", { state: "warn", title: "Results since the last tracking entry (2026-09-21)",
      facts: { last_entry: "2026-09-21T14:42:29+00:00", unlogged: [{ at: "2026-09-25T23:32:26+00:00", label: "universal scores" }] } })) });
    show(<Dashboard />);
    const button = await screen.findByRole("button", { name: "Write the entry…" });
    await leadText(/62\.82/);
    fireEvent.click(button);
    await waitFor(() => expect(location().pathname).toBe("/notebook/log"));
    expect(location().searchParams.get("entry")).toContain("EuclidPOLISH 257 is production, ∫PSNR 62.82 dB");
    expect(calls.some((c) => c.method === "POST")).toBe(false);
  });
});

const FAIL = () => ({ status: 400, body: { ok: false, error: "boom" } });

describe("Home · a failed check is not good news", () => {
  it("names what could not be checked, never 'Nothing needs you', and no 'Checked just now'", async () => {
    routes["GET /api/system/loop"] = FAIL;
    routes["GET /api/system/alerts"] = FAIL;
    show(<Dashboard />);
    const list = await needs();
    await waitFor(() => expect(list.textContent).toContain("Not checked: the health checks and the Loop"), { timeout: 4000 });
    expect(screen.queryByText("Nothing needs you.")).toBeNull();
    expect(lead().textContent).not.toMatch(/Checked (just|\d)/);
    expect(lead().textContent).toContain("Check failed");
    expect(within(list).getByRole("button", { name: "Check again" })).toBeTruthy();
  });

  it("says so above a partial list when only the health checks fail", async () => {
    routes["GET /api/system/alerts"] = FAIL;
    show(<Dashboard />);
    const list = await needs();
    await waitFor(() => expect(within(list).getAllByRole("listitem").length).toBe(2), { timeout: 4000 });
    expect(within(list).getAllByRole("listitem")[0].textContent).toContain("Not checked: the health checks");
  });

  it("never says there is no real benchmark, no score or no production when they could not be read", async () => {
    routes["GET /api/experiments"] = FAIL;
    routes["GET /ensemble/universal.json"] = FAIL;
    show(<Dashboard />);
    const text = await leadText(/benchmark could not be read/);
    expect(text).toContain("Its test score could not be read");
    expect(text).not.toContain("No real benchmark");
  });

  it("does not claim there is no production model when the catalog fails", async () => {
    routes["GET /api/models"] = FAIL;
    show(<Dashboard />);
    const text = await leadText(/could not be read/);
    expect(text).not.toContain("No production model yet");
  });

  it("does not check cluster jobs forever when the FASRC status fails", async () => {
    routes["GET /api/fasrc/status"] = FAIL;
    routes["GET /api/jobs?summary=1"] = () => ({ body: [] });
    show(<Dashboard />);
    const runs = await runsRegion();
    await waitFor(() => expect(runs.textContent).toContain("Cluster jobs unknown: the FASRC status could not be read."), { timeout: 4000 });
    expect(runs.textContent).not.toContain("Checking cluster jobs");
  });

  it("does not say no local job runs when the job list fails", async () => {
    routes["GET /api/jobs?summary=1"] = FAIL;
    show(<Dashboard />);
    const runs = await runsRegion();
    await waitFor(() => expect(runs.textContent).toContain("Local jobs could not be read."), { timeout: 4000 });
    expect(runs.textContent).not.toMatch(/No local jobs|Nothing running/);
  });
});

describe("Home · the Loop strip", () => {
  it("shows the six stages in order, compact, the reason in the name", async () => {
    show(<Dashboard />);
    const loop = await screen.findByRole("navigation", { name: "The loop" });
    await chipAt("Figures", "current");
    const chips = within(loop).getAllByRole("link");
    expect(chips.map((c) => c.getAttribute("aria-label")?.split(":")[0])).toEqual(["Priors", "Records", "Models", "Production", "Real SR", "Figures"]);
    expect(chip("Real SR").textContent).toBe("Real SRstale");
    expect(chip("Production").getAttribute("aria-label")).toBe("Production: current, EuclidPOLISH 257");
    expect(chip("Models").getAttribute("aria-label")).toBe("Models: current, 2 models");
  });

  it("reads 'checking' while the service answers and 'not checked' with a note when it fails", async () => {
    routes["GET /api/system/loop"] = () => ({ status: 404, body: { ok: false, error: "not found" } });
    show(<Dashboard />);
    const priors = await chipAt("Priors", "unknown");
    expect(priors.getAttribute("aria-label")).toBe("Priors: unknown, not checked");
    expect(await screen.findByText(/Could not read the Loop \(GET \/api\/system\/loop\)/)).toBeTruthy();
    expect(calls.some((c) => c.url === "/api/realism/overview" || c.url === "/ensemble/training-jobs.json")).toBe(false);
  });

  it("says when it checked and recomputes on Refresh Home (reads only)", async () => {
    routes["GET /api/system/loop?fresh=1"] = () => ({ body: LOOP_OK() });
    routes["GET /api/system/alerts?fresh=1"] = () => ({ body: alertsOf(CHECKS) });
    show(<Dashboard />);
    await chipAt("Figures", "current");
    await waitFor(() => expect(lead().textContent).toContain("Checked"));
    fireEvent.click(screen.getByRole("button", { name: "Refresh Home" }));
    await waitFor(() => expect(calls.some((c) => c.url === "/api/system/loop?fresh=1")).toBe(true));
    expect(calls.filter((c) => c.method !== "GET")).toEqual([]);
  });
});

describe("Home · the latest cached thumbnails", () => {
  it("names the model that made a stale tile, and says when the pictures could not be read", async () => {
    routes["GET /api/figures/real-sr"] = () => ({ body: { total: 1, items: [{ ref: "nexus/t1", source: "nexus", id: "t1", state: "stale",
      made_by: "257", thumb: "/api/figures/real-sr/nexus/t1.jpg" }] } });
    const view = show(<Dashboard />);
    const strip = await screen.findByRole("region", { name: "Latest real SR and plates" });
    await waitFor(() => expect(strip.textContent).toContain("NEXUS · from EuclidPOLISH 257 · stale"));
    view.unmount();
    queryClient.clear();
    routes["GET /api/figures/real-sr"] = FAIL;
    show(<Dashboard />);
    await waitFor(() => expect(screen.getByRole("region", { name: "Latest real SR and plates" }).textContent)
      .toContain("Some pictures could not be read."), { timeout: 4000 });
  });

  it("shows cached real SR tiles and crops (to their tile card) and the newest plates (to the plate), from cached files only", async () => {
    show(<Dashboard />);
    const strip = await screen.findByRole("region", { name: "Latest real SR and plates" });
    await waitFor(() => expect(within(strip).getAllByRole("link")).toHaveLength(3));
    const cards = within(strip).getAllByRole("link");
    expect(cards.map((a) => [a.querySelector(".home-thumbs__label")?.textContent, a.getAttribute("href")])).toEqual([
      ["ra1_dec2", "/sky/targets?inspect=realtile%3Atile%2Fra1_dec2"],
      ["Poster galaxy core", "/sky/targets?inspect=realtile%3Aposter%2Fg1"],
      ["NEXUS comparison", "/figures/plates?plate=nexus&run=prod-0926"],
    ]);
    expect(cards[0].querySelector("img")?.getAttribute("src")).toBe("/api/figures/real-sr/tile/ra1_dec2.jpg");
    expect(cards[1].querySelector("img")?.getAttribute("src")).toBe("/viewer/results/vr-aaaaaaaaaaaaaaaaaaaaaaaa/panel.png?size=240");
    expect(cards[2].querySelector("img")?.getAttribute("src")).toBe("/api/figures/nexus-plates/prod-0926/nexus_tiles_VIS.png?thumb=320");
    // opening Home starts nothing
    await waitFor(() => expect(calls.some((c) => c.url === "/poster/result/status")).toBe(true));
    expect(calls.filter((c) => c.method !== "GET")).toEqual([]);
  });
});

describe("Home · jobs submitted from a shell", () => {
  beforeEach(() => {
    routes["GET /api/jobs?summary=1"] = () => ({ body: [] });
    routes["GET /api/fasrc/current-submission"] = () => ({ body: { ok: true, live: [] } });
  });
  it("lists them as running, as Runs › Live does", async () => {
    routes["GET /api/fasrc/queue"] = () => ({ body: { ok: true, rows: [{ jobid: "48096695", name: "smoke-single", state: "RUNNING" }] } });
    show(<Dashboard />);
    const runs = await runsRegion();
    await waitFor(() => expect(runs.textContent).toContain("Running now: smoke-single on FASRC."));
    expect(runs.textContent).not.toContain("Nothing running");
  });
  it("says they are unknown when squeue fails", async () => {
    routes["GET /api/fasrc/queue"] = () => ({ status: 500, body: { ok: false, error: "squeue: timed out" } });
    show(<Dashboard />);
    const runs = await runsRegion();
    await waitFor(() => expect(runs.textContent).toContain("No console jobs; jobs submitted from a shell unknown."), { timeout: 4000 });
    expect(runs.textContent).not.toContain("Nothing running");
  });
});
