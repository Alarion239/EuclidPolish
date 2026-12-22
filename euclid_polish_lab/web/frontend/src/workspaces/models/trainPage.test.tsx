/* Models › Train against a mocked Flask: what the page may state (a model's
 * number, a duration, where a value comes from) and that a repeat link and
 * "Fork instead" do what they say. */
import { StrictMode } from "react";
import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { QueryClientProvider } from "@tanstack/react-query";
import { MemoryRouter, Route, Routes, useLocation } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { useJobsStore } from "../../api/jobs";
import { queryClient } from "../../api/query";
import { resetConfirm } from "../../ui";
import { repeatPath } from "../runs/historyModel";
import type { MemberRow } from "./api";
import Train from "./tabs/Train";
import { TRAIN_FIELDS, TRAIN_RECIPES } from "./testing/trainFixture";
import { payload as universalPayload, urow } from "./testing/universalFixture";

type Reply = { status?: number; body: unknown };
let routes: Record<string, (form: Record<string, string>) => Reply>;
let calls: { url: string; method: string; form: Record<string, string>; json?: unknown }[];
const posts = (u: string) => calls.filter((c) => c.method === "POST" && c.url === u);
const PREVIEW = "/ensemble/train/preview", ADVICE = "/api/fasrc/resources/ensemble_train/recommend";
const SUBMIT = "/api/fasrc/steps/ensemble_train/submit";

const formOf = (body: BodyInit | null | undefined): Record<string, string> => {
  const out: Record<string, string> = {};
  if (body instanceof FormData) body.forEach((v, k) => { out[k] = String(v); });
  else if (body instanceof URLSearchParams) body.forEach((v, k) => { out[k] = v; });
  return out;
};

const member = (n: number, patch: Partial<MemberRow> = {}): MemberRow => ({
  name: `member_${n}`, label: `${n}·psnr`, origin: null, loss: "l2", blocks: 16, asinh_knee: null,
  asinh_knees: [0.1, 1, 10], learned_output_knee: true, step: 70000, target_steps: 70000, fraction: 1,
  status: "complete", timeout: false, job: null, ...patch,
});

const JOB = {
  jobid: "48107719", state: "OUT_OF_MEMORY", submitted_at: "2026-09-24T04:54:24Z", mode: "add", member_names: ["member_195"],
  req_time_limit: "15:00:00", req_memory: "32G", req_cpus: 4, partition: "gpu", elapsed_seconds: 3000,
  params: { mode: "add", count: 1, steps: "70000", member_spec: '[{"loss":"l2","asinh_knees":[0.1,1,10],"learn_output_knee":true}]' },
};

const connected = (on: boolean, logAgeDays = 0) => {
  routes["GET /api/fasrc/status"] = () => ({ body: { ssh_connected: on } });
  routes["GET /api/fasrc/history?limit=2000"] = () => ({ body: {
    ok: true, total: 1, offset: 0, limit: 2000, facets: { steps: {}, states: {} }, unresolved: 0,
    log_updated_at: new Date(Date.now() - logAgeDays * 86_400_000).toISOString(),
    rows: [{ jobid: "1", step_id: "ensemble_train", submitted_at: "2026-09-24T04:54:24Z", params: { member_names: "member_195" } }],
  } });
};

beforeEach(() => {
  calls = [];
  routes = {
    "GET /ensemble/members.json": () => ({ body: { members: [member(195)], archived: [] } }),
    "GET /api/experiments": () => ({ body: { experiments: [] } }),
    "GET /api/models": () => ({ body: { models: [] } }),
    "GET /ensemble/training-jobs.json": () => ({ body: { jobs: [JOB] } }),
    "GET /ensemble/train/recipes.json": () => ({ body: { recipes: TRAIN_RECIPES } }),
    "GET /ensemble/universal.json": () => ({ body: universalPayload({ models: [] }) }),
    "GET /api/fasrc/steps/status": () => ({ body: { ssh_connected: true, steps: [{ step_id: "ensemble_train",
      defaults: { partition: "gpu", n_cpus: 16, n_gpus: 1, memory: "32G", time_limit: "48:00:00" }, fixed_gpus: 1,
      test_partition: "gpu_test", task_params: TRAIN_FIELDS }] } }),
    "GET /api/config": () => ({ body: { config: {} } }),
    [`POST ${PREVIEW}`]: (form) => ({ body: {
      ok: true, mode: form.mode, member_names: [form.mode === "continue" ? "member_195" : "member_199"], count: 1,
      array: null, command: [], command_text: "python", base_seed: null, star_prior: true,
      params: { mode: form.mode, steps: "70000" },
      models: [{ name: form.mode === "continue" ? "member_195" : "member_199", known: true, network: "EuclidPOLISH",
        values: { num_res_blocks: "16", loss: "l2" }, recorded: [] }],
    } }),
    [`POST ${SUBMIT}`]: () => ({ body: { ok: true, jobid: "52300000" } }),
  };
  connected(true);
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL, init: RequestInit = {}) => {
    const url = String(input), method = init.method ?? "GET", form = formOf(init.body);
    calls.push({ url, method, form, json: typeof init.body === "string" ? JSON.parse(init.body) : undefined });
    const r = routes[`${method} ${url}`]?.(form) ?? { status: 404, body: { ok: false, error: `no route ${url}` } };
    return new Response(JSON.stringify(r.body), { status: r.status ?? 200 });
  }));
  queryClient.clear();
  useJobsStore.getState().reset();
});
afterEach(() => { act(() => resetConfirm()); queryClient.clear(); });

let location = "";
function Spy() { const l = useLocation(); location = l.pathname + l.search; return null; }
const page = (url: string) => (
  <QueryClientProvider client={queryClient}>
    <MemoryRouter initialEntries={[url]} future={{ v7_startTransition: true, v7_relativeSplatPath: true }}>
      <Routes><Route path="/models/train" element={<><Train /><Spy /></>} /></Routes>
    </MemoryRouter>
  </QueryClientProvider>
);
const show = (url: string) => render(page(url));

async function submitted() {
  const submit = await screen.findByRole("button", { name: /^Submit 1 model/ });
  await waitFor(() => expect((submit as HTMLButtonElement).disabled).toBe(false));
  fireEvent.click(submit);
  fireEvent.click(within(await screen.findByRole("alertdialog")).getByRole("button", { name: "Submit" }));
  await waitFor(() => expect(posts(SUBMIT)).toHaveLength(1));
  return posts(SUBMIT)[0].form;
}

describe("a repeat link from Runs › History", () => {
  it("submits the memory it names", async () => {
    show(repeatPath("48107719", { resource: "memory", value: "48G", label: "Repeat with 48G" }));
    await waitFor(() => expect((screen.getByRole("textbox", { name: "Memory / model" }) as HTMLInputElement).value).toBe("48G"));
    expect(await submitted()).toMatchObject({ memory: "48G", n_cpus: "4" });
  });
  it("submits the time it names, on the billed partition when the free one is too short, and says so", async () => {
    show(repeatPath("48107719", { resource: "time_limit", value: "21:00:00", label: "Repeat with 21 h" }));
    expect(await screen.findByText(/The billed partition is chosen: the linked time limit of 21:00:00/)).toBeTruthy();
    expect(await submitted()).toMatchObject({ time_limit: "21:00:00", partition: "gpu" });
  });
  it("says the values are the cloned job's, not the last finished one's", async () => {
    show("/models/train?from=48107719");
    expect(await screen.findByText("As the cloned job 48107719")).toBeTruthy();
    expect(screen.queryByText(/the last finished/)).toBeNull();
  });
});

describe("a clone under React's development double run", () => {
  it("keeps the cloned job's resources", async () => {
    render(<StrictMode>{page("/models/train?from=48107719")}</StrictMode>);
    await screen.findByText("As the cloned job 48107719");
    expect((screen.getByRole("textbox", { name: "Memory / model" }) as HTMLInputElement).value).toBe("32G");
  });
});

describe("a new model's number", () => {
  it("is a forecast while FASRC is offline", async () => {
    connected(false);
    show("/models/train");
    expect(await screen.findByText("EuclidPOLISH, next free number, probably 199")).toBeTruthy();
  });
  it("is a forecast while the job log is old", async () => {
    connected(true, 54);
    show("/models/train");
    expect(await screen.findByText("EuclidPOLISH, next free number, probably 199")).toBeTruthy();
  });
  it("is stated with a connected cluster and a fresh log", async () => {
    show("/models/train");
    expect(await screen.findByText("EuclidPOLISH 199")).toBeTruthy();
  });
  it("comes with the missing-runs callout when the newest model has no run on record", async () => {
    routes["GET /ensemble/members.json"] = () => ({ body: { members: [member(195), member(279)], archived: [] } });
    show("/models/train");
    expect(await screen.findByText("EuclidPOLISH 279 has no run on record")).toBeTruthy();
  });
});

describe("an unstated length", () => {
  it("gets no estimate and asks for no time advice", async () => {
    show("/models/train?mode=continue&members=member_195");
    // member_195 is finished, so no number is filled in
    expect(await screen.findByText(/Duration shown once the steps are given/)).toBeTruthy();
    expect(screen.queryByText(/GPU-/)).toBeNull();
    expect(posts(ADVICE)).toHaveLength(0);
  });
  it("counts no models when none is picked", async () => {
    show("/models/train?mode=continue");
    expect(await screen.findByText("Duration shown once models are picked, free")).toBeTruthy();
    expect(screen.queryByText(/0 models/)).toBeNull();
  });
  it("tells the advisor the picked models' network before any preview answered", async () => {
    routes["GET /ensemble/universal.json"] = () => ({ body: universalPayload({ models: [urow(258)] }) });
    routes[`POST ${PREVIEW}`] = () => ({ status: 503, body: { ok: false, error: "no preview" } });
    show("/models/train?mode=continue&members=member_195");
    fireEvent.change(await screen.findByRole("spinbutton", { name: "Extra steps" }), { target: { value: "50000" } });
    await waitFor(() => expect((posts(ADVICE).at(-1)?.json as { params: unknown } | undefined)?.params)
      .toMatchObject({ extra_steps: "50000", num_res_blocks: "16", asinh_knees: "0.1,1,10" }));
  });
});

describe("continue", () => {
  it("shows a model's card in the page's words", async () => {
    routes["GET /ensemble/members.json"] = () => ({ body: { members: [member(195, { step: 15_000_000, target_steps: 15_000_000 })], archived: [] } });
    show("/models/train?mode=continue");
    expect(await screen.findByText(/^15M \/ 15M · EuclidPOLISH/)).toBeTruthy();
  });
  it("forks a finished model with an address that survives a reload", async () => {
    show("/models/train?mode=continue&members=member_195");
    fireEvent.click(await screen.findByRole("button", { name: "Fork instead" }));
    await waitFor(() => expect(location).toBe("/models/train?mode=fork&member=member_195"));
    await waitFor(() => expect(posts(PREVIEW).at(-1)?.form.fork_from).toBe("member_195"));
  });
});

/* member_258 trained 950k steps and its best checkpoint is at 380k: a continue run starts there. */
describe("continuing from the best checkpoint", () => {
  const best = () => {
    routes["GET /ensemble/members.json"] = () => ({ body: { members: [], archived: [] } });
    routes["GET /ensemble/universal.json"] = () => ({ body: universalPayload({ models: [
      urow(258, { steps: 950_000, served_step: 380_000, target_steps: 950_000 })] }) });
    routes[`POST ${PREVIEW}`] = (form) => ({ body: {
      ok: true, mode: form.mode, member_names: ["member_258"], count: 1, array: null, command: [], command_text: "python",
      base_seed: null, star_prior: true, params: { ...form },
      models: [{ name: "member_258", known: true, network: "EuclidPOLISH", values: { num_res_blocks: "16" }, recorded: [], from_step: 380_000 }],
    } });
  };
  it("says so on the card and in the finished note", async () => {
    best();
    show("/models/train?mode=continue&members=member_258");
    expect(await screen.findByText(/950k trained, continues from its best checkpoint at 380k/)).toBeTruthy();
    expect(screen.getByText(/at step 380k/)).toBeTruthy();
    expect(screen.queryByText(/at step 950k/)).toBeNull();
  });
  it("says how many steps 'up to step N' really trains and advises for those", async () => {
    best();
    // It stopped short of 1M, so the form fills that in as the target.
    routes["GET /ensemble/universal.json"] = () => ({ body: universalPayload({ models: [
      urow(258, { steps: 950_000, served_step: 380_000, target_steps: 1_000_000 })] }) });
    show("/models/train?mode=continue&members=member_258");
    expect(await screen.findByText(/EuclidPOLISH 258 trains 620k steps, from 380k/)).toBeTruthy();
    await waitFor(() => expect((posts(ADVICE).at(-1)?.json as { params: unknown } | undefined)?.params)
      .toMatchObject({ continue_basis: "extra", extra_steps: "620000" }));
  });
});

describe("a list that cannot be read", () => {
  it("does not blame the job for a clone link, offers Retry and holds the submit", async () => {
    routes["GET /ensemble/training-jobs.json"] = () => ({ status: 404, body: { ok: false, error: "log unreadable" } });
    show("/models/train?from=48107719");
    expect(await screen.findByText("Could not read the past jobs")).toBeTruthy();
    expect(screen.queryByText(/cannot be cloned/)).toBeNull();
    const submit = await screen.findByRole("button", { name: /^Submit 1 model/ });
    await waitFor(() => expect(posts(PREVIEW).length).toBeGreaterThan(0));
    await screen.findByText("EuclidPOLISH 199");
    expect((submit as HTMLButtonElement).disabled).toBe(true);
    routes["GET /ensemble/training-jobs.json"] = () => ({ body: { jobs: [JOB] } });
    fireEvent.click(screen.getByRole("button", { name: "Retry" }));
    expect(await screen.findByText("As the cloned job 48107719")).toBeTruthy();
  });
  it.each(["continue", "fork"])("says the models could not be loaded in %s", async (mode) => {
    routes["GET /ensemble/universal.json"] = () => ({ status: 404, body: { ok: false, error: "scores unreadable" } });
    show(`/models/train?mode=${mode}`);
    expect(await screen.findByText("Could not load the models")).toBeTruthy();
    expect(screen.getByText(/scores unreadable/)).toBeTruthy();
    expect(screen.getByRole("button", { name: "Retry" })).toBeTruthy();
    expect(screen.queryByText(/TIMEOUT models/)).toBeNull();
  });
});

describe("the booked GPU slices", () => {
  it("are counted from the step definition before any preview answers", async () => {
    routes["GET /api/fasrc/steps/status"] = () => ({ body: { ssh_connected: true, steps: [{ step_id: "ensemble_train",
      defaults: { partition: "gpu", n_cpus: 24, n_gpus: 1, memory: "32G", time_limit: "8:00:00" }, fixed_gpus: 1,
      test_partition: "gpu_test", test_cpus_per_gpu: 7, task_params: TRAIN_FIELDS }] } });
    routes[`POST ${PREVIEW}`] = () => ({ status: 503, body: { ok: false, error: "no preview" } });
    show("/models/train");
    expect(await screen.findByText(/4 GPU slices of an A100 booked/)).toBeTruthy();
  });
});

describe("the advice of a clone", () => {
  it("is told which job it repeats", async () => {
    show("/models/train?from=48107719");
    await waitFor(() => expect((posts(ADVICE).at(-1)?.json as { params: unknown } | undefined)?.params)
      .toMatchObject({ cloned_job: "48107719" }));
  });
});
