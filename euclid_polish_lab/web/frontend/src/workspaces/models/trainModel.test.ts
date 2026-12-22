import { describe, expect, it } from "vitest";
import type { MemberRow, TrainingJob } from "./api";
import { TRAIN_SCHEMA } from "./testing/trainFixture";
import { urow } from "./testing/universalFixture";
import {
  buildParams, buildSpec, continueTarget, defaultForm, defaultResources, formFromJob, lastBatch, missing, newRow,
  OWN_RUN, recipeSummary, recordedKind, rowFields, runFields, setKind, settingFields, settingLabel, settingText, shownField, startModels,
  withMode, type TrainForm,
} from "./trainModel";

const S = TRAIN_SCHEMA;
const EUCLID_ENTRY = {
  learn_output_knee: true, loss: "l2", num_res_blocks: 16, asinh_knees: [0.001, 0.1, 10, 1000], output_knee: 0.1, icnr: true,
  loss_floor: 1, isotropy_penalty: 0.5, isotropy_scales: [[128, 2, 3, 1], [128, 48, 64, 1]],
};
const JOB: TrainingJob = {
  jobid: "48107719", state: "COMPLETED", mode: "add", member_names: ["member_195", "member_196"],
  params: {
    mode: "add", count: 2, steps: "70000", batch_size: "4", forward_onthefly: "1", saturation_mask_prob: "0.5", array_max_parallel: 2,
    member_spec: JSON.stringify([{ ...EUCLID_ENTRY, smooth_light_prob: 0.2 }, { loss: "l2", bootstrap: 0.7, asinh_knee: 3000, num_res_blocks: 32, icnr: true }]),
  },
};
const form = (p: Partial<TrainForm> = {}): TrainForm => ({ ...defaultForm(S), ...p });
const names = (fields: { name: string }[]) => fields.map((f) => f.name);

describe("the two models", () => {
  it("starts from the recipe of EuclidPOLISH and sends what tells it apart", () => {
    expect(buildSpec(S, defaultForm(S).rows, "add")).toEqual([EUCLID_ENTRY]);
    expect(buildParams(S, defaultForm(S))).toMatchObject({ mode: "add", count: "1", steps: "900000", xla: "1", forward_onthefly: "1", blank_pixels: "dr1_light2" });
  });

  it("gives POLISH its own settings, and the job its recipe once every model is one", () => {
    const two = form({ rows: [newRow(S, "EuclidPOLISH"), { ...newRow(S, "EuclidPOLISH"), seed: "7" }] });
    const mixed = setKind(S, two, "POLISH", (i) => i === 1);
    expect(mixed.rows.map((r) => [r.kind, r.seed])).toEqual([["EuclidPOLISH", ""], ["POLISH", "7"]]);
    expect(mixed.run.steps).toBe("900000");
    const edited = { ...mixed, run: { ...mixed.run, batch_size: "8" } };
    const polish = setKind(S, edited, "POLISH");
    expect(polish.run).toMatchObject({ steps: "100000", xla: "0", batch_size: "8" });       // what was edited stays
    expect(buildSpec(S, polish.rows, "add")).toEqual([
      { num_res_blocks: 32, icnr: true, loss: "l1" }, { num_res_blocks: 32, icnr: true, loss: "l1", seed: 7 }]);
  });

  it("takes the network of a fork from its source", () => {
    const fork = buildParams(S, form({ mode: "fork", forkFrom: "member_279", forkTrack: "loss", baseSeed: "12" }));
    expect(fork).toMatchObject({ mode: "fork", fork_from: "member_279", fork_track: "loss", base_seed: "12" });
    expect(JSON.parse(fork.member_spec)).toEqual([{ loss: "l2", loss_floor: 1, isotropy_penalty: 0.5, isotropy_scales: EUCLID_ENTRY.isotropy_scales }]);
    expect(names(rowFields(S, newRow(S, "POLISH"), "fork"))).toEqual(["loss"]);
  });

  it("offers a continued model only the settings of the run, and leaves those of its whole run to it", () => {
    expect(names(runFields(S, "continue"))).toEqual(["forward_onthefly", "hr_crop_size", "batch_size", "milestones", "plateau_rollback_min_gap"]);
    const continued = withMode(S, form({ members: ["member_178", "member_179"], continueBasis: "target", targetSteps: "70000" }), "continue");
    expect(buildParams(S, continued)).toEqual({ mode: "continue", members: "member_178,member_179", continue_basis: "target", target_steps: "70000",
      forward_onthefly: "1", hr_crop_size: "256", batch_size: "4", array_max_parallel: "4" });
    expect(shownField(S.fields.find((f) => f.name === "milestones")!, "continue")).toMatchObject({ default: null, unset: OWN_RUN });
  });

  it("sends a setting of the whole run that a continue gives, and the recipe's again in another mode", () => {
    const continued = withMode(S, form(), "continue");
    const given = { ...continued, run: { ...continued.run, plateau_rollback_min_gap: "0.5" } };
    expect(buildParams(S, given)).toMatchObject({ plateau_rollback_min_gap: "0.5" });
    expect(withMode(S, continued, "add").run).toMatchObject({ milestones: "", plateau_rollback_min_gap: "0.2", plateau_lr_recovery: "1" });
    expect(withMode(S, given, "add").run.plateau_rollback_min_gap).toBe("0.5");     // what was given stays
  });

  it("sends a bad value as it stands, for the server to refuse", () => {
    const row = newRow(S, "EuclidPOLISH");
    const bad = { ...row, values: { ...row.values, num_res_blocks: "many", asinh_knees: "0.1,x", output_knee: "" }, seed: "a" };
    const [entry] = buildSpec(S, [bad], "add");
    expect(entry).toMatchObject({ num_res_blocks: "many", asinh_knees: [0.1, "x"], seed: "a" });
    expect(entry).not.toHaveProperty("output_knee");            // blank: the default
  });

  it("says what is left to pick", () => {
    expect(missing(form(), false)).toBeNull();
    expect(missing(form({ mode: "continue" }), false)).toBe("pick at least one model to continue");
    expect(missing(form({ mode: "continue", members: ["member_1"], continueBasis: "target" }), false)).toBe("say how many steps to train");
    expect(missing(form({ mode: "fork" }), false)).toBe("pick the model to fork from");
    const row = (p: Record<string, string>) => ({ ...form().rows[0], values: { ...form().rows[0].values, ...p } });
    const asked = missing(form({ rows: [form().rows[0], row({ real_equivariance: "0.3", real_equivariance_tiles: "" })] }), false);
    expect(asked).toMatch(/give the file with the real cutouts of #2 /);
    expect(missing(form({ rows: [row({ real_equivariance: "0.3", real_equivariance_tiles: "tiles.npy" })] }), false)).toBeNull();
    expect(missing(form({ rows: [row({ real_equivariance: "", real_equivariance_tiles: "" })] }), false)).toBeNull();
  });
});

describe("a past job as a form", () => {
  it("round-trips the settings there still are, without seeds", () => {
    const f = formFromJob(S, JOB);
    expect(f.rows.map((r) => r.kind)).toEqual(["EuclidPOLISH", "POLISH"]);
    expect(f.rows[0].values.smooth_light_prob).toBe("0.2");       // a data option of this model alone
    expect(JSON.parse(buildParams(S, f).member_spec)).toEqual([
      { ...EUCLID_ENTRY, smooth_light_prob: 0.2 }, { loss: "l2", asinh_knee: 3000, num_res_blocks: 32, icnr: true }]);
    expect(buildParams(S, f)).toMatchObject({ steps: "70000", batch_size: "4", array_max_parallel: "2", xla: "0" });
    // what the job left open stays open, and what Config owns is not sent
    for (const k of ["blank_pixels", "hr_crop_size", "saturation_mask_prob"]) expect(buildParams(S, f)).not.toHaveProperty(k);
  });

  it("reads a fork whose job does not name the network", () => {
    const job: TrainingJob = { ...JOB, mode: "fork", params: { mode: "fork", count: "1", fork_from: "member_279", member_spec: '[{"loss":"l2","isotropy_penalty":0.5}]' } };
    expect(formFromJob(S, job, "EuclidPOLISH").rows[0]).toMatchObject({ kind: "EuclidPOLISH", values: { isotropy_penalty: "0.5", loss_floor: "" } });
  });

  it("reads the network of a source that is not on this machine from the job that trained it", () => {
    const made: TrainingJob = { jobid: "53306565", state: "COMPLETED", mode: "add", member_names: ["member_226", "member_227"],
      params: { mode: "add", member_spec: JSON.stringify([{ loss: "l1" }, EUCLID_ENTRY]) } };
    const fork: TrainingJob = { jobid: "53724374", state: "COMPLETED", mode: "fork", member_names: ["member_240"],
      params: { mode: "fork", count: "1", fork_from: "member_227", member_spec: '[{"loss":"l2","loss_floor":0.25,"noise_texture_jitter":0.3}]' } };
    const more: TrainingJob = { ...made, jobid: "53800000", mode: "continue" };
    const jobs = [more, fork, made];                               // newest first
    expect(recordedKind(jobs, "member_227")).toBe("EuclidPOLISH");
    expect(recordedKind(jobs, "member_226")).toBe("POLISH");
    expect(recordedKind(jobs, "member_240")).toBe("EuclidPOLISH");   // a fork has the network of its source
    expect(recordedKind(jobs, "member_9")).toBeNull();
    expect(recordedKind([fork], "member_240")).toBeNull();
    // several knees with a fixed output knee: a network that can no longer be trained
    expect(recordedKind([{ ...made, member_names: ["member_5"], params: { asinh_knees: "1,10,100", output_knee: "10" } }], "member_5")).toBeNull();
    expect(formFromJob(S, fork, recordedKind(jobs, "member_227")).rows[0]).toMatchObject({ kind: "EuclidPOLISH", values: { loss_floor: "0.25" } });
  });

  it("keeps every recorded setting of a fork whose source is not known, and asks for another source", () => {
    const fork: TrainingJob = { jobid: "53724374", state: "COMPLETED", mode: "fork", member_names: ["member_240"],
      params: { mode: "fork", count: "1", steps: "100000", fork_from: "member_227", member_spec: '[{"loss":"l2","loss_floor":0.25,"noise_texture_jitter":0.3}]' } };
    const f = formFromJob(S, fork, null);
    expect(f.rows[0]).toMatchObject({ kind: null, values: { loss: "l2", loss_floor: "0.25" } });
    expect(JSON.parse(buildParams(S, f).member_spec)[0]).toMatchObject({ loss: "l2", loss_floor: 0.25 });
    expect(missing(f, false)).toBe("The network of member_227 is not known: no model and no job of this machine records it. Pick another source.");
    // the source picked then names the network; what the job recorded stays
    const picked = setKind(S, { ...f, forkFrom: "member_279" }, "EuclidPOLISH");
    expect(picked.rows[0]).toMatchObject({ kind: "EuclidPOLISH", values: { loss_floor: "0.25" } });
    expect(picked.run.steps).toBe("100000");
    expect(missing(picked, true)).toBeNull();
    expect(missing({ ...f, mode: "add" }, true)).toBe("pick the network of each model");
  });

  it("gives way to the default for a loss that is gone, and reads a broken spec as none", () => {
    const job = (params: Record<string, unknown>): TrainingJob => ({ ...JOB, params });
    expect(formFromJob(S, job({ member_spec: '[{"loss":"l3"}]' })).rows[0].values.loss).toBe("");
    expect(formFromJob(S, job({ member_spec: "[{broken", count: "2" })).rows).toHaveLength(2);
  });

  it("sums a job up in one line", () => {
    expect(recipeSummary(JOB)).toBe("add 2 models · EuclidPOLISH, POLISH at 3000 e⁻ · 70k steps");
    expect(recipeSummary({ ...JOB, mode: "continue", params: { continue_basis: "extra", extra_steps: "20000" } })).toBe("continue 2 · +20000");
    expect(recipeSummary({ ...JOB, mode: "fork", params: { fork_from: "member_279", count: 1, steps: 500 } })).toBe("fork 1 model · from member_279 · 500 steps");
    expect(lastBatch([{ ...JOB, mode: "continue" }, JOB])?.jobid).toBe("48107719");
  });
});

describe("resources and the models to start from", () => {
  const STEP = { n_cpus: 16, memory: "32G", time_limit: "48:00:00" };
  const DEFAULTS = { n_cpus: "16", memory: "32G", time_limit: "48:00:00", from: null };

  it("seeds the resources from the newest finished job of the same kind, else from the step", () => {
    const add = { ...JOB, jobid: "100", mode: "add", req_cpus: 12, req_memory: "48G", req_time_limit: "3:00:00" };
    const cont = { ...JOB, jobid: "200", mode: "continue", req_cpus: 8, req_memory: "16G", req_time_limit: "1:00:00" };
    const jobs = [cont, add];   // newest first
    expect(defaultResources(jobs, "add", STEP, 70_000)).toEqual({ n_cpus: "12", memory: "48G", time_limit: "3:00:00", from: "100" });
    expect(defaultResources(jobs, "fork", STEP, 70_000).from).toBe("100");
    expect(defaultResources(jobs, "continue", STEP, 70_000)).toEqual({ n_cpus: "8", memory: "16G", time_limit: "1:00:00", from: "200" });
    // a longer batch needs more time than that job had
    expect(defaultResources(jobs, "add", STEP, 900_000)).toEqual({ n_cpus: "12", memory: "48G", time_limit: "48:00:00", from: "100" });
    // no job of the kind: the step, not another kind's resources
    expect(defaultResources([cont], "add", STEP, 70_000)).toEqual(DEFAULTS);
    expect(defaultResources([{ ...add, state: "RUNNING" }], "add", STEP, 70_000)).toEqual(DEFAULTS);
  });

  it("continues models up to their recorded target", () => {
    const rows = [{ name: "member_178", target_steps: 70000 }, { name: "member_179", target_steps: 80000 }, { name: "member_7", target_steps: null }];
    expect(continueTarget(rows, ["member_178", "member_179"])).toBe(80000);
    expect(continueTarget(rows, ["member_7"])).toBeNull();
    expect(continueTarget(rows, [])).toBeNull();
  });

  it("leaves out a network that can no longer be trained", () => {
    const row = (n: number, p: Partial<MemberRow>): MemberRow => ({ name: `member_${n}`, label: "", origin: null, loss: "l2", status: "complete", timeout: false, job: null, ...p });
    const starts = startModels([row(1, { asinh_knee: 10 }), row(2, { asinh_knees: [1, 10], output_knee: 10 }), row(3, { asinh_knees: [1, 10], learned_output_knee: true })],
      [urow(4, { knee: "fixed" }), urow(5, { knee: "learned" })]);
    expect(starts.map((m) => [m.name, m.kind])).toEqual([["member_5", "EuclidPOLISH"], ["member_3", "EuclidPOLISH"], ["member_1", "POLISH"]]);
  });
});

describe("the fields in words", () => {
  const field = (name: string) => S.fields.find((f) => f.name === name)!;

  it("names a setting and what it does in the run", () => {
    expect(settingLabel("hr_crop_size")).toBe("HR crop size");
    expect(settingLabel("num_res_blocks")).toBe("Residual blocks");
    expect(settingLabel("isotropy_penalty")).toBe("Isotropy penalty");
    expect(settingText(field("hr_crop_size"), "")).toBe("256");
    expect(settingText(field("forward_onthefly"), "1")).toBe("on");
    expect(settingText(field("smooth_light_prob"), "0")).toBeNull();
    expect(settingText(field("blank_pixels"), "off")).toBeNull();
  });

  it("tells the training settings from the params of the job", () => {
    expect(settingFields([{ name: "mode", type: "choice", default: "add", help: "" }, field("loss")])).toEqual([field("loss")]);
    expect(settingFields(undefined)).toEqual([]);
  });
});
