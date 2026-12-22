import { describe, expect, it } from "vitest";
import {
  comparedWith, continueLength, diffFacts, durationSeconds, estimate, fitTime, groupModels, modelFacts, namesOf,
  resourceDiffs, resourceErrors, sameAs, type PreviewModel,
} from "./trainSummary";
import type { Recommendation } from "../shared/resourceAdviceModel";
import { TRAIN_FIELDS } from "./testing/trainFixture";

const model = (name: string, values: Record<string, string>, p: Partial<PreviewModel> = {}): PreviewModel =>
  ({ name, known: true, network: "EuclidPOLISH", values, recorded: [], ...p });

const VALUES = {
  num_res_blocks: "16", asinh_knees: "0.001,10,1000", output_knee: "0.1", learn_output_knee: "1", icnr: "1",
  loss: "l2", loss_floor: "1", isotropy_penalty: "0.5", steps: "900000", batch_size: "4",
};

describe("names", () => {
  it("says that the number of a model that does not exist yet is a forecast", () => {
    expect(namesOf(["member_280"], "EuclidPOLISH", true)).toBe("EuclidPOLISH, next free number, probably 280");
    expect(namesOf(["member_280", "member_281", "member_282"], "POLISH", true)).toBe("POLISH, next free numbers, probably 280–282");
  });
  it("shortens a row of numbers and keeps a gap visible", () => {
    expect(namesOf(["member_280"], "EuclidPOLISH")).toBe("EuclidPOLISH 280");
    expect(namesOf(["member_280", "member_281", "member_282"], "EuclidPOLISH")).toBe("EuclidPOLISH 280–282");
    expect(namesOf(["member_258", "member_281"], "POLISH")).toBe("POLISH 258, 281");
  });
});

describe("a model in words", () => {
  it("states network, loss, penalties and length", () => {
    const facts = Object.fromEntries(modelFacts(model("member_1", VALUES), TRAIN_FIELDS, null).map((f) => [f.label, f.value]));
    expect(facts.Network).toBe("EuclidPOLISH, 16 blocks, 3 knees from 0.001 to 1000 e⁻, learned output knee from 0.1, ICNR on");
    expect(facts.Loss).toBe("L2, floor 1");
    expect(String(facts.Penalties)).toContain("0.5");
    expect(String(facts.Steps)).toContain("batch 4");
  });
  it("puts the length first and takes a fork's output knee from its source", () => {
    const facts = modelFacts(model("member_1", VALUES), TRAIN_FIELDS, null, "source");
    expect(facts[0].label).toBe("Steps");
    expect(facts[1].value).toContain("learned output knee, from the source");
  });
  it("says when nothing records how a continued model was trained, and claims no penalties", () => {
    const facts = modelFacts(model("member_1", {}, { known: false, network: null }), TRAIN_FIELDS, "20k more steps");
    expect(facts.map((f) => f.label)).toEqual(["Steps", "Settings"]);
  });
  it("puts models with the same settings together", () => {
    expect(groupModels([model("member_1", VALUES), model("member_2", VALUES), model("member_3", { ...VALUES, loss: "l1" })])
      .map((g) => g.names)).toEqual([["member_1", "member_2"], ["member_3"]]);
  });
  it("words a continued run's length", () => {
    expect(continueLength({ mode: "continue", continue_basis: "extra", extra_steps: "" })).toBeNull();
    expect(continueLength({ mode: "continue", continue_basis: "target", target_steps: "1000000" })).toBe("up to step 1M");
  });
});

describe("how it differs", () => {
  it("names the comparison, the change and the models it applies to", () => {
    expect(comparedWith({ against: "job", job: "41" })).toBe("Compared with job 41");
    expect(sameAs({ against: "job", job: "41" })).toBe("Identical to job 41 except the seed.");
    const [fact] = diffFacts({ against: "recipe", job: null, unknown: [],
      rows: [{ setting: "loss", before: "l2", after: "l1", config: false, models: [1] }] },
    [model("member_1", VALUES), model("member_2", VALUES)], TRAIN_FIELDS);
    expect(fact.value).toBe("L2 → L1 (EuclidPOLISH 2)");
  });
  it("lists only the resources a clone asks for differently", () => {
    expect(resourceDiffs({ partition: "gpu", req_cpus: 16, req_memory: "48G" },
      { n_cpus: "16", memory: "32G", time_limit: "12:00:00" }, "gpu_test").map((f) => f.value))
      .toEqual(["gpu → gpu_test", "48G → 32G"]);
  });
});

describe("where and how long", () => {
  const step = { step_id: "ensemble_train", label: "Train", needs_gpu: true, fixed_gpus: 1,
    defaults: { partition: "gpu", n_cpus: 24, n_gpus: 1, memory: "32G", time_limit: "48:00:00" }, task_params: [] };
  const res = { n_cpus: "24", memory: "32G", time_limit: "48:00:00" };
  it("reads time limits as the server does", () => {
    expect(durationSeconds("12:00:00")).toBe(43200);
    expect(durationSeconds("1-00:00:00")).toBe(86400);
    expect(durationSeconds("soon")).toBeNull();
  });
  it("cuts an untyped time to the test partition and refuses a typed one over it", () => {
    expect(fitTime(res, true).time_limit).toBe("12:00:00");
    expect(fitTime(res, false)).toBe(res);
    expect(resourceErrors(step, res, true).time_limit).toContain("12:00:00");
    expect(resourceErrors(step, res, false).time_limit).toBeUndefined();
  });
  it("estimates from the measured rate and warns past the time limit, else says it did not", () => {
    const rec = { basis: { rate_s_per_unit: 0.02, units: 900_000 } } as never;
    expect(estimate(rec, { count: 1, billed: false, timeLimit: "" }).line)
      .toBe("About 5.0 h per model, 1 model, 5.0 GPU-slice hours, free");
    const out = estimate(rec, { count: 2, billed: true, timeLimit: "1:00:00" });
    expect(out.line).toBe("About 5.0 h per model, 2 models, 10.0 GPU-hours, billed");
    expect(out.over).toContain("1:00:00");
    expect(estimate(null, { count: 1, billed: false, timeLimit: "" }).line).toBe("Duration not estimated, 1 model, free");
  });
  it("says which runs the rate comes from", () => {
    const rec = (time_level: string) => ({ basis: { rate_s_per_unit: 0.02, units: 900_000, time_runs: 3, time_level } }) as never;
    const run = { count: 1, billed: true, timeLimit: "" };
    expect(estimate(rec("similar"), run).line).toContain("(from 3 runs with the same settings)");
    expect(estimate(rec("step"), run).line).toContain("(rough: from 3 runs with other settings too)");
    expect(estimate(rec("step"), { ...run, measuredOn: "gpu_test" }).line).toContain("rate measured on gpu_test");
  });
  it("never estimates below a run of the same plan that hit its limit", () => {
    const rec = { basis: { rate_s_per_unit: 0.031, units: 250_000, lower_bound: { jobid: "52", seconds: 25200 } } } as never;
    const out = estimate(rec, { count: 1, billed: false, timeLimit: "2:45:00" });
    expect(out.line).toBe("More than 7.0 h per model, 1 model, more than 7.0 GPU-slice hours, free (job 52 hit its time limit on this plan)");
    expect(out.over).toContain("job 52");
    const cloned = estimate(null, { count: 1, billed: true, timeLimit: "12:00:00", clone: { jobid: "7", seconds: 25200, timeout: true } });
    expect(cloned.line).toContain("More than 7.0 h per model");
    const took = estimate(rec && ({ basis: { rate_s_per_unit: 0.001, units: 250_000 } } as never),
      { count: 1, billed: true, timeLimit: "", clone: { jobid: "8", seconds: 3600, timeout: false } });
    expect(took.line).toBe("About 1.0 h per model, 1 model, 1.0 GPU-hours, billed (as job 8 took)");
  });
  it("gives no number while the length is not stated", () => {
    expect(estimate(null, { count: 1, billed: false, timeLimit: "", waiting: "Duration shown once the steps are given" }).line)
      .toBe("Duration shown once the steps are given, 1 model, free");
  });
});

describe("an estimate of models that train different lengths", () => {
  it("is per model for the longest and counts the total over all", () => {
    const rec = { basis: { rate_s_per_unit: 0.036, units: 600_000 } } as unknown as Recommendation;
    const out = estimate(rec, { count: 2, billed: true, timeLimit: "12:00:00", work: [600_000, 300_000] });
    expect(out.line).toContain("About 6.0 h per model, 2 models, 9.0 GPU-hours");
  });
});
