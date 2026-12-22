import { describe, expect, it } from "vitest";
import { cloneLoss, initialValues, resourcesFromRow, type Step } from "./stepForm";

const STEP: Step = {
  step_id: "ensemble_train", label: "Train models", needs_gpu: true, fixed_gpus: 1,
  defaults: { partition: "gpu", n_cpus: 16, n_gpus: 1, memory: "32G", time_limit: "48:00:00" },
  task_params: [
    { name: "steps", type: "int", default: 1000, help: "" },
    { name: "milestones", type: "str", default: null, help: "" },
  ],
  last_params: { steps: 950000, milestones: "500000" },
};

describe("a clone of a past run", () => {
  it("holds the defaults and the run's own values, nothing of the last successful run", () => {
    expect(initialValues(STEP, { clone: { steps: "200000" } }).values).toEqual({ steps: "200000", milestones: "" });
  });
  it("asks for the step's fixed GPU count, whatever the old run asked for", () => {
    expect(resourcesFromRow(STEP, { req_gpus: "3", req_memory: "48G" })).toMatchObject({ n_gpus: "1", memory: "48G", n_cpus: "16" });
  });
});

describe("what a clone cannot take over", () => {
  it("names the recorded settings the form has no field for, not the submission's own bookkeeping", () => {
    expect(cloneLoss(STEP, { steps: "200000", splits: "validate,test", seed: "12", n_cpus: 10, partition: "test", confirm: "yes",
      _star_prior_file: "x", milestones: "" })).toEqual({ taken: 2, lost: ["splits=validate,test", "seed=12"] });
  });
  it("takes nothing over from a run whose settings are all foreign", () => {
    expect(cloneLoss(STEP, { splits: "test", records_dir: "records_b" })).toEqual({ taken: 0, lost: ["splits=test", "records_dir=records_b"] });
  });
});
