import { describe, expect, it } from "vitest";
import { initialValues, resourcesFromRow, type Step } from "./stepForm";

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
