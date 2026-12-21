import { describe, expect, it } from "vitest";
import { benchmarkExperiment, changedConfigKnobs, forwardModelFacts, lrScheduleText, restoreText, runningBatches, submitLabel } from "./model";

describe("real-data benchmark", () => {
  const exp = (id: string, created: string, specs: string[], n = 4) => ({
    id, created, summary: Object.fromEntries(specs.map((s, i) => [s, { n_tiles: n, summary: { hole_pct_mean: 10 + i, hole_pct_max: 20 + i, median_R: 0.9, pct_R_lt_0p8: 5 } }])),
  });
  it("scores every model from ONE experiment: the newest that ran production", () => {
    const b = benchmarkExperiment([
      exp("e-new", "2026-09-26", ["universal:member_257"], 1),
      exp("e-prod", "2026-09-25", ["production", "universal:member_291"], 9),
      exp("e-old", "2026-09-20", ["production", "universal:member_257"]),
    ]);
    expect(b?.expId).toBe("e-prod");
    expect(b?.nTiles).toBe(9);
    expect([...(b?.bySpec.keys() ?? [])]).toEqual(["production", "universal:member_291"]);
    expect(b?.bySpec.get("universal:member_257")).toBeUndefined();
    expect(b?.bySpec.get("universal:member_291")).toMatchObject({ holeMean: 11, holeMax: 21 });
  });
  it("falls back to the newest experiment, and to nothing", () => {
    expect(benchmarkExperiment([exp("a", "2026-09-01", ["universal:member_257"]), exp("b", "2026-09-02", ["universal:member_258"])])?.expId).toBe("b");
    expect(benchmarkExperiment([])).toBeNull();
    expect(benchmarkExperiment(undefined)).toBeNull();
  });
  it("scores the experiment the user picked; an unknown pick falls back to the default", () => {
    const exps = [exp("e-new", "2026-09-26", ["universal:member_257"], 1), exp("e-prod", "2026-09-25", ["production", "universal:member_291"], 9)];
    expect(benchmarkExperiment(exps, "e-new")?.expId).toBe("e-new");
    expect(benchmarkExperiment(exps, "e-new")?.bySpec.get("production")).toBeUndefined();
    expect(benchmarkExperiment(exps, "gone")?.expId).toBe("e-prod");
    expect(benchmarkExperiment(exps, "")?.expId).toBe("e-prod");
  });
  it("names the tile set by the experiment label, else its tile count", () => {
    expect(benchmarkExperiment([exp("e", "2026-09-25", ["production"], 9)])?.tileSet).toBe("9 real tiles");
    expect(benchmarkExperiment([exp("e", "2026-09-25", ["production"], 1)])?.tileSet).toBe("1 real tile");
  });
});

describe("the Train tab's helpers", () => {
  it("names the count in the submit button", () => {
    expect(submitLabel("add", 4)).toBe("Submit 4 models to SLURM");
    expect(submitLabel("add", 1)).toBe("Submit 1 model to SLURM");
    expect(submitLabel("fork", 2)).toBe("Submit 2 forks to SLURM");
    expect(submitLabel("continue", 3)).toBe("Continue 3 models on SLURM");
    expect(submitLabel("continue", 0)).toBe("Continue models on SLURM");
  });

  it("reads the running training batches from the live SLURM rows, with their models", () => {
    const b = runningBatches(
      [{ jobid: "48107719", state: "RUNNING", step_id: "ensemble_train", progress_step: 10650, progress_total: 70000, time: "1:02:00", time_limit: "3:00:00" },
        { jobid: "5", state: "RUNNING", step_id: "synthetic_generate" }],
      [{ jobid: "48107719", mode: "add", member_names: ["member_199", "member_200", "member_201", "member_202"] }],
    );
    expect(b).toEqual([{ jobid: "48107719", state: "RUNNING", members: ["member_199", "member_200", "member_201", "member_202"],
      text: "Job 48107719 · models 199–202 · running · step 10,650 / 70,000 (15%) · 1:02:00 of 3:00:00" }]);
    expect(runningBatches([{ jobid: "7", state: "PENDING", step_id: "ensemble_train", reason: "Priority" }], [])[0].text)
      .toBe("Job 7 · pending (Priority)");
  });

  it("lists the forward-model values the batch takes from System › Config", () => {
    const facts = forwardModelFacts({ psf_warp_prob: 1, psf_warp_alpha_max: 5, psf_warp_sigma: 3, saturation_mask_prob: 0.5, lr_peak: 2e-4 });
    expect(facts.map((f) => [f.label, f.value, f.unit ?? null])).toEqual([
      ["PSF warp probability", "1", null], ["PSF warp α max", "5", null], ["PSF warp σ", "3", "HR px"], ["Saturation mask probability", "0.5", null],
    ]);
    expect(lrScheduleText({ lr_peak: 0.0002, lr_final: 1e-6, lr_warmup_steps: 2000, plateau_lr_enabled: false }))
      .toBe("LR warmup 2,000 steps to 2e-4, then cosine to 1e-6; plateau guard off");
    expect(lrScheduleText({})).toBeNull();
  });

  it("counts the Config knobs a step reads that differ from their defaults", () => {
    const payload = {
      config: { a: 1, b: "x", c: 0.30000000000000004, d: 5 }, defaults: { a: 2, b: "x", c: 0.3, d: 5 },
      used_by: { a: ["ensemble_train"], b: ["ensemble_train"], c: ["ensemble_train"], d: ["generate"] },
    };
    expect(changedConfigKnobs(payload, "ensemble_train")).toEqual(["a"]);
    expect(changedConfigKnobs({ ...payload, config: { ...payload.config, d: 6 } }, "ensemble_train")).toEqual(["a"]);
    expect(changedConfigKnobs(payload, "ensemble_train", { except: ["a"] })).toEqual([]);
    expect(changedConfigKnobs(null, "ensemble_train")).toEqual([]);
  });
});

describe("restoring an archived model", () => {
  it("says what the registry lists it as again", () => {
    expect(restoreText({ class: "universal" })).toBe("Unzips the archive and registers it as a universal model again.");
    expect(restoreText({})).toBe("Unzips the archive and registers the model as active again.");
  });
});
