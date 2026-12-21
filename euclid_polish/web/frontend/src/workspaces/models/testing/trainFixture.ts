/* What the server says about the Train form: some fields of the ensemble_train
   step (GET /api/fasrc/steps/status) and the two recipes
   (GET /ensemble/train/recipes.json), cut down to the cases the form tells
   apart. */
import type { SettingField, TrainSchema } from "../trainModel";

const field = (name: string, type: SettingField["type"], group: string, p: Partial<SettingField> = {}): SettingField => ({
  name, type, group, default: type === "bool" ? false : null, unset: type === "bool" ? "0" : "", help: `What ${name} does.`, kept: true, run_wide: false, list: false, ...p,
});

export const TRAIN_FIELDS: SettingField[] = [
  field("num_res_blocks", "int", "network", { unset: "32" }),
  field("asinh_knee", "float", "network"),
  field("asinh_knees", "str", "network", { list: true }),
  field("output_knee", "float", "network"),
  field("learn_output_knee", "bool", "network"),
  field("icnr", "bool", "network"),
  field("loss", "choice", "loss", { choices: ["l1", "l2"] }),
  field("loss_floor", "float", "loss"),
  field("isotropy_penalty", "float", "penalties", { unset: "0" }),
  field("isotropy_scales", "str", "penalties", { list: true, unset: "64:3:21:1" }),
  field("forward_onthefly", "bool", "observation", { kept: false }),
  field("blank_pixels", "choice", "observation", { choices: ["dr1", "dr1_light2", "off"], unset: "dr1_light2" }),
  field("hr_crop_size", "int", "scene", { kept: false, unset: "256" }),
  field("smooth_light_prob", "float", "scene", { unset: "0" }),
  field("steps", "int", "schedule", { kept: false, default: 100000, unset: "100000" }),
  field("batch_size", "int", "schedule", { kept: false, unset: "4" }),
  field("milestones", "str", "schedule", { kept: false, run_wide: true, list: true }),
  field("plateau_rollback_min_gap", "float", "schedule", { kept: false, run_wide: true, unset: "0.2" }),
  field("plateau_lr_recovery", "bool", "schedule", { kept: false, run_wide: true, default: true, unset: "1" }),
  field("xla", "bool", "execution"),
];

const DATA = { forward_onthefly: "1", blank_pixels: "dr1_light2", hr_crop_size: "256", smooth_light_prob: "0", batch_size: "4", milestones: "", plateau_rollback_min_gap: "0.2", plateau_lr_recovery: "1" };

export const TRAIN_RECIPES: TrainSchema["recipes"] = {
  POLISH: {
    settings: ["num_res_blocks", "asinh_knee", "icnr", "loss"], fixed: {},
    values: { ...DATA, num_res_blocks: "32", asinh_knee: "", icnr: "1", loss: "l1", steps: "100000", xla: "0" },
  },
  EuclidPOLISH: {
    settings: ["num_res_blocks", "asinh_knees", "output_knee", "icnr", "loss_floor", "isotropy_penalty", "isotropy_scales"],
    fixed: { learn_output_knee: true, loss: "l2" },
    values: { ...DATA, num_res_blocks: "16", asinh_knees: "0.001,0.1,10,1000", output_knee: "0.1", icnr: "1", loss_floor: "1",
      isotropy_penalty: "0.5", isotropy_scales: "128:2:3:1,128:48:64:1", steps: "900000", xla: "1" },
  },
};

export const TRAIN_SCHEMA: TrainSchema = { fields: TRAIN_FIELDS, recipes: TRAIN_RECIPES };
