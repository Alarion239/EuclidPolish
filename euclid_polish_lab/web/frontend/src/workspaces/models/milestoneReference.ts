/* How a JWST comparison names what it was measured against. A report calls its
   reference `production`, and that is whatever was production then: the word
   alone is used only when it is today's. No React, no DOM. */
import { modelName } from "../shared/modelName";

/** `resolution.<band>.reference` of the milestones payload. */
export type Reference = { model_id: string | null; measured_on: string | null };

export type ReferenceName = {
  /** In a sentence: "EuclidPOLISH 238 (production on 2026-10-29)". */
  long: string;
  /** After "vs" in a column header: "238". */
  column: string;
  /** In a chart legend: "238 (production 2026-10-29)". */
  legend: string;
  /** For a header's tooltip. */
  title: string;
  /** Its model, when a stored file names it. */
  model: string | null;
};

export function referenceName(ref: Reference | null | undefined, production: string | null): ReferenceName {
  const model = ref?.model_id ?? null;
  const day = ref?.measured_on ?? "an unknown date";
  if (model && model === production) {
    return { model, long: `production (${modelName(model)})`, column: "production", legend: "production",
      title: `against ${modelName(model)}, the production model` };
  }
  if (model) {
    return { model, long: `${modelName(model)} (production on ${day})`, column: modelName(model, "short"),
      legend: `${modelName(model, "short")} (production ${day})`,
      title: `against ${modelName(model)}, production when it was measured (${day})` };
  }
  const then = `the production of ${day}`;
  return { model: null, long: then, column: then, legend: then, title: `against ${then}: no file says which model that was` };
}
