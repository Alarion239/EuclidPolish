/* How the Sky pages name a model: `modelName` for every spec that is one
 * network, plain words for the older specs, and, for a comparison, the name
 * its record gives each spec. A record's `production` is the model it ran:
 * "production then" once production has moved on. Pure. */
import { modelName, modelOfSpec, type ModelNameStyle } from "../../shared/modelName";
import type { ExperimentRecord, ExperimentSummary, ModelSpecRow } from "./api";

/** A spec in words; `production` stays "production" (nothing says which
 *  model it is here). */
export function specName(spec: string, style: ModelNameStyle = "long"): string {
  if (spec === "mean") return "member mean";
  if (spec === "rbf") return "RBF combiner";
  if (spec.startsWith("gate:")) return `gate ${spec.slice("gate:".length)}`;
  return modelName(spec, style);
}

/** A server label in the console's words: "Production · Universal 257" →
 *  "EuclidPOLISH 257"; "universal model 279" → "EuclidPOLISH 279". */
export function plainModelWords(text: string): string {
  return text
    .replace(/^Production\s*·\s*/i, "")
    .replace(/\buniversal model\b(?! \d)/gi, "model")
    .replace(/\b[Uu]niversal (?:model )?(\d+)/g, "EuclidPOLISH $1")
    .replace(/\b[Mm]ilestone (\d+) @ ([\d.]+[kM]?)\b/g, "EuclidPOLISH $1 at $2 steps");
}

export type RunRecord = Pick<ExperimentSummary, "resolved"> & Pick<ExperimentRecord, "model_labels">;

export type RunBadge = "production" | "production then" | "production at the run";

export type RunName = {
  name: string;
  /** Shown beside the name, never instead of it. */
  badge: RunBadge | null;
  /** Name and badge as plain text (CSV, titles, confirms). */
  text: string;
};

const withBadge = (name: string, badge: RunBadge | null): RunName =>
  ({ name, badge, text: badge ? `${name} (${badge})` : name });

/** The name a comparison gives one of its specs. */
export function runModelName(record: RunRecord | null | undefined, spec: string, style: ModelNameStyle = "long"): RunName {
  const resolved = record?.resolved?.[spec];
  if (spec !== "production") return withBadge(specName(spec, style), resolved?.current_production ? "production" : null);
  const label = plainModelWords(record?.model_labels?.[spec] ?? "");
  const named = resolved?.model_id
    ? modelName(resolved.model_id, style)
    : label && !/^production$/i.test(label) ? label : "";
  if (!named) return withBadge("production", null);
  const current = resolved?.current_production;
  return withBadge(named, current === true ? "production" : current === false ? "production then" : "production at the run");
}

/** The specs that run a record's models again. An earlier production is run by
 *  its model, never by today's `production`; one that names no single model
 *  cannot be run again (null, left out). */
export function rerunSpec(record: RunRecord, spec: string): string | null {
  const resolved = record.resolved?.[spec];
  if (spec !== "production" || resolved?.current_production !== false) return spec;
  return resolved.model_id && modelOfSpec(resolved.model_id) ? `universal:${resolved.model_id}` : null;
}

export function rerunSpecs(record: RunRecord, specs: readonly string[]): string[] {
  return [...new Set(specs.map((s) => rerunSpec(record, s)).filter((s): s is string => !!s))];
}

/** The model that is production now, from the model catalog; null without one. */
export function currentProductionName(
  models: readonly Pick<ModelSpecRow, "kind" | "label" | "details">[] | null | undefined, style: ModelNameStyle = "long",
): string | null {
  const row = models?.find((m) => m.kind === "production");
  if (!row) return null;
  const spec = row.details?.model_spec;
  if (typeof spec === "string" && spec) return modelName(spec, style);
  return plainModelWords(row.label) || null;
}

/** A catalog row's name: the model, with its step for a milestone. */
export function catalogName(row: Pick<ModelSpecRow, "spec" | "kind" | "label" | "details">): string {
  if (row.spec !== "production") return specName(row.spec);
  return currentProductionName([{ ...row, kind: "production" }]) ?? "production";
}

/** The name a tile card gives one of the tile's outputs: its production SR
 *  says which model made it, and whether that is still production. */
export function cardName(
  model: { label?: string | null; state?: string | null } | null | undefined, spec: string, style: ModelNameStyle = "long",
): string {
  if (spec !== "production") return specName(spec, style);
  let named = plainModelWords(model?.label ?? "").trim();
  if (!named || /^production$/i.test(named)) return "production";
  // a narrow column says "257", as for every other model
  if (style === "short") named = named.replace(/^EuclidPOLISH /, "");
  if (model?.state === "current") return `${named} (production)`;
  return model?.state === "stale" ? `${named} (production then)` : named;
}
