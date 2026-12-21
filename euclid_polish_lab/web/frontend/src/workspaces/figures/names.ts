/* How the Figures pages name a model (workspaces/shared/modelName.ts): a
 * milestone is compact ("257 @ 4M"), any other model whole, and production is
 * named by the model behind it, never by the role alone. */
import { modelName, modelOfSpec } from "../shared/modelName";

/** "EuclidPOLISH 279", "257 @ 4M"; a spec that names no model is unchanged. */
export function compactName(spec: string): string {
  return modelName(spec, modelOfSpec(spec)?.step != null ? "short" : "long");
}

/** The number of the model a catalog or render label names ("Production ·
 *  Universal 279" → "279"), or one of the labels it reads ("279·psnr"). */
function labelledNumber(label?: string | null, reads?: readonly string[] | null): string | null {
  const read = reads?.length === 1 ? /^(\d+)(?:·|$)/.exec(reads[0]) : null;
  return read?.[1] ?? /(?:Universal|EuclidPOLISH) (\d+)/.exec(label ?? "")?.[1] ?? null;
}

/** The name of a catalog spec. `production` is the model behind it (from the
 *  row's `members` or label); unknown specs keep the catalog's label. */
export function namedModel(spec: string, label?: string | null, reads?: readonly string[] | null): string {
  if (spec === "production") {
    const n = labelledNumber(label, reads);
    return n ? compactName(`member_${n}`) : label || spec;
  }
  return modelOfSpec(spec) ? compactName(spec) : label || spec;
}
