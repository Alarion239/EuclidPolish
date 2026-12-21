/* The one place that names a model.
 *
 *   modelName("universal:member_279")                    "EuclidPOLISH 279"
 *   modelName("milestone:member_257@200000")             "EuclidPOLISH 257 at 200k steps"
 *   modelName("milestone:member_257@200000", "short")    "257 @ 200k"
 *   modelName("production", "long", { production: id })  the name of model `id`
 *
 * Production is a badge beside the name, never a name. A spec it does not
 * know comes back unchanged. Pure; keep the raw spec in `title` and in CSV. */

export type ModelNameStyle = "long" | "short";

export type ModelNameContext = {
  /** What `production` resolved to: a spec, `member_279` or a number. */
  production?: string | number | null;
  /** The step a model was trained to (a milestone's spec carries its own). */
  step?: number | null;
  /** A model of the published recipe (POLISH), not EuclidPOLISH. */
  polish?: boolean;
};

/** 200000 → "200k", 1005000 → "1.005M", 500 → "500". Never rounded: two
 *  milestones must not get one name. */
export function stepText(step: number): string {
  if (step >= 1e6) return `${step / 1e6}M`;
  return step >= 1000 ? `${step / 1000}k` : String(step);
}

/* `universal:member_211`, `universal:211`, `member:member_196`, `member_196`,
   each with an optional `·psnr` tag; `milestone:member_257@200000`. */
const MODEL = /^(?:(?:universal|member):(?:member_)?|member_)(\d+)(?:·\w+)?$/;
const MILESTONE = /^milestone:(?:member_)?(\d+)@(\d+)$/;

/** The number and, for a milestone, the step a spec names (null for no model). */
export function modelOfSpec(spec: string): { number: number; step: number | null } | null {
  const milestone = MILESTONE.exec(spec);
  if (milestone) return { number: Number(milestone[1]), step: Number(milestone[2]) };
  const model = MODEL.exec(spec);
  return model ? { number: Number(model[1]), step: null } : null;
}

export function modelName(spec: string, style: ModelNameStyle = "long", context: ModelNameContext = {}): string {
  if (spec === "production") {
    const id = context.production;
    if (id == null || id === "") return spec;
    const resolved = /^\d+$/.test(String(id)) ? `member_${id}` : String(id);
    return modelOfSpec(resolved) ? modelName(resolved, style, { step: context.step, polish: context.polish }) : spec;
  }
  const model = modelOfSpec(spec);
  if (!model) return spec;
  const family = context.polish ? "POLISH " : style === "long" ? "EuclidPOLISH " : "";
  const step = model.step ?? context.step;
  const at = step == null ? "" : style === "long" ? ` at ${stepText(step)} steps` : ` @ ${stepText(step)}`;
  return `${family}${model.number}${at}`;
}
