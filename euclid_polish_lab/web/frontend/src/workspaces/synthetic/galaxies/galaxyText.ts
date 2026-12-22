/* Synthetic › Galaxies: the tab's words and gates (pure; synthetic.test.tsx) —
   magnitude ranges at one shared precision, whether the cached Q1 brackets
   are complete enough to refit without an archive query, how the color model
   treats noise and faint galaxies, and the one caption
   under each marginal panel (what it is normalized to, which samples it
   draws), built from the payload so no number is made up. */
import { formatCount, formatNumber } from "../../../format";
import type { ColorModelMeta, ColorNoiseRemoval, FaintColors, GalaxyPayload } from "../api";

/** Magnitudes at one shared precision: integers stay "14–28", otherwise every
 *  value gets the fewest decimals (≤ 2) the least round one needs
 *  ("14.0–28.5", never "14–28.5"). */
export function magRange(...values: number[]): string {
  const need = (v: number) => (Math.abs(v - Math.round(v)) < 1e-6 ? 0 : Math.abs(v * 10 - Math.round(v * 10)) < 1e-6 ? 1 : 2);
  const digits = Math.max(...values.map(need));
  return values.map((v) => v.toFixed(digits)).join("–");
}

/** The Q1 aperture checkpoints and the Rₑ brackets are all cached, so the
 *  prior can be refitted without querying the archive. */
export function galaxyFitReady(api: Pick<GalaxyPayload, "q1_counts" | "q1_radius"> | null | undefined): boolean {
  const q1 = api?.q1_counts;
  const r = api?.q1_radius;
  if (!q1 || !r) return false;
  const done = q1.completed_queries ?? q1.query_count;
  const countsComplete = q1.complete !== false && (q1.total_queries == null || (done != null && done >= q1.total_queries));
  return countsComplete && r.complete && r.completed_queries >= r.total_queries;
}

/** How a fit treats the colors; the two settings of `POST /api/galaxy-distributions/fit`. */
export type ColorMethod = { color_noise_removal: ColorNoiseRemoval; faint_colors: FaintColors };

export const NOISE_REMOVALS: { value: ColorNoiseRemoval; label: string }[] = [
  { value: "one_gaussian", label: "One Gaussian" },
  { value: "measured_colors", label: "Measured colors" },
];
export const FAINT_COLORS: { value: FaintColors; label: string }[] = [
  { value: "deepest_rows", label: "From the deepest rows" },
  { value: "at_limit", label: "From the faint limit" },
];

/** The method of a color model; one that names none uses one Gaussian and the deepest rows. */
export function colorMethod(model?: ColorModelMeta | null): ColorMethod {
  return { color_noise_removal: model?.noise_removal ?? "one_gaussian", faint_colors: model?.faint_colors ?? "deepest_rows" };
}

const atLimit = (model: ColorModelMeta) =>
  `fainter than VIS ${formatNumber(model.faint_limit_mag, { digits: 1 })} take the colors at that magnitude`;

/** The method of the fitted color model in two sentences. */
export function colorMethodText(model: ColorModelMeta): string {
  const method = colorMethod(model);
  const removal = method.color_noise_removal === "one_gaussian" ? "one Gaussian" : "measured colors";
  const faint = method.faint_colors === "at_limit" ? `Galaxies ${atLimit(model)}` : "The faintest galaxies take their colors from the deepest rows";
  return `Noise removal of the colors: ${removal}. ${faint}.`;
}

/** The help of the color-forest diagnostic, one string per paragraph. */
export function colorModelHelp(model?: ColorModelMeta | null): string[] {
  const { color_noise_removal: removal, faint_colors: faint } = colorMethod(model);
  const oneGaussian = removal === "one_gaussian";
  const drawn = oneGaussian
    ? "the drawn row's ratio is then sampled from its Gaussian posterior with intrinsic variance = observed − noise (floored at zero)."
    : "the drawn galaxy then gets the measured color of a neighbor, picked by its maximum-likelihood weight times how well the drawn row's measurement and errors allow it.";
  const noisy = oneGaussian
    ? "Where the dashed noise curve approaches the solid observed curve, the catalog constrains only the median color relation."
    : "Where the dashed noise curve approaches the solid observed curve, some of the noise can stay in the drawn colors.";
  const beyond = model && faint === "at_limit" ? `galaxies ${atLimit(model)}` : "fainter magnitudes reuse the deepest leaves";
  return [
    `Generated colors resample real Q1 rows from the query point's forest leaves; ${drawn}`,
    `${noisy} Color rows need VIS 2FWHM S/N ≥ ${model?.vis_snr_floor ?? 5}; ${beyond}.`,
  ];
}

export type MarginalCaptions = { brightness: string; radius: string; colours: string; shape: string };

/** "5,489 galaxies in 200 test + validate scenes (36.4 arcmin²)", or null. */
function generatedText(api: GalaxyPayload): string | null {
  const s = api.sources.synthetic;
  if (!s?.available || s.rows == null) return null;
  const splits = api.training_included ? "train + test + validate" : "test + validate";
  const scenes = s.fields ? ` in ${formatCount(s.fields)} ${splits} scenes` : ` in the ${splits} scenes`;
  const area = s.area_arcmin2 ? ` (${formatNumber(s.area_arcmin2, { sig: 3 })} arcmin²)` : "";
  return `${formatCount(s.rows)} galaxies${scenes}${area}`;
}

/** The caption under each distributions panel. */
export function marginalCaptions(api: GalaxyPayload): MarginalCaptions {
  const footprint = api.q1_counts?.footprint_area_deg2;
  const q1Area = footprint != null ? ` over the ${formatNumber(footprint, { digits: 1 })} deg² deep fields` : "";
  const generated = generatedText(api);
  const measured = api.sources.synthetic?.measured_radius_rows;
  return {
    brightness: [`Q1: PHZ-weighted MER brackets${q1Area}`, generated ? `generated: ${generated}` : null,
      "per arcmin² per magnitude"].filter(Boolean).join(" · "),
    radius: [
      "Circularized Sérsic Rₑ: the Q1 brackets, the generated galaxies' requested Rₑ"
        + (measured ? ` and ${formatCount(measured)} half-light radii measured on their clean images` : ""),
      "per arcmin² per dex",
    ].join(" · "),
    colours: "Q1: raw forced-photometry colors, measurement noise included; generated: the deconvolved draws, "
      + "so their scatter sits below Q1 at fixed depth · per arcmin² per magnitude",
    shape: "Each curve integrates to one over log radius; the dashed curve is the full faint extension the generator draws",
  };
}

/** How the joint views name the model's colors: noised with the Q1
 *  flux-ratio errors (forward noised, so contour widths compare with the raw
 *  Q1 colors) or, on a cache built before that, deconvolved. */
export function modelColourWording(noise?: { applied: boolean } | null): string {
  return noise?.applied ? "colors with Q1 measurement noise" : "deconvolved colors (an older build: rebuild the plots to add Q1 noise)";
}
