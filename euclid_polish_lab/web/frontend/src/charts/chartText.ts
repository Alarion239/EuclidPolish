/* Text on the canvas. Ticks are 12 px sans (Plex Sans figures are tabular and
   its zero is plain). A power of ten arrives as Unicode superscripts
   ("10⁻³", `format.ts`); it is drawn as "10" plus a smaller raised exponent,
   which stays legible on a 1x screen. */
import type { Fonts } from "./canvasEnv";

export const TICK_PX = 12;
const EXP_PX = 9;
export const LABEL_PX = 11;

export const tickFont = (f: Fonts) => `${TICK_PX}px ${f.sans}`;

type Measure = (text: string, font: string) => number;
type Run = { text: string; raised: boolean };

const PLAIN: Record<string, string> = {
  "⁻": "−", "⁺": "+", "⁰": "0", "¹": "1", "²": "2", "³": "3", "⁴": "4",
  "⁵": "5", "⁶": "6", "⁷": "7", "⁸": "8", "⁹": "9",
};

/** The label as runs: an exponent after "10" is a raised run of plain digits
 *  (a unit such as "e⁻" is left as it is). */
export function powerRuns(label: string): Run[] {
  const out: Run[] = [];
  let from = 0;
  for (const m of label.matchAll(/(?<=10)[⁻⁺]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+/g)) {
    out.push({ text: label.slice(from, m.index), raised: false });
    out.push({ text: [...m[0]].map((c) => PLAIN[c]).join(""), raised: true });
    from = m.index + m[0].length;
  }
  if (from < label.length || !out.length) out.push({ text: label.slice(from), raised: false });
  return out;
}

const fontOf = (run: Run, f: Fonts) => (run.raised ? `${EXP_PX}px ${f.sans}` : tickFont(f));

export function tickWidth(measure: Measure, label: string, f: Fonts): number {
  return powerRuns(label).reduce((w, r) => w + measure(r.text, fontOf(r, f)), 0);
}

/** Draw one tick label: `x` per `align`; `y` is its top or its middle. */
export function drawTick(ctx: CanvasRenderingContext2D, label: string, x: number, y: number,
  align: "left" | "center" | "right", baseline: "top" | "middle", f: Fonts) {
  const runs = powerRuns(label);
  const widths = runs.map((r) => { ctx.font = fontOf(r, f); return ctx.measureText(r.text).width; });
  const total = widths.reduce((a, b) => a + b, 0);
  let at = align === "left" ? x : align === "right" ? x - total : x - total / 2;
  ctx.textAlign = "left";
  ctx.textBaseline = baseline;
  const lift = baseline === "top" ? -2 : -4;
  runs.forEach((r, i) => {
    ctx.font = fontOf(r, f);
    ctx.fillText(r.text, at, r.raised ? y + lift : y);
    at += widths[i];
  });
}
