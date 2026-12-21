/* Theme values and text measurement the canvas needs. */
export function cssVar(name: string, fallback: string): string {
  if (typeof document === "undefined") return fallback;
  const v = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  return v || fallback;
}

export type Fonts = { sans: string };
export const fonts = (): Fonts => ({
  sans: cssVar("--font-sans", "\"IBM Plex Sans\", system-ui, sans-serif"),
});

let measureCtx: CanvasRenderingContext2D | null | undefined;
export function measurer(): (text: string, font: string) => number {
  if (measureCtx === undefined) {
    measureCtx = typeof document === "undefined" ? null : document.createElement("canvas").getContext("2d");
  }
  const ctx = measureCtx;
  if (!ctx) return (text) => text.length * 6.6;   // no canvas (tests / SSR): an estimate
  return (text, font) => { ctx.font = font; return ctx.measureText(text).width; };
}
