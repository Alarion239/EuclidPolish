/* In-plot text painted after the series, each on a small surface-colored
   backing: band labels, guide labels and the point labels of a scatter. A
   label moves away from one already placed, or is left out when it has no
   room. Of the places left it takes the first that covers no data. */
import { LABEL_PX } from "./chartText";
import { cssVar } from "./canvasEnv";
import { dataUnder } from "./labelData";
import type { Layout } from "./layout";
import type { Band, PlotProps, Series } from "./types";

type Box = { x: number; y: number; w: number; h: number };
const H = LABEL_PX + 3;

function channels(color: string): number[] | null {
  const m = /^#([0-9a-f]{3}|[0-9a-f]{6}|[0-9a-f]{8})$/i.exec(color.trim());
  if (!m) return null;
  const h = m[1].length === 3 ? m[1].replace(/./g, "$&$&") : m[1];
  return [0, 2, 4].map((i) => parseInt(h.slice(i, i + 2), 16) / 255);
}

const luminance = (rgb: number[]) => {
  const [r, g, b] = rgb.map((c) => (c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4));
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
};

/** `color` when it reads as text on `surface` (contrast 3:1 or better, or it
 *  cannot be told), else `fallback`. */
export function legible(color: string | undefined, surface: string, fallback: string): string {
  if (!color) return fallback;
  const a = channels(color), b = channels(surface);
  if (!a || !b) return color;
  const [lo, hi] = [luminance(a), luminance(b)].sort((x, y) => x - y);
  return (hi + 0.05) / (lo + 0.05) >= 3 ? color : fallback;
}

const overlaps = (a: Box, b: Box) =>
  a.x < b.x + b.w && b.x < a.x + a.w && a.y < b.y + b.h && b.y < a.y + a.h;

export type LabelPaint = {
  sans: string; background?: string; dim?: ReadonlySet<number>;
  bandRect: (band: Band) => { a: number; b: number; x: number; y: number; w: number; h: number } | null;
  clipPlot: () => void;
};

export function paintLabels(ctx: CanvasRenderingContext2D, L: Layout, p: PlotProps, series: Series[], o: LabelPaint) {
  const { m, iw, ih } = L;
  const surface = o.background ?? cssVar("--surface-1", "#ffffff");
  const dim = cssVar("--text-dim", "#4a566a");
  const placed: Box[] = [];
  const inPlot = (b: Box) => b.x >= m.l && b.x + b.w <= m.l + iw && b.y >= m.t && b.y + b.h <= m.t + ih;
  const free = (b: Box) => inPlot(b) && !placed.some((q) => overlaps(b, q));
  const covers = dataUnder(L, series);
  const width = (text: string) => { ctx.font = `600 ${LABEL_PX}px ${o.sans}`; return ctx.measureText(text).width + 6; };
  /** Draw at the first candidate (top-left corner) with room and no data
   *  under it; else at the first of `at` with room. `more` are places tried
   *  only to keep clear of the data. */
  const place = (text: string, color: string, at: { x: number; y: number }[], alpha = 1, more: typeof at = []) => {
    const w = width(text);
    const boxes = (list: typeof at) => list.map((c) => ({ x: c.x, y: c.y, w, h: H }));
    const clear = (b: Box) => free(b) && !covers(b);
    const box = boxes([...at, ...more]).find(clear) ?? boxes(at).find(free);
    if (!box) return;
    placed.push(box);
    ctx.save(); o.clipPlot();
    ctx.globalAlpha = 0.85 * alpha;
    ctx.fillStyle = surface;
    ctx.fillRect(box.x, box.y, box.w, box.h);
    ctx.globalAlpha = alpha;
    ctx.fillStyle = color;
    ctx.font = `600 ${LABEL_PX}px ${o.sans}`;
    ctx.textAlign = "left"; ctx.textBaseline = "middle";
    ctx.fillText(text, box.x + 3, box.y + H / 2);
    ctx.restore();
  };

  for (const band of p.bands ?? []) {
    const r = band.label ? o.bandRect(band) : null;
    if (!r) continue;
    const color = legible(band.color, surface, dim);
    if (band.axis === "x") {
      const x0 = Math.max(r.x, m.l), x1 = Math.min(r.x + r.w, m.l + iw), w = width(band.label!);
      if (w <= x1 - x0) place(band.label!, color, [0, 1, 2].map((i) => ({ x: (x0 + x1 - w) / 2, y: m.t + 4 + i * H })));
    } else {
      const y0 = Math.max(r.y, m.t), y1 = Math.min(r.y + r.h, m.t + ih);
      if (H <= y1 - y0) place(band.label!, color, [{ x: m.l + 4, y: y0 + Math.min(4, y1 - y0 - H) }]);
    }
  }

  for (const g of p.guides ?? []) {
    if (!g.label) continue;
    const v = g.axis === "x" ? L.x.toPx(g.v) : L.y.toPx(g.v);
    const [lo, hi] = g.axis === "x" ? [m.l, m.l + iw] : [m.t, m.t + ih];
    if (!Number.isFinite(v) || v < lo - 0.5 || v > hi + 0.5) continue;
    const color = legible(g.color, surface, dim);
    const w = width(g.label), before = g.labelSide === "before";
    let at: { x: number; y: number }[], more: typeof at = [];
    if (g.axis === "x") {
      const sides = before ? [v - 3 - w, v + 3] : [v + 3, v - 3 - w];
      const row = (y: number) => sides.map((x) => ({ x, y }));
      at = [0, 1, 2, 3].flatMap((i) => row(m.t + 18 + i * H));
      more = Array.from({ length: Math.ceil(ih / H) }, (_, i) => row(m.t + 2 + i * H)).flat();
    } else {
      const sides = before ? [v - H - 2, v + 2] : [v + 2, v - H - 2];
      at = [m.l + 4, m.l + iw - w - 4].flatMap((x) => sides.map((y) => ({ x, y })));
    }
    place(g.label, color, at, Math.max(0.85, g.alpha ?? 1), more);
  }

  series.forEach((s, si) => {
    s.pointLabels?.forEach((label, i) => {
      const y = s.y[i];
      if (!label || y == null) return;
      const X = L.x.toPx(s.x[i]), Y = L.y.toPx(y);
      if (!Number.isFinite(X) || !Number.isFinite(Y) || X < m.l || X > m.l + iw || Y < m.t || Y > m.t + ih) return;
      const w = width(label);
      const at = [Y - H - 2, Y + 3].flatMap((top) => [X + 4, X - 4 - w].map((x) => ({ x, y: top })));
      place(label, dim, at, o.dim?.has(si) ? 0.3 : 1);
    });
  });
}
