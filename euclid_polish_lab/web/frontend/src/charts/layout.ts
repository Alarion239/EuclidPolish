/* Plot layout: margins and the two axes for a canvas of W × H px. */
import { measurer, type Fonts } from "./canvasEnv";
import { tickWidth } from "./chartText";
import { axis, type PlotGeometry } from "./plotModel";
import type { PlotProps } from "./types";

export type Layout = PlotGeometry & { W: number; H: number };

export function computeLayout(W: number, H: number, p: PlotProps, f: Fonts): Layout {
  const measure = measurer();
  const widestYTick = Math.max(0, ...(p.yTicks ?? []).map((t) => tickWidth(measure, t.label, f)));
  const lastXTickWidth = p.xTicks?.length ? tickWidth(measure, p.xTicks[p.xTicks.length - 1].label, f) : 0;
  // Tick text and axis titles have separate lanes; a heat plot reserves the
  // right margin for its colorbar.
  const m = {
    l: Math.max(p.yLabel ? 76 : 42, Math.ceil(widestYTick) + (p.yLabel ? 38 : 16)),
    r: p.heat ? 74 : Math.max(22, Math.ceil(lastXTickWidth / 2) + 7),
    t: p.title ? 30 : 12,
    b: p.xLabel ? 58 : 38,
  };
  const iw = Math.max(1, W - m.l - m.r), ih = Math.max(1, H - m.t - m.b);
  return {
    W, H, m, iw, ih,
    x: axis(p.xDomain, p.xScale ?? "linear", m.l, m.l + iw),
    y: axis(p.yDomain, p.yScale ?? "linear", m.t + ih, m.t),
  };
}
