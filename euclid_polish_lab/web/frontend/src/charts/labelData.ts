/* Whether a box of a plot, in canvas px, holds data: a bar of a histogram, a
   point of a scatter or a stretch of a line. In-plot labels keep off them. */
import type { Layout } from "./layout";
import type { Series } from "./types";

type Box = { x: number; y: number; w: number; h: number };
type Segment = [number, number, number, number];

/** Does the segment cross the box (Liang-Barsky)? */
function crosses([x0, y0, x1, y1]: Segment, b: Box): boolean {
  const dx = x1 - x0, dy = y1 - y0;
  let lo = 0, hi = 1;
  for (const [p, q] of [[-dx, x0 - b.x], [dx, b.x + b.w - x0], [-dy, y0 - b.y], [dy, b.y + b.h - y0]]) {
    if (p === 0) { if (q < 0) return false; continue; }
    if (p < 0) lo = Math.max(lo, q / p); else hi = Math.min(hi, q / p);
    if (lo > hi) return false;
  }
  return true;
}

export function dataUnder(L: Layout, series: Series[]): (box: Box) => boolean {
  const segments: Segment[] = [];
  const bars: Box[] = [];
  const floor = L.y.domain[0];
  const baseline = L.y.toPx(L.y.scale === "log" ? floor : Math.max(0, floor));
  for (const s of series) {
    let last: [number, number] | null = null;
    s.x.forEach((x, i) => {
      const y = s.y[i];
      const X = L.x.toPx(x), Y = y == null ? NaN : L.y.toPx(y);
      if (!Number.isFinite(X) || !Number.isFinite(Y)) { last = null; return; }
      if (s.mode === "histogram") {
        // the bar edges of paintSeries: half way to the neighbors
        const left = L.x.toPx(i > 0 ? (s.x[i - 1] + x) / 2 : x - ((s.x[i + 1] ?? L.x.domain[1]) - x) / 2);
        const right = L.x.toPx(i < s.x.length - 1 ? (x + s.x[i + 1]) / 2 : x + (x - (s.x[i - 1] ?? L.x.domain[0])) / 2);
        if (Number.isFinite(left) && Number.isFinite(right) && baseline > Y) {
          bars.push({ x: left, y: Y, w: right - left, h: baseline - Y });
        }
        return;
      }
      const joined: [number, number] = s.mode === "scatter" || !last ? [X, Y] : last;
      segments.push([joined[0], joined[1], X, Y]);
      last = [X, Y];
    });
  }
  return (b) => bars.some((r) => r.x < b.x + b.w && b.x < r.x + r.w && r.y < b.y + b.h && b.y < r.y + r.h)
    || segments.some((s) => crosses(s, b));
}
