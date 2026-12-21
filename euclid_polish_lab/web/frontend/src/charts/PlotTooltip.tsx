/* The hover / keyboard readout of a Plot, and where it sits. */
import type { CSSProperties } from "react";
import { formatValue, seriesName, type Hit, type Readout } from "./plotModel";
import type { Heat, PlotProps } from "./types";

/* Largest k with edges[k] <= v (edges strictly increasing); -1 if out of range. */
export function binOf(edges: number[], v: number): number {
  if (!(v >= edges[0]) || !(v <= edges[edges.length - 1])) return -1;
  let lo = 0, hi = edges.length - 1;
  while (lo < hi - 1) { const mid = (lo + hi) >> 1; if (edges[mid] <= v) lo = mid; else hi = mid; }
  return lo;
}

export function heatAt(heat: Heat, x: number, y: number) {
  const i = binOf(heat.xEdges, x), j = binOf(heat.yEdges, y);
  if (i < 0 || j < 0) return null;
  const z = heat.z[i]?.[j];
  if (z == null || !Number.isFinite(z)) return null;
  return { i, j, z, x0: heat.xEdges[i], x1: heat.xEdges[i + 1], y0: heat.yEdges[j], y1: heat.yEdges[j + 1] };
}

/** Keep the tooltip inside the plot: it sits above-right of the point, flips
 *  left near the right edge and below the point near the top edge. */
function tipPosition(pt: { x: number; y: number }, W: number, H: number): CSSProperties {
  const right = pt.x > W * 0.6, below = pt.y < H * 0.35;
  return {
    left: right ? undefined : pt.x + 14, right: right ? W - pt.x + 14 : undefined,
    top: below ? pt.y + 14 : undefined, bottom: below ? undefined : H - pt.y + 14,
  };
}

export function PlotTooltip({ p, at, W, H, hit, heatCell, readout, cursorX, fx, fy }: {
  p: PlotProps; at: { x: number; y: number }; W: number; H: number; hit: Hit | null;
  heatCell: ReturnType<typeof heatAt>; readout: { rows: Readout[]; more: number }; cursorX: number | null;
  fx: (v: number) => string; fy: (v: number) => string;
}) {
  return (
    <div className="plot__tooltip" aria-hidden="true"
      style={tipPosition(at, W, H)}>
      {heatCell && !hit ? (
        <>
          <div className="plot__tip-head">{fx(heatCell.x0)}–{fx(heatCell.x1)} × {fy(heatCell.y0)}–{fy(heatCell.y1)}</div>
          <div className="plot__tip-row"><span>{p.heat?.colorLabel ?? "count"}</span><b>{formatValue(heatCell.z)}</b></div>
        </>
      ) : hit && p.series[hit.series]?.mode === "scatter" ? (
        <>
          <div className="plot__tip-head">
            {[p.series[hit.series].pointLabels?.[hit.index], seriesName(p.series[hit.series], hit.series)]
              .filter(Boolean).join(" · ")}
          </div>
          <ul className="plot__tip-list">
            <li data-nearest="true"><span className="plot__tip-sw" style={{ background: p.series[hit.series].color }} />
              <span>x {fx(hit.x)}</span><b>y {fy(hit.y)}</b></li>
          </ul>
        </>
      ) : (
        <>
          <div className="plot__tip-head">{p.xLabel ? `${p.xLabel} ` : "x "}{fx(hit?.x ?? cursorX ?? 0)}</div>
          <ul className="plot__tip-list">
            {readout.rows.map((r) => (
              <li key={r.series} data-nearest={hit?.series === r.series || undefined}>
                <span className="plot__tip-sw" style={{ background: p.series[r.series].color }} />
                <span className="plot__tip-name">{seriesName(p.series[r.series], r.series)}</span>
                <b>{fy(r.y)}</b>
              </li>
            ))}
          </ul>
          {readout.more > 0 && <div className="plot__tip-more">+{readout.more} more</div>}
        </>
      )}
    </div>
  );
}
