/* The Scores plot: ∫PSNR by training time or by training length, one labeled
   dot per model in that model's color, production as a line. */
import { useMemo } from "react";
import Plot, { modelColor, type Guide, type Series } from "../../../charts/Plot";
import { C } from "../../../colors";
import { openInspector } from "../../../app/inspector";
import { logTicks, paddedDomain } from "../../../ticks";
import { Caption, EmptyState, Segmented, Toolbar, ToolbarGroup } from "../../../ui";
import { modelName } from "../../shared/modelName";
import {
  METRICS, X_AXES, depthLabel, hoursText, lengthLines, logDomain, nearestPoint, stepsShort, timePoints, type Metric, type ModelPoint,
  type ShapedRow, type XAxis,
} from "../universal";

export function ScoresPlot({ rows, ids, prodName, prodValue, x, onX, metric, onMetric }: {
  rows: readonly ShapedRow[]; ids: readonly string[]; prodName: string | null; prodValue: number | null;
  x: XAxis; onX: (x: XAxis) => void; metric: Metric; onMetric: (m: Metric) => void;
}) {
  const axis = (METRICS.find((m) => m.value === metric) ?? METRICS[0]).axis;
  const label = (METRICS.find((m) => m.value === metric) ?? METRICS[0]).label;
  const prodText = prodName ? modelName(prodName, "short") : null;
  const plot = useMemo(() => {
    const series: Series[] = [];
    const drawn: ModelPoint[] = [];
    let missing: { unscored: string[]; unplaced: string[] };
    const point = (p: ModelPoint) => {
      series.push({ x: [p.x], y: [p.y], mode: "scatter", marker: p.mig ? "ring" : "filled", color: modelColor(p.name, ids), width: 3,
        alpha: p.stale ? 0.35 : undefined, name: p.label, key: p.name,
        pointLabels: [`${p.num}${p.name === prodName ? " · production" : ""}`] });
      drawn.push(p);
    };
    if (x === "time") {
      const t = timePoints(rows);
      missing = { unscored: t.unscored, unplaced: t.untimed };
      t.points.forEach(point);
    } else {
      missing = { unscored: rows.filter((r) => r.value == null).map((r) => r.num),
        unplaced: rows.filter((r) => r.value != null && r.stepsDone == null).map((r) => r.num) };
      for (const l of lengthLines(rows)) {
        if (l.points.length > 1) {
          series.push({ x: l.points.map((p) => p.x), y: l.points.map((p) => p.y), color: C.muted, width: 1.4, alpha: 0.7,
            name: depthLabel(l.depth), key: l.key });
        }
        l.points.forEach(point);
      }
    }
    const guides: Guide[] = prodValue == null ? [] : [{ axis: "y", v: prodValue, dash: [6, 3], width: 1.4,
      color: prodName ? modelColor(prodName, ids) : C.muted, label: prodText ? `production (${prodText})` : "production" }];
    const xDomain = logDomain(drawn.map((p) => p.x), x === "time" ? [0.1, 100] : [1e4, 1e7]);
    const yDomain = paddedDomain([...drawn.map((p) => p.y), ...guides.map((g) => g.v)], { pad: 0.1, minSpan: 0.2 });
    return { series, drawn, guides, xDomain, yDomain, missing };
  }, [rows, ids, x, prodName, prodValue, prodText]);

  const { unscored, unplaced } = plot.missing;
  return (
    <section className="mdl-stack mdl-stack--tight" aria-labelledby="scores-plot-title">
      <div className="mdl-row">
        <h2 id="scores-plot-title" className="mdl-h2">{x === "time" ? "By training time" : "By training length"}</h2>
        <Toolbar label="Scores plot" plain>
          <ToolbarGroup label="X axis">
            <Segmented<XAxis> size="sm" aria-label="X axis" value={x} onChange={onX} options={[...X_AXES]} />
          </ToolbarGroup>
          <ToolbarGroup label="Metric">
            <Segmented<Metric> size="sm" aria-label="Metric" value={metric} onChange={onMetric}
              options={METRICS.map((m) => ({ value: m.value, label: m.label }))} />
          </ToolbarGroup>
        </Toolbar>
      </div>
      {plot.drawn.length ? (
        <Plot xScale="log" xDomain={plot.xDomain} xTicks={logTicks(plot.xDomain)} yDomain={plot.yDomain}
          xLabel={x === "time" ? "training time [h]" : "training steps"} yLabel={axis} series={plot.series} guides={plot.guides}
          aspect={0.34} onPlotClick={(at) => {
            const hit = nearestPoint(plot.drawn, at, plot.xDomain, plot.yDomain, true);
            if (hit) openInspector({ kind: "member", id: hit.name });
          }}
          xFormat={(v) => (x === "time" ? hoursText(v) : stepsShort(v))} yFormat={(v) => v.toFixed(2)}
          exportName={x === "time" ? "universal-by-time" : "universal-by-steps"}
          aria-label={`${label} by training ${x === "time" ? "time" : "steps"}`} />
      ) : <EmptyState compact icon="activity" title="Nothing to draw yet">Score the models on the test fields to place them.</EmptyState>}
      {(plot.drawn.length > 0 || unscored.length > 0 || unplaced.length > 0) && (
        <Caption>
          {plot.drawn.length > 0 && <>A dot opens its model; a ring was trained on a MIG slice of gpu_test; a faded dot is a stale
            score, drawn where it was made.{x === "steps" ? " A line joins the models of one depth." : ""}{" "}</>}
          {unscored.length > 0 && `Not drawn: ${unscored.join(", ")} (no score). `}
          {unplaced.length > 0 && `Not drawn: ${unplaced.join(", ")} (${x === "time" ? "no training time" : "no step count"}).`}
        </Caption>
      )}
    </section>
  );
}
