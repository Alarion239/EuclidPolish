/* One comparison, the answer first: the sentence (and, when production has
 * moved on since it ran, the way to score today's model on the same tiles),
 * what was skipped or failed, the pivot table of one metric (models ×
 * VIS / Y / J / H, the long form as CSV), the viewer, the band chart and the
 * run details. */
import { formatDateTime, formatDuration } from "../../../format";
import { openInspector } from "../../../app/inspector";
import {
  Badge, Button, Callout, Caption, DefList, Details, Select, Toolbar, ToolbarGroup, ToolbarSpacer, downloadText,
} from "../../../ui";
import { Term } from "../../../ui/Term";
import type { ExperimentRecord } from "../results/api";
import { CHART_METRICS, METRIC_BY_KEY, recordSpecs, specWords, type MetricKey } from "../results/model";
import { runModelName } from "../results/names";
import { CompareViewer } from "./CompareViewer";
import { longCsv } from "./model";
import { BandStrip, CompareSentence, PivotTable, useSpecColors } from "./parts";

/** The metrics the pivot offers (the chart metrics; counts stay in the CSV). */
export const PIVOT_METRICS: MetricKey[] = CHART_METRICS;

/** The glossary word a metric is about, beside the direction of "better". */
const METRIC_TERM: Partial<Record<MetricKey, "holes" | "flux-r">> = {
  hole_pct: "holes", hole_pct_100sigma: "holes", median_R: "flux-r", pct_R_lt_0p8: "flux-r", pct_R_lt_0p5: "flux-r",
};

function Problems({ record }: { record: ExperimentRecord }) {
  const errors = Object.entries(record.errors ?? {});
  const skipped = Object.entries(record.skipped ?? {});
  return (
    <>
      {!!skipped.length && (
        <Callout tone="warn" title={`${skipped.length} model${skipped.length === 1 ? "" : "s"} skipped`}>
          {skipped.map(([s, why]) => <div key={s} title={s}>{specWords(s)}: {why}</div>)}
        </Callout>
      )}
      {!!errors.length && (
        <Callout tone="bad" title={`${errors.length} error${errors.length === 1 ? "" : "s"}`}>
          {errors.slice(0, 5).map(([k, v]) => <div key={k} className="res-note"><code className="mono">{k}</code>: {v}</div>)}
          {errors.length > 5 && <div className="muted">… {errors.length - 5} more</div>}
        </Callout>
      )}
    </>
  );
}

export function Comparison({ record, scope, setScope, metric, setMetric, onDefs, productionNow, onSameTiles }: {
  record: ExperimentRecord; scope: string; setScope: (s: string) => void; metric: MetricKey; setMetric: (m: MetricKey) => void;
  /** Opens the one metric-definitions popover (the head's). */
  onDefs: () => void;
  /** The name of today's production model (null while unknown). */
  productionNow: string | null;
  /** A new comparison of production on this run's tiles. */
  onSameTiles: () => void;
}) {
  const specs = recordSpecs(record);
  const tiles = record.tiles ?? [];
  const colors = useSpecColors(record);
  const counts = record.counts ?? {};
  const def = METRIC_BY_KEY[metric];
  const term = METRIC_TERM[metric];
  const earlier = record.resolved?.production?.current_production === false;
  const exportCsv = () => downloadText(`comparison-${record.id}-${scope.replace("/", "_")}.csv`, longCsv(record, scope), "text/csv;charset=utf-8");
  return (
    <>
      <CompareSentence record={record} scope={scope} />
      {earlier && (
        <Callout tone="warn" dense className="sky-callout"
          action={<Button size="sm" onClick={onSameTiles}>Compare {productionNow ?? "production"} on the same tiles…</Button>}>
          {productionNow ? `Production is now ${productionNow}` : "Production has changed"}; this run scored an earlier model.
        </Callout>
      )}
      {record.status === "running" && (
        <Callout tone="info" title="Running">
          {record.duration_s != null ? `${formatDuration(record.duration_s)} so far. ` : ""}Results appear here as each tile finishes.
        </Callout>
      )}
      <Problems record={record} />
      <section className="cmp-metric" aria-label="Metric per model and band">
        <Toolbar label="Metric" plain>
          <ToolbarGroup label="Metric" hideLabel>
            <Select size="sm" value={metric} onChange={(v) => setMetric(v as MetricKey)} aria-label="Metric"
              options={PIVOT_METRICS.map((k) => ({ value: k, label: METRIC_BY_KEY[k].label }))} />
          </ToolbarGroup>
          <span className="cmp-metric__hint">
            {term && <><Term id={term} />. </>}
            {def?.better === "lower" ? "Lower is better." : def?.better === "higher" ? "Higher is better." : def?.better === "one" ? "1 is ideal." : ""}
          </span>
          <Button size="sm" variant="ghost" icon="help" onClick={onDefs}>What it measures</Button>
          <ToolbarSpacer />
          <Button size="sm" variant="ghost" icon="download" onClick={exportCsv}>CSV, every metric</Button>
        </Toolbar>
        <PivotTable record={record} scope={scope} metric={metric} colors={colors} />
        <Caption>
          {scope === "pooled" ? `Pooled over the ${tiles.length === 1 ? "tile" : `${tiles.length} tiles`}` : `On ${scope}`}
          {specs.length > 1 ? "; the best value per band is bold." : "."}
          {scope === "pooled" && tiles.length > 1 ? " Pick one tile in the scope to see it alone." : ""}
        </Caption>
      </section>
      <CompareViewer record={record} scope={scope} specs={specs} />
      <BandStrip record={record} scope={scope} metric={metric} colors={colors} />
      <Details summary="Run details">
        <DefList dense items={[
          ["id", <code className="mono">{record.id}</code>],
          ["created", record.created ? formatDateTime(record.created) : "—"],
          record.duration_s != null ? ["duration", formatDuration(record.duration_s)] : null,
          ["tiles", <span className="res-chips">{tiles.map((t) => (
            <Button key={t} size="sm" variant="ghost" onClick={() => setScope(t)}><span className="mono">{t}</span></Button>
          ))}</span>],
          ["models", <span className="res-chips">{specs.map((s) => <Badge key={s} size="sm" title={s}>{runModelName(record, s).text}</Badge>)}</span>],
          ["network SRs", `${counts.members_computed ?? 0} computed, ${counts.members_reused ?? 0} reused${counts.members_not_cached ? `, ${counts.members_not_cached} not cached` : ""}`],
          ["outputs", `${counts.outputs_computed ?? 0} computed, ${counts.outputs_reused ?? 0} reused`],
          tiles.length === 1 ? ["tile card", <Button size="sm" variant="ghost" onClick={() => openInspector({ kind: "tile", id: tiles[0] })}>Open</Button>] : null,
        ]} />
      </Details>
    </>
  );
}
