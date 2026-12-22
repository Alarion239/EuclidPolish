/* Sky › Compare: which model is safest on real bright objects? Models on
 * real tiles, no truth: holes, enclosed flux and total flux against the LR,
 * with JWST where a tile has it. The only producer of the real-holes numbers
 * that Models › Scores and Home read.
 *
 * It opens on the newest finished run that compares the most (`?exp=` picks
 * another). The actions (the ONE metric-definitions popover — `?defs=1` opens
 * it, Targets links there —, Log to notebook, New comparison, more) sit on the
 * description line; under it the comparison picker and the scope (pooled /
 * one tile), then the comparison (compare/Comparison.tsx: the answer first)
 * and the history with its headline result. The New comparison form
 * (`?new=1`, `?tiles=`, `?like=<run>`) opens above the comparison, complete:
 * that run's tiles and production, one confirmed click from running. Opening
 * the page runs nothing. */
import { useEffect, useMemo, useRef, useState } from "react";
import { useNavigate } from "react-router-dom";
import { useResource } from "../../../api/query";
import { openInspector } from "../../../app/inspector";
import { usePageActions } from "../../../app/palette";
import { WorkspaceActions } from "../../../app/workspace";
import { useMediaQuery } from "../../../hooks/useMediaQuery";
import { useUrlState } from "../../../hooks/useUrlState";
import { useSelection } from "../../../state/selection";
import {
  Button, Callout, DataTable, EmptyState, IconButton, Menu, Page, Popover, Section, Select, Skeleton, type MenuItem,
} from "../../../ui";
import { Comparison, PIVOT_METRICS } from "../compare/Comparison";
import { comparisonLabel } from "../compare/model";
import { NewComparison, type LikeRun } from "../compare/NewComparison";
import { historyColumns } from "../compare/parts";
import { refreshResults, runModels } from "../results/actions";
import { URLS, type ExperimentRecord, type ExperimentsPayload } from "../results/api";
import { MetricDefinitions } from "../results/common";
import { useModels } from "../results/ModelPicker";
import { defaultExperimentId, experimentMarkdown, newestRun, recordSpecs, type MetricKey } from "../results/model";
import { currentProductionName, rerunSpecs } from "../results/names";
import { LogToNotebookButton } from "../../shared/LogToNotebook";
import "../compare/compare.css";
import "../results/register";
import "../results/results.css";

const NEW_ID = "cmp-new";
const HISTORY = historyColumns();

export default function Compare() {
  const navigate = useNavigate();
  const reduce = useMediaQuery("(prefers-reduced-motion: reduce)");
  const [tiles, setTiles] = useUrlState<string[]>("tiles", []);
  const [models, setModels] = useUrlState<string[]>("models", ["production"]);
  const [exp, setExp] = useUrlState("exp", "");
  const [scope, setScope] = useUrlState("scope", "pooled");
  const [metricRaw, setMetric] = useUrlState("metric", "hole_pct");
  const [defs, setDefs] = useUrlState("defs", false);
  const [newFlag, setNewFlag] = useUrlState("new", false);
  const [like, setLike] = useUrlState("like", "");
  const metric = (PIVOT_METRICS.includes(metricRaw as MetricKey) ? metricRaw : "hole_pct") as MetricKey;
  const top = useRef<HTMLDivElement>(null);

  const [pollList, setPollList] = useState(false);
  const list = useResource<ExperimentsPayload>(URLS.experiments, [], { ttl: 10_000, poll: pollList ? 4_000 : undefined });
  const history = useMemo(() => list.data?.experiments ?? [], [list.data]);
  const anyRunning = history.some((e) => e.status === "running");
  useEffect(() => { setPollList(anyRunning); }, [anyRunning]);
  // A plain visit opens the newest comparison without writing it to the
  // URL; handed-over tiles (`?tiles=`) open the New-comparison drawer.
  const current = defaultExperimentId(history, exp, tiles);
  const summary = history.find((e) => e.id === current);
  const running = summary?.status === "running";
  const record = useResource<ExperimentRecord>(current ? URLS.experiment(current) : null, [], { ttl: 5_000, poll: running ? 3_000 : undefined });
  const newOpen = newFlag || (!list.loading && !history.length) || !!tiles.length || !!like;

  // The form opens complete: the tiles of the run it is like (the newest when
  // the link names none), unless tiles were handed over.
  const newest = newestRun(history);
  const filled = useRef(false);
  useEffect(() => {
    if (filled.current || !newest) return;
    filled.current = true;
    if (newFlag && !tiles.length && !like) setLike(newest.id);
  }, [newest, newFlag, tiles.length, like]);   // eslint-disable-line react-hooks/exhaustive-deps
  const likeRecord = useResource<ExperimentRecord>(newOpen && like ? URLS.experiment(like) : null, [], { ttl: 30_000 });
  const likeTiles = like ? likeRecord.data?.tiles ?? [] : [];
  const formTiles = tiles.length ? tiles : likeTiles;
  const likeId = like || newest?.id || "";
  const likeRun = useResource<ExperimentRecord>(newOpen && !like && likeId ? URLS.experiment(likeId) : null, [], { ttl: 30_000 });
  const offered = like ? likeRecord.data : likeRun.data;
  const likeOffer: LikeRun | null = offered?.tiles?.length ? { tiles: offered.tiles, newest: offered.id === newest?.id } : null;
  const changeTiles = (next: string[]) => { setLike(""); setTiles(next); };
  const likeSource = like ? likeRecord : likeRun;
  const likeFailed = likeSource.error && !tiles.length ? { message: likeSource.error.message, retry: likeSource.reload } : null;

  const reveal = (id: string | null) => {
    requestAnimationFrame(() => requestAnimationFrame(() => {
      const el = id ? document.getElementById(id) : top.current;
      el?.scrollIntoView?.({ block: "start", behavior: reduce ? "auto" : "smooth" });
    }));
  };
  const openNew = () => {
    if (!tiles.length && !like && current) setLike(current);
    setNewFlag(true);
    reveal(NEW_ID);
  };
  const closeNew = () => { setNewFlag(false); setLike(""); if (tiles.length) setTiles([]); };
  const sameTiles = () => {
    if (record.data) setLike(record.data.id);
    setTiles([]);
    setModels(["production"]);
    setNewFlag(true);
    reveal(NEW_ID);
  };
  const onStarted = (id: string | null) => {
    if (id) { setExp(id); setScope("pooled"); }
    closeNew();
    void list.reload();
    reveal(null);
  };
  const pick = (id: string) => {
    setExp(id);
    setScope("pooled");
    reveal(null);
  };
  const reload = () => { refreshResults(); void list.reload(); void record.reload(); };

  usePageActions([
    { id: "cmp-new", label: "New comparison…", group: "Compare", run: openNew },
    { id: "cmp-defs", label: "What the real-data metrics measure", group: "Compare", keywords: ["holes", "flux", "definitions"], run: () => setDefs(true) },
    { id: "cmp-refresh", label: "Refresh comparisons", group: "Compare", run: reload },
  ]);

  const r = record.data;
  const tilesOf = r?.tiles ?? [];
  const again = r ? rerunSpecs(r, recordSpecs(r)) : [];
  const more: MenuItem[] = r ? [
    { label: again.length ? "Re-run this comparison…" : "Re-run: no model of this run can run again", disabled: r.status === "running" || !again.length,
      onSelect: () => { void runModels(tilesOf, again, { label: r.label ? `${r.label} (re-run)` : undefined }); } },
    { label: "Select its tiles in Targets", onSelect: () => { useSelection.getState().select("tile", tilesOf); navigate("/sky/targets"); } },
    ...(scope !== "pooled" ? [{ label: "Open the tile card", onSelect: () => openInspector({ kind: "tile", id: scope }) }] : []),
    { type: "separator" },
    { label: "Refresh", onSelect: reload },
  ] : [{ label: "Refresh", onSelect: reload }];
  const pooledLabel = tilesOf.length === 1 ? "Pooled (1 tile)" : `Pooled (${tilesOf.length} tiles)`;
  const choices = history.map((e) => ({ value: e.id, label: comparisonLabel(e) }));

  const catalogue = useModels();
  const productionNow = currentProductionName(catalogue.data?.models);
  const form = (
    <Section id={NEW_ID} className="cmp-drawer" title="New comparison"
      sub={formTiles.length ? `${formTiles.length} tile${formTiles.length === 1 ? "" : "s"}, ${models.length} model${models.length === 1 ? "" : "s"}` : undefined}
      right={history.length ? <IconButton icon="close" size="sm" label="Close the new comparison" onClick={closeNew} /> : undefined}>
      <NewComparison tiles={formTiles} setTiles={changeTiles} models={models} setModels={setModels} like={likeOffer}
        likeFailed={likeFailed} onStarted={onStarted} />
    </Section>
  );
  return (
    <Page className="res-page cmp-page">
      <WorkspaceActions>
        <Popover label="What the metrics measure" width={440} align="end" open={defs} onOpenChange={setDefs}
          trigger={<IconButton icon="help" label="What the metrics measure" size="sm" pressed={defs} />}>
          <div className="res-form">
            <strong>What the metrics measure</strong>
            <p className="res-note">Real tiles have no truth: every metric compares the SR with its own LR, per band.</p>
            <MetricDefinitions />
          </div>
        </Popover>
        {r && <LogToNotebookButton from="Sky › Compare" note={() => experimentMarkdown(r)} disabled={r.status === "running"} />}
        <Button size="sm" icon="plus" onClick={openNew}>New comparison</Button>
        <Menu label="More comparison actions" items={more} trigger={<IconButton icon="more" size="sm" label="More comparison actions" />} />
      </WorkspaceActions>
      <div ref={top} className="cmp-top">
        {newOpen && form}
        {history.length > 0 && (
          <div className="cmp-head">
            <Select size="sm" value={current} onChange={pick} aria-label="Comparison" className="cmp-pick" searchable={history.length > 8}
              options={choices} />
            {r && (
              <Select size="sm" value={scope} onChange={setScope} aria-label="Scope" className="cmp-scope"
                options={[{ value: "pooled", label: pooledLabel }, ...tilesOf.map((t) => ({ value: t, label: t }))]} />
            )}
          </div>
        )}

        {list.loading ? <Skeleton lines={8} /> : list.error && !history.length ? (
          <Callout tone="bad" title="Could not load the comparisons" action={<Button size="sm" onClick={() => { void list.reload(); }}>Retry</Button>}>
            {list.error.message}
          </Callout>
        ) : !current ? (
          history.length ? null : (
            <EmptyState icon="table" title="No comparison yet"
              action={<Button size="sm" onClick={openNew}>New comparison</Button>}>
              Run production, other models or their milestones on the poster galaxy, NEXUS tiles or the Q1 targets.
            </EmptyState>
          )
        ) : record.loading && !r ? <Skeleton lines={8} /> : !r ? (
          <Callout tone="bad" title={record.error?.status === 404 ? `Unknown comparison ${current}` : "Could not load the comparison"}
            action={<Button size="sm" onClick={() => setExp("")}>Show the newest</Button>}>
            {record.error?.message ?? "No data."}
          </Callout>
        ) : (
          <Comparison record={r} scope={scope !== "pooled" && !tilesOf.includes(scope) ? "pooled" : scope} setScope={setScope}
            metric={metric} setMetric={setMetric} onDefs={() => { setDefs(true); reveal(null); }}
            productionNow={productionNow} onSameTiles={sameTiles} />
        )}
      </div>

      {history.length > 0 && (
        <Section title="History" collapsible defaultOpen>
          <DataTable rows={history} columns={HISTORY} rowKey={(e) => e.id} aria-label="Comparisons"
            activeKey={current || null} onRowClick={(e) => pick(e.id)}
            dense height={history.length > 8 ? 300 : "auto"} hideToolbar={history.length <= 8} exportName="comparisons" urlKey="ch" />
        </Section>
      )}
    </Page>
  );
}
