/* The viewer of one comparison: LR, the models, JWST on one tile. The tile is
 * the scope's, or the one with the most SRs of this run still saved (a later
 * run or an archive can take them). Under it, the models whose SR is not saved
 * and which of them cannot run here; where no SR is left, that and a confirmed
 * re-run take the viewer's place. A load that failed is said to have failed,
 * with Retry. */
import { useMemo, useState } from "react";
import { useLocation } from "react-router-dom";
import { useResource } from "../../../api/query";
import { Button, Callout, EmptyState, Skeleton } from "../../../ui";
import { ImageViewer } from "../../../viewer";
import { runModels } from "../results/actions";
import { splitRef, URLS, type ExperimentRecord, type TileList, type TileRow } from "../results/api";
import { useFollowViewer } from "../results/follow";
import { useModels } from "../results/ModelPicker";
import { plainModelWords, rerunSpec, rerunSpecs, runModelName } from "../results/names";
import { cachedSpecs } from "./model";
import { DeltaFooter } from "./parts";

type ViewerMeta = { objects?: { id: string; tiers?: string[] }[] };
type Saved = { tiers: Map<string, string[]>; rows: Map<string, TileRow["models"]> };
type Failure = { message: string; retry: () => void } | null;

/** The tiers the viewer has per tile of one source and the tiles' saved
 *  outputs; `ready` once both answered. Either can fail: `images` (the
 *  viewer cannot be drawn) and `outputs` (which SRs are this run's is unknown). */
function useSaved(source: string, specs: readonly string[]): { ready: boolean; saved: Saved; images: Failure; outputs: Failure } {
  const query = source ? new URLSearchParams({ source, models: specs.join(",") || "," }) : null;
  const meta = useResource<ViewerMeta>(query ? `/viewer/meta/real?${query}` : null, [], { ttl: 30_000 });
  const list = useResource<TileList>(source ? URLS.list(source) : null, [], { ttl: 30_000 });
  const saved = useMemo(() => ({
    tiers: new Map((meta.data?.objects ?? []).flatMap((o) => (o.tiers ? [[`${source}/${o.id}`, o.tiers] as const] : []))),
    rows: new Map((list.data?.tiles ?? []).map((t) => [t.ref, t.models])),
  }), [source, meta.data, list.data]);
  return {
    ready: !source || (!meta.loading && !list.loading), saved,
    images: meta.error ? { message: meta.error.message, retry: meta.reload } : null,
    outputs: list.error ? { message: list.error.message, retry: list.reload } : null,
  };
}

/** The tiers a URL carried for the comparison viewer (`v.cmp.t`), read once
 *  at mount: a shared link's tier choice wins over the page's default. */
function urlTiers(search: string): string[] | null {
  const raw = new URLSearchParams(search).get("v.cmp.t");
  const list = raw ? raw.split(",").map((t) => t.trim()).filter(Boolean) : [];
  return list.length ? list : null;
}

/** For the models of a run that have no saved SR: each by its name with why it
 *  cannot run here (nothing when it can), and the specs a re-run would run
 *  (none when not one of the missing can). */
function useRerun(record: ExperimentRecord, specs: readonly string[], missing: readonly string[]) {
  const models = useModels();
  const catalogue = models.data?.models;
  const why = (spec: string): string => {
    const target = rerunSpec(record, spec);
    if (!target) return "cannot be run again";
    if (!catalogue) return "";
    const row = catalogue.find((m) => m.spec === target);
    if (row?.available) return "";
    return (row?.reason && plainModelWords(row.reason)) || "no checkpoint here";
  };
  const named = missing.map((spec) => ({ spec, name: runModelName(record, spec).text, why: why(spec) }));
  const unchecked = models.error ? `Could not check which models can run here (${models.error.message}).` : "";
  const runnable = !models.loading && named.some((m) => !m.why);
  return { named, unchecked, run: runnable ? rerunSpecs(record, specs) : [] };
}

/** The names, those that share a reason listed together before it. */
function missingText(named: readonly { name: string; why: string }[]): string {
  const byReason = new Map<string, string[]>();
  for (const m of named) byReason.set(m.why, [...(byReason.get(m.why) ?? []), m.name]);
  return [...byReason].map(([why, names]) => `${names.join(", ")}${why ? ` — ${why}` : ""}`).join("; ");
}

function NotCached({ record, tile, specs, missing }: {
  record: ExperimentRecord; tile: string; specs: string[]; missing: string[];
}) {
  const { named, unchecked, run } = useRerun(record, specs, missing);
  return (
    <p className="cmp-missing res-note" aria-label="Models without a cached SR">
      Not cached on {tile}: {missingText(named)}.{unchecked ? ` ${unchecked}` : ""}{" "}
      {!!run.length && <Button size="sm" variant="ghost" onClick={() => { void runModels([tile], run); }}>Re-run on this tile…</Button>}
    </p>
  );
}

function Gone({ record, tile, specs, scoped }: {
  record: ExperimentRecord; tile: string; specs: string[]; scoped: boolean;
}) {
  const { named, unchecked, run } = useRerun(record, specs, specs);
  const stuck = named.filter((m) => m.why);
  return (
    <EmptyState compact icon="image" title="SRs of this run are no longer cached"
      action={run.length ? <Button size="sm" onClick={() => { void runModels([tile], run); }}>Re-run on this tile…</Button> : undefined}>
      {scoped ? `Nothing is saved for ${tile}.` : "Nothing is saved for its tiles."} The numbers above were measured when it ran.
      {stuck.length ? ` Cannot be re-run: ${missingText(stuck)}.` : ""}{unchecked ? ` ${unchecked}` : ""}
    </EmptyState>
  );
}

function Frames({ record, tile, specs }: { record: ExperimentRecord; tile: string; specs: string[] }) {
  const location = useLocation();
  const [source, tileId] = splitRef(tile);
  const params = useMemo(() => ({ source, models: specs.join(",") || "," }), [source, specs]);
  const tiers = useMemo(
    () => ["lr", ...specs.slice(0, 4).map((s) => `m:${s}`), ...(source === "nexus" || source === "pair" ? ["jwst"] : [])],
    [specs, source],
  );
  const [mountTiers] = useState(() => urlTiers(location.search));
  // nav off: the collection walks every tile of the source; the scope select
  // is this comparison's navigation (the follower keeps the images on it).
  const follow = useFollowViewer(tileId, mountTiers ?? tiers);
  return (
    <ImageViewer key={`${record.id}:${source}:${specs.join(",")}`} collection="real" params={params} initialId={tileId}
      nav={false} onReady={follow.onReady} onState={follow.onState} tiers={tiers}
      id={`comparison-${record.id}`} urlKey="cmp" toolbar="full" />
  );
}

export function CompareViewer({ record, scope, specs }: { record: ExperimentRecord; scope: string; specs: string[] }) {
  const tiles = useMemo(() => record.tiles ?? [], [record.tiles]);
  const scoped = scope !== "pooled" && tiles.includes(scope) ? scope : null;
  const source = splitRef(scoped ?? tiles[0] ?? "")[0];
  const { ready, saved, images, outputs } = useSaved(source, specs);
  const cached = (ref: string) => cachedSpecs(record, ref, specs, saved.tiers.get(ref), saved.rows.get(ref));
  // pooled: the tile that shows the most of the run's models (the first such)
  const fullest = tiles.filter((t) => splitRef(t)[0] === source)
    .reduce<{ ref: string; n: number } | null>((best, ref) => {
      const n = cached(ref).length;
      return !best || n > best.n ? { ref, n } : best;
    }, null);
  const tile = scoped ?? (fullest?.n ? fullest.ref : tiles[0]);
  if (!tile) return null;
  if (!ready) return <Skeleton height={220} />;
  if (images) {
    return (
      <Callout tone="bad" title="Could not load the images" action={<Button size="sm" onClick={images.retry}>Retry</Button>}>
        {images.message}
      </Callout>
    );
  }
  const here = splitRef(tile)[0] === source ? cached(tile) : specs;
  const done = record.status !== "running";
  if (!here.length && done && specs.length) return <Gone record={record} tile={tile} specs={specs} scoped={!!scoped} />;
  const missing = specs.filter((s) => !here.includes(s));
  return (
    <div className="cmp-viewer" role="region" aria-label={`Comparison on ${tile}`}>
      <Frames record={record} tile={tile} specs={here.length ? here : specs} />
      {outputs && (
        <Callout tone="warn" dense className="sky-callout" action={<Button size="sm" onClick={outputs.retry}>Retry</Button>}>
          Could not check whether these SRs are still this run's: {outputs.message}
        </Callout>
      )}
      {done && !!here.length && !!missing.length && <NotCached record={record} tile={tile} specs={specs} missing={missing} />}
      <DeltaFooter record={record} tile={tile} />
    </div>
  );
}
