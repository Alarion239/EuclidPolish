/* The viewer of one comparison: LR, the models, JWST on one tile. The tile is
 * the scope's, or the first that still has SRs of this run (a later run or an
 * archive can take them); where none has, it says so and offers a confirmed
 * re-run instead of showing the input alone. */
import { useMemo, useState } from "react";
import { useLocation } from "react-router-dom";
import { useResource } from "../../../api/query";
import { Button, EmptyState, Skeleton } from "../../../ui";
import { ImageViewer } from "../../../viewer";
import { runModels } from "../results/actions";
import { splitRef, URLS, type ExperimentRecord, type TileList, type TileRow } from "../results/api";
import { useFollowViewer } from "../results/follow";
import { cachedSpecs } from "./model";
import { DeltaFooter } from "./parts";

type ViewerMeta = { objects?: { id: string; tiers?: string[] }[] };
type Saved = { tiers: Map<string, string[]>; rows: Map<string, TileRow["models"]> };

/** The tiers the viewer has per tile of one source and the tiles' saved
 *  outputs; `ready` once both answered (or failed: then nothing is known). */
function useSaved(source: string, specs: readonly string[]): { ready: boolean; saved: Saved } {
  const query = source ? new URLSearchParams({ source, models: specs.join(",") || "," }) : null;
  const meta = useResource<ViewerMeta>(query ? `/viewer/meta/real?${query}` : null, [], { ttl: 30_000 });
  const list = useResource<TileList>(source ? URLS.list(source) : null, [], { ttl: 30_000 });
  const saved = useMemo(() => ({
    tiers: new Map((meta.data?.objects ?? []).flatMap((o) => (o.tiers ? [[`${source}/${o.id}`, o.tiers] as const] : []))),
    rows: new Map((list.data?.tiles ?? []).map((t) => [t.ref, t.models])),
  }), [source, meta.data, list.data]);
  return { ready: !source || (!meta.loading && !list.loading), saved };
}

/** The tiers a URL carried for the comparison viewer (`v.cmp.t`), read once
 *  at mount: a shared link's tier choice wins over the page's default. */
function urlTiers(search: string): string[] | null {
  const raw = new URLSearchParams(search).get("v.cmp.t");
  const list = raw ? raw.split(",").map((t) => t.trim()).filter(Boolean) : [];
  return list.length ? list : null;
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
    <div className="cmp-viewer" role="region" aria-label={`Comparison on ${tile}`}>
      <ImageViewer key={`${record.id}:${source}:${specs.join(",")}`} collection="real" params={params} initialId={tileId}
        nav={false} onReady={follow.onReady} onState={follow.onState} tiers={tiers}
        id={`comparison-${record.id}`} urlKey="cmp" toolbar="full" />
      <DeltaFooter record={record} tile={tile} />
    </div>
  );
}

export function CompareViewer({ record, scope, specs }: { record: ExperimentRecord; scope: string; specs: string[] }) {
  const tiles = useMemo(() => record.tiles ?? [], [record.tiles]);
  const scoped = scope !== "pooled" && tiles.includes(scope) ? scope : null;
  const source = splitRef(scoped ?? tiles[0] ?? "")[0];
  const { ready, saved } = useSaved(source, specs);
  const cached = (ref: string) => cachedSpecs(record, ref, specs, saved.tiers.get(ref), saved.rows.get(ref));
  const tile = scoped ?? tiles.find((t) => splitRef(t)[0] === source && cached(t).length) ?? tiles[0];
  if (!tile) return null;
  if (!ready) return <Skeleton height={220} />;
  const here = splitRef(tile)[0] === source ? cached(tile) : specs;
  if (!here.length && record.status !== "running" && specs.length) {
    return (
      <EmptyState compact icon="image" title="SRs of this run are no longer cached"
        action={<Button size="sm" onClick={() => { void runModels([tile], specs); }}>Re-run on this tile…</Button>}>
        {scoped ? `Nothing is saved for ${tile}.` : "Nothing is saved for its tiles."} The numbers above were measured when it ran.
      </EmptyState>
    );
  }
  return <Frames record={record} tile={tile} specs={here.length ? here : specs} />;
}
