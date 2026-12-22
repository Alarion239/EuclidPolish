/* Sky › Compare › New comparison (`?new=1`; tiles handed over with `?tiles=`
 * or `?like=<run>` open it). It opens complete: the tiles of the run it is
 * like and production, so one confirmed click remains. Target-set chips add
 * their tiles — the same tiles as that run, the poster galaxy, the NEXUS tiles
 * of the shared selection (Sky › Targets, the atlas), every lens candidate or
 * Q1 galaxy — or paste refs; a chip that offers nothing says why in words. The
 * model picker beside; Run states the cost and asks first
 * (results/actions.ts runModels). A list that failed to load is said to have
 * failed, with Retry, never to be empty. Opening it starts nothing: the set lists
 * load only while it is open. */
import { useMemo, useState } from "react";
import { Link } from "react-router-dom";
import { useJob } from "../../../api/jobs";
import { useResource } from "../../../api/query";
import { formatCount } from "../../../format";
import { useSelected, useSelection } from "../../../state/selection";
import { Button, Callout, Chip, Input, JobProgress, Tooltip } from "../../../ui";
import { runModels } from "../results/actions";
import { URLS, type TileList } from "../results/api";
import { ModelPicker, useModels } from "../results/ModelPicker";
import { experimentCost, experimentCostText, parseRefs } from "../results/model";
import { setRefs, type CompareSetId } from "./model";

const TTL = { ttl: 60_000 };
const plural = (n: number, word: string) => `${formatCount(n)} ${word}${n === 1 ? "" : "s"}`;
/** A longer list of tiles is folded. */
const FOLD_TILES = 12;

const SETS: { id: CompareSetId; label: string; hint: string; none: string }[] = [
  { id: "poster", label: "Poster galaxy", hint: "The poster galaxy's 102.4″ LR.", none: "no poster target file." },
  { id: "nexus", label: "NEXUS selection", hint: "The NEXUS × JWST tiles selected in Sky › Targets or on the atlas.",
    none: "select NEXUS tiles in Targets or on the atlas first." },
  { id: "lenses", label: "Lens candidates", hint: "Every Q1 lens candidate with a reconstruction (grades A–C).",
    none: "none has a reconstruction yet." },
  { id: "galaxies", label: "Q1 galaxies", hint: "Every Q1 galaxy of the catalog evaluation.", none: "none has a reconstruction yet." },
];

/** The run whose tiles the form offers as they are. */
export type LikeRun = { tiles: string[]; newest: boolean };

function TargetSets({ tiles, setTiles, like }: { tiles: string[]; setTiles: (t: string[]) => void; like: LikeRun | null }) {
  const selection = useSelected("tile");
  const posters = useResource<TileList>(URLS.list("poster"), [], TTL);
  const evals = useResource<TileList>(URLS.list("eval"), [], TTL);
  const from = useMemo(() => ({
    selection, evals: evals.data?.tiles ?? [], posters: posters.data?.tiles ?? [],
  }), [selection, evals.data, posters.data]);
  const sets = useMemo(() => SETS.map((s) => ({ ...s, refs: setRefs(s.id, from) })), [from]);
  const others = selection.filter((r) => !r.startsWith("nexus/") && !tiles.includes(r));
  // the NEXUS set is the selection: it has no list to load
  const listOf = (id: CompareSetId) => (id === "poster" ? posters : id === "nexus" ? null : evals);
  const has = (refs: readonly string[]) => refs.length > 0 && refs.every((r) => tiles.includes(r));
  const toggle = (refs: readonly string[]) => {
    setTiles(has(refs) ? tiles.filter((t) => !refs.includes(t)) : [...tiles, ...refs.filter((r) => !tiles.includes(r))]);
  };
  const unavailable = sets.filter((s) => !s.refs.length);
  return (
    <>
      <div className="cmp-sets" role="group" aria-label="Target sets">
        {like && !!like.tiles.length && (
          <Chip on={has(like.tiles)} onClick={() => toggle(like.tiles)}>
            {like.newest ? "Same tiles as the last run" : "Same tiles as this run"}{" "}
            <span className="cmp-count">{formatCount(like.tiles.length)}</span>
          </Chip>
        )}
        {sets.map((s) => (
          <Tooltip key={s.id} content={s.hint}>
            <span>
              <Chip on={has(s.refs)} disabled={!s.refs.length} onClick={() => toggle(s.refs)}>
                {s.label}{s.refs.length ? <>{" "}<span className="cmp-count">{formatCount(s.refs.length)}</span></> : null}
              </Chip>
            </span>
          </Tooltip>
        ))}
        {!!others.length && (
          <Chip onClick={() => setTiles([...tiles, ...others])}>
            Other selected tiles{" "}<span className="cmp-count">{formatCount(others.length)}</span>
          </Chip>
        )}
      </div>
      {!!unavailable.length && (
        <ul className="res-new__why res-note" aria-label="Unavailable target sets">
          {unavailable.map((s) => {
            const list = listOf(s.id);
            return (
              <li key={s.id}>
                {s.label}: {list?.error ? (
                  <>could not load the list ({list.error.message}).{" "}
                    <Button size="sm" variant="ghost" aria-label={`Retry the ${s.label} list`} onClick={list.reload}>Retry</Button></>
                ) : list?.loading ? "loading the list…" : s.none}
              </li>
            );
          })}
        </ul>
      )}
    </>
  );
}

function TileChips({ tiles, setTiles }: { tiles: string[]; setTiles: (t: string[]) => void }) {
  const list = (
    <div className="res-tilelist" aria-label="Comparison tiles">
      {tiles.map((t) => <Chip key={t} onRemove={() => setTiles(tiles.filter((x) => x !== t))}><span className="mono">{t}</span></Chip>)}
    </div>
  );
  if (tiles.length <= FOLD_TILES) return list;
  return (
    <details className="ui-details">
      <summary>List the {formatCount(tiles.length)} tiles</summary>
      <div className="ui-details__body">{list}</div>
    </details>
  );
}

export function NewComparison({ tiles, setTiles, models, setModels, like, likeFailed, onStarted }: {
  tiles: string[]; setTiles: (t: string[]) => void; models: string[]; setModels: (m: string[]) => void;
  like: LikeRun | null; onStarted: (id: string | null) => void;
  /** The run the form takes its tiles from did not load. */
  likeFailed?: { message: string; retry: () => void } | null;
}) {
  const catalogue = useModels();
  const job = useJob("sky:experiment");
  const [paste, setPaste] = useState("");
  const [label, setLabel] = useState("");
  const [busy, setBusy] = useState(false);
  const addPasted = () => {
    const refs = parseRefs(paste);
    if (refs.length) setTiles([...tiles, ...refs.filter((r) => !tiles.includes(r))]);
    setPaste("");
  };
  const cost = catalogue.data && tiles.length && models.length
    ? experimentCostText(experimentCost(models, catalogue.data.models, tiles.length)) : "";
  const run = async () => {
    setBusy(true);
    try {
      const r = await runModels(tiles, models, { label });
      if (r) { onStarted(r.experimentId); setLabel(""); }
    } finally { setBusy(false); }
  };
  const missing = !tiles.length ? "Add tiles to run." : !models.length ? "Tick at least one model to run." : "";
  const pickQuery = new URLSearchParams({ for: "compare" });
  if (models.length) pickQuery.set("models", models.join(","));
  return (
    <div className="res-new cmp-new">
      <div className="res-new__tiles">
        {likeFailed && (
          <Callout tone="bad" dense className="sky-callout" action={<Button size="sm" onClick={likeFailed.retry}>Retry</Button>}>
            Could not load the tiles of that run: {likeFailed.message}
          </Callout>
        )}
        <TargetSets tiles={tiles} setTiles={setTiles} like={like} />
        <Input size="sm" value={paste} onChange={setPaste} onEnter={addPasted} icon="search"
          placeholder="Paste refs: nexus/f200w-0040 poster/… (Enter)" aria-label="Add tiles by ref" />
        <div className="res-bar res-bar--inline">
          <strong>{tiles.length ? plural(tiles.length, "tile") : "No tiles yet"}</strong>
          <span className="res-bar__spacer" />
          <Button size="sm" variant="ghost" asChild>
            <Link to={`/sky/targets?${pickQuery}`} onClick={() => { useSelection.getState().select("tile", tiles); }}>
              Pick in Targets
            </Link>
          </Button>
          {!!tiles.length && <Button size="sm" variant="ghost" onClick={() => setTiles([])}>Clear tiles</Button>}
        </div>
        {!!tiles.length && <TileChips tiles={tiles} setTiles={setTiles} />}
        <div className="res-new__foot">
          <Input size="sm" value={label} onChange={setLabel} placeholder="Label (optional)" aria-label="Comparison label" />
          <Button variant="primary" icon="activity" loading={busy || job.busy} disabled={!!missing}
            onClick={() => { void run(); }}>
            Run {plural(models.length, "model")} on {plural(tiles.length, "tile")}…
          </Button>
          <span className="res-note res-new__cost">{missing || cost}</span>
          <JobProgress job={job.job} error={job.error} />
        </div>
      </div>
      <div>
        <ModelPicker value={models} onChange={setModels} />
      </div>
    </div>
  );
}
