/* The model-catalog picker (GET /api/models): production, then the trained
 * models, each with its availability — an unavailable one is disabled and
 * says why — and each with its depth, steps, knee and training time. The
 * milestones of the long runs are folded away, one row per run with a box per
 * kept step (the last first), and a filter. Quick picks for the common
 * comparisons ("Production + all models" leaves out the model production
 * already runs). Specs are the tooltips; names are `modelName`'s, and
 * production is a badge beside the name. The row of the model production runs
 * says so, and the two cannot both be ticked. */
import { useMemo, useState } from "react";
import { useResource } from "../../../api/query";
import { Badge, Button, Callout, Checkbox, Input, Skeleton, Tooltip } from "../../../ui";
import { modelOfSpec, stepText } from "../../shared/modelName";
import { URLS, type ModelSpecRow, type ModelsPayload } from "./api";
import { groupModels, productionUniversalSpec, universalDetailText } from "./model";
import { catalogName, plainModelWords } from "./names";
import "./results.css";

export function useModels() {
  return useResource<ModelsPayload>(URLS.models, [], { ttl: 60_000 });
}

/** The line under a model's name. */
const detail = (m: ModelSpecRow): string => universalDetailText(m);

const reasonText = (m: ModelSpecRow) => plainModelWords(m.reason ?? "");

/** A list this long gets a filter. */
const FILTER_FROM = 8;

const matches = (m: ModelSpecRow, needle: string) =>
  `${m.spec} ${m.label} ${catalogName(m)} ${detail(m)}`.toLowerCase().includes(needle);

type Toggle = (spec: string, on: boolean) => void;

/** The other row that runs the same network: whether it is ticked, and what to say. */
type Twin = { ticked: boolean; note: string };

function ModelRow({ m, checked, onToggle, compact, twin }: {
  m: ModelSpecRow; checked: boolean; onToggle: Toggle; compact: boolean; twin: Twin | null;
}) {
  const production = m.kind === "production";
  const name = catalogName(m);
  const why = m.available ? detail(m) : reasonText(m);
  const locked = !!twin?.ticked && !checked;
  return (
    <Tooltip content={[m.spec, why && (m.available ? why : `unavailable: ${why}`)].filter(Boolean).join(" — ")}>
      <span className="res-models__item" data-unavailable={!m.available || undefined}>
        <Checkbox checked={checked} disabled={!m.available || locked} onChange={(on) => onToggle(m.spec, on)}>
          <span className="res-models__name">{name}</span>
          {production && name !== "production" && <>{" "}<Badge size="sm" tone="info">production</Badge></>}
          {twin?.note && <>{" "}<span className="res-models__twin muted">{twin.note}</span></>}
          {/* the twin's note stands for its facts, which are production's */}
          {(m.available ? !compact && !twin?.note : true) && why && <>{" "}<span className="res-models__detail muted">{why}</span></>}
        </Checkbox>
      </span>
    </Tooltip>
  );
}

/** The milestones, one row per run: its kept steps, the last first. */
function Milestones({ items, selected, onToggle }: {
  items: readonly ModelSpecRow[]; selected: ReadonlySet<string>; onToggle: Toggle;
}) {
  const [q, setQ] = useState("");
  const [open, setOpen] = useState(() => items.some((m) => selected.has(m.spec)));
  const runs = useMemo(() => {
    const byRun = new Map<number, { m: ModelSpecRow; step: number }[]>();
    for (const m of items) {
      const parts = modelOfSpec(m.spec);
      if (!parts || parts.step == null) continue;
      byRun.set(parts.number, [...(byRun.get(parts.number) ?? []), { m, step: parts.step }]);
    }
    return [...byRun.entries()].sort(([a], [b]) => a - b)
      .map(([run, steps]) => ({ run, steps: steps.sort((a, b) => b.step - a.step) }));
  }, [items]);
  const needle = q.trim().toLowerCase();
  const shown = needle ? runs.filter((r) => r.steps.some((s) => matches(s.m, needle))) : runs;
  const picked = items.filter((m) => selected.has(m.spec)).length;
  return (
    <details className="ui-details res-models__milestones" open={open} onToggle={(e) => setOpen(e.currentTarget.open)}>
      <summary>
        Milestones of {runs.length} run{runs.length === 1 ? "" : "s"} ({items.length}){picked ? `, ${picked} ticked` : ""}
      </summary>
      {items.length > FILTER_FROM && (
        <Input size="sm" value={q} onChange={setQ} icon="search" clearable placeholder="Filter milestones"
          aria-label="Filter milestones" className="res-models__filter" />
      )}
      <div className="res-models__runs">
        {shown.map((r) => (
          <div key={r.run} className="res-models__run" role="group" aria-label={`Milestones of EuclidPOLISH ${r.run}`}>
            <span className="res-models__runname">{r.run}</span>
            {r.steps.map(({ m, step }) => (
              <span key={m.spec} className="res-models__step" data-unavailable={!m.available || undefined}
                title={m.available ? m.spec : `${m.spec} — unavailable: ${reasonText(m)}`}>
                <Checkbox checked={selected.has(m.spec)} disabled={!m.available} onChange={(on) => onToggle(m.spec, on)}>
                  <span className="sr-only">EuclidPOLISH {r.run} at </span>{stepText(step)}<span className="sr-only"> steps</span>
                </Checkbox>
              </span>
            ))}
          </div>
        ))}
        {!shown.length && <span className="muted">No milestone matches.</span>}
      </div>
    </details>
  );
}

export function ModelPicker({ value, onChange, compact = false }: {
  value: readonly string[]; onChange: (specs: string[]) => void; compact?: boolean;
}) {
  const models = useModels();
  const [q, setQ] = useState("");
  const offered = useMemo(() => models.data?.models ?? [], [models.data]);
  const selected = new Set(value);
  const groups = useMemo(() => groupModels(offered), [offered]);
  const available = offered.filter((m) => m.available);
  const trained = groups.find((g) => g.id === "universal");
  const runnable = (trained?.items ?? []).filter((m) => m.available).map((m) => m.spec);
  const set = (specs: Iterable<string>) => {
    const want = new Set(specs);
    onChange(offered.map((m) => m.spec).filter((s) => want.has(s)));
  };
  const toggle: Toggle = (spec, on) => {
    const next = new Set(selected);
    if (on) next.add(spec); else next.delete(spec);
    set(next);
  };
  if (models.loading) return <Skeleton lines={4} />;
  if (!models.data) {
    return (
      <Callout tone="bad" title="Could not load the model catalog"
        action={<Button size="sm" onClick={models.reload}>Retry</Button>}>
        {models.error?.message ?? "No data."}
      </Callout>
    );
  }
  const production = available.filter((m) => m.kind === "production").map((m) => m.spec);
  // the spec production runs: `production` covers it
  const runsAlready = productionUniversalSpec(offered);
  const needle = q.trim().toLowerCase();
  const ownRow = offered.find((m) => m.kind === "production");
  const twinOf = (m: ModelSpecRow): Twin | null => {
    if (!ownRow || !runsAlready) return null;
    if (m.spec === runsAlready) {
      const ticked = selected.has(ownRow.spec);
      return { ticked, note: ticked && !selected.has(m.spec) ? "same network as production, ticked above" : "same network as production" };
    }
    if (m.spec === ownRow.spec && selected.has(runsAlready) && !selected.has(m.spec)) {
      return { ticked: true, note: `same network as ${catalogName(m)}, ticked below` };
    }
    return null;
  };
  // "Add all" never adds the network the ticked production already runs
  const withoutTwin = ownRow && selected.has(ownRow.spec) ? runnable.filter((s) => s !== runsAlready) : runnable;
  return (
    <div className="res-models" data-compact={compact || undefined}>
      <div className="res-models__quick" role="group" aria-label="Quick picks">
        <Button size="sm" variant="subtle" onClick={() => set(production)}>Production</Button>
        {trained && (
          <Button size="sm" variant="subtle" disabled={!runnable.length}
            onClick={() => set([...production, ...runnable.filter((s) => !production.length || s !== runsAlready)])}>
            Production + all models
          </Button>
        )}
        {trained && (
          <Button size="sm" variant="subtle" disabled={!runnable.length} onClick={() => set([...selected, ...withoutTwin])}>
            Add all models
          </Button>
        )}
        <Button size="sm" variant="ghost" disabled={!value.length} onClick={() => onChange([])}>Clear</Button>
        <span className="res-models__count muted">{value.length} selected</span>
      </div>
      {groups.map((g) => {
        if (g.id === "milestone") return <Milestones key={g.id} items={g.items} selected={selected} onToggle={toggle} />;
        const filtered = g.id === "universal" && needle ? g.items.filter((m) => matches(m, needle)) : g.items;
        return (
          <fieldset key={g.id} className="res-models__group" data-group={g.id}>
            <legend>{g.label}{g.id === "universal" && <span className="muted"> ({g.items.length})</span>}</legend>
            {g.id === "universal" && g.items.length > FILTER_FROM && (
              <Input size="sm" value={q} onChange={setQ} icon="search" clearable placeholder="Filter models"
                aria-label="Filter models" className="res-models__filter" />
            )}
            <div className="res-models__list">
              {filtered.map((m) => (
                <ModelRow key={m.spec} m={m} checked={selected.has(m.spec)} onToggle={toggle} compact={compact} twin={twinOf(m)} />
              ))}
              {!filtered.length && <span className="muted">No model matches.</span>}
            </div>
          </fieldset>
        );
      })}
    </div>
  );
}
