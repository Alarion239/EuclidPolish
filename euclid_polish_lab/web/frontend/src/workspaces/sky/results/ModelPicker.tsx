/* The model-catalogue picker (GET /api/models): specs grouped production /
 * universal models / milestones, each with its availability — an unavailable
 * spec is disabled and says why. Universal models list their depth, steps,
 * knee and training time; so does production, named first ("Universal 279 ·
 * depth 16 · …"). Quick picks for the common comparisons ("Production +
 * universal" leaves out the universal spec production already runs); a filter
 * for a long list of universal models. */
import { useMemo, useState } from "react";
import { useResource } from "../../../api/query";
import { Button, Callout, Checkbox, Input, Skeleton, Tooltip } from "../../../ui";
import { URLS, type ModelSpecRow, type ModelsPayload } from "./api";
import {
  groupModels, productionModelLabel, productionUniversalSpec, universalDetailText,
} from "./model";
import "./results.css";

export function useModels() {
  return useResource<ModelsPayload>(URLS.models, [], { ttl: 60_000 });
}

function detail(m: ModelSpecRow): string {
  const text = universalDetailText(m);
  return m.kind === "production" ? [productionModelLabel(m), text].filter(Boolean).join(" · ") : text;
}

/** The groups long enough to filter (more than 8 rows), with the filter's words. */
const FILTERED: Record<string, { placeholder: string; none: string }> = {
  universal: { placeholder: "Filter universal models", none: "No universal model matches." },
};

export function ModelPicker({ value, onChange, compact = false }: {
  value: readonly string[]; onChange: (specs: string[]) => void; compact?: boolean;
}) {
  const models = useModels();
  const [q, setQ] = useState<Record<string, string>>({});
  const offered = useMemo(() => models.data?.models ?? [], [models.data]);
  const selected = new Set(value);
  const groups = useMemo(() => groupModels(offered), [offered]);
  const available = offered.filter((m) => m.available);
  // the runnable universal models
  const universalGroup = groups.find((g) => g.id === "universal");
  const universal = (universalGroup?.items ?? []).filter((m) => m.available).map((m) => m.spec);
  const set = (specs: Iterable<string>) => {
    const want = new Set(specs);
    onChange(offered.map((m) => m.spec).filter((s) => want.has(s)));
  };
  const toggle = (spec: string, on: boolean) => {
    const next = new Set(selected);
    if (on) next.add(spec); else next.delete(spec);
    set(next);
  };
  if (models.loading) return <Skeleton lines={4} />;
  if (!models.data) {
    return (
      <Callout tone="bad" title="Could not load the model catalogue"
        action={<Button size="sm" onClick={models.reload}>Retry</Button>}>
        {models.error?.message ?? "No data."}
      </Callout>
    );
  }
  const production = available.filter((m) => m.kind === "production").map((m) => m.spec);
  // the universal spec production runs (a universal model is production): `production` covers it
  const runsAlready = productionUniversalSpec(offered);
  return (
    <div className="res-models" data-compact={compact || undefined}>
      <div className="res-models__quick" role="group" aria-label="Quick picks">
        <Button size="sm" variant="subtle" onClick={() => set(production)}>
          Production
        </Button>
        {universalGroup && (
          <Button size="sm" variant="subtle" disabled={!universal.length}
            onClick={() => set([...production, ...universal.filter((s) => !production.length || s !== runsAlready)])}>
            Production + universal
          </Button>
        )}
        {universalGroup && (
          <Button size="sm" variant="subtle" disabled={!universal.length} onClick={() => set([...selected, ...universal])}>
            + all universal
          </Button>
        )}
        <Button size="sm" variant="ghost" disabled={!value.length} onClick={() => onChange([])}>Clear</Button>
        <span className="res-models__count muted">{value.length} selected</span>
      </div>
      {groups.map((g) => {
        const filter = FILTERED[g.id];
        const needle = (q[g.id] ?? "").trim().toLowerCase();
        const items = filter && needle
          ? g.items.filter((m) => `${m.spec} ${m.label} ${detail(m)}`.toLowerCase().includes(needle)) : g.items;
        return (
          <fieldset key={g.id} className="res-models__group" data-group={g.id}>
            <legend>
              {g.label}
              {filter && <span className="muted"> ({g.items.length})</span>}
            </legend>
            {filter && g.items.length > 8 && (
              <Input size="sm" value={q[g.id] ?? ""} onChange={(v) => setQ({ ...q, [g.id]: v })} icon="search" clearable
                placeholder={filter.placeholder} aria-label={filter.placeholder} className="res-models__filter" />
            )}
            <div className="res-models__list">
              {items.map((m) => {
                const line = (
                  <Checkbox checked={selected.has(m.spec)} disabled={!m.available}
                    onChange={(on) => toggle(m.spec, on)}>
                    <span className="res-models__name mono">{m.spec}</span>
                    {!compact && <span className="res-models__detail muted">{m.available ? detail(m) : m.reason}</span>}
                  </Checkbox>
                );
                const tip = [m.label, m.available ? detail(m) : `unavailable: ${m.reason ?? "?"}`].filter(Boolean).join(" — ");
                return (
                  <Tooltip key={m.spec} content={tip}>
                    <span className="res-models__item" data-unavailable={!m.available || undefined}>{line}</span>
                  </Tooltip>
                );
              })}
              {!items.length && <span className="muted">{filter?.none ?? "Nothing to pick."}</span>}
            </div>
          </fieldset>
        );
      })}
    </div>
  );
}
