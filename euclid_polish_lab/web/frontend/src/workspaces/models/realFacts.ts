/* The real-field facts of models: each spec's newest Sky › Compare run that
   scored the CURRENT model (universal.ts realPicks), used by the Scores
   table and the model inspector. The production model also takes a run of
   `production`, which runs it. Reads only. */
import { useMemo, useState } from "react";
import { useExperimentDetails, useExperiments, useModelCatalog } from "./api";
import { preferCurrent, realPicks, type RealPick } from "./universal";

export function useRealFacts(specs: readonly string[], productionSpec: string | null): (spec: string) => RealPick | undefined {
  const exps = useExperiments();
  const catalog = useModelCatalog();
  const all = useMemo(() => [...specs, ...(productionSpec ? ["production"] : [])], [specs, productionSpec]);
  const [ids, setIds] = useState<string[]>([]);
  const records = useExperimentDetails(ids);
  // An unreadable catalog leaves every run "earlier" (nothing proven current), never "checking…" forever.
  const catalogFailed = !!catalog.error && !catalog.data;
  const real = useMemo(() => realPicks(all, exps.data?.experiments, records.details,
    catalog.data ?? (catalogFailed ? { models: [] } : null), undefined, records.failed), [all, exps.data, records, catalog.data, catalogFailed]);
  if (real.ids.join(",") !== ids.join(",")) setIds(real.ids); // state derived from the previous render
  return (spec) => (!exps.data && exps.loading ? { state: "loading" }
    : spec === productionSpec ? preferCurrent(real.picks.get(spec), real.picks.get("production")) : real.picks.get(spec));
}
