/* The real-field facts of models: each spec's newest Sky › Compare run that
   scored the CURRENT model (realPicks.ts), used by the Scores table and the
   model inspector. Reads only. */
import { useMemo, useState } from "react";
import { useExperimentDetails, useExperiments, useModelCatalog } from "./api";
import { newestRun, realPicks, type RealPick } from "./realPicks";

export type RealFacts = {
  pickOf: (spec: string) => RealPick | undefined;
  /** The newest run's id (a new comparison can take its tiles). */
  lastRun: string | null;
  /** True when the runs could not be read; `reload` reads them again. */
  failed: boolean;
  reload: () => void;
};

export function useRealFacts(specs: readonly string[]): RealFacts {
  const exps = useExperiments();
  const catalog = useModelCatalog();
  const [ids, setIds] = useState<string[]>([]);
  const records = useExperimentDetails(ids);
  const catalogFailed = !!catalog.error && !catalog.data;
  const real = useMemo(() => realPicks(specs, exps.data?.experiments, records.details,
    catalogFailed ? "failed" : catalog.data, undefined, records.failed), [specs, exps.data, records, catalog.data, catalogFailed]);
  if (real.ids.join(",") !== ids.join(",")) setIds(real.ids); // state derived from the previous render
  const failed = !!exps.error && !exps.data;
  return {
    pickOf: (spec) => (failed ? undefined : !exps.data ? { state: "loading" } : real.picks.get(spec)),
    lastRun: newestRun(exps.data?.experiments)?.id ?? null,
    failed,
    reload: () => void exps.reload(),
  };
}
