/* Runs that were submitted from a shell are not in the job log until they are
 * imported: the confirmed job that reads them from the cluster, and the
 * callout shown when the newest model has no run on record. */
import { useJob } from "../../api/jobs";
import { invalidate } from "../../api/query";
import { formatDateTime } from "../../format";
import { Button, Callout, confirm, toast } from "../../ui";
import { modelName } from "../shared/modelName";
import { HISTORY_IMPORT_URL, type HistoryImportResult } from "./api";
import { ConnectionBar } from "./Connection";
import type { MissingRuns } from "./historyModel";

/** What the import reads, said before it starts (web/cluster/history_import.py). */
const READS = "It reads your job accounting (sacct, up to 400 days back), the settings file of each model folder and "
  + "the list of log files on the cluster, and adds the finished runs this log lacks, marked CLI. It only reads there; "
  + "nothing is submitted or changed. Running and queued jobs stay on Runs › Live.";

export function importSummary(r: HistoryImportResult): string {
  const without = r.members_without_a_job?.length ?? 0;
  return `Added ${r.added} run${r.added === 1 ? "" : "s"}, updated ${r.updated}`
    + (without ? `; ${without} model folder${without === 1 ? "" : "s"} matched no single job` : "");
}

export function useImportRuns() {
  const job = useJob("fasrc-history-import");
  async function run() {
    if (!(await confirm({ title: "Import runs from FASRC?", message: READS, confirmLabel: "Import" }))) return;
    await job.run(HISTORY_IMPORT_URL, { confirm: "1" }, {
      onDone: (j) => {
        void invalidate("/api/fasrc/history");
        if (j.status === "done" && j.result) toast.success(importSummary(j.result as HistoryImportResult));
      },
    });
  }
  return { job, run };
}

export function MissingRunsCallout({ missing, connected, busy, onImport }: {
  missing: MissingRuns; connected: boolean; busy: boolean; onImport: () => void;
}) {
  const last = missing.lastSubmitted ? `The newest run on record was submitted ${formatDateTime(missing.lastSubmitted)}. ` : "No run is on record. ";
  return (
    <Callout tone="warn" dense title={`${modelName(`member_${missing.model}`)} has no run on record`}
      action={connected ? <Button size="sm" loading={busy} onClick={onImport}>Import runs from FASRC…</Button> : <ConnectionBar />}>
      {last}Runs submitted from a shell are missing until they are imported.
    </Callout>
  );
}
