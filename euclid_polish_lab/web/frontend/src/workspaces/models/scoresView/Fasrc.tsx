/* The models trained on FASRC that are not here: the callout with its pull
   buttons and the table with one row each. */
import { Table, Badge, Button, Callout, Caption, Tooltip, type Column } from "../../../ui";
import { formatRelative } from "../../../format";
import { modelName } from "../../shared/modelName";
import type { UniversalFasrcRow } from "../api";
import { pullUniversal } from "../jobs";
import { fasrcKind, fasrcSplit, numbersText, stepsShort } from "../universal";

const plural = (n: number, one: string, many = `${one}s`) => `${n} ${n === 1 ? one : many}`;
const stateText = (r: UniversalFasrcRow) => (r.state ?? (r.finished ? "finished" : "running")).toLowerCase();

export function pullRow(r: UniversalFasrcRow) {
  const kind = fasrcKind(r);
  void pullUniversal([r.name], kind === "again" ? { again: true } : kind === "try" ? { state: r.state ?? "unfinished" } : {});
}

function stateCell(r: UniversalFasrcRow) {
  const kind = fasrcKind(r);
  if (kind === "training") return <Badge tone="info" size="sm" dot>{stateText(r)}</Badge>;
  if (kind === "try") return <Badge tone="warn" size="sm">{stateText(r)}</Badge>;
  if (kind === "again") {
    return (
      <Tooltip content="Registered as a model, but its last pull left no checkpoint here">
        <span tabIndex={0} className="mdl-warn">{stateText(r)} · not pulled</span>
      </Tooltip>
    );
  }
  return <span className="mdl-muted">{stateText(r)}</span>;
}

const COLUMNS: Column<UniversalFasrcRow>[] = [
  { header: "Model", cell: (r) => <span className="mdl-member" title={r.name}>{modelName(r.name, "short")}</span> },
  { header: "Depth", align: "right", cell: (r) => <span className="mdl-tnum">{r.num_res_blocks ?? "—"}</span> },
  { header: "Steps", align: "right", cell: (r) => <span className="mdl-tnum">{stepsShort(r.steps)}</span> },
  { header: "Knee", cell: (r) => r.knee ?? "—" },
  { header: "State", cell: stateCell },
  { header: "Partition", cell: (r) => r.partition ?? "—" },
  { header: "Jobs", cell: (r) => <span className="mdl-mono">{r.jobids.join(", ") || "—"}</span> },
  { header: "Submitted", cell: (r) => (r.submitted_at ? formatRelative(r.submitted_at) : "—") },
];

type Props = { rows: readonly UniversalFasrcRow[]; offline: boolean; offlineTip: string; busy: boolean };

/** One row: what finished or failed there, and the pull buttons. */
export function FasrcCallout({ rows, offline, offlineTip, busy }: Props) {
  const split = fasrcSplit(rows);
  const failed = rows.filter((r) => fasrcKind(r) === "try").map((r) => `${modelName(r.name, "short")} ${stateText(r)}`).join(", ");
  const text = [
    split.finished.length ? `${plural(split.finished.length, "model")} finished on FASRC and ${split.finished.length === 1 ? "is" : "are"} not here: ${numbersText(split.finished)}` : null,
    split.again.length ? `${plural(split.again.length, "model")} registered here with no checkpoint (the last pull failed): ${numbersText(split.again)}` : null,
    split.failed.length ? `${plural(split.failed.length, "model")} ended without a clean finish (${failed}): try ${split.failed.length === 1 ? "it" : "each"} from the table below` : null,
    split.training.length ? `${plural(split.training.length, "model")} still training: ${numbersText(split.training)}` : null,
  ].filter(Boolean).join("; ");
  if (!text) return null;
  return (
    <Callout tone={split.again.length || split.failed.length ? "warn" : "info"} dense action={(split.finished.length > 0 || split.again.length > 0) && (
      <span className="mdl-row">
        {split.finished.length > 0 && (
          <Tooltip content={offline ? offlineTip : "Registers them as models and copies their checkpoints"}>
            <span><Button size="sm" icon="download" disabled={offline || busy} loading={busy} onClick={() => void pullUniversal(split.finished)}>
              Pull {plural(split.finished.length, "model")} from FASRC
            </Button></span>
          </Tooltip>
        )}
        {split.again.length > 0 && (
          <Tooltip content={offline ? offlineTip : "Copies their checkpoints again: they are registered, but the last pull left none here"}>
            <span><Button size="sm" icon="download" disabled={offline || busy} onClick={() => void pullUniversal(split.again, { again: true })}>
              Pull {plural(split.again.length, "model")} again
            </Button></span>
          </Tooltip>
        )}
      </span>
    )}>
      {text}.
    </Callout>
  );
}

export function FasrcTable({ rows, offline, offlineTip, busy }: Props) {
  if (!rows.length) return null;
  const columns: Column<UniversalFasrcRow>[] = [...COLUMNS, {
    header: "", cell: (r) => {
      const kind = fasrcKind(r);
      if (kind === "training") return null;
      const label = kind === "again" ? "Pull again" : kind === "try" ? "Try pull" : "Pull";
      return (
        <Tooltip content={offline ? offlineTip : kind === "try" ? `Its job ended ${stateText(r)}: FASRC may hold no checkpoint (then nothing is registered)`
          : kind === "again" ? "Copies its checkpoint again (it is registered as a model)" : "Registers it as a model and copies its checkpoint"}>
          <span><Button size="sm" variant="ghost" disabled={offline || busy} aria-label={`${label} ${modelName(r.name, "short")}`}
            onClick={() => pullRow(r)}>{label}</Button></span>
        </Tooltip>
      );
    },
  }];
  return (
    <section className="mdl-stack mdl-stack--tight" aria-labelledby="scores-fasrc-title">
      <h2 id="scores-fasrc-title" className="mdl-h2">On FASRC, not here</h2>
      <Caption>
        Pull: finished COMPLETED or TIMEOUT. Try pull: the job ended otherwise, so FASRC may hold no checkpoint (the pull then
        refuses and registers nothing). Pull again: registered here, but the last pull left no checkpoint.
      </Caption>
      <Table className="mdl-table-mini" aria-label="Models on FASRC" columns={columns} rows={[...rows]} rowKey={(r) => r.name} />
    </section>
  );
}
