/* The Scores table: the models and the milestones without a score, with each
   band's ∫PSNR (the best current value in bold), the difference from
   production, the noise the model was trained on, and the action that scores
   it. Rows can be ticked for Sky › Compare. */
import { useMemo, type ReactNode } from "react";
import { Link, useNavigate } from "react-router-dom";
import { modelColor } from "../../../charts/Plot";
import { formatDate } from "../../../format";
import { Badge, DataTable, IconButton, Menu, Segmented, Tooltip, toast, type DataColumn } from "../../../ui";
import { modelName, stepText } from "../../shared/modelName";
import { BAND_SHORT } from "../api";
import { openMember } from "../common";
import { pullUniversal, scoreUniversal, setProduction } from "../jobs";
import { compareRunPath, db, dbDelta } from "../model";
import { bestPerBand, scoreCommand, type ScoreRow } from "../scores";
import {
  STATUS_TEXT, compareHref, hardwareText, hoursText, kneeWords, learnedKneesText, stepImplText, type RealPick,
} from "../universal";

export type ScoresTableProps = {
  rows: readonly ScoreRow[];
  bands: readonly string[];
  ids: readonly string[];
  prodName: string | null;
  nFields: number;
  offline: boolean;
  pickOf: (spec: string) => RealPick | undefined;
  selected: readonly string[];
  onSelected: (keys: string[]) => void;
  /** Every unscored milestone, or each model's last one. */
  all: boolean;
  onAll: (all: boolean) => void;
  nMilestones: number;
};

const STALE_DELTA = "A stale score (an earlier checkpoint or other test fields): re-score the model before reading this Δ";

export function copyScoreCommand(name: string) {
  const command = scoreCommand(name);
  const tell = () => toast.info("Run this from the project folder", { description: command });
  if (!navigator.clipboard) tell();
  else void navigator.clipboard.writeText(command).then(() => toast.success("Scoring command copied", { description: command }), tell);
}

function RealHoles({ pick }: { pick: RealPick | undefined }) {
  if (!pick || pick.state === "none") return <span className="mdl-faint">—</span>;
  if (pick.state === "loading") return <span className="mdl-faint">checking…</span>;
  if (pick.state === "earlier") {
    return (
      <Tooltip content={`The newest Sky › Compare run of this model${pick.created ? ` (${formatDate(pick.created)})` : ""} scored an earlier checkpoint. Compare it on real sky again.`}>
        <span tabIndex={0} className="mdl-faint">earlier fit</span>
      </Tooltip>
    );
  }
  const b = pick.bench;
  const w = b.worst;
  const per = b.bands.map((x) => `${x.short} ${x.pct == null ? "—" : x.pct.toFixed(1)}`).join(" · ");
  return (
    <Tooltip content={`Holes per band: ${per || "—"} % · from the Sky › Compare run ${pick.label ? `“${pick.label}”` : pick.expId} on ${pick.tileSet}${pick.created ? ` (${formatDate(pick.created)})` : ""}`}>
      <Link className="mdl-tnum" to={compareRunPath(pick.expId)}>
        {w?.pct != null ? `${w.short} ${w.pct.toFixed(0)}` : b.holeMean != null ? b.holeMean.toFixed(0) : "—"}
      </Link>
    </Tooltip>
  );
}

function statusCell(r: ScoreRow): ReactNode {
  if (!r.model) return <span className="mdl-faint">{STATUS_TEXT.unscored}</span>;
  if (r.model.status === "stale") return <Badge tone="warn" size="sm">{STATUS_TEXT.stale}</Badge>;
  return <span className={r.model.status === "scored" ? "mdl-muted" : "mdl-faint"}>{STATUS_TEXT[r.model.status]}</span>;
}

function stepsCell(r: ScoreRow): ReactNode {
  if (r.step == null) return "—";
  const served = r.model?.served_step;
  if (served == null || served === r.step) return stepText(r.step);
  return (
    <Tooltip content={`The score is of the checkpoint the model serves (step ${stepText(served)}), not of its last step (${stepText(r.step)})`}>
      <span tabIndex={0}>{stepText(served)}/{stepText(r.step)}</span>
    </Tooltip>
  );
}

function hoursCell(r: ScoreRow): ReactNode {
  const hours = r.model?.hours;
  if (hours == null) return "—";
  const parent = r.model?.forked_from;
  const short = (h: number) => hoursText(h).replace(/ h$/, "");
  if (parent?.hours == null) return short(hours);
  return (
    <Tooltip content={`${hoursText(hours)} here, forked from ${modelName(parent.id)} (${hoursText(parent.hours)})`}>
      <span tabIndex={0}>{short(hours)} + {short(parent.hours)}</span>
    </Tooltip>
  );
}

function RowMenu({ r, p }: { r: ScoreRow; p: ScoresTableProps }) {
  const navigate = useNavigate();
  const prodSpec = p.prodName ? `universal:${p.prodName}` : null;
  const name = modelName(r.spec, "short");
  const m = r.model;
  const known = p.ids.includes(r.name);
  const label = `${name} actions`;
  const items = [
    ...(m ? [{ label: "Inspect", onSelect: () => openMember(m.name) }] : []),
    { label: "Compare on real sky", disabled: !!m && !m.fingerprint, onSelect: () => navigate(compareHref([r.spec], prodSpec)) },
    ...(m?.fingerprint ? [{ label: m.status === "scored" ? "Re-score…" : "Score…",
      onSelect: () => void scoreUniversal([m.name], p.nFields, m.status === "scored") }] : []),
    // A milestone: its run's last step is the model itself, which a pull brings here to score.
    ...(!m && r.final && !known ? [{ label: "Pull the model from FASRC to score it…", disabled: p.offline,
      onSelect: () => void pullUniversal([r.name]) }] : []),
    ...(!m && r.final && known ? [{ label: "Score the model…", onSelect: () => void scoreUniversal([r.name], p.nFields) }] : []),
    ...(!m ? [{ label: "Copy the scoring command", onSelect: () => copyScoreCommand(r.name) }] : []),
    ...(m && m.class === "universal" && m.name !== p.prodName ? [{ type: "separator" as const },
      { label: "Make production…", disabled: !m.fingerprint,
        onSelect: () => void setProduction({ spec: m.spec, label: modelName(m.name) },
          p.prodName ? modelName(p.prodName) : "the current production model") }] : []),
  ];
  return <Menu label={label} trigger={<IconButton size="sm" icon="more" label={label} />} items={items} />;
}

function columnsOf(p: ScoresTableProps, best: Map<number, number>): DataColumn<ScoreRow>[] {
  const value = (v: number | null, i: number, r: ScoreRow) => {
    if (v == null) return <span className="mdl-faint">—</span>;
    const text = db(v);
    if (r.stale) return <span className="mdl-faint">{text}</span>;
    return v === best.get(i) ? <b>{text}</b> : text;
  };
  const rounded = (v: number | null) => (v == null ? null : Number(v.toFixed(4)));
  const pick = (r: ScoreRow) => (r.model ? p.pickOf(r.spec) : undefined);
  const current = (r: ScoreRow) => { const x = pick(r); return x?.state === "current" ? x.bench : null; };
  return [
    { id: "model", header: "Model", accessor: (r) => r.number * 1e9 + (r.step ?? 0), csv: (r) => r.spec, width: 136,
      cell: (r) => (
        <span className="mdl-member" title={r.spec}>
          <span className="mdl-swatch" data-ring={r.model?.mig || undefined} data-bare={!r.model || undefined}
            style={r.model ? { ["--sw" as string]: modelColor(r.name, p.ids) } : undefined} />
          {modelName(r.spec, "short", { step: r.model ? null : r.step })}
          {r.model && r.name === p.prodName && <Badge tone="info" size="sm">production</Badge>}
        </span>
      ) },
    { id: "mean", header: "∫PSNR", headerText: "∫PSNR, mean of the bands [dB]", numeric: true, width: 86,
      accessor: (r) => rounded(r.mean), cell: (r) => value(r.mean, -1, r) },
    ...p.bands.map((b, i): DataColumn<ScoreRow> => ({
      id: `b_${b}`, header: BAND_SHORT[b] ?? b, headerText: `∫PSNR, ${BAND_SHORT[b] ?? b} [dB]`, numeric: true, width: 58,
      accessor: (r) => rounded(r.bands[i] ?? null), cell: (r) => value(r.bands[i] ?? null, i, r),
    })),
    { id: "vsProduction", header: "vs prod.",
      headerText: `∫PSNR minus ${p.prodName ? `production's (${modelName(p.prodName)})` : "production's"} (dB)`, numeric: true, width: 72,
      accessor: (r) => r.vsProduction,
      cell: (r) => (r.stale && r.vsProduction != null
        ? <Tooltip content={STALE_DELTA}><span tabIndex={0} className="mdl-faint">{dbDelta(r.vsProduction)}*</span></Tooltip>
        : dbDelta(r.vsProduction)) },
    { id: "noise", header: "Noise", headerText: "the noise model it was trained on", width: 62, priority: 2,
      accessor: (r) => r.noise, cell: (r) => (r.noise ? <span title={r.model?.noise_model ?? undefined}>{r.noise}</span> : <span className="mdl-faint">—</span>) },
    { id: "steps", header: "Steps", numeric: true, width: 96, accessor: (r) => r.step, cell: stepsCell },
    { id: "hours", header: "Train h", headerText: "training time in hours (a fork: its own plus its parent's)", numeric: true, width: 112, priority: 3,
      accessor: (r) => (r.model?.hours == null ? null : Number(r.model.hours.toFixed(3))), cell: hoursCell },
    { id: "status", header: "Status", accessor: (r) => (r.model ? STATUS_TEXT[r.model.status] : STATUS_TEXT.unscored), width: 86, cell: statusCell },
    { id: "holes", header: "Real holes %", headerText: "real-data holes in the worst band (%), newest Sky › Compare run of this model",
      numeric: true, width: 112, priority: 4, accessor: (r) => current(r)?.worst?.pct ?? current(r)?.holeMean ?? null,
      cell: (r) => <RealHoles pick={pick(r)} /> },
    { id: "medianR", header: "R̃", headerText: "median SR/LR peak flux ratio on real sky", numeric: true, width: 60, priority: 5,
      accessor: (r) => current(r)?.medianR ?? null, cell: (r) => current(r)?.medianR?.toFixed(2) ?? "—" },
    { id: "depth", header: "Depth", numeric: true, hidden: true, width: 70, accessor: (r) => r.model?.depth ?? null },
    { id: "batch", header: "Batch", numeric: true, hidden: true, width: 70, accessor: (r) => r.model?.batch_size ?? null },
    { id: "crops", header: "Crops/field", numeric: true, hidden: true, width: 92, accessor: (r) => r.model?.crops_per_field ?? null },
    { id: "knee", header: "Knee", hidden: true, width: 100, accessor: (r) => (r.model ? kneeWords(r.model) : null),
      cell: (r) => (r.model ? <span title={learnedKneesText(r.model, p.bands) ?? undefined}>{kneeWords(r.model)}</span> : "—") },
    { id: "impl", header: "Step code", headerText: "how the training step ran (XLA / bf16)", hidden: true, width: 96,
      accessor: (r) => (r.model ? stepImplText(r.model) : null) },
    { id: "hardware", header: "Hardware", hidden: true, width: 130, accessor: (r) => (r.model ? hardwareText(r.model.hardware) : null),
      cell: (r) => (r.model ? <span title={r.model.hardware.jobs.join(", ") || undefined}>{hardwareText(r.model.hardware)}</span> : "—") },
    { id: "actions", header: "", sortable: false, filterable: false, csv: false, hideable: false, width: 52,
      cell: (r) => <RowMenu r={r} p={p} /> },
  ];
}

export function ScoresTable(p: ScoresTableProps) {
  const best = useMemo(() => bestPerBand(p.rows), [p.rows]);
  // Rebuilt each render: the real-field facts (`pickOf`) are read by the cells and their sort.
  const columns = columnsOf(p, best);
  return (
    <DataTable rows={p.rows} columns={columns} rowKey={(r) => r.key} aria-label="Models and unscored milestones" urlKey="u"
      defaultSort={[{ id: "mean", desc: true }, { id: "model", desc: true }]} exportName="model-scores" height={430}
      selectable dense className="mdl-scores" selected={p.selected} onSelectedChange={(keys) => p.onSelected(keys)}
      inspect={(r) => (r.model ? { kind: "member", id: r.name } : null)} empty="No model here yet."
      toolbar={p.nMilestones > 0 ? (
        <Segmented<"final" | "all"> size="sm" aria-label="Unscored milestones" value={p.all ? "all" : "final"}
          onChange={(v) => p.onAll(v === "all")}
          options={[{ value: "final", label: "Last step of each run" }, { value: "all", label: `All ${p.nMilestones} unscored` }]} />
      ) : undefined} />
  );
}
