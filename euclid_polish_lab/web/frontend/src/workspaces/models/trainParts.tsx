/* The parts of the Train tab: one model's row, the grid of setting fields, the
   Continue picker and the "Running batch" strip. */
import { useMemo, useState } from "react";
import { Link } from "react-router-dom";
import { useJobsFeed } from "../../api/jobs";
import { openInspector } from "../../app/inspector";
import { pagePath } from "../../app/nav";
import { LOSS_COLOR } from "../../colors";
import { Badge, Button, Caption, Checkbox, Field, IconButton, Input, Select } from "../../ui";
import { ParamField } from "../runs/steps/ParamField";
import { useTrainingJobs } from "./api";
import { runningBatches } from "./model";
import {
  lacksRealCutouts, MODEL_KINDS, rowFields, settingLabel, settingText,
  type ModelKind, type ModelRow, type SettingField, type StartModel, type TrainMode, type TrainSchema, type Values,
} from "./trainModel";
import { resumeStep } from "./trainContinue";
import { nameOf, type Preview } from "./trainSummary";
import { stepText } from "../shared/modelName";

/** The controls of some settings; one that differs from the recipe is marked. */
export function SettingFields({ fields, values, recipe, onChange }: {
  fields: readonly SettingField[]; values: Values; recipe: Values; onChange: (p: Values) => void;
}) {
  return <>
    {fields.map((f) => (
      <div key={f.name} className={f.list ? "mdl-spec__wide" : undefined}>
        <ParamField param={f} label={settingLabel(f.name)} value={values[f.name] ?? ""}
          changed={(values[f.name] ?? "") !== (recipe[f.name] ?? "")} onChange={(v) => onChange({ [f.name]: v })} />
      </div>
    ))}
  </>;
}

/** One new model: which network, then its own settings. */
export function ModelRowEditor({ schema, row, i, mode, fixedKind, baseline, onKind, onChange, onRemove, onDuplicate, canRemove }: {
  schema: TrainSchema; row: ModelRow; i: number; mode: TrainMode;
  /** The source of a fork decides the network (not known: null). */
  fixedKind: boolean;
  /** The values of the cloned job: a field that differs from them is marked. */
  baseline?: Values;
  onKind: (k: ModelKind) => void; onChange: (p: Partial<ModelRow>) => void; onRemove: () => void; onDuplicate: () => void; canRemove: boolean;
}) {
  const [open, setOpen] = useState(() => lacksRealCutouts(row));
  const recipe = baseline ?? (row.kind ? schema.recipes[row.kind].values : row.values);
  const fields = rowFields(schema, row, mode);
  const penalties = fields.filter((f) => f.group === "penalties");
  const set = (p: Values) => onChange({ values: { ...row.values, ...p } });
  // A penalty is on while its weight is not 0; the weights are the fields that are 0 when unset.
  const on = penalties.flatMap((f) => {
    const text = f.unset === "0" ? settingText(f, row.values[f.name]) : null;
    return text ? [`${settingLabel(f.name)} ${text}`] : [];
  });
  return (
    <div className="mdl-spec__row" role="group" aria-label={`Model ${i + 1}`}>
      <span className="mdl-spec__idx">#{i + 1}</span>
      <Field label="Model">
        <Select value={row.kind ?? ""} placeholder="unknown" disabled={fixedKind} onChange={(v) => onKind(v as ModelKind)} options={MODEL_KINDS.map((k) => ({ value: k, label: k }))} />
      </Field>
      <SettingFields fields={fields.filter((f) => f.group !== "penalties")} values={row.values} recipe={recipe} onChange={set} />
      {/* A text input: a number input hides what it cannot read, and the seed would silently be drawn. */}
      <Field label="Seed"><Input inputMode="numeric" value={row.seed} onChange={(v) => onChange({ seed: v })} placeholder="auto" /></Field>
      {penalties.length > 0 && (
        <div className="mdl-row mdl-spec__full">
          <Caption>{on.length ? on.join(" · ") : "No penalties"}</Caption>
          <Button size="sm" variant="ghost" aria-expanded={open} onClick={() => setOpen(!open)}>{open ? "Hide the penalties" : "Edit the penalties"}</Button>
        </div>
      )}
      {open && <SettingFields fields={penalties} values={row.values} recipe={recipe} onChange={set} />}
      <div className="mdl-row mdl-spec__tools">
        <IconButton icon="copy" size="sm" label={`Duplicate model ${i + 1}`} onClick={onDuplicate} />
        <IconButton icon="close" size="sm" label={`Remove model ${i + 1}`} onClick={onRemove} disabled={!canRemove} />
      </div>
    </div>
  );
}

/** A model's steps on its card; a checkpoint before the last step is where a continue run starts. */
function stepsLine(model: StartModel, preview: Preview | null): string {
  const from = resumeStep(model, preview);
  return from != null && model.trained != null && from < model.trained
    ? `${stepText(model.trained)} trained, continues from its checkpoint at ${stepText(from)}` : model.steps;
}

export function ContinuePicker({ rows, picked, production, preview, onChange }: {
  rows: StartModel[]; picked: string[]; production?: string | null; preview: Preview | null; onChange: (v: string[]) => void;
}) {
  const set = new Set(picked);
  const timeouts = rows.filter((m) => m.timeout).map((m) => m.name);
  return (
    <div className="mdl-stack mdl-stack--tight">
      <div className="mdl-row">
        <span className="mdl-muted">{picked.length} selected</span>
        <Button size="sm" variant="ghost" disabled={!timeouts.length} onClick={() => onChange(timeouts)}>TIMEOUT models ({timeouts.length})</Button>
        <Button size="sm" variant="ghost" onClick={() => onChange(rows.map((m) => m.name))}>all</Button>
        <Button size="sm" variant="ghost" disabled={!picked.length} onClick={() => onChange([])}>none</Button>
      </div>
      <div className="mdl-picker" role="group" aria-label="Models to continue">
        {rows.map((m) => (
          <label key={m.name} className="mdl-pick" data-on={set.has(m.name)} style={m.loss ? { ["--sw" as string]: LOSS_COLOR[m.loss] } : undefined}>
            <span className="mdl-pick__top">
              <span title={m.name}>{nameOf(m.name, m.kind)}{m.timeout ? " ⚠" : ""}</span>
              <Checkbox checked={set.has(m.name)} aria-label={`Continue ${nameOf(m.name, m.kind)}`}
                onChange={(on) => onChange(on ? [...picked, m.name] : picked.filter((x) => x !== m.name))} />
            </span>
            <span className="mdl-pick__meta">{stepsLine(m, preview)} · {m.recipe}</span>
            {m.name === production && <Badge size="sm" tone="info">production</Badge>}
          </label>
        ))}
      </div>
    </div>
  );
}

/** The live SLURM ensemble_train jobs (Runs › Live's feed), one line each. */
export function RunningBatch() {
  const feed = useJobsFeed();
  const jobs = useTrainingJobs();
  const batches = useMemo(() => runningBatches(feed.slurm, jobs.data?.jobs ?? []), [feed.slurm, jobs.data]);
  if (!batches.length) return null;
  return (
    <section className="mdl-batch" aria-label="Running batch">
      {batches.map((b) => (
        <p key={b.jobid} className="mdl-batch__line">
          <span className="mdl-dot" data-tone={b.state === "PENDING" ? "info" : "good"} aria-hidden />
          <strong>Running batch</strong>
          <span>{b.text}</span>
          <Button size="sm" variant="ghost" onClick={() => openInspector({ kind: "job", id: `slurm/${b.jobid}` })}>Monitor</Button>
          <Link to={pagePath("runs", { tab: "live" })}>Runs › Live</Link>
        </p>
      ))}
    </section>
  );
}
