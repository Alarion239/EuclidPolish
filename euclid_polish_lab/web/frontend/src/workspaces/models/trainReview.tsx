/* Models › Train › before the submit: how the run differs from the recipe or
   from the cloned job, and "What will be submitted" — each model's resolved
   settings, where and for how long, the raw command folded, and the button.
   The same facts are in the confirmation. */
import type { ReactNode } from "react";
import { Badge, Callout, Card, CardBody, CardHead, CopyButton, Details, FactsList, type Fact } from "../../ui";
import {
  comparedWith, continueLength, dataFacts, diffFacts, groupModels, modelFacts, nameOf, namesOf, sameAs,
  type Estimate, type ModelGroup, type Preview, type WeightsFrom,
} from "./trainSummary";
import type { SettingField } from "./trainModel";

/** The models of an add or fork run do not exist yet: their numbers are a
 *  forecast while nobody can check them (`unsure`). */
const forecast = (preview: Preview | null, unsure: boolean): boolean => unsure && preview?.mode !== "continue";

export function DiffCard({ preview, fields, resources, note, unsure }: {
  preview: Preview | null; fields: readonly SettingField[]; unsure: boolean;
  /** What a clone asks of the cluster that its job did not. */
  resources: Fact[];
  note?: ReactNode;
}) {
  const c = preview?.comparison, models = preview?.models ?? [];
  const guess = forecast(preview, unsure);
  const facts = c ? [...diffFacts(c, models, fields, guess), ...resources] : [];
  const unknown = c?.unknown.length
    ? namesOf(c.unknown.map((i) => models[i].name), models[c.unknown[0]]?.network ?? null, guess) : null;
  // With nothing to compare with, no "identical" is claimed.
  const comparable = !!c && c.unknown.length < models.length;
  return (
    <Card>
      <CardHead title={c ? comparedWith(c) : "How it differs"} />
      <CardBody>
        <div className="mdl-stack mdl-stack--tight trn-facts">
          {note}
          {!preview && <p className="mdl-note">Shown once the run is complete enough to preview.</p>}
          {facts.length > 0 && <FactsList facts={facts} />}
          {c && comparable && !c.rows.length && <p className="mdl-note">{sameAs(c)}</p>}
          {unknown && <p className="mdl-note">No record of how {unknown} was trained, so there is nothing to compare with.</p>}
        </div>
      </CardBody>
    </Card>
  );
}

function ModelBlock({ group, fields, length, production, from, guess }: {
  group: ModelGroup; fields: readonly SettingField[]; length: string | null; production?: string | null;
  from: WeightsFrom; guess: boolean;
}) {
  return (
    <section>
      <h3 className="trn-model">
        <span title={group.names.join(", ")}>{namesOf(group.names, group.model.network, guess)}</span>
        {production && group.names.includes(production) && <Badge size="sm" tone="info">production</Badge>}
      </h3>
      <FactsList facts={modelFacts(group.model, fields, length, from)} />
    </section>
  );
}

/** Each model's facts (the same ones together), then the data options they share. */
export function ModelFacts({ preview, fields, production, unsure }: {
  preview: Preview; fields: readonly SettingField[]; production?: string | null; unsure: boolean;
}) {
  const from: WeightsFrom = preview.mode === "continue" ? "own" : preview.mode === "fork" ? "source" : null;
  const guess = forecast(preview, unsure);
  const length = continueLength(Object.fromEntries(Object.entries({ ...preview.params, mode: preview.mode })
    .map(([k, v]) => [k, String(v ?? "")])));
  const models = preview.models;
  if (!models) {
    return (
      <p className="trn-model">
        {guess ? <span title={preview.member_names.join(", ")}>{namesOf(preview.member_names, null, true)}</span>
          : preview.member_names.map((n) => <span key={n} title={n}>{nameOf(n, null)}</span>)}
      </p>
    );
  }
  const groups = groupModels(models);
  const data = groups.map((g) => dataFacts(g.model, fields));
  const shared = data.every((d) => JSON.stringify(d) === JSON.stringify(data[0]));
  return (
    <>
      {groups.map((g, i) => (
        <div key={g.names.join()} className="mdl-stack mdl-stack--tight">
          <ModelBlock group={g} fields={fields} length={length} production={production} from={from} guess={guess} />
          {!shared && <FactsList facts={data[i]} />}
        </div>
      ))}
      {shared && data[0]?.length > 0 && <FactsList facts={data[0]} />}
    </>
  );
}

/** The partition, the resources and the run's layout. */
export function whereFacts(preview: Preview | null, run: { partition: string; billed: boolean; resources: string; count: number }): Fact[] {
  const array = preview?.array;
  return [
    { label: "Run on", value: `${run.partition} (${run.billed ? "billed" : "free"})` },
    { label: "Per model", value: run.resources },
    array ? { label: "At once", value: `${Math.min(array.max_parallel, array.tasks)} of ${array.tasks} models (a job array)` } : null,
    preview ? { label: "Seed", value: preview.base_seed != null ? String(preview.base_seed) : "drawn at submit" } : null,
    { label: "Code", value: "what FASRC has checked out when the job starts" },
  ].filter(Boolean) as Fact[];
}

function Command({ preview }: { preview: Preview }) {
  const flags = (list: string[] | undefined) => <span className="mdl-mono">{list!.join(" ")}</span>;
  return (
    <Details summary="The command" className="trn-command">
      <div className="mdl-stack mdl-stack--tight">
        {!!preview.overridden?.length && <p className="mdl-note">A model's --member-spec replaces {flags(preview.overridden)}.</p>}
        {!!preview.unread?.length && <p className="mdl-note">A continued model keeps its own and does not read {flags(preview.unread)}.</p>}
        <div className="mdl-row mdl-row--top">
          <pre className="mdl-cmd" aria-label="Final command">{preview.command_text}</pre>
          <CopyButton value={preview.command_text} label="Copy the command" />
        </div>
      </div>
    </Details>
  );
}

export function SubmitCard({ preview, error, fields, estimate, where, production, unsure, foot }: {
  preview: Preview | null; error: string | null; fields: readonly SettingField[]; unsure: boolean;
  estimate: Estimate; where: Fact[]; production?: string | null;
  /** The button and what stands beside it. */
  foot: ReactNode;
}) {
  return (
    <Card className="trn-submit" aria-label="What will be submitted">
      <CardHead title="What will be submitted" />
      <CardBody>
        <div className="trn-submit__body trn-facts">
          {error && <Callout tone="bad" title="The submit would be refused"><span className="mdl-mono">{error}</span></Callout>}
          <p className="trn-estimate" role="status">{estimate.line}</p>
          {estimate.over && <Callout tone="warn" dense>{estimate.over}</Callout>}
          <FactsList facts={where} />
          {preview && <ModelFacts preview={preview} fields={fields} production={production} unsure={unsure} />}
          {preview && <Command preview={preview} />}
        </div>
        <div className="trn-submit__foot">{foot}</div>
      </CardBody>
    </Card>
  );
}

/** The confirmation's text: what, where, how long. */
export function ConfirmBody({ preview, fields, estimate, where, unsure }: {
  preview: Preview; fields: readonly SettingField[]; estimate: Estimate; where: Fact[]; unsure: boolean;
}) {
  return (
    <div className="mdl-stack mdl-stack--tight trn-facts">
      <p className="trn-estimate">{estimate.line}</p>
      {estimate.over && <p>{estimate.over}</p>}
      <FactsList facts={where} />
      <ModelFacts preview={preview} fields={fields} unsure={unsure} />
      <p>It waits in the local queue when another job is active.</p>
    </div>
  );
}
