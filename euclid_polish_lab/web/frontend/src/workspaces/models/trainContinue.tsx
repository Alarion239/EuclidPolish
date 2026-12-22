/* Models › Train › Continue: where each model really starts. A continued model
   resumes from its last validation, or from its best checkpoint in the folder of
   an older run, which may lie well before the last step it trained; "up to step N" and the learning-rate restart count from
   there. */
import { Button, Callout } from "../../ui";
import { stepText } from "../shared/modelName";
import type { TrainingJob } from "./api";
import type { StartModel } from "./trainModel";
import { nameOf, type Preview } from "./trainSummary";

/** The step a continued model resumes from: as the preview read its checkpoint,
 *  else (until the preview answers) the scored best checkpoint, else the last step it trained. */
export function resumeStep(model: StartModel | undefined, preview: Preview | null): number | null {
  if (!model) return null;
  return preview?.models?.find((m) => m.name === model.name)?.from_step ?? model.served ?? model.trained;
}

/** The steps each picked model trains up to `target`; null where its start is
 *  not known. */
export function stepsToTarget(starts: readonly StartModel[], picked: readonly string[], target: number, preview: Preview | null): (number | null)[] {
  return picked.map((name) => {
    const from = resumeStep(starts.find((m) => m.name === name), preview);
    return from == null ? null : Math.max(0, target - from);
  });
}

/** Under "Up to step": what each model will really train. */
export function TrainsNote({ starts, picked, target, preview }: {
  starts: readonly StartModel[]; picked: readonly string[]; target: number; preview: Preview | null;
}) {
  const trains = stepsToTarget(starts, picked, target, preview);
  return (
    <ul className="mdl-note trn-trains">
      {picked.map((name, i) => {
        const model = starts.find((m) => m.name === name), from = resumeStep(model, preview), n = trains[i];
        const who = nameOf(name, model?.kind ?? null);
        return (
          <li key={name}>
            {n == null ? `The step ${who} continues from is not known on this machine.`
              : n > 0 ? `${who} trains ${stepText(n)} steps, from ${stepText(from!)}`
                : `${who} is skipped: its checkpoint is at ${stepText(from!)}`}
          </li>
        );
      })}
    </ul>
  );
}

/** Continuing finished runs restarts the learning-rate cosine: say so, and offer a fork. */
export function FinishedNote({ starts, jobs, picked, preview, onFork }: {
  starts: readonly StartModel[]; jobs: readonly TrainingJob[]; picked: readonly string[]; preview: Preview | null; onFork: () => void;
}) {
  const models = picked.map((n) => starts.find((m) => m.name === n));
  if (!models.length || !models.every((m) => m && !m.timeout && m.target_steps)) return null;
  const made = jobs.find((j) => j.mode !== "continue" && j.member_names.includes(picked[0]))?.params;
  const froms = models.map((m) => resumeStep(m, preview) ?? m!.target_steps!);
  const at = [...new Set(froms)].map((s) => stepText(s)).join(", ");
  const rates = made?.lr_final && made?.lr_peak ? `from ${String(made.lr_final)} towards ${String(made.lr_peak)}` : "from its floor";
  return (
    <Callout tone="warn" title={models.length === 1 ? "This run is finished" : "These runs are finished"}
      action={<Button size="sm" onClick={onFork}>Fork instead</Button>}>
      Continuing restarts the cosine: the learning rate rises again, {rates}, at step {at}.
    </Callout>
  );
}
