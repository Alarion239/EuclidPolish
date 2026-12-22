/* Models › Scores (`/models/universal`): how each model scores on the
   synthetic test fields. From the top:
   - one sentence: the highest score and how it compares with production; it
     does not rank the models when the test fields are older than a prior or
     the models were trained on different noise (scores.ts caveats), and then
     a warning links to Synthetic › Records;
   - callouts with their confirmed jobs: score the models without a current
     score, pull the models that finished on FASRC, a stale production score;
   - the table of the models and of the milestones without a score (?ml=all:
     every milestone, else each run's last): per band ∫PSNR, the difference
     from production, the noise trained on, and an action that scores it; a
     row opens the model, ticked rows open in Sky › Compare;
   - the plot by training time (?x=) or length, of one metric (?y=);
   - the milestones of a long run, and the models still on FASRC.
   The panel lists models from #257 on (helpers/universal_models.py).
   Opening the page reads caches only (GETs: the payload, the Sky › Compare
   runs and their records, the catalog); every job and the production switch
   ask first. */
import { useMemo, useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { useJob } from "../../../api/jobs";
import { modelColor } from "../../../charts/Plot";
import { pagePath } from "../../../app/nav";
import { usePageActions } from "../../../app/palette";
import { useFasrcStatus } from "../../../app/status";
import { WorkspaceActions } from "../../../app/workspace";
import { useUrlState } from "../../../hooks/useUrlState";
import { Button, Callout, Caption, EmptyState, JobProgress, Menu, Page, Tooltip } from "../../../ui";
import { Term } from "../../../ui/Term";
import { LogToNotebookButton } from "../../shared/LogToNotebook";
import { modelName } from "../../shared/modelName";
import { BANDS, useUniversal, type UniversalPayload } from "../api";
import { LoadState } from "../common";
import { JOB, pullUniversal, scoreUniversal, useOnJobEnd } from "../jobs";
import { MilestonesSection, type MilestoneReference } from "../MilestonesSection";
import { universalNote } from "../notes";
import { useRealFacts } from "../realFacts";
import { SCORE_COMMAND_DOES, caveats, rankNote, scoreRows } from "../scores";
import { FasrcCallout, FasrcTable } from "../scoresView/Fasrc";
import { Lead, PredatesWarning } from "../scoresView/Lead";
import { ScoresPlot } from "../scoresView/ScoresPlot";
import { ScoresTable } from "../scoresView/ScoresTable";
import {
  compareHref, fasrcSplit, metricValue, numbersText, parseMetric, parseXAxis, productionReference, scoredFields, shapeRows, toScore,
  universalSummary, type Metric, type XAxis,
} from "../universal";
import "../models.css";

const plural = (n: number, one: string, many = `${one}s`) => `${n} ${n === 1 ? one : many}`;

/** The server's notes the page does not already say, without the old family word. */
export function pageNotes(notes: readonly string[]): string[] {
  return notes.filter((n) => !/^(training time =|\d+ universal model\(s\) not scored|\d+ score\(s\) stale)/.test(n))
    .map((n) => {
      const s = n.trim().replace(/universal model/g, "model");
      return `${s[0]?.toUpperCase() ?? ""}${s.slice(1)}${/[.!?]$/.test(s) ? "" : "."}`;
    });
}

export default function Universal() {
  const navigate = useNavigate();
  const res = useUniversal();
  const fasrc = useFasrcStatus().data;
  const offline = fasrc ? !fasrc.ssh_connected : false;
  const offlineTip = `FASRC offline: ${fasrc?.last_error ?? "not connected"}`;
  const scoreJob = useJob(JOB.universalScore);
  const pullJob = useJob(JOB.universalPull);
  useOnJobEnd(scoreJob.job);
  useOnJobEnd(pullJob.job);
  const [x, setX] = useUrlState<XAxis>("x", "time", { parse: parseXAxis });
  const [metric, setMetric] = useUrlState<Metric>("y", "mean", { parse: parseMetric });
  const [ml, setMl] = useUrlState("ml", "final");
  const [selected, setSelected] = useState<string[]>([]);

  const data = res.data;
  const bands = useMemo(() => (data?.bands?.length ? data.bands : [...BANDS]), [data]);
  const byMean = useMemo(() => (data ? shapeRows(data, { metric: "mean" }) : []), [data]);
  const byMetric = useMemo(() => (data ? shapeRows(data, { metric }) : []), [data, metric]);
  const tableRows = useMemo(() => (data ? scoreRows(data, byMean, ml === "all") : []), [data, byMean, ml]);
  const ids = useMemo(() => byMean.map((r) => r.name), [byMean]);
  const summary = useMemo(() => (data ? universalSummary(byMean, data) : null), [data, byMean]);
  const why = useMemo(() => (data ? caveats(data) : null), [data]);
  const nFields = scoredFields(data);
  const scoreNames = useMemo(() => toScore(data?.models ?? []), [data]);
  const split = useMemo(() => fasrcSplit(data?.fasrc ?? []), [data]);
  const localSpecs = useMemo(() => byMean.filter((r) => r.fingerprint).map((r) => r.spec), [byMean]);
  const prodName = data?.production_model ?? null;
  const prodSpec = prodName ? `universal:${prodName}` : null;
  const prodValue = metricValue(data ? productionReference(data) : null, metric, bands);
  const real = useRealFacts(useMemo(() => byMean.map((r) => r.spec), [byMean]));
  const ranks = why ? rankNote(why) : null;
  // the difference from production is as good as production's own score
  const differences = [ranks, data?.production?.stale ? "Production's score is stale." : null].filter(Boolean).join(" ") || null;

  const score = () => void scoreUniversal(scoreNames, nFields);
  const rescore = () => void scoreUniversal([], nFields, true);
  const ticked = tableRows.filter((r) => selected.includes(r.key)).map((r) => r.spec);
  const compare = compareHref(ticked.length ? ticked : localSpecs, prodSpec);
  const canCompare = ticked.length > 0 || localSpecs.length > 0;
  usePageActions([
    { id: "uni-score", label: "Scores: score the models without a current score…", group: "Models", keywords: ["universal", "knee", "psnr"],
      disabled: !scoreNames.length, run: score },
    { id: "uni-rescore", label: "Scores: re-score every model…", group: "Models", keywords: ["universal", "force"],
      disabled: !localSpecs.length, run: rescore },
    { id: "uni-pull", label: "Scores: pull the finished models from FASRC…", group: "Models", keywords: ["universal", "download", "rsync"],
      disabled: offline || !split.finished.length, run: () => void pullUniversal(split.finished) },
    { id: "uni-pull-again", label: "Scores: pull again the registered models with no checkpoint here…", group: "Models",
      keywords: ["universal", "download", "rsync", "retry"], disabled: offline || !split.again.length,
      run: () => void pullUniversal(split.again, { again: true }) },
    { id: "uni-compare", label: "Scores: compare the models on real sky", group: "Models", keywords: ["sky", "real", "holes", "universal"],
      disabled: !canCompare, run: () => navigate(compare) },
    { id: "uni-x-time", label: "Scores: plot by training time", group: "Models", disabled: x === "time", run: () => setX("time") },
    { id: "uni-x-steps", label: "Scores: plot by training length (steps)", group: "Models", disabled: x === "steps", run: () => setX("steps") },
  ]);

  const note = () => (data ? universalNote(byMean, { nFields, integration: data.integration, production: prodName }) : "");
  const compareLabel = ticked.length ? `Compare ${ticked.length} on real sky` : "Compare on real sky";
  const actions = (
    <WorkspaceActions>
      {canCompare
        ? (
          <Tooltip content={`Sky › Compare: ${ticked.length ? "the ticked rows" : "every model here"} and production on real tiles`}>
            <Button size="sm" variant={ticked.length ? "primary" : undefined} icon="external" asChild><Link to={compare}>{compareLabel}</Link></Button>
          </Tooltip>
        )
        : <Button size="sm" icon="external" disabled>{compareLabel}</Button>}
      <LogToNotebookButton from="Models › Scores" disabled={!byMean.length} note={note}
        title="Open Notebook › Log with the models table; you edit it there first" />
      <Menu label="Run" trigger={<Button size="sm" iconRight="chevronDown" loading={scoreJob.busy || pullJob.busy}>Run</Button>} items={[
        { label: scoreNames.length ? `Score ${plural(scoreNames.length, "model")}…` : "Every model has a current score",
          disabled: !scoreNames.length, onSelect: score },
        { label: "Re-score every model…", disabled: !localSpecs.length, onSelect: rescore },
        { type: "separator" },
        { label: split.finished.length ? `Pull ${plural(split.finished.length, "model")} from FASRC…` : "Nothing to pull from FASRC",
          disabled: offline || !split.finished.length, onSelect: () => void pullUniversal(split.finished) },
        ...(split.again.length ? [{ label: `Pull ${plural(split.again.length, "model")} again…`, disabled: offline,
          onSelect: () => void pullUniversal(split.again, { again: true }) }] : []),
      ]} />
    </WorkspaceActions>
  );
  const empty = data && !data.models.length && !data.fasrc.length && !data.unscored?.length;
  const notes = data ? pageNotes(data.notes) : [];

  return (
    <Page className="mdl-page">
      <LoadState loading={res.loading} error={res.error} onRetry={res.reload}
        empty={empty && (
          <EmptyState icon="layers" title="No models yet"
            action={<Button variant="primary" asChild><Link to={pagePath("models", { tab: "train" })}>Train</Link></Button>}>
            Train a model in Models › Train; when it finishes on FASRC, pull it here.
            {notes.length ? ` ${notes.join(" ")}` : ""}
          </EmptyState>
        )}>
        {data && why && (
          <div className="mdl-stack">
            {actions}
            {summary && <div className="mdl-result"><Lead s={summary} why={why} nFields={nFields} /></div>}
            <PredatesWarning why={why} />
            {scoreNames.length > 0 && (
              <Callout tone="info" dense action={(
                <Button size="sm" variant="primary" loading={scoreJob.busy} onClick={score}>
                  Score {plural(scoreNames.length, "model")} on the {nFields} test fields
                </Button>
              )}>
                {`${plural(scoreNames.length, "model")} ${scoreNames.length === 1 ? "has" : "have"} no current score: ${numbersText(scoreNames)}.`}
              </Callout>
            )}
            <FasrcCallout rows={data.fasrc} offline={offline} offlineTip={offlineTip} busy={pullJob.busy} />
            {data.production?.stale && (
              <Callout tone="warn" dense>
                Production's ∫PSNR{prodName ? ` (${modelName(prodName)})` : ""} is stale (an earlier checkpoint or other test
                fields): score it again before reading the differences from it.
              </Callout>
            )}
            {notes.length > 0 && <Caption>{notes.join(" ")}</Caption>}
            {(scoreJob.job || pullJob.job || scoreJob.error || pullJob.error) && (
              <div className="mdl-jobs">
                <JobProgress job={scoreJob.job} error={scoreJob.error} />
                <JobProgress job={pullJob.job} error={pullJob.error} />
              </div>
            )}
            <section className="mdl-stack mdl-stack--tight" aria-label="Models">
              <ScoresTable rows={tableRows} bands={bands} ids={ids} prodName={prodName} nFields={nFields} offline={offline}
                pickOf={real.pickOf} lastRun={real.lastRun} rankNote={differences} selected={selected} onSelected={setSelected} all={ml === "all"} onAll={(all) => setMl(all ? "all" : "final")}
                nMilestones={data.unscored?.length ?? 0} />
              <Caption>
                ∫PSNR in dB, averaged over log <Term id="knee">knee</Term> on the test fields; the best current value of a column is
                bold. A{" "}
                <Term id="milestone">milestone</Term> is scored with its run by scripts/process_milestones.py; its row copies a
                command that {SCORE_COMMAND_DOES}. * marks a stale score. Real holes (worst band) and R̃ come from the newest Sky › Compare run of the current
                checkpoint.
                {differences && <> † {differences}</>}
              </Caption>
              {real.failed && (
                <Callout tone="warn" dense action={<Button size="sm" onClick={real.reload}>Retry</Button>}>
                  Could not load the Compare runs: the real-holes and R̃ columns are empty because of that, not because nothing was
                  measured.
                </Callout>
              )}
            </section>
            <ScoresPlot rows={byMetric} ids={ids} prodName={prodName} prodValue={prodValue} x={x} onX={setX}
              metric={metric} onMetric={setMetric} />
            <MilestonesSection references={milestoneRefs(data, ids)} ids={ids} production={prodName} rankNote={differences} />
            <FasrcTable rows={data.fasrc} offline={offline} offlineTip={offlineTip} busy={pullJob.busy} />
          </div>
        )}
      </LoadState>
    </Page>
  );
}

/** The milestone charts' reference lines: production and the highest score
 *  of the other models. */
function milestoneRefs(data: UniversalPayload, ids: readonly string[]): MilestoneReference[] {
  const out: MilestoneReference[] = [];
  if (data.production?.mean != null) {
    out.push({ label: `production${data.production_model ? ` (${modelName(data.production_model, "short")})` : ""}`,
      mean: data.production.mean, integrated: data.production.integrated,
      color: data.production_model ? modelColor(data.production_model, ids) : undefined });
  }
  const scored = data.models.filter((r) => r.score?.mean != null && !r.score.stale);
  const best = [...scored].sort((a, b) => (b.score?.mean ?? 0) - (a.score?.mean ?? 0))[0];
  if (best && best.name !== data.production_model) {
    out.push({ label: modelName(best.name, "short"), mean: best.score?.mean ?? null, integrated: best.score?.integrated ?? null, color: modelColor(best.name, ids) });
  }
  return out;
}
