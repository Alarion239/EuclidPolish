/* The Scores tab's first sentence and, when the test fields are older than a
   prior, the warning with its remedy. It never ranks models across test
   fields older than the priors or different noise models. */
import { Link } from "react-router-dom";
import { pagePath } from "../../../app/nav";
import { Badge, Button, Callout, Num, SummaryLine } from "../../../ui";
import { Term } from "../../../ui/Term";
import { modelName } from "../../shared/modelName";
import { db, dbDelta } from "../model";
import { andList, type Caveats } from "../scores";
import { hoursText, type ShapedRow, type universalSummary } from "../universal";

const Production = () => <Badge size="sm" tone="info">production</Badge>;

/** "70.3 h", or "10.4 h + 70.3 h" for a fork (its parent's time added). */
export function trainedFor(r: Pick<ShapedRow, "hours" | "forked_from"> | null | undefined): string | null {
  if (r?.hours == null) return null;
  const parent = r.forked_from?.hours;
  return parent == null ? hoursText(r.hours) : `${hoursText(r.hours)} + ${hoursText(parent)}`;
}

type Summary = ReturnType<typeof universalSummary>;

function ProductionText({ s }: { s: Summary }) {
  const p = s.production;
  if (!p?.name) return <>production</>;
  return <>{modelName(p.name)} <Production />{p.mean != null && <> (<Num unit="dB">{db(p.mean)}</Num>)</>}</>;
}

export function Lead({ s, why, nFields }: { s: Summary; why: Caveats; nFields: number }) {
  if (!s.n) return null;
  const b = s.best;
  if (!b || b.mean == null) return <SummaryLine>No model is scored on the test fields yet.</SummaryLine>;
  const isProd = !!s.production?.name && b.name === s.production.name;
  const after = trainedFor(b);
  const psnr = <><Num unit="dB">{db(b.mean)}</Num> <Term id="integrated-psnr">integrated PSNR</Term></>;
  if (why.blocked) {
    const reasons = [
      why.predates.length ? `these fields are older than ${andList(why.predates)}` : null,
      why.noises.length ? `the models were trained on different noise (${why.noises.join(", ")})` : null,
    ].filter(Boolean).join(", and ");
    return (
      <SummaryLine>
        Highest on the {nFields} test fields{why.date ? ` of ${why.date}` : ""}: <strong>{modelName(b.name)}</strong>
        {isProd && <> <Production /></>} at {psnr}{s.bestStale && " (a stale score)"}. This does not rank it
        {isProd || !s.production?.name ? " against the other models" : <> against <ProductionText s={s} /></>}: {reasons}.
      </SummaryLine>
    );
  }
  return (
    <SummaryLine>
      Best on the {nFields} test fields: <strong>{modelName(b.name)}</strong>{isProd && <> <Production /></>} at {psnr}
      {after && <> after {after} of training</>}
      {!isProd && s.gain != null && <>, <Num tone={s.gain < 0 ? "warn" : undefined}>{dbDelta(s.gain)}</Num> dB against <ProductionText s={s} /></>}
      {s.bestStale && " (a stale score)"}.
    </SummaryLine>
  );
}

export function PredatesWarning({ why }: { why: Caveats }) {
  if (!why.predates.length) return null;
  return (
    <Callout tone="warn" dense action={<Button size="sm" asChild><Link to={pagePath("synthetic", { tab: "records" })}>Synthetic › Records</Link></Button>}>
      The test fields are older than {andList(why.predates)}: ∫PSNR here does not show how a model does on the sky as it is
      modeled now.
    </Callout>
  );
}
