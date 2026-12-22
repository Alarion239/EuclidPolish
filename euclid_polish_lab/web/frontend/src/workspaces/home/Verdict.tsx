/* The verdict on production: its score, the best scored model and the
 * difference (only when the test fields allow a ranking), and its benchmark on
 * real tiles. Numbers and their definitions: homeModel.ts. */
import { type ReactNode } from "react";
import { Link } from "react-router-dom";
import { formatDate, formatNumber } from "../../format";
import { Badge, Caption, Num, Skeleton, SummaryLine } from "../../ui";
import { Term } from "../../ui/Term";
import { andList, type Caveats } from "../models/scores";
import { modelName } from "../shared/modelName";
import { compareRunPath, type ProductionModel, type Ranking, type RealHoles, type UniversalScore } from "./homeModel";

const db = (v: number | null | undefined) => formatNumber(v, { digits: 2 });

/** Sky › Compare with the new-comparison form open, on the tiles of the run
 *  `like` when there is one. */
export const newComparePath = (like?: string | null) =>
  `/sky/compare?${new URLSearchParams(like ? { new: "1", like } : { new: "1" }).toString()}`;

/** Production's worst-band holes on real tiles, or why there are none. */
function RealBenchmark({ holes, name, like }: { holes: RealHoles; name: string; like: string | null }) {
  if (holes.state === "loading") return null;
  if (holes.state === "error") {
    return <>Its real-tile benchmark could not be read. <Link to="/sky/compare">Sky › Compare</Link></>;
  }
  if (holes.state === "none") {
    const when = holes.why === "earlier" && holes.created ? formatDate(holes.created, { fallback: "" }) : "";
    return (
      <>
        No real benchmark for {name} yet{holes.expId && <> (the <Link to={compareRunPath(holes.expId)}>last run</Link>
          {when ? `, ${when},` : ""} scored an earlier model)</>}.{" "}
        <Link to={newComparePath(like)}>Score it on real tiles</Link>
      </>
    );
  }
  const run = <Link to={compareRunPath(holes.expId)}>Sky › Compare{holes.created ? `, ${formatDate(holes.created, { fallback: "" })}` : ""}</Link>;
  if (!holes.worst) return <>Its real-tile run ({run}) has no per-band hole values.</>;
  return (
    <>
      On real tiles, <Term id="holes">holes</Term> reach <Num>{formatNumber(holes.worst.pct, { digits: 0 })}%</Num>{" "}
      in {holes.worst.band}, its worst band ({run}).
    </>
  );
}

function Rank({ ranking, caveats }: { ranking: Ranking | null; caveats: Caveats | null }): ReactNode {
  if (caveats?.blocked) {
    const why = [
      caveats.predates.length ? `the test fields predate ${andList(caveats.predates)}` : null,
      caveats.noises.length ? `the models were trained on different noise (${caveats.noises.join(", ")})` : null,
    ].filter(Boolean).join(", and ");
    return <p className="home-verdict__line">The models are not ranked: {why}. <Link to="/models/universal">See the scores</Link></p>;
  }
  if (!ranking) return null;
  return (
    <p className="home-verdict__line">
      {ranking.isProduction ? <>It is the best of <Num>{ranking.scored}</Num> scored models. </>
        : <>{modelName(ranking.best)} scores <Num>{db(ranking.gain)}</Num>{"\u00a0"}dB higher on the same fields. </>}
      <Link to="/models/universal">Compare the scores</Link>
    </p>
  );
}

export function Verdict({ pending, catalogError, scoreError, production, score, ranking, caveats, holes, like, scored }: {
  pending: boolean; production: ProductionModel | null;
  /** The model catalog / the scores could not be read: why. */
  catalogError: string | null; scoreError: boolean;
  /** undefined: the scores are not read (yet), so none is claimed. */
  score: UniversalScore | null | undefined;
  ranking: Ranking | null; caveats: Caveats | null; holes: RealHoles; like: string | null;
  /** "scored 3 h ago" and the like. */
  scored: string[];
}) {
  if (pending) return <Skeleton lines={2} width="60%" />;
  if (!production && catalogError) {
    return <SummaryLine>The production model could not be read: {catalogError}. <Link to="/models/universal">Models › Scores</Link></SummaryLine>;
  }
  if (!production) {
    return (
      <SummaryLine>
        No production model yet. <Link to="/models/train">Set up a training run</Link>, then choose the production model on{" "}
        <Link to="/models/universal">Models › Scores</Link>.
      </SummaryLine>
    );
  }
  const name = production.name ? modelName(production.name) : production.label;
  return (
    <div className="home-verdict">
      <SummaryLine>
        <span title={production.name ?? undefined}>{name}</span> <Badge size="sm" tone="info">production</Badge>{" "}
        {scoreError ? <>. Its test score could not be read.</>
          : score === undefined ? null
          : score?.mean != null
            ? <>scores <Num>{db(score.mean)}</Num>{"\u00a0"}dB <Term id="integrated-psnr">integrated PSNR</Term> on the test fields
              {score.stale && <> (<Num tone="warn">stale</Num>)</>}.</>
            : <>is <Link to="/models/universal">not scored on the test fields yet</Link>.</>}
      </SummaryLine>
      <Rank ranking={ranking} caveats={caveats} />
      <p className="home-verdict__line">
        <RealBenchmark holes={holes} name={name} like={like} />
      </p>
      {scored.length > 0 && <Caption className="home-verdict__caption">{scored.join(" · ")}</Caption>}
    </div>
  );
}
