/* A model's real holes (worst band) as the Scores table and the model
   inspector write them: the figure with its run, or why there is none. */
import { Link } from "react-router-dom";
import { formatDate } from "../../../format";
import { Tooltip } from "../../../ui";
import { modelName } from "../../shared/modelName";
import { compareRunPath } from "../model";
import type { RealPick } from "../realPicks";
import { compareHref } from "../universal";

const UNKNOWN = {
  catalog: "the model catalog could not be read",
  record: "its record could not be read",
  fingerprint: "it does not record which checkpoint, or this model has none here",
} as const;

/** The New-comparison drawer with production and `spec`, on the last run's tiles. */
export function measureHref(spec: string, productionSpec: string | null, lastRun: string | null): string {
  const href = compareHref([spec], productionSpec);
  return lastRun ? `${href}&like=${encodeURIComponent(lastRun)}` : href;
}

const onDay = (created: string | undefined) => (created ? ` (${formatDate(created)})` : "");

export function RealHoles({ pick, spec, productionSpec, lastRun }: {
  pick: RealPick | undefined; spec: string; productionSpec: string | null; lastRun: string | null;
}) {
  if (!pick) return <span className="mdl-faint">—</span>;
  if (pick.state === "loading") return <span className="mdl-faint">checking…</span>;
  const name = modelName(spec);
  if (pick.state === "none") {
    return (
      <Tooltip content={`No Sky › Compare run is known to have scored ${name}. Compare it${lastRun ? " on the last run's tiles" : " on real tiles"}.`}>
        <Link className="mdl-faint" to={measureHref(spec, productionSpec, lastRun)}>not measured</Link>
      </Tooltip>
    );
  }
  if (pick.state === "earlier" || pick.state === "unknown") {
    const why = pick.state === "earlier"
      ? `The newest Sky › Compare run of ${name}${onDay(pick.created)} scored an earlier checkpoint. Compare it on real sky again.`
      : `A Sky › Compare run${onDay(pick.created)} scored ${name}, but which checkpoint cannot be told: ${UNKNOWN[pick.why]}.`;
    return (
      <Tooltip content={why}>
        <Link className="mdl-faint" to={measureHref(spec, productionSpec, pick.expId)}>
          {pick.state === "earlier" ? "earlier fit" : "unknown"}
        </Link>
      </Tooltip>
    );
  }
  const b = pick.bench;
  const w = b.worst;
  const per = b.bands.map((x) => `${x.short} ${x.pct == null ? "—" : x.pct.toFixed(1)}`).join(" · ");
  return (
    <Tooltip content={`Holes per band: ${per || "—"} % · from the Sky › Compare run ${pick.label ? `“${pick.label}”` : pick.expId} on ${pick.tileSet}${onDay(pick.created)}`}>
      <Link className="mdl-tnum" to={compareRunPath(pick.expId)}>
        {w?.pct != null ? `${w.short} ${w.pct.toFixed(0)}` : b.holeMean != null ? b.holeMean.toFixed(0) : "—"}
      </Link>
    </Tooltip>
  );
}
