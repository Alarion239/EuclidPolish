/* What runs, and how the last runs ended: the running jobs (or that cluster
 * jobs are unknown), the newest ended runs with failures first, and the age of
 * the job log. */
import { Link } from "react-router-dom";
import { useResource } from "../../api/query";
import type { JobsFeed } from "../../api/jobs";
import { FasrcConnectButton } from "../../app/fasrcConnection";
import { Badge, Skeleton } from "../../ui";
import { historyUrl, type HistoryResp } from "../runs/api";
import { endedText, isFailedState, lastEnded, logAge } from "../runs/historyModel";
import { historyItems, jobStateTone } from "../runs/model";
import { runningItems, type ClusterKnown } from "./loop";

const RECENT_URL = historyUrl({ limit: 40 });

/** `shell`: what is known of the jobs submitted from a shell (squeue). */
function Now({ items, cluster, why, offline, localFailed, shell }: {
  items: string[]; cluster: ClusterKnown; why: string; offline: boolean; localFailed: boolean;
  shell: ClusterKnown;
}) {
  const shellUnknown = cluster === "known" && shell === "unknown";
  return (
    <p className="home__running">
      {items.length > 0 ? <><span className="home__running-lead">Running now:</span> {items.join("; ")}. </>
        : localFailed || shellUnknown ? null
          : cluster === "known" && shell === "known" ? <span className="home__running-lead">Nothing running. </span>
            : <span className="home__running-lead">No local jobs. </span>}
      {localFailed && <>Local jobs could not be read. </>}
      {cluster === "unknown" && <>Cluster jobs unknown: {why}. </>}
      {shellUnknown && <>{items.length ? "Jobs" : "No console jobs; jobs"} submitted from a shell unknown. </>}
      {(cluster === "checking" || (cluster === "known" && shell === "checking")) && <>Checking cluster jobs… </>}
      <Link to="/runs/live">Runs › Live</Link>
      {offline && <span className="home__running-connect"><FasrcConnectButton /></span>}
    </p>
  );
}

export function RunsNow({ feed, cluster, offline, statusFailed }: {
  feed: JobsFeed; cluster: ClusterKnown; offline: boolean; statusFailed: boolean;
}) {
  const history = useResource<HistoryResp>(RECENT_URL, [], { ttl: 60_000 });
  const last = lastEnded(historyItems(history.data?.rows ?? [], feed.jobs));
  const items = runningItems({ local: feed.jobs, slurm: [...feed.slurm, ...feed.cli], cluster });
  const shell: ClusterKnown = feed.squeueError ? "unknown" : feed.squeueAnswered ? "known" : "checking";
  return (
    <section className="home-section" aria-labelledby="home-runs-title">
      <h2 id="home-runs-title" className="home-section__title">Runs</h2>
      <Now items={items} cluster={cluster} offline={offline} localFailed={!!feed.error} shell={shell}
        why={offline ? "FASRC offline" : statusFailed ? "the FASRC status could not be read" : "the SLURM queue could not be read"} />
      {history.loading && !history.data ? <Skeleton lines={3} />
        : history.error && !history.data ? <p className="home__running">Could not read the job log: {history.error.message}</p>
          : last.length === 0 ? <p className="home__running">No ended run is on record yet.</p>
            : (
              <ul className="home-runs" aria-label="Last ended runs">
                {last.map((i) => {
                  const when = endedText(i);
                  const failure = i.row?.failure ?? (isFailedState(i.state) ? "No cause was recorded" : null);
                  return (
                    <li key={i.key} className="home-runs__row">
                      <span className="home-runs__state"><Badge size="sm" tone={jobStateTone(i.state)}>{i.state}</Badge></span>
                      <span className="home-runs__what">
                        <Link to={`/runs/history?run=${encodeURIComponent(i.key)}`} title={i.label}>{i.label}</Link>
                        {isFailedState(i.state) && failure && <span className="home-runs__why">{failure}</span>}
                      </span>
                      <span className="home-runs__when" title={when.title}>{when.text}</span>
                    </li>
                  );
                })}
              </ul>
            )}
      {history.staleError && <p className="home__running">The job log could not be read again; these rows are from the last answer.</p>}
      {history.data && (
        <p className="home__age">
          {logAge(history.data.log_updated_at, history.data.unknown_end)}. <Link to="/runs/history">All runs</Link>
        </p>
      )}
    </section>
  );
}
