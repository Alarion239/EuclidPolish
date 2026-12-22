/* Home: the morning report. Top to bottom:
 *  1. the verdict on production: its ∫PSNR (GET /ensemble/universal.json),
 *     the best scored model and the difference when the test fields allow a
 *     ranking, and its benchmark on real tiles (the newest Sky › Compare run
 *     of this production model, else "no real benchmark for" it);
 *  2. Runs: what runs now (or that cluster jobs are unknown), the last ended
 *     runs with failures first, and the age of the job log;
 *  3. "Needs you": one row per problem, ordered by severity (needs.ts; the
 *     rail badge counts the same rows);
 *  4. the Loop strip (Priors, Records, Models, Production, Real SR, Figures),
 *     compact: the verdicts of GET /api/system/loop;
 *  5. up to six cached thumbnails.
 * No job launchers: opening Home only reads. Everything works offline. */
import { useState } from "react";
import { Link } from "react-router-dom";
import { apiGet } from "../../api/client";
import { useJobsFeed } from "../../api/jobs";
import { invalidate, useResource } from "../../api/query";
import { usePageActions } from "../../app/palette";
import { SYSTEM_ALERTS_URL } from "../../app/status";
import { formatDateTime, formatRelative } from "../../format";
import { Callout, IconButton, Page, Tooltip, toast } from "../../ui";
import { caveats as testCaveats } from "../models/scores";
import { isComparable } from "../models/universal";
import { useSlurmAnswered } from "../runs/slurm";
import { useLogToNotebook } from "../shared/LogToNotebook";
import {
  homeCaption, productionModel, productionRealHoles, ranking, trackingCatchUpNote, universalScore, type ExperimentDetail,
  type ExperimentSummary, type ModelsCatalog, type RealHoles, type UniversalSlice,
} from "./homeModel";
import { clusterKnown, homeThumbs, loopStages, type PlatesSlice, type RealSrSlice, type Stage, type Thumb } from "./loop";
import { LOOP_URL, plainWords, useNeeds } from "./needs";
import { NeedsYou } from "./NeedsYou";
import { RunsNow } from "./RunsNow";
import { Verdict } from "./Verdict";
import "./home.css";

const TTL = { ttl: 60_000 };
/** The model scores (Models › Scores' URL, so they share its cache). */
const UNIVERSAL_URL = "/ensemble/universal.json";
const STATE_TEXT: Record<Stage["state"], string> = { current: "current", stale: "stale", blocked: "blocked", unknown: "unknown", loading: "checking" };
const REFRESHED = ["/api/system", "/ensemble/", "/api/models", "/api/experiments", "/api/figures/",
  "/viewer/results", "/poster/result/", "/api/version", "/api/fasrc/"];

function StageChip({ stage }: { stage: Stage }) {
  const reason = plainWords(stage.reason);
  return (
    <li className="home-loop__item">
      <Tooltip content={stage.detail ? `${reason}. ${plainWords(stage.detail)}` : reason}>
        <Link to={stage.to} className="home-loop__chip" data-state={stage.state}
          aria-label={`${stage.label}: ${STATE_TEXT[stage.state]}, ${reason}`}>
          <span className="home-loop__dot" data-state={stage.state} aria-hidden />
          <span className="home-loop__label">{stage.label}</span>
          <span className="home-loop__state">{STATE_TEXT[stage.state]}</span>
        </Link>
      </Tooltip>
    </li>
  );
}

function Thumbs({ thumbs, failed }: { thumbs: Thumb[]; failed: boolean }) {
  if (!thumbs.length && !failed) return null;
  return (
    <section className="home-section" aria-labelledby="home-thumbs-title">
      <h2 id="home-thumbs-title" className="home-section__title">Latest real SR and plates</h2>
      {failed && <p className="home__running">Some pictures could not be read.</p>}
      <ul className="home-thumbs__list">
        {thumbs.map((t) => (
          <li key={t.key}>
            <Link to={t.to} className="home-thumbs__card" title={t.kind === "plate" ? `Open the ${t.label} plate` : `${t.label}: open its tile card`}>
              <img src={t.src} alt="" loading="lazy" decoding="async" className="home-thumbs__img" data-kind={t.kind} />
              <span className="home-thumbs__label">{t.label}</span>
              <span className="home-thumbs__sub">{[t.kind === "plate" ? null : t.sub, t.at ? formatRelative(t.at) : null].filter(Boolean).join(" · ")}</span>
            </Link>
          </li>
        ))}
      </ul>
    </section>
  );
}

/** When the checks were computed: the older of the two answers. */
function Checked({ stamps, busy, failed, onRefresh }: {
  stamps: (string | undefined)[]; busy: boolean; failed: boolean; onRefresh: () => void;
}) {
  const at = stamps.filter((s): s is string => !!s).sort()[0];
  return (
    <div className="home__checked">
      {busy ? <span aria-live="polite">Checking…</span>
        : failed ? <span aria-live="polite">Check failed</span>
        : at ? <Tooltip content={formatDateTime(at)}><span tabIndex={0}>Checked {formatRelative(at)}</span></Tooltip> : null}
      <IconButton size="sm" icon="reset" label="Refresh Home" loading={busy} onClick={onRefresh} />
    </div>
  );
}

export default function Dashboard() {
  const feed = useJobsFeed();
  const { rows: needs, alerts, loop, fasrc, checking, failed: checkFailed } = useNeeds();
  const slurmAnswered = useSlurmAnswered();
  const models = useResource<ModelsCatalog>("/api/models", [], TTL);
  const production = productionModel(models.data);
  const universal = useResource<UniversalSlice>(UNIVERSAL_URL, [], TTL);
  const exps = useResource<{ experiments: ExperimentSummary[] }>("/api/experiments", [], TTL);
  const benchRun = (exps.data?.experiments ?? [])
    .filter((e) => !!e.summary && "production" in e.summary)
    .sort((a, b) => String(b.created ?? "").localeCompare(String(a.created ?? "")))[0] ?? null;
  const benchDetail = useResource<ExperimentDetail>(benchRun ? `/api/experiments/${encodeURIComponent(benchRun.id)}` : null, [benchRun?.id], { ttl: 5 * 60_000 });
  const plates = useResource<PlatesSlice>("/api/figures/nexus-plates", [], TTL);
  const realSr = useResource<RealSrSlice>("/api/figures/real-sr", [], TTL);
  const saved = useResource<{ results?: Parameters<typeof homeThumbs>[0]["results"] }>("/viewer/results", [], TTL);
  const poster = useResource<{ png?: { mtime?: number; pulled_at?: string } | null }>("/poster/result/status", [], TTL);
  const logToNotebook = useLogToNotebook("Home");
  const [refreshing, setRefreshing] = useState(false);

  const refreshAll = async () => {
    setRefreshing(true);
    const checks = [SYSTEM_ALERTS_URL, LOOP_URL].map((url) => apiGet(`${url}?fresh=1`).then(() => invalidate(url)));
    const done = await Promise.allSettled([...checks, ...REFRESHED.map((prefix) => invalidate(prefix))]);
    setRefreshing(false);
    const failed = done.slice(0, checks.length).find((r) => r.status === "rejected");
    if (failed) toast.error("The checks could not be run", { description: String((failed as PromiseRejectedResult).reason?.message ?? "") });
  };
  // undefined while the payload is not in (or failed): the verdict claims no score then
  const score = universal.data ? universalScore(universal.data) : undefined;
  const holes: RealHoles = exps.error || benchDetail.error || models.error ? { state: "error" }
    : productionRealHoles(exps.data?.experiments, benchDetail.data, models.data);
  const loopFailed = !!loop.error && !loop.data;
  const stages = loopStages(loop.data, loopFailed);
  const offline = !!fasrc.data && !fasrc.data.ssh_connected;
  const statusFailed = !fasrc.data && !!fasrc.error;
  const cluster = clusterKnown({ status: fasrc.data, statusFailed, offline: feed.fasrcOffline, answered: slurmAnswered,
    error: !!feed.slurmError && !feed.slurm.length });
  const thumbs = homeThumbs({ realSr: realSr.data, results: saved.data?.results, plates: plates.data, poster: poster.data });
  const trackingCheck = alerts.data?.checks.find((c) => c.id === "tracking");
  // The notebook row and its palette action: Notebook › Log, prefilled with
  // what was written after the last entry.
  const logCatchUp = () => logToNotebook(trackingCatchUpNote(trackingCheck, { production, score }));
  usePageActions([
    { id: "home:refresh", label: "Refresh Home", group: "Home", keywords: ["reload", "loop", "summary"], run: () => void refreshAll() },
    { id: "home:log", label: "Log the unlogged results to the notebook…", group: "Home", keywords: ["notebook", "tracking"], run: logCatchUp },
  ]);
  const data = universal.data;
  const rank = data ? testCaveats({ models: (data.models ?? []) as never, test_fields: data.test_fields ?? undefined }) : null;
  return (
    <Page className="home">
      <section className="home__lead" aria-label="Production model">
        <Verdict pending={(models.loading && !models.data) || (universal.loading && !data)}
          catalogError={models.data ? null : models.error?.message ?? null}
          scoreError={!data && !!universal.error}
          production={production} score={score} caveats={rank}
          ranking={data && !rank?.blocked ? ranking(data, isComparable(data as never)) : null}
          holes={holes} like={benchRun?.id ?? null} scored={homeCaption({ production, score })} />
        <Checked stamps={[loop.data?.computed_at, alerts.data?.computed_at]} busy={refreshing} failed={checkFailed}
          onRefresh={() => void refreshAll()} />
      </section>
      {loopFailed && <Callout tone="warn" dense>Could not read the Loop (GET {LOOP_URL}): {loop.error?.message ?? "no answer"}. Restart the server if it predates the staleness service.</Callout>}

      <RunsNow feed={feed} cluster={cluster} offline={offline} statusFailed={statusFailed} />
      <NeedsYou rows={needs} checking={checking} onLog={logCatchUp} onRetry={() => void refreshAll()} />

      <nav className="home-loop" aria-label="The loop">
        <ol className="home-loop__list">{stages.map((s) => <StageChip key={s.id} stage={s} />)}</ol>
      </nav>

      <Thumbs thumbs={thumbs} failed={!!(realSr.error || plates.error || saved.error || poster.error)} />
    </Page>
  );
}
