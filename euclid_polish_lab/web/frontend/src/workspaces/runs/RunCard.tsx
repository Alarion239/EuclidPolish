/* The card of one SLURM run, beside Runs › History's table: why it did not
 * complete (first, with "Repeat with …"), its resource use, the stored error
 * lines (offline too), the .out / .err log on FASRC and, for ensemble_train,
 * the wall time per 1000 steps of the models it trained. */
import { useMemo } from "react";
import { Link } from "react-router-dom";
import { useResource } from "../../api/query";
import Plot from "../../charts/Plot";
import { categorical } from "../../colors";
import { formatDateTime, formatDuration, formatNumber } from "../../format";
import { Badge, Button, Callout, Caption, Card, CardBody, CardHead, FactsList, LogView, Skeleton } from "../../ui";
import { modelName } from "../shared/modelName";
import { TRAINING_CURVES_URL, type LogPage, type TrainingCurvesResp } from "./api";
import { ConnectionBar } from "./Connection";
import { buildLogPageUrl, logTargetFromRow } from "./fasrcLogs";
import { cloneHref, didNotComplete, isFailedState, repeatPath, repeatWith } from "./historyModel";
import { LogViewer } from "./LogViewer";
import {
  accountingNotes, cpuUsage, exitCodeText, formatMemory, gpuUsage, hasGpu, jobLabel, jobStateTone, memoryUsage,
  modelNames, modelsText, paramsSummary, rowParams, wallPer1k, type HistoryRow,
} from "./model";
import "./runs.css";

export const pct = (v: number | null | undefined) => (v == null ? "—" : `${v.toFixed(0)}%`);

/** The seconds per 1000 steps of the models an ensemble_train run trained. */
function WallTime({ row, failed }: { row: HistoryRow; failed: boolean }) {
  const models = useMemo(() => modelNames(rowParams(row)), [row]);
  const curves = useResource<TrainingCurvesResp>(models.length ? TRAINING_CURVES_URL : null, [], { ttl: 120_000 });
  const w = useMemo(() => wallPer1k(curves.data?.members ?? [], models), [curves.data, models]);
  // A run that did not complete and left no log has nothing to plot.
  const empty = !w.models.some((m) => m.points.length);
  if (!models.length || (failed && empty && !curves.loading && !curves.error && !curves.data?.remote_error)) return null;
  const missing = models.filter((name) => !w.models.some((m) => m.name === name && m.points.length));
  const unread = missing.length && curves.data?.remote_error
    ? <Callout tone="warn">{`No training log of ${modelsText(missing)} on this laptop, and the one on FASRC could not be read: ${curves.data.remote_error}`}</Callout>
    : null;
  const series = w.models.map((m, i) => ({
    x: m.points.map((p) => p[0]), y: m.points.map((p) => p[1]), color: categorical(i), name: modelName(m.name, "short"),
  }));
  return (
    <section className="runs-stack" aria-label="Wall time per 1000 steps">
      <h3 className="runs-section-title">Wall time per 1000 steps</h3>
      {curves.loading && !curves.data ? <Skeleton height={160} />
        : curves.error && !curves.data ? <Callout tone="bad">{curves.error.message}</Callout>
        : !series.some((s) => s.x.length) ? unread ?? <p className="runs-note">No training log of {modelsText(models)} on this laptop yet (pull the models first).</p>
        : (
          <>
            <Plot xDomain={[0, Math.max(1, ...series.flatMap((s) => s.x))]} yDomain={[0, Math.max(1, ...series.flatMap((s) => s.y)) * 1.1]}
              xLabel="step" yLabel="s / 1k steps" series={series} height={180} legend="auto" exportName={`wall-time-${row.jobid}`}
              aria-label={`Wall time per 1000 steps, ${modelsText(models)}`} />
            <Caption>
              Median {formatNumber(w.median, { sig: 3 })} s per 1000 steps over {modelsText(w.models.map((m) => m.name))};
              each model's whole training log on this laptop.
            </Caption>
            {unread}
          </>
        )}
    </section>
  );
}

/** The stored last lines of a failed run's error log: readable offline. */
function SavedLog({ row }: { row: HistoryRow }) {
  const path = row.saved_logs?.[0];
  const log = useResource<LogPage & { saved_at?: string }>(path ? buildLogPageUrl(path, 0, 200) : null, [path], { ttl: 60_000 });
  if (!path) return null;
  if (!log.data) return log.error ? <Callout tone="warn" dense>{`Could not read the stored error lines: ${log.error.message}`}</Callout> : <Skeleton lines={3} />;
  return (
    <LogView text={log.data.content} maxHeight="220px" exportName={`${row.jobid}.err`} empty="(empty file)"
      title={<span className="runs-small">Stored error lines{log.data.saved_at ? `, saved ${formatDateTime(log.data.saved_at)}` : ""}</span>} />
  );
}

/** Why a run did not complete, first in its card, with the way to run it
 *  again with the resource it ran out of. */
function Failure({ row, state }: { row: HistoryRow; state: string }) {
  if (!didNotComplete(state)) return null;
  const repeat = row.step_id === "ensemble_train" && row.settings_recorded !== false ? repeatWith(row, state) : null;
  return (
    <Callout tone={isFailedState(state) ? "bad" : "warn"} title={row.failure || "The accounting records no cause"}
      action={repeat && <Button asChild size="sm"><Link to={repeatPath(row.jobid, repeat)}>{repeat.label}</Link></Button>}>
      {exitCodeText(row) ? <>Exit code <code className="mono">{exitCodeText(row)}</code></> : null}
    </Callout>
  );
}

/** The selected SLURM run: why it stopped, resource use once it ended, its
 *  log, its wall time. */
export function RunCard({ row, logs, onLogs, gpuStep, fasrcConnected, offlineTitle }: {
  row: HistoryRow; logs: boolean; onLogs: (on: boolean) => void; gpuStep: boolean; fasrcConnected: boolean;
  /** Why there is no connection: offline, unknown or still being checked. */
  offlineTitle: string;
}) {
  const cpu = cpuUsage(row);
  const mem = memoryUsage(row);
  const gpu = gpuUsage(row);
  const notes = accountingNotes(row);
  // A training run's params are run-wide values a model may override: its
  // title (the server's resolved summary) says what it trained.
  const params = row.step_id === "ensemble_train" ? "" : paramsSummary(rowParams(row), 8);
  const state = String(row.state_display || row.state || row.db_state || "PENDING").toUpperCase();
  return (
    <Card>
      <CardHead title={<span className="runs-card__title">{jobLabel(row) || row.jobid}</span>}
        sub={<span className="mono">#{row.jobid}{row.step_id ? ` · ${row.step_id}` : ""}</span>}
        right={<>{row.source === "cluster" && <CliBadge />}<Badge size="sm" tone={jobStateTone(state)}>{state}</Badge></>} />
      <CardBody>
        <div className="runs-stack">
          <Failure row={row} state={state} />
          <FactsList facts={[
            { label: "Submitted", value: formatDateTime(row.submitted_at) },
            row.elapsed_seconds ? { label: "Elapsed", value: formatDuration(Number(row.elapsed_seconds)), unit: row.req_time_limit ? `of ${row.req_time_limit}` : undefined } : null,
            cpu.requested != null && { label: "CPU", value: `${cpu.used == null ? "—" : cpu.used.toFixed(1)} / ${cpu.requested}`, unit: `cores · peak ${pct(cpu.pct)}` },
            mem.requested != null && { label: "Memory", value: `${formatMemory(mem.used)} / ${formatMemory(mem.requested)}` },
            gpuStep && hasGpu(row) && { label: "GPU", value: pct(gpu.mean), unit: `mean · memory ${pct(gpu.memPct)}` },
          ]} />
          {notes && <Caption>Jobstats: {notes}</Caption>}
          {params && <Caption>{params}</Caption>}
          <div className="runs-row">
            {row.step_id && row.settings_recorded !== false && (
              <Button asChild size="sm" icon="copy">
                <Link to={cloneHref(String(row.step_id), row.jobid)}>Clone</Link>
              </Button>
            )}
            <Button size="sm" variant={logs ? "primary" : "default"} onClick={() => onLogs(!logs)}>{logs ? "Hide logs" : "Logs"}</Button>
          </div>
          {logs && (!fasrcConnected
            ? <Callout tone="warn" title={offlineTitle} action={<ConnectionBar />}>The full logs are read from FASRC over SSH.</Callout>
            : <LogViewer key={row.jobid} target={logTargetFromRow(row)} />)}
          {!(logs && fasrcConnected) && <SavedLog row={row} />}
          {row.step_id === "ensemble_train" && <WallTime row={row} failed={didNotComplete(state)} />}
        </div>
      </CardBody>
    </Card>
  );
}

/** A run submitted from a shell and imported from the cluster. */
export function CliBadge() {
  return <Badge size="sm" tone="neutral" title="Submitted outside the console; imported from the cluster">CLI</Badge>;
}
