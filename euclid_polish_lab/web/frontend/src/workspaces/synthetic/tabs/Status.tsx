/* Synthetic › Status (landing tab): can synthetic fields be generated now,
   and do the local records use the current ingredients? First a conclusion and
   the next step (statusModel.ts statusLead), with the confirmed "Generate
   validate+test on FASRC" (a dialog with the step card; disabled while FASRC is
   offline, beside Connect). Then the ingredients from GET /api/realism/overview
   in three groups: what must be ready to generate (galaxies, stars), what
   changes what is drawn, and what the realism checks read. Each row has two
   labelled columns: the ingredient (state dot and word, name, ONE verdict
   number, its fix where one exists, all confirmed) and what the local records
   were made with; then a link to its tab and the row inspector
   (fingerprints and facts). Opening the tab starts nothing. */
import { useState } from "react";
import { Link } from "react-router-dom";
import { FasrcConnectButton } from "../../../app/fasrcConnection";
import { openInspector } from "../../../app/inspector";
import { usePageActions } from "../../../app/palette";
import { WorkspaceActions } from "../../../app/workspace";
import { formatDateTime, formatRelative } from "../../../format";
import { Badge, Button, Caption, Dialog, EmptyState, IconButton, Page, Tooltip } from "../../../ui";
import { Term } from "../../../ui/Term";
import { useGalaxies, useOverview, usePixels, useStars, type ItemAction, type OverviewItem } from "../api";
import { LoadState, StateDot } from "../common";
import { GeneratePanel } from "../generate";
import {
  UNKNOWN_HINT, keyForUrl, offlinePolicy, runAction, useCluster, useRealismJob, type Cluster, type JobKey,
} from "../jobs";
import {
  recordsCell, rowVerdict, stateWord, statusGroups, statusLead, type StatusLead, type VerdictContext,
} from "../statusModel";
import "../synthetic.css";

function FixButton({ item, action, cluster }: { item: OverviewItem; action: ItemAction; cluster: Cluster }) {
  const job = useRealismJob(keyForUrl(action.url) as JobKey);
  const policy = offlinePolicy(action, cluster);
  const button = (
    <Button size="sm" variant={item.state === "ok" ? "ghost" : "default"} loading={job.busy}
      disabled={policy.disabled} onClick={() => void runAction(action)}>
      {action.label}
    </Button>
  );
  if (!policy.hint) return button;
  return <Tooltip content={policy.hint}>{policy.disabled ? <span tabIndex={0}>{button}</span> : button}</Tooltip>;
}

function RecordsCellView({ item }: { item: OverviewItem }) {
  const cell = recordsCell(item);
  const at = item.records?.records_at;
  const prior = item.records?.prior_at;
  const when = `${at ? ` Records ${formatDateTime(at)}` : ""}${prior ? `, activated ${formatDateTime(prior)}.` : ""}`;
  return (
    <Tooltip content={`${cell.tip}${when}`}>
      <span tabIndex={0} className="syn-row__records" data-tone={cell.tone}>
        <span className="sr-only">Your records: </span>{cell.text}
      </span>
    </Tooltip>
  );
}

function StatusRow({ item, ctx, cluster, records }: {
  item: OverviewItem; ctx: VerdictContext; cluster: Cluster; records: boolean;
}) {
  const verdict = rowVerdict(item, ctx);
  const problem = item.state !== "ok";
  return (
    <li className="syn-row" data-state={item.state} data-records={records}>
      <span className="syn-row__state">
        <StateDot state={item.state} label={stateWord(item)} />
        <span aria-hidden="true">{stateWord(item)}</span>
      </span>
      <div className="syn-row__main">
        <div className="syn-row__line">
          <span className="syn-row__name">{item.label}</span>
          {verdict && <span className="syn-row__verdict" data-tone={verdict.tone}>{verdict.text}</span>}
        </div>
        {/* The OK state is the line above alone; a problem says what and why. */}
        {problem && (
          <div className="syn-row__problem">{item.title}{item.detail ? <span className="syn-row__detail"> · {item.detail}</span> : null}</div>
        )}
        {item.action && <div className="syn-row__fix"><FixButton item={item} action={item.action} cluster={cluster} /></div>}
      </div>
      {records && <RecordsCellView item={item} />}
      <div className="syn-row__actions">
        {item.to && (
          <Button asChild size="sm" variant="ghost" iconRight="chevronRight">
            <Link to={item.to} aria-label={`Open ${item.label}`}>Open</Link>
          </Button>
        )}
        <IconButton size="sm" icon="panelRight" label={`Inspect ${item.label}`}
          onClick={() => openInspector({ kind: "readiness", id: item.id })} />
      </div>
    </li>
  );
}

function Group({ title, items, ctx, cluster, records = false }: {
  title: string; items: OverviewItem[]; ctx: VerdictContext; cluster: Cluster; records?: boolean;
}) {
  if (!items.length) return null;
  return (
    <section className="syn-group" aria-label={title}>
      <header className="syn-group__head" data-records={records}>
        <h2 className="syn-group__title">{title}</h2>
        {records && <span className="syn-group__col">Your <Term id="records">records</Term></span>}
      </header>
      <ul className="syn-rows">
        {items.map((i) => <StatusRow key={i.id} item={i} ctx={ctx} cluster={cluster} records={records} />)}
      </ul>
    </section>
  );
}

/** Why Generate is disabled, or null. */
function generateBlock(blocked: boolean, cluster: Cluster): string | null {
  if (blocked) return "Fix the blockers first";
  if (cluster === "unknown") return UNKNOWN_HINT;
  return cluster === "off" ? "FASRC is offline: connect first" : null;
}

function Lead({ lead, cluster, onGenerate }: { lead: StatusLead; cluster: Cluster; onGenerate: () => void }) {
  const why = generateBlock(lead.generate === "blocked", cluster);
  return (
    <>
      <p className="syn-gate__conclusion" data-tone={lead.tone}>{lead.conclusion}</p>
      <div className="syn-gate__line">
        <span className="syn-gate__next">{lead.next}</span>
        <Tooltip content={why ?? "Rebuild the validate and test splits with the current ingredients (the step card confirms)"}>
          <span tabIndex={why ? 0 : -1}>
            <Button variant={lead.generate === "needed" && !why ? "primary" : "default"} icon="server"
              disabled={why != null} onClick={onGenerate}>Generate validate+test on FASRC</Button>
          </span>
        </Tooltip>
        {cluster === "off" && lead.generate !== "blocked" && <FasrcConnectButton />}
      </div>
    </>
  );
}

export default function Status() {
  const overview = useOverview();
  const data = overview.data;
  // The verdicts read the payloads the ingredient tabs share (cached GETs;
  // a row shows its prior's own number until they arrive).
  const galaxies = useGalaxies(false);
  const stars = useStars(false);
  const pixels = usePixels(false);
  const ctx: VerdictContext = { galaxies: galaxies.data, stars: stars.data, pixels: pixels.data };
  const cluster = useCluster();
  const [generate, setGenerate] = useState(false);
  const generateWhy = generateBlock(!data?.gate.ready, cluster);
  usePageActions([
    { id: "status-refresh", label: "Refresh the synthetic status", group: "Synthetic", keywords: ["priors", "gate", "readiness"],
      run: () => overview.reload() },
    { id: "status-generate", label: "Generate validate + test records on FASRC…", group: "Synthetic",
      keywords: ["synthetic_generate", "regenerate"], disabled: !data || generateWhy != null,
      hint: generateWhy ?? undefined, run: () => setGenerate(true) },
    ...(data?.items ?? []).filter((i) => i.action && i.state !== "ok").map((i) => {
      const policy = offlinePolicy(i.action!, cluster);
      return {
        id: `status-fix-${i.id}`, label: `${i.action!.label} (${i.label})`, group: "Synthetic",
        disabled: policy.disabled, hint: policy.hint ?? undefined, run: () => { void runAction(i.action!); },
      };
    }),
  ]);
  const groups = data ? statusGroups(data.items) : null;
  return (
    <Page className="rl-page syn-page">
      <WorkspaceActions>
        {data && <span className="syn-checked">checked {formatRelative(data.computed_at)}</span>}
        <IconButton size="sm" icon="reset" label="Refresh the status" loading={overview.fetching}
          onClick={() => overview.reload()} />
      </WorkspaceActions>
      <LoadState loading={overview.loading && !data} error={overview.error} onRetry={overview.reload}>
        {data && groups && (
          <>
            <section className="syn-gate" aria-label="Generation gate" data-ready={data.gate.ready}>
              <Lead lead={statusLead(data, cluster)} cluster={cluster} onGenerate={() => setGenerate(true)} />
              {!data.gate.ready && (
                <ul className="syn-gate__blockers">
                  {data.gate.blockers.map((b) => <li key={b.message}><StateDot state="bad" /> {b.message}</li>)}
                </ul>
              )}
              {data.records?.generated_at && (
                <Caption>Local test and validate records: {formatDateTime(data.records.generated_at)}</Caption>
              )}
            </section>
            <Group title="Must be ready to generate" items={groups.gate} ctx={ctx} cluster={cluster} records />
            <Group title="Change what is drawn" items={groups.drawn} ctx={ctx} cluster={cluster} records />
            <Group title="Used by the realism checks" items={groups.checks} ctx={ctx} cluster={cluster} />
            {!data.items.length && <EmptyState icon="table" title="No status rows" />}
          </>
        )}
      </LoadState>
      <Dialog open={generate} onOpenChange={setGenerate} size="lg" title="Generate synthetic records on FASRC"
        description="synthetic_generate draws every scene from the active ingredients above. Validate + test are preselected; add train for a full rebuild.">
        {generate && <GeneratePanel defaultSplits={["validate", "test"]} />}
        {data && !data.gate.ready && <Badge tone="bad">Blocked: {data.gate.message}</Badge>}
      </Dialog>
    </Page>
  );
}
