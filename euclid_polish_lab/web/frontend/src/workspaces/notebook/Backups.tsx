/* A campaign's model / FITS / image backups (each with its comment, commit
 * stamp and ⏱ time travel), and the "Back up…" dialog (a model checkpoint
 * dir — e.g. a registered model —, a FITS file or an image). */
import { useMemo, useState, type ReactNode } from "react";
import { Link } from "react-router-dom";
import { apiPost } from "../../api/client";
import { invalidate, useResource } from "../../api/query";
import { formatBytes, formatDateTime, formatRelative } from "../../format";
import {
  Badge, Button, Callout, DataTable, Dialog, Field, IconButton, Input, Segmented, Select, Textarea, Tooltip, toast,
  type DataColumn,
} from "../../ui";
import { modelName } from "../shared/modelName";
import { TRACKING_STATE_URL, type BackupRec, type Backups } from "./api";
import { commitText, storedPath } from "./model";
import type { TimeTravelTarget } from "./TimeTravel";

type Kind = "models" | "fits" | "images";
const KIND_LABEL: Record<Kind, string> = { models: "Models", fits: "FITS", images: "Images" };
const FILE_KIND: Record<Exclude<Kind, "models">, "fits" | "image"> = { fits: "fits", images: "image" };

/** One kind of a campaign's backups, each row with its ⏱ time travel (a
 *  model seeds the sandbox with its checkpoint; a FITS or image restores the
 *  code it was made with) and, for FITS, Open in Files. */
export function BackupTable({ backups, kind, campaign, trackingDir, title, onTimeTravel, toolbar, height = 420, countText }: {
  backups: Backups; kind: Kind; campaign: string; trackingDir?: string; title: string;
  onTimeTravel: (t: TimeTravelTarget) => void; toolbar?: ReactNode; height?: number | "auto";
  /** The table's row count (DataTable `countText`; `null` when a chip already says it). */
  countText?: string | null;
}) {
  const rows = backups[kind] ?? [];
  const columns = useMemo<DataColumn<BackupRec>[]>(() => [
    { id: "name", header: "Name", cell: (r) => (kind === "models"
      ? <span title={r.name}>{modelName(r.name)}</span> : <code className="mono">{r.name}</code>) },
    { id: "comment", header: "Comment", priority: 3, cell: (r) => <span className="nb-ellipsis" title={r.comment}>{r.comment || <span className="nb-dim">—</span>}</span> },
    { id: "size_bytes", header: "Size", numeric: true, width: 90, priority: 1, cell: (r) => formatBytes(r.size_bytes) },
    { id: "commit", header: "Commit", width: 140, accessor: (r) => commitText(r.commit),
      cell: (r) => (
        <span className="nb-row nb-nowrap"><code className="mono">{commitText(r.commit)}</code>
          {typeof r.commit === "object" && r.commit?.dirty && (
            <Tooltip content="Saved from a working tree with uncommitted changes: time travel restores the commit only">
              <span tabIndex={0}><Badge size="sm" tone="warn">dirty</Badge></span>
            </Tooltip>
          )}
        </span>
      ) },
    { id: "created_at", header: "Saved", width: 104, priority: 2,
      cell: (r) => <span className="nb-dim nb-small" title={formatDateTime(r.created_at)}>{formatRelative(r.created_at)}</span> },
    { id: "actions", header: "", sortable: false, filterable: false, csv: false, hideable: false, width: 80,
      cell: (r) => (
        <span className="nb-row-actions">
          <IconButton size="sm" icon="reset" label={`Time-travel to ${r.name}`}
            onClick={() => onTimeTravel(kind === "models"
              ? { campaign, model: r.name, title: r.name, commit: r.commit }
              : { campaign, backup: { name: r.name, kind: FILE_KIND[kind] }, title: r.name, commit: r.commit })} />
          {kind === "fits" && (
            <Tooltip content="Open in Files">
              <Link className="nb-iconlink" aria-label={`Open ${r.name} in Files`}
                to={`/files?fits=${encodeURIComponent(storedPath(trackingDir, campaign, kind, r.name))}`}>⌕</Link>
            </Tooltip>
          )}
        </span>
      ) },
  ], [kind, campaign, trackingDir, onTimeTravel]);
  return (
    <DataTable rows={rows} columns={columns} rowKey={(r) => r.name} aria-label={`${title} ${KIND_LABEL[kind]}`}
      height={height} dense exportName={`backups-${kind}`} countText={countText}
      empty={`No ${KIND_LABEL[kind].toLowerCase()} backed up in this campaign.`} toolbar={toolbar} />
  );
}

/** A campaign's backups with a kind switch (the campaign inspector). */
export function BackupTables(props: {
  backups: Backups; campaign: string; trackingDir?: string; title: string; onTimeTravel: (t: TimeTravelTarget) => void;
}) {
  const [kind, setKind] = useState<Kind>("models");
  return (
    <BackupTable {...props} kind={kind}
      toolbar={<Segmented<Kind> size="sm" value={kind} onChange={setKind} aria-label="Backup kind"
        options={(Object.keys(KIND_LABEL) as Kind[]).map((k) => ({ value: k, label: `${KIND_LABEL[k]} · ${props.backups[k]?.length ?? 0}` }))} />} />
  );
}

type ModelsResp = { models?: { spec: string; kind: string }[]; production?: { spec?: string | null } | null };
const UNIVERSAL = "universal:";
type BackupKind = "model" | "fits" | "image";

/** "Back up…" into the active campaign (POST /api/tracking/backup). */
export function BackupDialog({ open, onOpenChange }: { open: boolean; onOpenChange: (o: boolean) => void }) {
  const models = useResource<ModelsResp>(open ? "/api/models" : null, [open], { ttl: 5 * 60_000 });
  const [kind, setKind] = useState<BackupKind>("model");
  const [model, setModel] = useState("");
  const [path, setPath] = useState("");
  const [comment, setComment] = useState("");
  const [name, setName] = useState("");
  const [busy, setBusy] = useState(false);
  const [warning, setWarning] = useState<string | null>(null);
  // A model's spec ends with the name of its checkpoint folder.
  const options = (models.data?.models ?? []).filter((m) => m.kind === "universal")
    .map((m) => ({
      value: m.spec.slice(UNIVERSAL.length),
      // a Select row holds text only, so production is a word here, not a badge
      label: `${modelName(m.spec)}${m.spec === models.data?.production?.spec ? " · production" : ""}`,
    }));
  const ckpt = kind === "model" ? (model ? `ckpt/ensemble/${model}` : path) : "";

  async function save() {
    setBusy(true); setWarning(null);
    try {
      const r = await apiPost<{ ok?: boolean; error?: string; warning?: string | null; record?: { name?: string }; sync?: { ok?: boolean; error?: string } }>(
        "/api/tracking/backup", {
          kind, comment, name: name.trim() || undefined,
          ckpt_dir: kind === "model" ? ckpt : undefined, path: kind === "model" ? undefined : path,
        });
      if (r.error) { toast.error(r.error); return; }
      toast.success(`Backed up ${r.record?.name ?? kind}${r.sync && !r.sync.ok ? " (holylabs push skipped)" : ""}`);
      if (r.warning) setWarning(r.warning); else onOpenChange(false);
      void invalidate(TRACKING_STATE_URL);
    } catch (e) { toast.error(e instanceof Error ? e.message : String(e)); }
    finally { setBusy(false); }
  }
  return (
    <Dialog open={open} onOpenChange={onOpenChange} title="Back up into the campaign"
      description="Copies it into the active campaign with a comment and the current commit stamp, then pushes to holylabs (best effort)."
      footer={<>
        <Button variant="ghost" onClick={() => onOpenChange(false)}>{warning ? "Close" : "Cancel"}</Button>
        <Button variant="primary" loading={busy} disabled={kind === "model" ? !ckpt : !path.trim()} onClick={save}>Back up</Button>
      </>}>
      <div className="nb-stack">
        <Segmented<BackupKind> value={kind} onChange={setKind} aria-label="What to back up"
          options={[{ value: "model", label: "Model" }, { value: "fits", label: "FITS" }, { value: "image", label: "Image" }]} />
        {kind === "model" ? (
          <>
            <Field label="Model" hint="Its checkpoint dir (ckpt/ensemble/member_NNN) is copied restorably.">
              <Select searchable value={model} onChange={setModel} placeholder={models.loading ? "Loading…" : "Pick a model"}
                options={[{ value: "", label: "Custom path…" }, ...options]} />
            </Field>
            {!model && (
              <Field label="Checkpoint dir" hint="Under the checkpoint root, e.g. ckpt/ensemble/member_279.">
                <Input value={path} onChange={setPath} spellCheck={false} placeholder="ckpt/ensemble/member_…" />
              </Field>
            )}
          </>
        ) : (
          <Field label={kind === "fits" ? "FITS file" : "Image file"} hint="A project path, e.g. data/eval_results/…/SR.fits.">
            <Input value={path} onChange={setPath} spellCheck={false} placeholder={kind === "fits" ? "data/…/file.fits" : "figures/…/plot.png"} />
          </Field>
        )}
        <Field label="Name" hint="Optional stored name (defaults to the source's).">
          <Input value={name} onChange={setName} spellCheck={false} />
        </Field>
        <Field label="Comment"><Textarea value={comment} onChange={setComment} rows={2} placeholder="Why this one?" /></Field>
        {warning && <Callout tone="warn" title="Saved, but not exactly reproducible">{warning}</Callout>}
      </div>
    </Dialog>
  );
}
