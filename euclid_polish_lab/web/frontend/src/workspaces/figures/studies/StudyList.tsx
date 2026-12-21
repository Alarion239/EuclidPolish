/* Figures › Studies, the list: every study, newest first — name (a battery
 * study is marked), created, models, fields, note and (only on a problem)
 * its state. Delete is confirmed. Studies are made on the command line
 * (scripts/model_battery.py --study). Reads `/api/studies` only. */
import { useMemo } from "react";
import { Link, useNavigate } from "react-router-dom";
import { formatBytes, formatCount, formatDate } from "../../../format";
import { Badge, Button, Callout, DataTable, EmptyState, Tooltip, type DataColumn } from "../../../ui";
import { PageLead } from "../../shared/PageLead";
import { namedModel } from "../names";
import { deleteStudy } from "./actions";
import { studyPath, useStudies, type StudySummary } from "./api";

const COLUMNS: DataColumn<StudySummary>[] = [
  { id: "name", header: "Study", cell: (s) => (
    <span className="stu-row-actions">
      <Link to={studyPath(s.id)} className="stu-name">{s.name}</Link>
      {s.kind === "battery" && <Badge size="sm" title={`Model battery: ${(s.models ?? []).map((m) => namedModel(m)).join(", ")}`}>battery</Badge>}
    </span>
  ) },
  { id: "created", header: "Created", width: 118, cell: (s) => formatDate(s.created), priority: 3 },
  { id: "members", header: "Models", numeric: true, width: 90, cell: (s) => formatCount(s.members) },
  { id: "fields", header: "Fields", numeric: true, width: 72, cell: (s) => formatCount(s.fields) },
  { id: "note", header: "Note", priority: 5, cell: (s) => <span className="stu-note-cell" title={s.note}>{s.note || "—"}</span> },
  { id: "state", header: "State", width: 150, accessor: (s) => s.state, cell: (s) => (s.state === "complete"
    ? <span className="muted">complete</span>
    : <Tooltip content={s.reason ?? "incomplete"}><span tabIndex={0}><Badge tone="warn" dot>incomplete</Badge></span></Tooltip>) },
  { id: "actions", header: "", sortable: false, filterable: false, csv: false, hideable: false, width: 110, cell: (s) => (
    <Button size="sm" variant="ghost" onClick={() => void deleteStudy(s)}>Delete</Button>
  ) },
];

export function StudyList() {
  const list = useStudies();
  const navigate = useNavigate();
  const studies = useMemo(() => list.data?.studies ?? [], [list.data]);
  const bytes = studies.reduce((t, s) => t + (s.numbers_bytes || 0), 0);

  return (
    <div className="stu-stack">
      {studies.length > 0 && (
        <PageLead>
          A study keeps every model's numbers after the model is archived. New ones come from the model battery
          (scripts/model_battery.py --study).
        </PageLead>
      )}
      {list.error && !list.data && (
        <Callout tone="bad" title="Could not read the studies" action={<Button size="sm" onClick={list.reload}>Retry</Button>}>{list.error.message}</Callout>
      )}
      {list.data && !studies.length ? (
        <EmptyState icon="layers" title="No studies yet">
          First step: run <code>python scripts/model_battery.py --study NAME</code> with the models to compare. The study then
          appears here and keeps their numbers after they are archived.
        </EmptyState>
      ) : (
        <DataTable rows={studies} columns={COLUMNS} rowKey={(s) => s.id} aria-label="Studies" loading={list.loading}
          onRowClick={(s) => navigate(studyPath(s.id))} height="auto" countText={null}
          caption={studies.length ? `${formatCount(studies.length)} stud${studies.length === 1 ? "y" : "ies"} · numbers ${formatBytes(bytes)} locally` : undefined} />
      )}
    </div>
  );
}
