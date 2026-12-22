/* The model inspector's first facts: this model beside production — ∫PSNR
   per band and their difference, the real holes of the newest Sky › Compare
   run of each (or why there are none), and the noise each was trained on. */
import { useMemo, type ReactNode } from "react";
import { Badge, Button, Callout } from "../../ui";
import { modelName } from "../shared/modelName";
import { BANDS, BAND_SHORT, useUniversal } from "./api";
import { db, dbDelta } from "./model";
import { useRealFacts } from "./realFacts";
import type { RealPick } from "./realPicks";
import { caveats, noiseVersion, rankNote } from "./scores";
import { RealHoles } from "./scoresView/RealHoles";

const holes = (p: RealPick | undefined): number | null => (p?.state === "current" ? p.bench.worst?.pct ?? p.bench.holeMean : null);

export function ProductionCompare({ name }: { name: string }) {
  const res = useUniversal();
  const data = res.data;
  const prodName = data?.production_model ?? null;
  const spec = `universal:${name}`;
  const prodSpec = prodName ? `universal:${prodName}` : null;
  const real = useRealFacts(useMemo(() => [spec, ...(prodSpec ? [prodSpec] : [])], [spec, prodSpec]));
  if (!data && res.error) {
    return (
      <Callout tone="warn" dense action={<Button size="sm" onClick={() => void res.reload()}>Retry</Button>}>
        Could not load the scores, so this model is not compared with production here.
      </Callout>
    );
  }
  const own = data?.models?.find((m) => m.name === name);
  const prod = data?.models?.find((m) => m.name === prodName);
  if (!data || !own) return null;
  const same = name === prodName;
  const note = same ? null : [rankNote(caveats(data)), data.production?.stale ? "Production's score is stale." : null]
    .filter(Boolean).join(" ") || null;
  const rows: { label: string; a: ReactNode; b: ReactNode; d: string }[] = BANDS.map((band, i) => {
    const a = own.score?.integrated?.[i] ?? null;
    const b = data.production?.integrated?.[i] ?? null;
    return { label: `∫PSNR ${BAND_SHORT[band]}${own.score?.stale ? " (stale)" : ""}`, a: db(a), b: db(b),
      d: a != null && b != null ? dbDelta(a - b) : "—" };
  });
  const cell = (of: string) => (real.failed
    ? <span className="mdl-faint">could not load</span>
    : <RealHoles pick={real.pickOf(of)} spec={of} productionSpec={prodSpec} lastRun={real.lastRun} />);
  const [a, b] = [holes(real.pickOf(spec)), prodSpec ? holes(real.pickOf(prodSpec)) : null];
  rows.push({ label: "Real holes %", a: cell(spec), b: prodSpec ? cell(prodSpec) : "—",
    d: a != null && b != null ? `${dbDelta(a - b, 0)} pts` : "—" });
  rows.push({ label: "Noise", a: noiseVersion(own.noise_model) ?? "—", b: noiseVersion(prod?.noise_model) ?? "—", d: "" });
  const head = modelName(name, "short");
  return (
    <>
      <table className="mdl-table-mini" aria-label="Against production">
        <thead>
          <tr>
            <th scope="col" />
            <th scope="col">{head}</th>
            {!same && <><th scope="col">{prodName ? modelName(prodName, "short") : "—"} <Badge size="sm" tone="info">production</Badge></th>
              <th scope="col">difference{note ? " †" : ""}</th></>}
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r.label}>
              <td>{r.label}</td>
              <td>{r.a}</td>
              {!same && <><td>{r.b}</td><td>{r.d}</td></>}
            </tr>
          ))}
        </tbody>
      </table>
      {note && <p className="mdl-note">† {note}</p>}
      {real.failed && <p className="mdl-note mdl-warn">Could not load the Compare runs. <Button size="sm" variant="ghost" onClick={real.reload}>Retry</Button></p>}
    </>
  );
}
