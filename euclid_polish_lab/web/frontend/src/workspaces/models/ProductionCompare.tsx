/* The model inspector's first facts: this model beside production — ∫PSNR
   per band and their difference, the real holes of the newest Sky › Compare
   run of each, and the noise each was trained on. */
import { useMemo } from "react";
import { Badge } from "../../ui";
import { modelName } from "../shared/modelName";
import { BANDS, BAND_SHORT, useUniversal } from "./api";
import { db, dbDelta } from "./model";
import { useRealFacts } from "./realFacts";
import { noiseVersion } from "./scores";
import type { RealPick } from "./universal";

const holes = (p: RealPick | undefined): number | null => (p?.state === "current" ? p.bench.worst?.pct ?? p.bench.holeMean : null);
const pct = (v: number | null) => (v == null ? "—" : `${v.toFixed(0)}%`);

export function ProductionCompare({ name }: { name: string }) {
  const res = useUniversal();
  const data = res.data;
  const prodName = data?.production_model ?? null;
  const spec = `universal:${name}`;
  const prodSpec = prodName ? `universal:${prodName}` : null;
  const pickOf = useRealFacts(useMemo(() => [spec], [spec]), prodSpec);
  const own = data?.models?.find((m) => m.name === name);
  const prod = data?.models?.find((m) => m.name === prodName);
  if (!own) return null;
  const same = name === prodName;
  const rows: { label: string; a: string; b: string; d: string }[] = BANDS.map((band, i) => {
    const a = own.score?.integrated?.[i] ?? null;
    const b = data?.production?.integrated?.[i] ?? null;
    return { label: `∫PSNR ${BAND_SHORT[band]}`, a: db(a), b: db(b), d: a != null && b != null ? dbDelta(a - b) : "—" };
  });
  const [a, b] = [holes(pickOf(spec)), prodSpec ? holes(pickOf(prodSpec)) : null];
  rows.push({ label: "Real holes", a: pct(a), b: pct(b), d: a != null && b != null ? `${dbDelta(a - b, 0)} pts` : "—" });
  rows.push({ label: "Noise", a: noiseVersion(own.noise_model) ?? "—", b: noiseVersion(prod?.noise_model) ?? "—", d: "" });
  const head = modelName(name, "short");
  return (
    <table className="mdl-table-mini" aria-label="Against production">
      <thead>
        <tr>
          <th scope="col" />
          <th scope="col">{head}</th>
          {!same && <><th scope="col">{prodName ? modelName(prodName, "short") : "—"} <Badge size="sm" tone="info">production</Badge></th>
            <th scope="col">difference</th></>}
        </tr>
      </thead>
      <tbody>
        {rows.map((r) => (
          <tr key={r.label}>
            <td>{r.label}{own.score?.stale && r.label.startsWith("∫") ? " (stale)" : ""}</td>
            <td>{r.a}</td>
            {!same && <><td>{r.b}</td><td>{r.d}</td></>}
          </tr>
        ))}
      </tbody>
    </table>
  );
}
