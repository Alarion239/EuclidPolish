/* The models a provenance record names, read as everywhere else
 * (modelName), production marked by a badge. The stored ids stay in the
 * title, the sort value and the CSV. */
import { Badge } from "../../../ui";
import { modelName } from "../../shared/modelName";

export function ModelsCell({ names, production }: { names: string[]; production: string | null }) {
  if (!names.length) return <span className="mono sys-small">—</span>;
  return (
    <span className="sys-small" title={names.join(", ")}>
      {names.map((n, i) => (
        <span key={n}>{i ? ", " : ""}{modelName(n)}
          {n === production && <>{" "}<Badge size="sm" tone="info">production</Badge></>}</span>
      ))}
    </span>
  );
}
