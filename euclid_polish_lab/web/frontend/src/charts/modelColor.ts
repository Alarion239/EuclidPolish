/* One color per model, the same in every chart that lists the same models. */
import { categorical } from "../colors";

/** The categorical color of model `id` among `ids`: its place in natural id
 *  order (…257, 279, 1000), so the order a chart lists them in does not matter
 *  and a newer model leaves the older ones' colors. Eight colors repeat. */
export function modelColor(id: string, ids: readonly string[]): string {
  const sorted = [...new Set([...ids, id])].sort((a, b) => a.localeCompare(b, "en", { numeric: true }));
  return categorical(sorted.indexOf(id));
}
