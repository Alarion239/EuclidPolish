/* Which outputs the picked NEXUS tiles hold, per model, and who made the
 * stored production ones: what the NEXUS plate form says before it renders. */
import { namedModel } from "../names";

/* ─── NEXUS plates ────────────────────────────────────────────────────────── */

/** Tile references from free text: `40, 42 70` → ["40","42","70"]; ids and
 *  refs (`f200w-0040`, `nexus/f200w-0040`) pass through; duplicates dropped. */
export function parseTileList(text: string): string[] {
  const out: string[] = [];
  for (const raw of text.split(/[\s,;]+/)) {
    const item = raw.trim().replace(/^nexus\//, "");
    if (!item) continue;
    const key = /^\d+$/.test(item) ? String(Number(item)) : item;
    if (!out.includes(key)) out.push(key);
  }
  return out;
}

export type NexusTile = { id: string; ref: string; models?: Record<string, { state?: string; legacy?: boolean; label?: string | null }> };

/** The NEXUS tile a typed token names (number → `…-NNNN`, else the id). */
export function matchTile(token: string, tiles: readonly NexusTile[]): NexusTile | null {
  if (/^\d+$/.test(token)) {
    const n = Number(token);
    return tiles.find((t) => Number(t.id.match(/(\d+)$/)?.[1]) === n) ?? null;
  }
  return tiles.find((t) => t.id === token) ?? null;
}

export type Coverage = { tiles: NexusTile[]; unknown: string[]; missing: string[]; stale: string[] };

/** Which picked tiles hold an output of `spec` (and whether it is current). */
export function plateCoverage(tokens: readonly string[], tiles: readonly NexusTile[], spec: string): Coverage {
  const out: Coverage = { tiles: [], unknown: [], missing: [], stale: [] };
  for (const token of tokens) {
    const tile = matchTile(token, tiles);
    if (!tile) { out.unknown.push(token); continue; }
    out.tiles.push(tile);
    const m = tile.models?.[spec];
    if (!m) out.missing.push(tile.id);
    else if (m.state && m.state !== "current") out.stale.push(tile.id);
  }
  return out;
}

/** Production outputs that today's production did not make (or that cannot be
 *  checked), by the model each says made it (null: it does not say). */
export type OldProduction = { name: string | null; state: string; ids: string[] };

/** The `production` outputs of the picked tiles: those that are current, and
 *  the others by maker; they are what a plate drawn with `production` shows. */
export function productionOutputs(tiles: readonly NexusTile[]): { current: string[]; old: OldProduction[] } {
  const current: string[] = [];
  const old: OldProduction[] = [];
  for (const tile of tiles) {
    const m = tile.models?.production;
    if (!m) continue;
    if (m.state === "current") { current.push(tile.id); continue; }
    const number = /(?:Universal|EuclidPOLISH) (\d+)/.exec(m.label ?? "")?.[1];
    const name = number ? namedModel(`member_${number}`) : null;
    const state = m.state ?? "unknown";
    const group = old.find((g) => g.name === name && g.state === state);
    if (group) group.ids.push(tile.id);
    else old.push({ name, state, ids: [tile.id] });
  }
  return { current, old };
}

/** Specs with an output on every picked tile, best first. */
export function specsCoveringAll(tiles: readonly NexusTile[], specs: readonly string[]): string[] {
  return specs.filter((s) => tiles.length > 0 && tiles.every((t) => !!t.models?.[s]));
}
