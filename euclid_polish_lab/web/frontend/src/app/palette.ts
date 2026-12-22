/* Page actions for the command palette (contract C8).
 *
 *   usePageActions([
 *     { id: "score", label: "Score on the test fields", group: "Models",
 *       keywords: ["psnr"], shortcut: "Shift+E", run: () => evalJob.run(...) },
 *   ]);
 *
 * A page registers its actions while it is mounted; the palette lists them
 * under their `group` (default "This page") next to the routes and the global
 * commands. `run` is read from a ref, so passing new closures on every render
 * costs nothing (the registration only changes when an id, label, group,
 * keyword list, shortcut or `disabled` changes). An action with a `shortcut`
 * (tinykeys syntax, see hooks/useShortcut.ts) is also bound while mounted and
 * listed in the ? sheet; a disabled action ignores its shortcut.
 */
import { useEffect, useId, useMemo, useRef } from "react";
import { create } from "zustand";
import { bindShortcut } from "../hooks/useShortcut";
import { modelName, modelOfSpec } from "../workspaces/shared/modelName";

export type PageAction = {
  id: string;
  label: string;
  group?: string;
  keywords?: string[];
  /** tinykeys combo, e.g. "Shift+E" or "$mod+Enter". */
  shortcut?: string;
  disabled?: boolean;
  /** Said beside the entry, e.g. why it is disabled. */
  hint?: string;
  run: () => void;
};

type Registry = {
  /** Registering hook instance → its actions (insertion order kept). */
  sources: Record<string, PageAction[]>;
  order: string[];
  set: (source: string, actions: PageAction[]) => void;
  remove: (source: string) => void;
  list: () => PageAction[];
  reset: () => void;
};

export const usePaletteRegistry = create<Registry>()((set, get) => ({
  sources: {},
  order: [],
  set: (source, actions) => {
    const { sources, order } = get();
    set({
      sources: { ...sources, [source]: actions },
      order: order.includes(source) ? order : [...order, source],
    });
  },
  remove: (source) => {
    const { sources, order } = get();
    if (!(source in sources)) return;
    const next = { ...sources };
    delete next[source];
    set({ sources: next, order: order.filter((s) => s !== source) });
  },
  list: () => {
    const { sources, order } = get();
    return order.flatMap((s) => sources[s] ?? []);
  },
  reset: () => set({ sources: {}, order: [] }),
}));

const signature = (actions: PageAction[]) => actions.map((a) => [
  a.id, a.label, a.group ?? "", (a.keywords ?? []).join(","), a.shortcut ?? "", a.disabled ? 1 : 0,
].join("\u0001")).join("\u0002");

/** Register the current page's palette actions (see the module comment). */
export function usePageActions(actions: PageAction[]): void {
  const source = useId();
  const latest = useRef(actions);
  useEffect(() => { latest.current = actions; });
  const sig = signature(actions);
  useEffect(() => {
    const call = (id: string) => () => {
      const a = latest.current.find((x) => x.id === id);
      if (a && !a.disabled) a.run();
    };
    const snapshot = latest.current.map((a) => ({ ...a, run: call(a.id) }));
    usePaletteRegistry.getState().set(source, snapshot);
    const unbind = snapshot
      .filter((a) => a.shortcut)
      .map((a) => bindShortcut(a.shortcut!, () => {
        if (a.disabled) return false;
        a.run();
        return true;
      }, { description: a.label, scope: a.group ?? "This page" }));
    return () => {
      unbind.forEach((off) => off());
      usePaletteRegistry.getState().remove(source);
    };
    // `sig` captures everything the registration depends on.
  }, [source, sig]);
}

/** Every registered page action (re-renders on change). */
export function usePaletteActions(): PageAction[] {
  const sources = usePaletteRegistry((s) => s.sources);
  const order = usePaletteRegistry((s) => s.order);
  return useMemo(() => order.flatMap((s) => sources[s] ?? []), [sources, order]);
}

/* ── query-driven suggestions (global commands that take the typed text) ── */

export type Suggestion =
  | { id: string; label: string; hint?: string; fallback?: boolean; weak?: boolean; kind: "navigate"; to: string }
  | { id: string; label: string; hint?: string; fallback?: boolean; weak?: boolean; kind: "inspect"; target: { kind: string; id: string } };

const fmt = (v: number) => String(Number(v.toFixed(5)));

/** The History tab filtered to the runs that made or continued a model. */
export const runsOfModelPath = (model: number): string => `/runs/history?model=${model}`;

/** A model's inspector and its runs, for a number the user typed. Only a
 *  number of `listed` (the models of `/api/models`, once read) is called
 *  EuclidPOLISH: older numbers belong to other recipes, or to no model. */
function modelSuggestions(id: string, listed?: ReadonlySet<number>): Suggestion[] {
  const member = id.startsWith("member_") ? id : `member_${id}`;
  const found = modelOfSpec(member);
  const known = !!found && !!listed?.has(found.number);
  const name = !found ? modelName(member) : known ? modelName(member) : `model ${found.number}`;
  const open: Suggestion = {
    id: "model", kind: "inspect", label: `Open ${name}`, hint: found && listed && !known ? "not in the model list" : "inspector",
    target: { kind: "member", id: member },
  };
  if (!found) return [open];
  return [open, { id: "model-runs", kind: "navigate", label: `Runs of ${name}`, hint: "Runs › History", to: runsOfModelPath(found.number) }];
}

/** A name a sky resolver could know: letters and digits ("M 87", "NGC 6543"). */
const looksLikeObject = (text: string) => /[a-z]/i.test(text) && /\d/.test(text);

/** An object name, not a model the user named: the sky lookup goes above the
 *  catalogue's models. */
export const skyBeforeModels = (query: string): boolean =>
  looksLikeObject(query) && !/^\s*(euclidpolish|polish|model|member)/i.test(query);

/** What the palette offers for free text, in order:
 *  - "RA Dec" (degrees or sexagesimal) → the Sky atlas centered there
 *    (`/sky/atlas?ra=&dec=`);
 *  - a bare 3-digit number, "model 279" / "member_279" / "member279" → the
 *    model's inspector (`member:member_279`) and its runs ("models" is a
 *    word, not model "s");
 *  - 6 or more digits (a cluster run id, `#` allowed) → that run in History;
 *  - "nexus 12" / "tile 12" → the NEXUS tile inspector (`tile:nexus/12`);
 *  - a path containing ".fits" → Files (`/files?fits=`);
 *  - any other text with a letter → "find on the sky" through the atlas's
 *    name resolver (`/sky/atlas?goto=<text>`), marked `fallback`: the palette
 *    lists it last. It is `weak` when the text does not look like an object
 *    name, and then Enter never picks it by itself. */
export function paletteSuggestions(
  query: string, parseCoord: (text: string) => { ra: number; dec: number } | null, listed?: ReadonlySet<number>,
): Suggestion[] {
  const text = query.trim();
  if (!text) return [];
  const coord = parseCoord(text);
  if (coord) {
    const ra = fmt(coord.ra); const dec = fmt(coord.dec);
    return [{
      id: "sky-coord", kind: "navigate", label: `Go to RA ${ra}°, Dec ${dec}° on the sky`,
      hint: "Sky › Atlas", to: `/sky/atlas?ra=${ra}&dec=${dec}`,
    }];
  }
  const out: Suggestion[] = [];
  const model = /^(?:member[\s_:#-]+([\w.-]+)|(?:member|model)[\s_:#-]*(\d+)|(\d{3}))$/i.exec(text);
  if (model) out.push(...modelSuggestions(model[1] ?? model[2] ?? model[3], listed));
  const run = /^#?(\d{6,})$/.exec(text);
  if (run) {
    out.push({ id: "run", kind: "navigate", label: `Open run #${run[1]}`, hint: "Runs › History", to: `/runs/history?run=${run[1]}` });
  }
  const tile = /^(?:nexus|tile)[\s_:#/-]*(\d+)$/i.exec(text);
  if (tile) {
    out.push({ id: "tile", kind: "inspect", label: `Open NEXUS tile ${tile[1]}`, hint: "inspector", target: { kind: "tile", id: `nexus/${tile[1]}` } });
  }
  if (/\.fits(\.gz|\.fz)?$/i.test(text) || /\.fits\b/i.test(text)) {
    out.push({ id: "fits", kind: "navigate", label: `Open ${text} in Files`, hint: "Files", to: `/files?fits=${encodeURIComponent(text)}` });
  }
  if (!out.length && /[a-z]/i.test(text) && text.length >= 2) {
    out.push({
      id: "sky-name", kind: "navigate", fallback: true, weak: !looksLikeObject(text),
      label: `Find “${text}” on the sky`, hint: "Sky › Atlas name resolver",
      to: `/sky/atlas?goto=${encodeURIComponent(text)}`,
    });
  }
  return out;
}

/* ── the models of the catalogue ──────────────────────────────────────── */

/** What the palette reads of a `GET /api/models` row. */
type CatalogModel = { spec: string; kind: string; details?: Record<string, unknown> | null };

export type ModelChoice = {
  key: string; label: string; keywords: string[];
  /** The model the production pointer names. */
  production: boolean;
  /** `member_279` for a model and its runs, null for a milestone. */
  of: string | null;
} & ({ kind: "inspect"; member: string } | { kind: "navigate"; to: string });

/** Each listed model (and milestone) and, for a model, its runs. The
 *  production row is no model of its own: it marks the one it runs. */
export function modelChoices(models: readonly CatalogModel[]): ModelChoice[] {
  const production = models.find((m) => m.kind === "production")?.details?.model_spec;
  return models.flatMap((m): ModelChoice[] => {
    const found = m.kind === "production" ? null : modelOfSpec(m.spec);
    if (!found) return [];
    const member = `member_${String(found.number).padStart(3, "0")}`;
    const isProduction = m.spec === production;
    const label = modelName(m.spec);
    // Not the raw spec: its digits and words would match unrelated text.
    const keywords = [String(found.number), member, modelName(m.spec, "short"), "universal",
      ...(isProduction ? ["production"] : [])];
    const open: ModelChoice = { key: m.spec, label, keywords, production: isProduction, of: found.step == null ? member : null, kind: "inspect", member };
    if (found.step != null) return [open];
    return [open, {
      key: `runs:${m.spec}`, label: `Runs of ${label}`, keywords, production: isProduction, of: member,
      kind: "navigate", to: runsOfModelPath(found.number),
    }];
  });
}
