/* ⌘K command palette: search over
 *   - suggestions from the typed text (RA/Dec, a model or run number, NEXUS
 *     tile N, FITS path — `paletteSuggestions`), first;
 *   - the current page's actions (`usePageActions`);
 *   - every page: each workspace × tab;
 *   - global commands: theme, Display panel, jobs, connections, run a FASRC
 *     step, open a file, shortcuts, rail, inspector, refresh data, copy link;
 *   - the global "Run a job" launchers (RunActions);
 *   - the models of `GET /api/models` (read when the palette opens), with
 *     their runs, and the console's words (glossary.ts), when typed;
 *   - "Find <text> on the sky" (the name resolver), last, or just above the
 *     models when the text looks like an object name and names no model; it
 *     is never preselected unless it looks like an object name.
 * The ranking is ours (`rankPalette`, cmdk's filter is off): the page or
 * command the user named comes first — an exact or word-start match beats a
 * scattered-letter one, pages and commands win ties over job launchers — so
 * Enter does what was typed. Selecting an entry runs it and closes the
 * palette. "Nothing matches" shows only when there is nothing to pick. */
import * as RDialog from "@radix-ui/react-dialog";
import { Command } from "cmdk";
import { useMemo, useState, type ReactNode } from "react";
import { useNavigate } from "react-router-dom";
import { invalidate, useResource } from "../api/query";
import { comboParts } from "../hooks/useShortcut";
import { parseSkyCoord } from "../format";
import { useInspector } from "../state/inspector";
import { usePrefs } from "../state/prefs";
import { Badge, Icon, Kbd, copyText, toast, type IconName } from "../ui";
import { WORDS, type GlossaryId } from "./glossary";
import { closeInspector, openInspector } from "./inspector";
import { WORKSPACE_META, allPages, pagePath } from "./nav";
import { modelOfSpec } from "../workspaces/shared/modelName";
import { modelChoices, paletteSuggestions, skyBeforeModels, usePaletteActions, type PageAction } from "./palette";
import { rankPalette, type RankGroup } from "./paletteRank";
import { RUN_GROUP } from "./RunActions";
import { useShellUi } from "./shellStore";
import type { ModelsPayload } from "../workspaces/sky/results/api";
import "./palette.css";

type Entry = {
  key: string;
  label: string;
  /** Said on the second line and searched. */
  hint?: string;
  /** Said on the second line only (a word's definition). */
  detail?: string;
  badge?: string;
  icon?: IconName;
  keywords?: string[];
  shortcut?: string;
  disabled?: boolean;
  run: () => void;
};

function Row({ entry, onPick }: { entry: Entry; onPick: (e: Entry) => void }) {
  return (
    <Command.Item value={entry.key} disabled={entry.disabled} onSelect={() => onPick(entry)} className="cmdk__item">
      {entry.icon && <Icon name={entry.icon} size={15} className="cmdk__icon" />}
      <span className="cmdk__text">
        <span className="cmdk__label">{entry.label}</span>
        {(entry.detail ?? entry.hint) && <span className="cmdk__hint">{entry.detail ?? entry.hint}</span>}
      </span>
      {entry.badge && <Badge size="sm" tone="info">{entry.badge}</Badge>}
      {entry.shortcut && (
        <span className="cmdk__keys">{comboParts(entry.shortcut).map((k, i) => <Kbd key={i} keys={k} />)}</span>
      )}
    </Command.Item>
  );
}

function Group({ heading, children }: { heading: string; children: ReactNode }) {
  return <Command.Group heading={heading} className="cmdk__group">{children}</Command.Group>;
}

/** Page actions by group, the page's own groups first; the shell's global
 *  "Run a job" group (RunActions) comes after them. */
export function groupActions(actions: PageAction[]): [string, PageAction[]][] {
  const groups = new Map<string, PageAction[]>();
  for (const a of actions) {
    const g = a.group ?? "This page";
    groups.set(g, [...(groups.get(g) ?? []), a]);
  }
  const entries = [...groups.entries()];
  return [...entries.filter(([g]) => g !== RUN_GROUP), ...entries.filter(([g]) => g === RUN_GROUP)];
}

/** The console's words, found by term or alias; picking one opens the ? sheet
 *  at its definition. */
const WORD_ENTRIES: Entry[] = WORDS.map((w) => ({
  key: `word:${w.id}`, label: w.term, detail: w.text, keywords: w.aliases, icon: "help",
  run: () => useShellUi.getState().openWord(w.id as GlossaryId),
}));

export function CommandPalette() {
  const open = useShellUi((s) => s.palette);
  const [query, setQuery] = useState("");
  const navigate = useNavigate();
  const actions = usePaletteActions();
  const inspectorOpen = useInspector((s) => s.open);
  const pages = useMemo(() => allPages(), []);
  const catalog = useResource<ModelsPayload>(open ? "/api/models" : null, [], { ttl: 60_000 });

  const setOpen = (v: boolean) => {
    useShellUi.getState().setOpen("palette", v);
    if (!v) setQuery("");
  };
  const pick = (entry: Entry) => {
    setOpen(false);
    entry.run();
  };

  const listed = useMemo(() => (catalog.data
    ? new Set((catalog.data.models ?? []).flatMap((m) => modelOfSpec(m.spec)?.number ?? [])) : undefined), [catalog.data]);
  const typed = paletteSuggestions(query, parseSkyCoord, listed);
  const choices = useMemo(() => modelChoices(catalog.data?.models ?? []), [catalog.data]);
  const producing = choices.find((c) => c.production && c.kind === "inspect")?.of;
  const toEntry = (s: (typeof typed)[number]): Entry => ({
    key: `suggest:${s.id}`, label: s.label, hint: s.hint,
    badge: s.kind === "inspect" && s.target.id === producing ? "production" : undefined,
    icon: s.kind === "inspect" ? "panelRight" : s.id.startsWith("sky") ? "globe" : s.id.includes("run") ? "activity" : "fileSearch",
    run: s.kind === "navigate" ? () => navigate(s.to) : () => openInspector(s.target),
  });
  const suggestions = typed.filter((s) => !s.fallback).map(toEntry);
  const fallbacks = typed.filter((s) => s.fallback).map(toEntry);
  const weakFallback = typed.some((s) => s.weak);
  // The words and models are listed for typed text only (a bare palette is
  // pages and commands); a model already offered above is not listed twice.
  const searching = query.trim().length >= 2;
  const offered = new Set(typed.flatMap((s) => (s.id === "model" && s.kind === "inspect" ? [s.target.id] : [])));
  const modelEntries: Entry[] = !searching ? [] : choices
    .filter((c) => !(c.of && offered.has(c.of)))
    .map((c) => ({
      key: `model:${c.key}`, label: c.label, keywords: c.keywords, badge: c.production ? "production" : undefined,
      icon: c.kind === "inspect" ? "panelRight" : "activity",
      run: c.kind === "inspect" ? () => openInspector({ kind: "member", id: c.member }) : () => navigate(c.to),
    }));

  const pageEntries: Entry[] = pages.map((p) => ({
    key: `page:${p.path}`, label: p.label, hint: p.description, icon: WORKSPACE_META[p.workspace]?.icon,
    keywords: [p.workspace, p.tab ?? "", p.path, ...(p.keywords ?? [])],
    run: () => navigate(p.path),
  }));

  const prefs = usePrefs.getState();
  const commands: Entry[] = [
    { key: "cmd:theme", label: "Toggle light / dark theme", icon: "sun", shortcut: "Shift+T", run: () => prefs.toggleTheme() },
    { key: "cmd:theme-light", label: "Theme: light", icon: "sun", keywords: ["appearance"], run: () => prefs.setTheme("light") },
    { key: "cmd:theme-dark", label: "Theme: dark", icon: "moon", keywords: ["appearance"], run: () => prefs.setTheme("dark") },
    { key: "cmd:theme-system", label: "Theme: follow the system", icon: "monitor", keywords: ["appearance", "auto"], run: () => prefs.setTheme("system") },
    { key: "cmd:display", label: "Open the Display panel", icon: "contrast", shortcut: "Shift+D", keywords: ["colour", "color", "stretch", "knee"], run: () => useShellUi.getState().openOnly("display") },
    { key: "cmd:jobs", label: "Show running jobs", icon: "activity", shortcut: "Shift+J", keywords: ["tray", "slurm"], run: () => useShellUi.getState().openOnly("tray") },
    { key: "cmd:settings-connections", label: "FASRC & archive connections", hint: "System › Connections", icon: "server",
      keywords: ["ssh", "connect", "login", "euclid", "tng", "token", "credentials", "settings"], run: () => navigate(pagePath("system", { tab: "connections" })) },
    {
      key: "cmd:fasrc-step", label: "Run a FASRC step…", hint: "Runs › Steps", icon: "server",
      keywords: ["run job", "job", "slurm", "submit", "step", "pipeline", "cluster", "sbatch"],
      run: () => navigate(pagePath("runs", { tab: "steps" })),
    },
    {
      key: "cmd:failed-runs", label: "Failed runs", hint: "Runs › History", icon: "warn",
      keywords: ["failed", "failures", "error", "errors", "crash", "what failed"],
      run: () => navigate(`${pagePath("runs", { tab: "history" })}?state=FAILED`),
    },
    {
      key: "cmd:words", label: "What the console's words mean", icon: "help", keywords: ["glossary", "words", "help", "definitions"],
      run: () => useShellUi.getState().openOnly("shortcuts"),
    },
    { key: "cmd:files", label: "Open a file", hint: "Files", icon: "fileSearch",
      keywords: ["fits", "inspect", "hdu", "header", "browse"], run: () => navigate(pagePath("files")) },
    { key: "cmd:shortcuts", label: "Keyboard shortcuts", icon: "keyboard", shortcut: "Shift+?", run: () => useShellUi.getState().openOnly("shortcuts") },
    { key: "cmd:rail", label: "Collapse / expand the navigation", icon: "sidebar", shortcut: "[", run: () => prefs.toggleRail() },
    ...(inspectorOpen ? [{ key: "cmd:close-inspector", label: "Close the inspector", icon: "close" as IconName, run: closeInspector }] : []),
    { key: "cmd:refresh", label: "Refresh all data", icon: "reset", keywords: ["reload", "invalidate"], run: () => { void invalidate(); toast("Refreshing data…"); } },
    {
      key: "cmd:copy-link", label: "Copy a link to this view", icon: "link", keywords: ["share", "url"],
      run: () => { void copyText(window.location.href).then((ok) => (ok ? toast.success("Link copied") : toast.error("Could not copy"))); },
    },
  ];

  // Pages and commands before the job launchers; a small bias breaks ties.
  const actionGroups = groupActions(actions).map(([heading, list]): RankGroup<Entry> => ({
    heading,
    bias: heading === RUN_GROUP ? -1 : 0,
    items: list.map((a) => ({
      key: `action:${a.id}`, label: a.label, keywords: a.keywords, shortcut: a.shortcut,
      disabled: a.disabled, hint: a.hint, icon: "command" as IconName, run: a.run,
    })),
  }));
  const groups = rankPalette(query, [
    ...actionGroups.filter((g) => g.heading !== RUN_GROUP),
    { heading: "Pages", items: pageEntries, bias: 2 },
    { heading: "Commands", items: commands, bias: 1 },
    // Below pages and commands of the same kind of match, above the sky.
    { heading: "Models", items: modelEntries, bias: -15 },
    { heading: "Words", items: searching ? WORD_ENTRIES : [], bias: -25 },
    ...actionGroups.filter((g) => g.heading === RUN_GROUP),
  ]);
  const nothing = suggestions.length === 0 && groups.length === 0 && (fallbacks.length === 0 || weakFallback);
  const modelsAt = skyBeforeModels(query) ? groups.findIndex((g) => g.heading === "Models") : -1;
  const sky = fallbacks.length > 0 && (
    <Group key="sky" heading="Search the sky">{fallbacks.map((e) => <Row key={e.key} entry={e} onPick={pick} />)}</Group>
  );
  const listedGroups = groups.map((g) => (
    <Group key={g.heading} heading={g.heading}>
      {g.items.map((e) => <Row key={e.key} entry={e} onPick={pick} />)}
    </Group>
  ));

  return (
    <RDialog.Root open={open} onOpenChange={setOpen}>
      <RDialog.Portal>
        <RDialog.Overlay className="ui-dialog__overlay cmdk__overlay" />
        <RDialog.Content className="cmdk" aria-describedby={undefined}>
          <RDialog.Title className="sr-only">Command palette</RDialog.Title>
          {/* vimBindings off: Ctrl-K is the palette's own toggle, not "up".
              shouldFilter off: `rankPalette` filters and orders. */}
          <Command label="Command palette" loop vimBindings={false} shouldFilter={false}>
            <div className="cmdk__search">
              <Icon name="search" size={16} />
              <Command.Input value={query} onValueChange={setQuery} className="cmdk__input"
                placeholder="Search pages and actions, models and words, or type a run number, RA Dec, nexus 12…" />
              <Kbd keys="escape" />
            </div>
            <Command.List className="cmdk__list" label="Results">
              {nothing && (fallbacks.length
                // A first item that does nothing: Enter must not leave for the sky.
                ? <Command.Item value="none" className="cmdk__item cmdk__empty">Nothing matches “{query}”.</Command.Item>
                : <div className="cmdk__empty" role="status">Nothing matches “{query}”.</div>)}
              {suggestions.length > 0 && (
                <Group heading="Go to">{suggestions.map((e) => <Row key={e.key} entry={e} onPick={pick} />)}</Group>
              )}
              {modelsAt < 0 ? [...listedGroups, sky]
                : [...listedGroups.slice(0, modelsAt), sky, ...listedGroups.slice(modelsAt)]}
            </Command.List>
          </Command>
        </RDialog.Content>
      </RDialog.Portal>
    </RDialog.Root>
  );
}
