/* Navigation metadata for the nine workspaces (the "Loop console" rail:
 * Home, Synthetic, Models, Sky, Figures, Files, Runs, Notebook, System): rail icon, description,
 * "g <key>" shortcut and the human label of every tab.
 *
 * The URLs themselves come from the route manifest (`spa_routes.json`, C1,
 * via `manifest.ts`); this module only adds the presentation the manifest
 * does not carry. `nav.test.ts` fails when a manifest workspace or tab has no
 * entry here (or when an entry names a tab the manifest lacks), so adding a
 * tab to the manifest forces a label.
 *
 * Pure (no React), so the palette, breadcrumbs, rail, document titles and
 * tests share it.
 */
import type { IconName } from "../ui/icons";
import { MANIFEST, matchPage, workspace, type PageMatch } from "./manifest";

/** `keywords`: other words the palette finds the page by (e.g. the page's
 *  old name: "git" finds System › Code). */
export type TabMeta = { label: string; description?: string; keywords?: string[] };

export type WorkspaceMeta = {
  icon: IconName;
  description: string;
  /** Second key of the "g <key>" go-to shortcut. */
  goKey: string;
  tabs: Record<string, TabMeta>;
  /** Palette words for every page of the workspace (e.g. its old name). */
  keywords?: string[];
};

export const WORKSPACE_META: Record<string, WorkspaceMeta> = {
  home: {
    icon: "home", goKey: "h", tabs: {},
    description: "What changed, what is running and what needs you now",
  },
  synthetic: {
    icon: "sparkle", goKey: "y", keywords: ["realism", "data"],
    description: "What goes into a synthetic scene, how each ingredient matches Euclid Q1, and whether you can generate",
    tabs: {
      status: { label: "Status", description: "Can you generate: every ingredient's state and the generation gate", keywords: ["overview", "readiness", "generate"] },
      records: { label: "Records", description: "Generated records against their truth sources, and the census", keywords: ["tfrecords", "census", "truth"] },
      galaxies: { label: "Galaxies", description: "Galaxy distributions against Q1, the prior and the TNG templates", keywords: ["tng", "templates", "galaxy distributions"] },
      stars: { label: "Stars", description: "Star density and colors against Q1, and the stellar prior" },
      noise: { label: "Noise", description: "How a scene gets its noise, from Q1 noise maps" },
      psf: { label: "PSF", description: "Real Euclid stars, their cutouts and the empirical PSFs", keywords: ["catalog", "catalogue", "cutouts", "psfs", "epsf"] },
      fields: { label: "Fields", description: "Synthetic against real LR fields: look, statistics, detection", keywords: ["pixels", "visual", "field statistics", "detection"] },
    },
  },
  models: {
    icon: "layers", goKey: "m", keywords: ["universal", "euclidpolish"],
    description: "EuclidPOLISH models: how they score on synthetic truth, the knees they read, their spectra, and training new ones",
    tabs: {
      universal: { label: "Scores", description: "How each model scores by training time, length and depth, against production",
        keywords: ["universal", "scores", "multi-knee", "learned knee", "scaling", "training time", "gpu hours", "depth", "steps", "psnr", "production"] },
      knees: { label: "Knees", description: "Which asinh knees a multi-knee model relies on, for which pixels",
        keywords: ["knee attribution", "attribution", "multi-knee", "gradient", "ablation", "sensitivity", "cross-band"] },
      spectra: { label: "Spectra", description: "The models' power spectra, coherence and error direction against the truth",
        keywords: ["power spectrum", "transfer", "coherence", "isotropy", "grid", "anisotropy", "direction"] },
      train: { label: "Train", description: "Train, continue or fork models on FASRC" },
    },
  },
  sky: {
    icon: "globe", goKey: "s",
    description: "What SR does on real Euclid sky: tiles and targets, production SR on each, and the safest model",
    tabs: {
      atlas: { label: "Atlas", description: "Where it is: the celestial sphere with coverage, tiles and targets", keywords: ["jwst", "map"] },
      targets: { label: "Targets", description: "Production SR on each science target, and whether it is current", keywords: ["nexus", "results", "real results", "catalog eval", "lenses", "evaluation", "inference"] },
      compare: { label: "Compare", description: "Models on real tiles, no truth: holes, flux, JWST", keywords: ["experiments", "holes"] },
    },
  },
  figures: {
    icon: "image", goKey: "f",
    description: "Figures for the paper and poster, whether they use the current model, and their export",
    tabs: {
      plates: { label: "Plates", description: "Presentation and publication plates", keywords: ["publication", "poster", "nexus"] },
      sheet: { label: "Sheet", description: "Contact sheets of saved crops", keywords: ["grid", "results", "crops"] },
      studies: { label: "Studies", description: "Saved comparisons of earlier trainings for the paper: charts, exports and attached fields", keywords: ["study", "paired", "bootstrap", "loss choice"] },
    },
  },
  files: {
    icon: "fileSearch", goKey: "i", tabs: {}, keywords: ["inspect", "fits", "hdu", "header"],
    description: "What is inside a FITS file, and where it came from",
  },
  runs: {
    icon: "activity", goKey: "r", keywords: ["ops", "jobs", "fasrc", "slurm"],
    description: "What is running or queued, locally and on FASRC, how past runs went, and which step makes what",
    tabs: {
      live: { label: "Live", description: "Running and queued jobs, local and SLURM", keywords: ["queue", "running"] },
      history: { label: "History", description: "Every past run, with its logs", keywords: ["logs", "ledger", "failed", "error", "crash"] },
      resources: { label: "Resources", description: "What past runs asked for vs used, and what to ask for next",
        keywords: ["cpu", "memory", "time", "gpu", "efficiency", "sacct"] },
      steps: { label: "Steps", description: "The FASRC step catalogue by stage", keywords: ["pipeline", "submit"] },
    },
  },
  notebook: {
    icon: "copy", goKey: "n", keywords: ["tracking", "campaign"],
    description: "What we tried and concluded, and how to get the exact state back",
    tabs: {
      log: { label: "Log", description: "The campaign's lab notebook", keywords: ["notebook"] },
      backups: { label: "Backups", description: "Model, FITS and image backups with time travel", keywords: ["archive", "time travel"] },
      sandboxes: { label: "Sandboxes", description: "Running time-travel servers" },
    },
  },
  system: {
    icon: "settings", goKey: ",", keywords: ["settings"],
    description: "Connections, the job config, lineage, code and disk",
    tabs: {
      connections: { label: "Connections", description: "FASRC, the Euclid archive and the TNG token", keywords: ["ssh", "login"] },
      config: { label: "Config", description: "The job config every pipeline job reads", keywords: ["job config", "knobs"] },
      lineage: { label: "Lineage", description: "Where a product came from, and whether it is stale", keywords: ["provenance", "staleness"] },
      code: { label: "Code", description: "Laptop, server and FASRC commits", keywords: ["git", "commit", "about", "version"] },
      storage: { label: "Storage", description: "Local and FASRC disk, data roots and caches", keywords: ["disk", "about"] },
      appearance: { label: "Appearance", description: "Theme, accent, density and layout", keywords: ["theme"] },
    },
  },
};

export const APP_NAME = "EuclidPolish";

/** "catalog-eval" → "Catalog eval" (fallback for a tab without a label). */
export function humanize(slug: string): string {
  const s = slug.replace(/[-_]+/g, " ").trim();
  return s ? s[0].toUpperCase() + s.slice(1) : slug;
}

export function workspaceLabel(id: string): string {
  return MANIFEST.workspaces.find((w) => w.id === id)?.label ?? humanize(id);
}

export function tabLabel(workspaceId: string, tab: string): string {
  return WORKSPACE_META[workspaceId]?.tabs[tab]?.label ?? humanize(tab);
}

/** The URL of one tab (or of the workspace itself when it has no tabs). */
export function pagePath(workspaceId: string, opts: { tab?: string | null } = {}): string {
  const ws = workspace(workspaceId);
  const tab = opts.tab ?? ws.defaultTab ?? ws.tabs[0] ?? null;
  if (!tab || !ws.tabs.includes(tab)) return ws.path;
  return ws.path === "/" ? `/${tab}` : `${ws.path}/${tab}`;
}

/** Where a rail entry / "g <key>" goes: the default tab. */
export function landingPath(workspaceId: string): string {
  return pagePath(workspaceId);
}

export type LocationInfo = {
  match: PageMatch;
  workspaceLabel: string;
  tabLabel: string | null;
};

/** Labels for the page a pathname addresses (null for non-pages). */
export function describePath(pathname: string): LocationInfo | null {
  const match = matchPage(pathname);
  if (!match) return null;
  return {
    match,
    workspaceLabel: workspaceLabel(match.workspace),
    tabLabel: match.tab ? tabLabel(match.workspace, match.tab) : null,
  };
}

/** `document.title` for a page: "Scores · Models · EuclidPolish". */
export function pageTitle(pathname: string): string {
  const info = describePath(pathname);
  if (!info) return `Not found · ${APP_NAME}`;
  return [info.tabLabel, info.workspaceLabel, APP_NAME].filter(Boolean).join(" · ");
}

/** The page's one h1 (visually hidden; screen readers and the outline), in
 *  plain words: "Scores, Models", "Records, Synthetic", "Home". */
export function pageHeading(pathname: string): string {
  const info = describePath(pathname);
  if (!info) return "Not found";
  return info.tabLabel ? `${info.tabLabel}, ${info.workspaceLabel}` : info.workspaceLabel;
}

export type NavTarget = {
  workspace: string;
  tab: string | null;
  path: string;
  label: string;
  description?: string;
  /** Palette words (the workspace's and the tab's `keywords`). */
  keywords?: string[];
};

/** Every addressable page (each workspace and tab), for the palette. */
export function allPages(): NavTarget[] {
  const out: NavTarget[] = [];
  for (const ws of MANIFEST.workspaces) {
    const meta = WORKSPACE_META[ws.id];
    if (!ws.tabs.length) {
      out.push({
        workspace: ws.id, tab: null, path: ws.path, label: ws.label,
        description: meta?.description, keywords: meta?.keywords,
      });
      continue;
    }
    for (const tab of ws.tabs) {
      out.push({
        workspace: ws.id, tab,
        path: pagePath(ws.id, { tab }),
        label: `${ws.label} › ${tabLabel(ws.id, tab)}`,
        description: meta?.tabs[tab]?.description,
        keywords: [...(meta?.keywords ?? []), ...(meta?.tabs[tab]?.keywords ?? [])],
      });
    }
  }
  return out;
}
