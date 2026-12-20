import { describe, expect, it } from "vitest";
import { ICON_NAMES } from "../ui/icons";
import { MANIFEST, isPagePath } from "./manifest";
import {
  WORKSPACE_META, allPages, describePath, humanize, landingPath, pageHeading, pagePath, pageTitle, tabLabel,
} from "./nav";

describe("nav metadata ↔ route manifest", () => {
  it("has an entry for every manifest workspace and nothing else", () => {
    expect(Object.keys(WORKSPACE_META).sort()).toEqual(MANIFEST.workspaces.map((w) => w.id).sort());
  });

  it("labels exactly the manifest tabs of each workspace", () => {
    for (const ws of MANIFEST.workspaces) {
      expect(Object.keys(WORKSPACE_META[ws.id].tabs).sort(), ws.id).toEqual([...ws.tabs].sort());
    }
  });

  it("uses real icons and unique go-keys", () => {
    const keys = Object.values(WORKSPACE_META).map((m) => m.goKey);
    expect(new Set(keys).size).toBe(keys.length);
    for (const m of Object.values(WORKSPACE_META)) expect(ICON_NAMES).toContain(m.icon);
  });

  it("gives every tab a label that is unique across the rail, in sentence case", () => {
    const labels = MANIFEST.workspaces.flatMap((ws) => ws.tabs.map((t) => tabLabel(ws.id, t)));
    expect(new Set(labels).size).toBe(labels.length);
    for (const label of labels) expect(label, label).toMatch(/^[A-Z][a-z]*( [a-z]+)*$|^PSF$/);
    const ws = MANIFEST.workspaces.map((w) => w.label);
    expect(new Set([...ws, ...labels]).size).toBe(ws.length + labels.length);
  });
});

describe("paths", () => {
  it("lands on the default tab with default params", () => {
    expect(landingPath("home")).toBe("/");
    expect(landingPath("synthetic")).toBe("/synthetic/status");
    expect(landingPath("models")).toBe("/models/universal");
    expect(landingPath("sky")).toBe("/sky/atlas");
    expect(landingPath("figures")).toBe("/figures/plates");
    expect(landingPath("files")).toBe("/files");
    expect(landingPath("runs")).toBe("/runs/live");
    expect(landingPath("notebook")).toBe("/notebook/log");
    expect(landingPath("system")).toBe("/system/connections");
  });

  it("builds tab paths", () => {
    expect(pagePath("models", { tab: "spectra" })).toBe("/models/spectra");
    // a workspace without path params ignores any (old links passed the regime)
    expect(pagePath("models", { tab: "spectra", params: { mode: "starless" } })).toBe("/models/spectra");
    // a removed tab is no page: the base
    expect(pagePath("models", { tab: "combiner" })).toBe("/models");
    // an unknown tab falls back to the base
    expect(pagePath("sky", { tab: "nope" })).toBe("/sky");
  });

  it("every palette target is a page path", () => {
    const pages = allPages();
    expect(pages.length).toBeGreaterThan(30);
    for (const p of pages) expect(isPagePath(p.path), p.path).toBe(true);
    // one page per models tab (no star regime)
    expect(pages.filter((p) => p.workspace === "models")).toHaveLength(4);
    expect(pages.find((p) => p.path === "/models/universal")?.label).toBe("Models › Universal");
    expect(pages.find((p) => p.path === "/models/knees")?.label).toBe("Models › Knees");
    expect(pages.find((p) => p.path === "/models/spectra")?.label).toBe("Models › Spectra");
    expect(pages.find((p) => p.path === "/models/train")?.label).toBe("Models › Train");
    expect(pages.find((p) => p.path === "/files")?.label).toBe("Files");
  });
});

describe("labels", () => {
  it("humanizes slugs", () => {
    expect(humanize("catalog-eval")).toBe("Catalog eval");
    expect(tabLabel("synthetic", "psf")).toBe("PSF");
    expect(tabLabel("sky", "zzz-top")).toBe("Zzz top");
  });

  it("describes a location and titles the document", () => {
    const d = describePath("/models/spectra");
    expect(d?.workspaceLabel).toBe("Models");
    expect(d?.tabLabel).toBe("Spectra");
    expect(d?.paramLabels).toEqual([]);
    expect(pageTitle("/models/spectra")).toBe("Spectra · Models · EuclidPolish");
    expect(pageTitle("/runs/history")).toBe("History · Runs · EuclidPolish");
    expect(pageTitle("/")).toBe("Home · EuclidPolish");
    expect(pageTitle("/sky")).toBe("Sky · EuclidPolish");
    expect(pageTitle("/nope")).toBe("Not found · EuclidPolish");
    expect(describePath("/ensemble/members.json")).toBeNull();
  });

  it("gives every page a heading: the tab, then where it lives", () => {
    expect(pageHeading("/models/spectra")).toBe("Spectra, Models");
    expect(pageHeading("/synthetic/records")).toBe("Records, Synthetic");
    expect(pageHeading("/")).toBe("Home");
    expect(pageHeading("/files")).toBe("Files");
    expect(pageHeading("/inspect")).toBe("Not found");
    expect(pageHeading("/nope")).toBe("Not found");
  });
});
