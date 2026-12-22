/* Sky › Compare against a mocked backend: it opens on the newest comparison
 * (sentence, viewer with the Δm footer, band strip, pivot), the scope moves
 * the viewer, the metric definitions live in one popover (`?defs=1`), Log to
 * notebook, the history with its headline result, and the New comparison
 * drawer (set chips, pasted refs, a confirmed Run). */
import { fireEvent, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import Compare from "../tabs/Compare";
import { RECORD, answer, installBackend, show, teardownBackend, type Post, type Routes } from "../testing/backend";

type MockViewerProps = {
  collection: string; initialId?: string; tiers?: string[]; params?: Record<string, string>; nav?: boolean;
  onReady?: (api: unknown) => void; onState?: (s: unknown) => void;
};
const viewerMock = vi.hoisted(() => ({ id: null as string | null, goTo: [] as string[], mounts: 0 }));
vi.mock("../../../viewer", async () => {
  const { useEffect } = await import("react");
  return {
    ImageViewer: (p: MockViewerProps) => {
      useEffect(() => {
        viewerMock.mounts += 1;
        viewerMock.id = p.initialId ?? null;
        const api = {
          getState: () => ({ id: viewerMock.id, tiers: p.tiers }),
          goToId: async (id: string) => { viewerMock.goTo.push(id); viewerMock.id = id; p.onState?.({ id, tiers: p.tiers }); return true; },
          setTiers: () => undefined,
        };
        p.onReady?.(api);
        return () => p.onReady?.(null);
        // eslint-disable-next-line react-hooks/exhaustive-deps
      }, []);
      return (
        <div data-testid="viewer" data-nav={String(p.nav ?? true)}>
          {p.collection}|{p.initialId ?? ""}|{(p.tiers ?? []).join(",")}|{p.params?.models ?? ""}
        </div>
      );
    },
  };
});

let routes: Routes;
let posts: Post[];

beforeEach(() => {
  ({ routes, posts } = installBackend());
  Object.assign(viewerMock, { id: null, goTo: [], mounts: 0 });
});
afterEach(() => teardownBackend());

const sentence = () => document.querySelector(".cmp-sentence")?.textContent;

describe("Sky › Compare", () => {
  it("opens on the newest comparison: one sentence, the viewer with its Δm footer, the pivot; history below", async () => {
    const older = { ...RECORD, id: "20260901-000000-000000", label: "older", created: "2026-09-01T00:00:00Z" };
    routes["GET /api/experiments"] = () => ({ body: { experiments: [older, RECORD] } });
    const { container } = show(<Compare />, "/sky/compare");
    await waitFor(() => expect(sentence()).toBe(
      "On 2 tiles, production leaves holes in 8.3 % of the bright pixels of its worst band (J), against 2.5 % for EuclidPOLISH 211 (VIS), the best of 2 other models."));
    const viewer = await screen.findByTestId("viewer");
    expect(viewer.textContent).toBe("real|f200w-0001|lr,m:production,m:universal:member_211,m:universal:member_257,jwst|production,universal:member_211,universal:member_257");
    expect(viewer.dataset.nav).toBe("false");
    // Δm per model against the LR on the shown tile, warned beyond 0.1 mag
    const delta = container.querySelector(".cmp-delta") as HTMLElement;
    expect(delta.textContent).toBe("VIS, Δm vs LR on nexus/f200w-0001: production +0.04 · EuclidPOLISH 257 +1.31");
    expect(delta.querySelector("[data-warn]")?.textContent).toContain("EuclidPOLISH 257");
    // models × bands for one metric, the best per band bold
    const pivot = screen.getByRole("grid", { name: "Hole % per model and band" });
    expect(within(pivot).getAllByRole("columnheader").map((h) => h.textContent)).toEqual(["Model", "VIS (%)", "Y (%)", "J (%)", "H (%)"]);
    expect(within(pivot).getByText("2.5").tagName).toBe("STRONG");            // universal 211 has the fewest VIS holes
    // the history with its headline result, below the comparison
    const history = screen.getByRole("grid", { name: "Comparisons" });
    expect(within(history).getAllByText("production 8.3 % (J) · 211 2.5 % (VIS), best of 2 others")).toHaveLength(2);
    expect(viewer.compareDocumentPosition(history) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    // the URL is untouched, the drawer folded, nothing posted
    expect(screen.getByTestId("loc").textContent).toBe("/sky/compare");
    expect(screen.queryByRole("group", { name: "Target sets" })).toBeNull();
    expect(posts).toEqual([]);
  });

  it("keeps the viewer on the scope's tile; per tile, the sentence and pivot are that tile's", async () => {
    show(<Compare />, "/sky/compare?exp=20260926-101010-abcdef");
    await screen.findByTestId("viewer");
    fireEvent.change(screen.getByRole("combobox", { name: "Scope" }), { target: { value: "poster/p1" } });
    // another source: the viewer remounts on that tile (the collection is per source)
    await waitFor(() => expect(screen.getByTestId("viewer").textContent).toMatch(/^real\|p1\|lr,m:production/));
    expect(screen.getByTestId("loc").textContent).toContain("scope=poster%2Fp1");
    expect(sentence()).toBe("On poster/p1, production leaves holes in 7.0 % of the bright pixels of its worst band (VIS).");
  });

  it("moves the viewer between tiles of one source without remounting it", async () => {
    const two = { ...RECORD, id: "x1", tiles: ["nexus/f200w-0001", "nexus/f200w-0002"], results: {} };
    routes["GET /api/experiments"] = () => ({ body: { experiments: [two] } });
    routes["GET /api/experiments/x1"] = () => ({ body: two });
    show(<Compare />, "/sky/compare?exp=x1");
    expect((await screen.findByTestId("viewer")).textContent).toMatch(/^real\|f200w-0001\|/);
    fireEvent.change(screen.getByRole("combobox", { name: "Scope" }), { target: { value: "nexus/f200w-0002" } });
    await waitFor(() => expect(viewerMock.goTo).toEqual(["f200w-0002"]));
    expect(viewerMock.mounts).toBe(1);
    fireEvent.change(screen.getByRole("combobox", { name: "Scope" }), { target: { value: "pooled" } });
    await waitFor(() => expect(viewerMock.goTo).toEqual(["f200w-0002", "f200w-0001"]));   // pooled shows the first tile
  });

  it("pivots another metric from the metric select", async () => {
    show(<Compare />, "/sky/compare?exp=20260926-101010-abcdef&metric=flux_ratio");
    const pivot = await screen.findByRole("grid", { name: "Flux SR/LR per model and band" });
    expect(within(pivot).getByText("0.9900")).toBeTruthy();
    fireEvent.change(screen.getByRole("combobox", { name: "Metric" }), { target: { value: "median_R" } });
    expect(await screen.findByRole("grid", { name: "Median R per model and band" })).toBeTruthy();
  });

  it("keeps the ONE metric-definitions text in its popover (?defs=1 opens it)", async () => {
    show(<Compare />, "/sky/compare?defs=1");
    expect(await screen.findByText(/SR pixels under the brightest 1 % of LR pixels/)).toBeTruthy();
    expect(screen.getByText(/Median enclosed-flux ratio over the peaks/)).toBeTruthy();
  });

  it("reads well for production against many universal models: they reach the viewer, own colours, a best-other headline", async () => {
    const uni = Array.from({ length: 9 }, (_, i) => `universal:member_${206 + i}`);
    const holes = (v: number) => ({ per_band: { VIS: { hole_pct: v, flux_ratio: 1 } } });
    const rec = {
      ...RECORD, id: "u1", label: "universal sweep", models: ["production", ...uni],
      model_labels: Object.fromEntries(uni.map((s) => [s, `Universal ${s.slice(-3)}`])),
      summary: { production: holes(8), ...Object.fromEntries(uni.map((s, i) => [s, holes(10 - i)])) },
      results: { "nexus/f200w-0001": { production: { state: "computed", metrics: holes(8) } } },
    };
    routes["GET /api/experiments"] = () => ({ body: { experiments: [rec] } });
    routes["GET /api/experiments/u1"] = () => ({ body: rec });
    show(<Compare />, "/sky/compare");
    const viewer = await screen.findByTestId("viewer");
    // production first, then the universal models (the viewer opens on the first four model tiers)
    expect(viewer.textContent).toBe(
      `real|f200w-0001|lr,m:production,m:${uni[0]},m:${uni[1]},m:${uni[2]},jwst|production,${uni.join(",")}`);
    const pivot = screen.getByRole("grid", { name: "Hole % per model and band" });
    expect([...pivot.querySelectorAll(".cmp-model")].slice(0, 3).map((m) => m.textContent)).toEqual(
      ["production ", "EuclidPOLISH 206 ", "EuclidPOLISH 207 "]);
    // ten models, ten different swatches (the categorical cycle repeats after 8)
    const swatches = [...pivot.querySelectorAll<HTMLElement>(".cmp-swatch")].map((s) => s.style.background);
    expect(swatches).toHaveLength(10);
    expect(new Set(swatches).size).toBe(10);
    const history = screen.getByRole("grid", { name: "Comparisons" });
    expect(within(history).getByText("production 8.0 % (VIS) · 214 2.0 % (VIS), best of 9 others")).toBeTruthy();
  });

  it("logs the comparison on Notebook › Log, appending nothing itself", async () => {
    show(<Compare />, "/sky/compare?exp=20260926-101010-abcdef");
    fireEvent.click(await screen.findByRole("button", { name: "Log to notebook" }));
    await waitFor(() => expect(screen.getByTestId("loc").textContent?.startsWith("/notebook/log?")).toBe(true));
    const q = new URLSearchParams((screen.getByTestId("loc").textContent ?? "").split("?")[1]);
    expect(q.get("from")).toBe("Sky › Compare");
    expect(q.get("entry")).toContain("**Real-data experiment `20260926-101010-abcdef`** — core check");
    expect(q.get("entry")).toContain("| production | 5.5");
    expect(posts).toHaveLength(0);
  });
});

describe("Sky › Compare › New comparison", () => {
  it("opens with handed-over tiles, states the cost and runs only after a confirm", async () => {
    routes["POST /api/experiments"] = () => ({ body: { ok: true, job_id: "j2", experiment_id: "20260926-121212-111111", skipped: {} } });
    routes["GET /api/experiments/20260926-121212-111111"] = () => ({ body: { ...RECORD, id: "20260926-121212-111111", status: "running" } });
    show(<Compare />, "/sky/compare?tiles=nexus%2Ff200w-0001%2Cposter%2Fp1");
    const list = await screen.findByLabelText("Comparison tiles");
    expect(within(list).getByText("nexus/f200w-0001")).toBeTruthy();
    expect(within(list).getByText("poster/p1")).toBeTruthy();
    await screen.findByRole("checkbox", { name: /^EuclidPOLISH 279 production/ });
    expect(screen.getByText(/2 outputs \(1 model on 2 tiles\)\. At most 2 inferences on this machine/)).toBeTruthy();
    // tiles handed over: the form is the point, no comparison opens by itself
    expect(screen.queryByTestId("viewer")).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "Run 1 model on 2 tiles…" }));
    const dlg = await answer(/Run 1 model on 2 tiles/, "Run");
    expect(dlg.textContent).toContain("2 outputs (1 model on 2 tiles).");
    await waitFor(() => expect(posts[0]).toEqual({
      url: "/api/experiments", form: { tiles: "nexus/f200w-0001,poster/p1", models: "production" },
    }));
    await waitFor(() => expect(screen.getByTestId("loc").textContent).toContain("exp=20260926-121212-111111"));
  });

  it("adds a target set's tiles from its chip (poster, lens candidates, Q1 galaxies)", async () => {
    show(<Compare />, "/sky/compare?new=1");
    fireEvent.click(await screen.findByRole("button", { name: "Lens candidates 2" }));
    const list = await screen.findByLabelText("Comparison tiles");
    expect(within(list).getAllByText(/^eval\//).map((el) => el.textContent)).toEqual(["eval/lensA", "eval/lensB"]);
    fireEvent.click(screen.getByRole("button", { name: "Poster galaxy 1" }));
    expect(within(list).getByText("poster/p1")).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Lens candidates 2" }));           // a second click takes them out
    await waitFor(() => expect(within(list).queryByText("eval/lensA")).toBeNull());
    expect(screen.getByTestId("loc").textContent).toContain("tiles=poster%2Fp1");
    // the NEXUS chip is the shared selection's NEXUS tiles: none selected, nothing to add
    expect((screen.getByRole("button", { name: "NEXUS selection" }) as HTMLButtonElement).disabled).toBe(true);
  });

  it("preselects the models of a deep link (?new=1&models=…), e.g. the Models › Universal tab's \"Compare on real fields\"", async () => {
    routes["POST /api/experiments"] = () => ({ body: { ok: true, job_id: "j3", experiment_id: "20261013-121212-111111", skipped: {} } });
    show(<Compare />, "/sky/compare?new=1&models=production%2Cuniversal%3Amember_211");
    const picked = await screen.findByRole("checkbox", { name: /EuclidPOLISH 211/ });
    expect((picked as HTMLInputElement).checked).toBe(true);
    expect((screen.getByRole("checkbox", { name: /^EuclidPOLISH 279 production/ }) as HTMLInputElement).checked).toBe(true);
    expect((screen.getByRole("checkbox", { name: /^EuclidPOLISH 279 same network/ }) as HTMLInputElement).checked).toBe(false);
    expect(screen.getByRole("group", { name: /^Models/ })).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Poster galaxy 1" }));
    fireEvent.click(await screen.findByRole("button", { name: "Run 2 models on 1 tile…" }));
    const dlg = await answer(/Run 2 models on 1 tile/, "Run");
    expect(dlg.textContent).toContain("EuclidPOLISH 279 (production), EuclidPOLISH 211 on poster/p1.");
    await waitFor(() => expect(posts[0]).toEqual({
      url: "/api/experiments", form: { tiles: "poster/p1", models: "production,universal:member_211" },
    }));
  });

  it("before any comparison: says so and opens the drawer", async () => {
    routes["GET /api/experiments"] = () => ({ body: { experiments: [] } });
    show(<Compare />, "/sky/compare");
    expect(await screen.findByText("No comparison yet")).toBeTruthy();
    expect(await screen.findByLabelText("Target sets")).toBeTruthy();
  });
});

describe("Sky › Compare, a run of an earlier production", () => {
  const EARLIER = { ...RECORD, resolved: { production: { model_id: "member_257", current_production: false } } };
  beforeEach(() => {
    routes["GET /api/experiments"] = () => ({ body: { experiments: [EARLIER] } });
    routes[`GET /api/experiments/${RECORD.id}`] = () => ({ body: EARLIER });
  });

  it("names the model it scored and opens a comparison of today's production on the same tiles", async () => {
    show(<Compare />, "/sky/compare");
    await waitFor(() => expect(sentence()).toContain("EuclidPOLISH 257 production then leaves holes in"));
    expect(await screen.findByText(/Production is now EuclidPOLISH 279; this run scored an earlier model/)).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Compare EuclidPOLISH 279 on the same tiles…" }));
    expect(await screen.findByRole("button", { name: "Run 1 model on 2 tiles…" })).toBeTruthy();
    expect(screen.getByRole("button", { name: "Same tiles as the last run 2" }).getAttribute("aria-pressed") ?? "").not.toBe("false");
    expect(screen.getByTestId("loc").textContent).toContain(`like=${RECORD.id}`);
    expect(posts).toEqual([]);
  });

  it("opens ?new=1&like= complete: one confirmed click remains", async () => {
    routes["POST /api/experiments"] = () => ({ body: { ok: true, job_id: "j4", experiment_id: "x", skipped: {} } });
    show(<Compare />, `/sky/compare?new=1&like=${RECORD.id}`);
    fireEvent.click(await screen.findByRole("button", { name: "Run 1 model on 2 tiles…" }));
    await answer(/Run 1 model on 2 tiles/, "Run");
    await waitFor(() => expect(posts[0]?.form).toEqual({ tiles: "nexus/f200w-0001,poster/p1", models: "production" }));
  });

  it("fills a bare ?new=1 from the newest run, and Clear empties it", async () => {
    show(<Compare />, "/sky/compare?new=1");
    await screen.findByRole("button", { name: "Run 1 model on 2 tiles…" });
    fireEvent.click(screen.getByRole("button", { name: "Clear tiles" }));
    await screen.findByText("No tiles yet");
    expect(screen.getByText("Add tiles to run.")).toBeTruthy();
    expect(screen.getByText("NEXUS selection: select NEXUS tiles in Targets or on the atlas first.")).toBeTruthy();
  });

  it("keeps the chosen models on the way to Targets", async () => {
    show(<Compare />, "/sky/compare?new=1&models=production%2Cuniversal%3Amember_211");
    const link = await screen.findByRole("link", { name: "Pick in Targets" });
    expect(link.getAttribute("href")).toBe("/sky/targets?for=compare&models=production%2Cuniversal%3Amember_211");
  });

  it("says when the SRs of a run are gone instead of showing the input alone", async () => {
    routes["GET /viewer/meta/real?source=nexus&models=production%2Cuniversal%3Amember_211%2Cuniversal%3Amember_257"] = () => ({
      body: { objects: [{ id: "f200w-0001", tiers: ["lr", "jwst"] }] },
    });
    show(<Compare />, "/sky/compare");
    expect(await screen.findByText("SRs of this run are no longer cached")).toBeTruthy();
    expect(screen.queryByTestId("viewer")).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "Re-run on this tile…" }));
    // the earlier production is 257, already listed: today's production does not run
    await answer(/Run 2 models on 1 tile/, "Cancel");
    expect(posts).toEqual([]);
  });
});

const META = "GET /viewer/meta/real?source=nexus&models=production%2Cuniversal%3Amember_211%2Cuniversal%3Amember_257";
const SLOW = { timeout: 5000 };                       // a 500 is retried twice first

describe("Sky › Compare, what could not be loaded", () => {
  it("says the tiles of the run it was to copy did not load", async () => {
    const other = { ...RECORD, id: "gone" };
    routes["GET /api/experiments"] = () => ({ body: { experiments: [other] } });
    routes["GET /api/experiments/gone"] = () => ({ status: 404, body: { ok: false, error: "unknown experiment" } });
    show(<Compare />, "/sky/compare?new=1&like=gone");
    expect(await screen.findByText("Could not load the tiles of that run: unknown experiment")).toBeTruthy();
  });

  it("never says a target set is empty when its list failed to load; Retry loads it", async () => {
    let up = false;
    const fail = { status: 500, body: { ok: false, error: "disk gone" } };
    const eval0 = routes["GET /api/real/eval"], poster0 = routes["GET /api/real/poster"];
    routes["GET /api/real/eval"] = (f) => (up ? eval0(f) : fail);
    routes["GET /api/real/poster"] = (f) => (up ? poster0(f) : fail);
    show(<Compare />, "/sky/compare?new=1");
    const why = await screen.findByRole("list", { name: "Unavailable target sets" });
    await waitFor(() => expect(why.textContent).toContain("Poster galaxy: could not load the list (disk gone)."), SLOW);
    await waitFor(() => expect(why.textContent).toContain("Lens candidates: could not load the list (disk gone)."), SLOW);
    expect(why.textContent).toContain("Q1 galaxies: could not load the list (disk gone).");
    expect(why.textContent).not.toMatch(/no poster target file|none has a reconstruction/);
    up = true;
    for (const b of within(why).getAllByRole("button", { name: /^Retry/ })) fireEvent.click(b);
    expect(await screen.findByRole("button", { name: "Poster galaxy 1" })).toBeTruthy();
    expect(await screen.findByRole("button", { name: "Lens candidates 2" })).toBeTruthy();
  }, 20_000);

  it("shows the images' load error with Retry where the viewer would be", async () => {
    let up = false;
    routes[META] = () => (up ? { body: { objects: [] } } : { status: 500, body: { ok: false, error: "no viewer" } });
    show(<Compare />, "/sky/compare");
    expect(await screen.findByText("Could not load the images", {}, SLOW)).toBeTruthy();
    expect(screen.getByText("no viewer")).toBeTruthy();
    expect(screen.queryByTestId("viewer")).toBeNull();
    up = true;
    fireEvent.click(screen.getByRole("button", { name: "Retry" }));
    expect(await screen.findByTestId("viewer")).toBeTruthy();
  });

  it("names the models whose SR is not cached and which have no checkpoint here, and re-runs what it says", async () => {
    const rec = { ...RECORD, resolved: { production: { model_id: "member_257", current_production: false } } };
    routes["GET /api/experiments"] = () => ({ body: { experiments: [rec] } });
    routes[`GET /api/experiments/${RECORD.id}`] = () => ({ body: rec });
    routes[META] = () => ({ body: { objects: [{ id: "f200w-0001", tiers: ["lr", "jwst", "m:universal:member_257"] }] } });
    routes["POST /api/experiments"] = () => ({ body: { ok: true, job_id: "j9", experiment_id: "x", skipped: {} } });
    show(<Compare />, "/sky/compare");
    await screen.findByTestId("viewer");
    const line = await screen.findByLabelText("Models without a cached SR");
    // production then was 257, which this machine's catalog does not have
    await waitFor(() => expect(line.textContent).toContain(
      "Not cached on nexus/f200w-0001: EuclidPOLISH 257 (production then) — no checkpoint here; EuclidPOLISH 211."));
    fireEvent.click(within(line).getByRole("button", { name: "Re-run on this tile…" }));
    // never today's production in place of the earlier one
    const dlg = await answer(/Run 2 models on 1 tile/, "Run");
    expect(dlg.textContent).toContain("EuclidPOLISH 257, EuclidPOLISH 211 on nexus/f200w-0001.");
    await waitFor(() => expect(posts[0]?.form).toMatchObject({ models: "universal:member_257,universal:member_211" }));
  });
});
