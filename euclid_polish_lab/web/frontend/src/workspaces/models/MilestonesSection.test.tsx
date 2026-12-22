/* Models › Universal › Milestones: "sharper/blurrier" wording (never a
 * signed %), and the section drawn from a mocked payload: the summary line,
 * the four charts and a table row per milestone; nothing when no run has
 * milestones. */
import { QueryClientProvider } from "@tanstack/react-query";
import { render, screen, waitFor, within } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { queryClient } from "../../api/query";
import { MilestonesSection, milestonesUrl, sharpnessText, type MilestonesPayload } from "./MilestonesSection";

const scan = (a: number) => [0.1, 1, 10].map((multiple, i) => ({ multiple, sb: 28 - i, arcsec: a / (i + 1) }));
const payload = (): MilestonesPayload => ({
  members: [{
    member: "member_257",
    steps: [200_000, 8_000_000].map((step, i) => ({
      step, spec: `milestone:member_257@${step}`, mean: 59.2 + 3.3 * i, integrated: [53 + i, 63 + i, 60 + i, 59 + i],
      hours: 0.9 + 36 * i, learned_knees: [0.5, 0.1, 0.1, 0.1], scored_at: "2026-10-27T10:00:00Z",
    })),
    resolution: { H_E: { jwst_filter: "F200W", noise_sb: 25.7, models: {
      "milestone:member_257@200000": scan(1.1), "milestone:member_257@8000000": scan(1.0), production: scan(1.2),
    }, reference: { model_id: "member_238", measured_on: "2026-10-29" } } },
  }],
});

let body: unknown;
beforeEach(() => {
  body = payload();
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => new Response(
    JSON.stringify(String(input) === milestonesUrl ? body : {}), { status: 200 })));
  queryClient.clear();
});
afterEach(() => queryClient.clear());

const show = (props: { production?: string | null; rankNote?: string | null } = { production: "member_279" }) => render(
  <QueryClientProvider client={queryClient}>
    <MemoryRouter initialEntries={["/models/universal"]} future={{ v7_startTransition: true, v7_relativeSplatPath: true }}>
      <MilestonesSection references={[{ label: "production (279)", mean: 62.13, integrated: [56.5, 66.3, 63.2, 62.4] }]} {...props} />
    </MemoryRouter>
  </QueryClientProvider>,
);

describe("milestones", () => {
  it("says sharper or blurrier, never a signed percentage", () => {
    expect(sharpnessText(1.0, 1.2)).toBe("16.7% sharper");
    expect(sharpnessText(1.2, 1.0)).toBe("20.0% blurrier");
    expect(sharpnessText(1.0, 1.0)).toBe("same");
    expect(sharpnessText(null, 1.0)).toBe("—");
  });

  it("draws the newest run's milestones: summary, four charts and a row per milestone", async () => {
    show();
    expect(await screen.findByRole("heading", { name: "Milestones of a long run" })).toBeTruthy();
    expect(document.querySelector(".ui-summary")?.textContent).toMatch(
      /EuclidPOLISH 257 at 8M steps \(36\.9 h\): ∫PSNR 62\.50 dB \(\+0\.37 dB vs production\); H at 1σ: 16\.7% sharper on JWST than EuclidPOLISH 238 \(production on 2026-10-29\)\./);
    for (const name of ["Milestone integrated PSNR vs training steps", "Resolution vs surface brightness, H",
      "Resolution at 1 sigma vs training steps, H", "Learned output knee vs training steps"]) {
      expect(screen.getByRole("figure", { name })).toBeTruthy();
    }
    const table = screen.getByRole("table", { name: "Milestones" });
    expect(table.querySelectorAll("tbody tr")).toHaveLength(2);
    expect(table.textContent).toContain("0.500″ · 16.7% sharper");
  });

  it("names the model the JWST reports measured as production, in columns and tooltips too", async () => {
    show();
    const table = await screen.findByRole("table", { name: "Milestones" });
    const header = within(table).getByText("H at 1σ, vs 238");
    expect(header.getAttribute("title")).toBe("against EuclidPOLISH 238, production when it was measured (2026-10-29)");
    expect(document.body.textContent).toContain("compares, at that brightness, with EuclidPOLISH 238 (production on 2026-10-29); "
      + "production is now EuclidPOLISH 279, not measured here.");
    expect(document.body.textContent).not.toMatch(/sharper than production/);
  });

  it("says the plain word production only when the measured model is today's", async () => {
    show({ production: "member_238" });
    const table = await screen.findByRole("table", { name: "Milestones" });
    expect(within(table).getByText("H at 1σ, vs production")).toBeTruthy();
    expect(document.querySelector(".ui-summary")?.textContent).toContain("sharper on JWST than production (EuclidPOLISH 238)");
  });

  it("dates a reference whose model no file names", async () => {
    const p = payload();
    p.members[0].resolution.H_E.reference = { model_id: null, measured_on: "2026-10-29" };
    body = p;
    show();
    const table = await screen.findByRole("table", { name: "Milestones" });
    expect(within(table).getByText("H at 1σ, vs the production of 2026-10-29")).toBeTruthy();
    expect(document.querySelector(".ui-summary")?.textContent).toContain("than the production of 2026-10-29.");
  });

  it("gives no unqualified difference when the scores do not rank the models", async () => {
    show({ production: "member_279", rankNote: "Differences here do not rank the models: why." });
    const table = await screen.findByRole("table", { name: "Milestones" });
    expect(within(table).getByText("vs production †")).toBeTruthy();
    expect(document.querySelector(".ui-summary")?.textContent).not.toMatch(/dB vs production/);
    expect(document.body.textContent).toContain("† Differences here do not rank the models: why.");
  });

  it("draws nothing when no run has milestones", async () => {
    body = { members: [] };
    const { container } = show();
    await waitFor(() => expect(vi.mocked(fetch)).toHaveBeenCalled());
    expect(container.querySelector("section")).toBeNull();
  });
});
