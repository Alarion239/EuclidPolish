import { fireEvent, render, screen } from "@testing-library/react";
import { QueryClientProvider } from "@tanstack/react-query";
import { MemoryRouter } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { queryClient } from "../api/query";
import { UiProvider } from "../ui";
import { FasrcPanel, fasrcState } from "./fasrcConnection";
import { FASRC_LAST_SEEN_KEY } from "./status";

let status: Record<string, unknown>;
let posts: string[];

beforeEach(() => {
  posts = [];
  queryClient.clear();
  localStorage.clear();
  vi.stubGlobal("fetch", vi.fn(async (url: string, init?: RequestInit) => {
    if (init?.method === "POST") posts.push(String(url));
    return new Response(JSON.stringify(status), { status: 200 });
  }));
});
afterEach(() => { queryClient.clear(); vi.unstubAllGlobals(); });

const mount = () => render(
  <QueryClientProvider client={queryClient}>
    <MemoryRouter><UiProvider><FasrcPanel /></UiProvider></MemoryRouter>
  </QueryClientProvider>,
);

describe("the FASRC panel", () => {
  it("says the state in words and remembers when it last saw a connection", async () => {
    status = { ssh_connected: true, connected_at: Date.now() / 1000 - 120, last_error: null };
    const first = mount();
    expect(await screen.findByText("FASRC connected")).toBeTruthy();
    expect(Number(localStorage.getItem(FASRC_LAST_SEEN_KEY))).toBeGreaterThan(0);
    first.unmount();
    queryClient.clear();
    status = { ssh_connected: false, connected_at: null, last_error: null };
    mount();
    expect(await screen.findByText("FASRC offline")).toBeTruthy();
    expect(screen.getByText(/^Last seen connected .*\(in this browser\)\.$/)).toBeTruthy();
    expect(screen.queryByText("Last error")).toBeNull();
    expect(posts).toEqual([]);
  });

  it("does not call a switched-off startup connect a failed attempt", async () => {
    status = { ssh_connected: false, last_error: "auto-connect disabled by EUCLID_POLISH_DISABLE_AUTO_SSH" };
    mount();
    expect((await screen.findByText("Last error")).closest(".ui-callout")!.className).not.toContain("bad");
  });

  it("asks before it disconnects", async () => {
    status = { ssh_connected: true };
    mount();
    fireEvent.click(await screen.findByRole("button", { name: "Disconnect" }));
    expect(await screen.findByRole("alertdialog")).toBeTruthy();
    expect(posts).toEqual([]);
  });

  it("claims nothing before the first answer", () => {
    expect(fasrcState(null, true)).toEqual({ state: "unknown", word: "…" });
    expect(fasrcState(null, false)).toEqual({ state: "unknown", word: "unknown" });
  });
});
