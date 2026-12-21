import { act, renderHook } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { useShortcutRegistry } from "../hooks/useShortcut";
import {
  modelChoices, paletteSuggestions, runsOfModelPath, usePageActions, usePaletteActions, usePaletteRegistry, type PageAction,
} from "./palette";
import { rankPalette } from "./paletteRank";

afterEach(() => {
  usePaletteRegistry.getState().reset();
  useShortcutRegistry.getState().reset();
});

describe("usePageActions", () => {
  it("registers the page's actions while mounted", () => {
    const run = vi.fn();
    const { unmount } = renderHook(() => usePageActions([
      { id: "evaluate", label: "Evaluate on test set", group: "Models", run },
    ]));
    const listed = renderHook(() => usePaletteActions());
    expect(listed.result.current.map((a) => a.label)).toEqual(["Evaluate on test set"]);
    act(() => listed.result.current[0].run());
    expect(run).toHaveBeenCalledTimes(1);
    unmount();
    expect(usePaletteRegistry.getState().list()).toEqual([]);
  });

  it("runs the latest closure without re-registering on every render", () => {
    const first = vi.fn(); const second = vi.fn();
    const set = vi.spyOn(usePaletteRegistry.getState(), "set");
    const { rerender } = renderHook(({ run }: { run: () => void }) => usePageActions([
      { id: "a", label: "A", run },
    ]), { initialProps: { run: first } });
    rerender({ run: second });
    rerender({ run: second });
    expect(set).toHaveBeenCalledTimes(1);
    usePaletteRegistry.getState().list()[0].run();
    expect(first).not.toHaveBeenCalled();
    expect(second).toHaveBeenCalledTimes(1);
  });

  it("re-registers when labels or the list change", () => {
    const { rerender } = renderHook(({ actions }: { actions: PageAction[] }) => usePageActions(actions), {
      initialProps: { actions: [{ id: "a", label: "A", run: () => {} }] },
    });
    rerender({ actions: [{ id: "a", label: "A2", run: () => {} }, { id: "b", label: "B", run: () => {} }] });
    expect(usePaletteRegistry.getState().list().map((a) => a.label)).toEqual(["A2", "B"]);
  });

  it("keeps several pages' actions apart", () => {
    const a = renderHook(() => usePageActions([{ id: "x", label: "X", run: () => {} }]));
    renderHook(() => usePageActions([{ id: "y", label: "Y", run: () => {} }]));
    expect(usePaletteRegistry.getState().list().map((x) => x.label)).toEqual(["X", "Y"]);
    a.unmount();
    expect(usePaletteRegistry.getState().list().map((x) => x.label)).toEqual(["Y"]);
  });

  it("binds an action's shortcut and lists it in the ? sheet", () => {
    const run = vi.fn();
    const { unmount } = renderHook(() => usePageActions([
      { id: "e", label: "Evaluate", group: "Models", shortcut: "Shift+E", run },
    ]));
    expect(useShortcutRegistry.getState().entries.map((e) => [e.combo, e.description, e.scope]))
      .toEqual([["Shift+E", "Evaluate", "Models"]]);
    act(() => { window.dispatchEvent(new KeyboardEvent("keydown", { key: "E", code: "KeyE", shiftKey: true, bubbles: true })); });
    expect(run).toHaveBeenCalledTimes(1);
    unmount();
    expect(useShortcutRegistry.getState().entries).toEqual([]);
  });

  it("does not run a disabled action from its shortcut", () => {
    const run = vi.fn();
    renderHook(() => usePageActions([{ id: "e", label: "E", shortcut: "Shift+E", run, disabled: true }]));
    act(() => { window.dispatchEvent(new KeyboardEvent("keydown", { key: "E", code: "KeyE", shiftKey: true, bubbles: true })); });
    expect(run).not.toHaveBeenCalled();
  });
});

describe("paletteSuggestions", () => {
  const parse = (t: string) => (/^(\d+(?:\.\d+)?)\s+([+-]?\d+(?:\.\d+)?)$/.test(t)
    ? { ra: Number(t.split(/\s+/)[0]), dec: Number(t.split(/\s+/)[1]) } : null);

  it("offers nothing for an empty query", () => {
    expect(paletteSuggestions("  ", parse)).toEqual([]);
  });

  it("turns coordinates into a sky jump", () => {
    const [s] = paletteSuggestions("269.2 66.1", parse);
    expect(s).toMatchObject({ kind: "navigate", to: "/sky/atlas?ra=269.2&dec=66.1" });
  });

  it("opens models, NEXUS tiles and FITS files", () => {
    expect(paletteSuggestions("model 279", parse)[0]).toMatchObject({ kind: "inspect", target: { kind: "member", id: "member_279" } });
    expect(paletteSuggestions("member 196", parse)[0]).toMatchObject({ kind: "inspect", target: { kind: "member", id: "member_196" } });
    expect(paletteSuggestions("member_171", parse)[0]).toMatchObject({ target: { id: "member_171" } });
    expect(paletteSuggestions("nexus 12", parse)[0]).toMatchObject({ target: { kind: "tile", id: "nexus/12" } });
    expect(paletteSuggestions("tile#7", parse)[0]).toMatchObject({ target: { id: "nexus/7" } });
    expect(paletteSuggestions("data/eval_results/a b.fits", parse)[0])
      .toMatchObject({ kind: "navigate", to: "/files?fits=data%2Feval_results%2Fa%20b.fits" });
  });

  it("falls back to a sky name lookup for other text, marked as the fallback (listed last)", () => {
    expect(paletteSuggestions("M 87", parse)[0]).toMatchObject({ to: "/sky/atlas?goto=M%2087", fallback: true });
    expect(paletteSuggestions("7", parse)).toEqual([]);
    expect(paletteSuggestions("member 196", parse)[0].fallback).toBeFalsy();
  });

  it("reads 'model' or 'member' and a number as a model, never a word", () => {
    expect(paletteSuggestions("members", parse).map((s) => s.id)).toEqual(["sky-name"]);
    expect(paletteSuggestions("models", parse).map((s) => s.id)).toEqual(["sky-name"]);
    expect(paletteSuggestions("model catalogue", parse).map((s) => s.id)).toEqual(["sky-name"]);
    expect(paletteSuggestions("membership", parse).map((s) => s.id)).toEqual(["sky-name"]);
    expect(paletteSuggestions("member196", parse)[0]).toMatchObject({ target: { id: "member_196" } });
    expect(paletteSuggestions("model #12", parse)[0]).toMatchObject({ target: { id: "member_12" } });
    expect(paletteSuggestions("member: m3", parse)[0]).toMatchObject({ target: { id: "member_m3" } });
  });
});

describe("paletteSuggestions: models and runs by number", () => {
  const none = () => null;

  it("reads a bare 3-digit number as a model, with its runs", () => {
    expect(paletteSuggestions("279", none, new Set([279]))).toMatchObject([
      { label: "Open EuclidPOLISH 279", target: { kind: "member", id: "member_279" } },
      { label: "Runs of EuclidPOLISH 279", to: "/runs/history?model=279" },
    ]);
    expect(runsOfModelPath(7)).toBe("/runs/history?model=7");
  });

  it("names the family only for a model the list has", () => {
    const known = new Set([279]);
    for (const n of ["189", "999"]) {
      expect(paletteSuggestions(n, none, known)).toMatchObject([
        { label: `Open model ${n}`, hint: "not in the model list" },
        { label: `Runs of model ${n}` },
      ]);
    }
    // the list has not arrived yet: nothing is known either way
    expect(paletteSuggestions("279", none)[0]).toMatchObject({ label: "Open model 279", hint: "inspector" });
  });

  it("reads six or more digits as a cluster run", () => {
    expect(paletteSuggestions("53306565", none)).toMatchObject([{ label: "Open run #53306565", to: "/runs/history?run=53306565" }]);
    expect(paletteSuggestions("#1833296", none)[0]).toMatchObject({ to: "/runs/history?run=1833296" });
    expect(paletteSuggestions("1234", none)).toEqual([]);
  });

  it("marks a lookup of something that is no object name as weak", () => {
    expect(paletteSuggestions("yesterday", none)[0]).toMatchObject({ fallback: true, weak: true });
    expect(paletteSuggestions("NGC 6543", none)[0]).toMatchObject({ fallback: true, weak: false });
  });
});

describe("modelChoices", () => {
  it("marks the production model and gives each model its runs", () => {
    const choices = modelChoices([
      { spec: "production", kind: "production", details: { model_spec: "universal:member_279" } },
      { spec: "universal:member_279", kind: "universal" },
      { spec: "milestone:member_279@200000", kind: "milestone" },
    ]);
    expect(choices.map((c) => [c.label, c.production])).toEqual([
      ["EuclidPOLISH 279", true], ["Runs of EuclidPOLISH 279", true], ["EuclidPOLISH 279 at 200k steps", false],
    ]);
  });
});

describe("modelChoices: what a typed query finds", () => {
  const rows = [
    { spec: "universal:member_257", kind: "universal" },
    ...["member_257@200000", "member_271@500000", "member_277@500000", "member_284@3000000",
      "member_285@3000000", "member_287@500000", "member_283@1000000"].map((m) => ({ spec: `milestone:${m}`, kind: "milestone" })),
  ];
  const found = (query: string) => rankPalette(query, [{ heading: "Models", items: modelChoices(rows) }])
    .flatMap((g) => g.items.map((i) => i.label));

  it("matches a number only as a whole number, so a Messier name opens no model", () => {
    for (const q of ["M 87", "M 57", "M 77", "M 71"]) expect(found(q), q).toEqual([]);
  });

  it("does not list other models for a model's name", () => {
    expect(found("EuclidPOLISH 283")).toEqual(["EuclidPOLISH 283 at 1M steps"]);
    expect(found("milestone 257")).toEqual([]);                    // the raw spec is not searched
    expect(found("257")[0]).toBe("EuclidPOLISH 257");
  });
});
