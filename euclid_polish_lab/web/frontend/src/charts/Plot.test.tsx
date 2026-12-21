import { act, fireEvent, render, screen, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import Plot, { Legend, useLegend, type PlotView, type Series } from "./Plot";

const downloads = vi.hoisted(() => ({ text: [] as { name: string; text: string }[] }));
vi.mock("../ui/download", async (orig) => ({
  ...(await orig<typeof import("../ui/download")>()),
  downloadText: (name: string, text: string) => { downloads.text.push({ name, text }); },
}));

afterEach(() => { downloads.text = []; });

/* Without layout (happy-dom) the plot is 640×320 px with default margins
   l=42 r=22 t=12 b=38 → inner 576×270. These helpers map data → client px. */
const W = 640, L = 42, T = 12, IW = 576, IH = 270;
const px = (x: number, [a, b]: [number, number]) => L + ((x - a) / (b - a)) * IW;
const py = (y: number, [a, b]: [number, number]) => T + (1 - (y - a) / (b - a)) * IH;

const X: [number, number] = [0, 10], Y: [number, number] = [0, 100];
const SERIES: Series[] = [
  { x: [0, 5, 10], y: [10, 50, 90], color: "red", name: "mean" },
  { x: [0, 5, 10], y: [20, 30, 40], color: "blue", name: "sr" },
];

const surface = () => document.querySelector("canvas") as HTMLCanvasElement;
function hover(x: number, y: number) { fireEvent.pointerMove(surface(), { clientX: x, clientY: y, pointerType: "mouse" }); }
const tooltip = () => document.querySelector(".plot__tooltip") as HTMLElement | null;

/** A recording 2D context (happy-dom has none): the text drawn with
 *  fillText and every straight moveTo → lineTo segment. */
function recordCanvas() {
  const texts: string[] = [];
  const lines: [number, number, number, number][] = [];
  let at: [number, number] = [0, 0];
  const store: Record<string | symbol, unknown> = {};
  const ctx = new Proxy(store, {
    get: (t, k) => {
      if (k === "fillText") return (s: string) => { texts.push(String(s)); };
      if (k === "measureText") return (s: string) => ({ width: String(s).length * 6.6 });
      if (k === "moveTo") return (x: number, y: number) => { at = [x, y]; };
      if (k === "lineTo") return (x: number, y: number) => { lines.push([at[0], at[1], x, y]); at = [x, y]; };
      if (k in t) return t[k];
      return () => {};
    },
    set: (t, k, v) => { t[k] = v; return true; },
  });
  const spy = vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue(ctx as never);
  return { texts, lines, restore: () => spy.mockRestore() };
}

describe("Plot v2 hover", () => {
  it("shows a crosshair and a tooltip with the nearest series and every line at that x", () => {
    render(<Plot xDomain={X} yDomain={Y} series={SERIES} aria-label="demo" />);
    hover(px(5, X) + 2, py(31, Y));
    const tip = tooltip()!;
    expect(tip).toBeTruthy();
    const rows = within(tip).getAllByRole("listitem", { hidden: true }).map((li) => li.textContent);
    expect(rows).toEqual(["mean50", "sr30"]);
    expect(tip.querySelector("[data-nearest='true']")!.textContent).toBe("sr30");
    expect(document.querySelector(".plot__cross-x")).toBeTruthy();
    fireEvent.pointerLeave(surface());
    expect(tooltip()).toBeNull();
  });

  it("always lists and marks the nearest series when there are more lines than rows", () => {
    // 26 flat lines y = 4i (m0 … m25); m20 sits at y = 80, a line in the middle.
    const many: Series[] = Array.from({ length: 26 }, (_, i) => ({
      x: [0, 5, 10], y: [4 * i, 4 * i, 4 * i], color: `hsl(${i * 13} 60% 45%)`, name: `m${i}`,
    }));
    render(<Plot xDomain={X} yDomain={Y} series={many} />);
    hover(px(5, X) + 2, py(81, Y));
    const tip = tooltip()!;
    const rows = within(tip).getAllByRole("listitem", { hidden: true }).map((li) => li.textContent);
    // the 8 lines nearest the cursor (not the first 8 in array order), in series order
    expect(rows).toEqual(["m1768", "m1872", "m1976", "m2080", "m2184", "m2288", "m2392", "m2496"]);
    expect(tip.querySelector("[data-nearest='true']")!.textContent).toBe("m2080");
    expect(tip.textContent).toContain("+18 more");
  });

  it("keeps the hovered series in the readout even when it is far from the others", () => {
    const many: Series[] = [
      ...Array.from({ length: 12 }, (_, i) => ({ x: [0, 5, 10], y: [i, i, i], color: "gray", name: `p${i}` })),
      { x: [0, 5, 10], y: [90, 90, 90], color: "red", name: "mean" },
    ];
    render(<Plot xDomain={X} yDomain={Y} series={many} />);
    hover(px(5, X), py(90, Y));
    const tip = tooltip()!;
    const rows = within(tip).getAllByRole("listitem", { hidden: true }).map((li) => li.textContent);
    expect(rows).toHaveLength(8);
    expect(rows).toContain("mean90");
    expect(tip.querySelector("[data-nearest='true']")!.textContent).toBe("mean90");
    expect(tip.textContent).toContain("+5 more");
  });

  it("can turn the tooltip off", () => {
    render(<Plot xDomain={X} yDomain={Y} series={SERIES} tooltip={false} />);
    hover(px(5, X), py(30, Y));
    expect(tooltip()).toBeNull();
  });

  it("reads the heat cell under the cursor", () => {
    render(<Plot xDomain={[0, 2]} yDomain={[0, 2]} series={[]}
      heat={{ z: [[1, 2], [3, 40]], xEdges: [0, 1, 2], yEdges: [0, 1, 2] }} />);
    // heat plots reserve a 74 px right margin → inner width 524
    fireEvent.pointerMove(surface(), { clientX: L + 0.75 * 524, clientY: T + 0.25 * IH });
    expect(tooltip()!.textContent).toContain("40");
  });

  it("links cursors across plots sharing a syncKey", () => {
    render(<>
      <div data-testid="a"><Plot xDomain={X} yDomain={Y} series={SERIES} syncKey="curves" /></div>
      <div data-testid="b"><Plot xDomain={X} yDomain={Y} series={SERIES} syncKey="curves" /></div>
    </>);
    const [a] = document.querySelectorAll("canvas");
    fireEvent.pointerMove(a, { clientX: px(5, X), clientY: py(50, Y) });
    const remote = screen.getByTestId("b").querySelector(".plot__cross-x") as HTMLElement;
    expect(remote).toBeTruthy();
    expect(parseFloat(remote.style.left)).toBeCloseTo(px(5, X), 0);
    fireEvent.pointerLeave(a);
    expect(screen.getByTestId("b").querySelector(".plot__cross-x")).toBeNull();
  });
});

describe("Plot v2 legend", () => {
  it("builds an auto legend whose entries toggle series", () => {
    const onHiddenChange = vi.fn();
    render(<Plot xDomain={X} yDomain={Y} series={SERIES} legend="auto" onHiddenChange={onHiddenChange} />);
    const sr = screen.getByRole("button", { name: "sr" });
    expect(sr.getAttribute("aria-pressed")).toBe("true");
    fireEvent.click(sr);
    expect(sr.getAttribute("aria-pressed")).toBe("false");
    expect(onHiddenChange).toHaveBeenLastCalledWith(["sr"]);
    hover(px(5, X), py(31, Y));
    expect(within(tooltip()!).getAllByRole("listitem", { hidden: true }).map((li) => li.textContent)).toEqual(["mean50"]);
  });

  it("keeps a static legend when legendToggle is false", () => {
    render(<Plot xDomain={X} yDomain={Y} series={SERIES} legend="auto" legendToggle={false} />);
    expect(screen.queryByRole("button", { name: "sr" })).toBeNull();
    expect(screen.getByText("sr")).toBeTruthy();
  });

  it("connects an external Legend through useLegend", () => {
    function Demo() {
      const lg = useLegend();
      return <>
        <Plot xDomain={X} yDomain={Y} series={SERIES} {...lg.plotProps} />
        <Legend items={[{ label: "mean", color: "red" }, { label: "sr", color: "blue" }]} {...lg.legendProps} />
      </>;
    }
    render(<Demo />);
    fireEvent.click(screen.getByRole("button", { name: "mean" }));
    hover(px(5, X), py(50, Y));
    expect(within(tooltip()!).getAllByRole("listitem", { hidden: true }).map((li) => li.textContent)).toEqual(["sr30"]);
  });

  it("renders the compat static Legend unchanged", () => {
    render(<Legend items={[{ label: "LR", color: "red", dash: true }]} />);
    expect(screen.getByText("LR")).toBeTruthy();
    expect(screen.queryByRole("button")).toBeNull();
  });
});

describe("Plot v2 zoom", () => {
  it("box-zooms on drag, suppresses the click, and resets on double-click", () => {
    const onViewChange = vi.fn();
    const onPlotClick = vi.fn();
    render(<Plot xDomain={X} yDomain={Y} series={SERIES} onViewChange={onViewChange} onPlotClick={onPlotClick} />);
    const c = surface();
    fireEvent.pointerDown(c, { clientX: px(2, X), clientY: py(80, Y), button: 0, pointerId: 1 });
    fireEvent.pointerMove(c, { clientX: px(6, X), clientY: py(20, Y), buttons: 1, pointerId: 1 });
    expect(document.querySelector(".plot__box")).toBeTruthy();
    fireEvent.pointerUp(c, { clientX: px(6, X), clientY: py(20, Y), pointerId: 1 });
    fireEvent.click(c, { clientX: px(6, X), clientY: py(20, Y) });
    expect(onPlotClick).not.toHaveBeenCalled();
    const v = onViewChange.mock.lastCall![0] as PlotView;
    expect(v.x![0]).toBeCloseTo(2, 5);
    expect(v.x![1]).toBeCloseTo(6, 5);
    expect(v.y![0]).toBeCloseTo(20, 5);
    expect(v.y![1]).toBeCloseTo(80, 5);
    expect(screen.getByRole("button", { name: "Reset zoom" })).toBeTruthy();
    fireEvent.doubleClick(c);
    expect(onViewChange).toHaveBeenLastCalledWith(null);
    expect(screen.queryByRole("button", { name: "Reset zoom" })).toBeNull();
  });

  it("zooms only the x axis when zoomAxes='x'", () => {
    const onViewChange = vi.fn();
    render(<Plot xDomain={X} yDomain={Y} series={SERIES} zoomAxes="x" onViewChange={onViewChange} />);
    const c = surface();
    fireEvent.pointerDown(c, { clientX: px(2, X), clientY: py(80, Y), button: 0, pointerId: 1 });
    fireEvent.pointerMove(c, { clientX: px(4, X), clientY: py(20, Y), buttons: 1, pointerId: 1 });
    fireEvent.pointerUp(c, { clientX: px(4, X), clientY: py(20, Y), pointerId: 1 });
    const v = onViewChange.mock.lastCall![0] as PlotView;
    expect(v.y).toBeNull();
    expect(v.x![1]).toBeCloseTo(4, 5);
  });

  it("wheel-zooms with Ctrl held and not otherwise", () => {
    const onViewChange = vi.fn();
    render(<Plot xDomain={X} yDomain={Y} series={SERIES} onViewChange={onViewChange} />);
    const c = surface();
    // happy-dom's WheelEvent drops the MouseEvent init fields: set them by hand.
    const wheel = (init: { ctrlKey?: boolean }) => {
      const ev = new WheelEvent("wheel", { deltaY: -100, bubbles: true, cancelable: true });
      Object.defineProperties(ev, {
        ctrlKey: { value: !!init.ctrlKey }, metaKey: { value: false },
        clientX: { value: px(5, X) }, clientY: { value: py(50, Y) },
      });
      act(() => { c.dispatchEvent(ev); });
      return ev;
    };
    expect(wheel({}).defaultPrevented).toBe(false);
    expect(onViewChange).not.toHaveBeenCalled();
    expect(wheel({ ctrlKey: true }).defaultPrevented).toBe(true);
    const v = onViewChange.mock.lastCall![0] as PlotView;
    expect(v.x![1] - v.x![0]).toBeLessThan(10);
  });

  it("does not trap the page wheel after a mouse click focuses the plot; keyboard focus zooms", () => {
    const onViewChange = vi.fn();
    render(<Plot xDomain={X} yDomain={Y} series={SERIES} onViewChange={onViewChange} aria-label="curves" />);
    const c = surface();
    const fig = screen.getByRole("figure", { name: "curves" });
    const wheel = () => {
      const ev = new WheelEvent("wheel", { deltaY: -100, bubbles: true, cancelable: true });
      Object.defineProperties(ev, {
        ctrlKey: { value: false }, metaKey: { value: false },
        clientX: { value: px(5, X) }, clientY: { value: py(50, Y) },
      });
      act(() => { c.dispatchEvent(ev); });
      return ev;
    };
    // a mouse click: pointerdown, then the browser focuses the tabIndex=0 frame
    fireEvent.pointerDown(c, { clientX: px(5, X), clientY: py(50, Y), button: 0, pointerId: 1 });
    act(() => { fig.focus(); });
    fireEvent.pointerUp(c, { clientX: px(5, X), clientY: py(50, Y), pointerId: 1 });
    expect(document.activeElement).toBe(fig);
    expect(wheel().defaultPrevented).toBe(false);
    expect(onViewChange).not.toHaveBeenCalled();
    // a key the plot acts on switches to keyboard mode
    fireEvent.keyDown(fig, { key: "ArrowRight" });
    expect(wheel().defaultPrevented).toBe(true);
    // keyboard focus (Tab) without a pointer: wheel zooms
    act(() => { fig.blur(); });
    onViewChange.mockClear();
    act(() => { fig.focus(); });
    expect(wheel().defaultPrevented).toBe(true);
    expect(onViewChange).toHaveBeenCalled();
    // once blurred, plain wheel scrolls again
    act(() => { fig.blur(); });
    expect(wheel().defaultPrevented).toBe(false);
  });

  it("keeps the page wheel after a Ctrl-wheel or any key the plot does not handle", () => {
    const onViewChange = vi.fn();
    render(<Plot xDomain={X} yDomain={Y} series={SERIES} onViewChange={onViewChange} aria-label="curves" />);
    const c = surface();
    const fig = screen.getByRole("figure", { name: "curves" });
    const wheel = (ctrlKey = false) => {
      const ev = new WheelEvent("wheel", { deltaY: -100, bubbles: true, cancelable: true });
      Object.defineProperties(ev, {
        ctrlKey: { value: ctrlKey }, metaKey: { value: false },
        clientX: { value: px(5, X) }, clientY: { value: py(50, Y) },
      });
      act(() => { c.dispatchEvent(ev); });
      return ev;
    };
    fireEvent.pointerDown(c, { clientX: px(5, X), clientY: py(50, Y), button: 0, pointerId: 1 });
    act(() => { fig.focus(); });                                   // a mouse click
    fireEvent.pointerUp(c, { clientX: px(5, X), clientY: py(50, Y), pointerId: 1 });
    // the documented mouse gesture: hold Ctrl, wheel, release
    fireEvent.keyDown(fig, { key: "Control", ctrlKey: true });
    expect(wheel(true).defaultPrevented).toBe(true);
    fireEvent.keyUp(fig, { key: "Control" });
    expect(wheel().defaultPrevented).toBe(false);
    // other modifiers and page keys the plot ignores do not trap the wheel either
    for (const k of ["Meta", "Shift", "Alt", " ", "PageDown", "Tab", "a"]) {
      fireEvent.keyDown(fig, { key: k });
      expect(wheel().defaultPrevented, k).toBe(false);
    }
    // browser shortcuts (Ctrl/⌘ + = − 0: page zoom) are left to the browser
    onViewChange.mockClear();
    for (const k of ["=", "-", "0"]) {
      expect(fireEvent.keyDown(fig, { key: k, ctrlKey: true }), k).toBe(true);   // not prevented
      expect(fireEvent.keyDown(fig, { key: k, metaKey: true }), k).toBe(true);
    }
    expect(onViewChange).not.toHaveBeenCalled();
    expect(wheel().defaultPrevented).toBe(false);
  });

  it("reads a Tab into the plot as keyboard focus after a click on one of its tool buttons", () => {
    render(<Plot xDomain={X} yDomain={Y} series={SERIES} view={{ x: [2, 4], y: null }} aria-label="curves" />);
    const fig = screen.getByRole("figure", { name: "curves" });
    const reset = screen.getByRole("button", { name: "Reset zoom" });
    fireEvent.pointerDown(reset, { button: 0 });
    act(() => { reset.focus(); });
    fireEvent.pointerUp(reset, { button: 0 });
    act(() => { reset.blur(); fig.focus(); });                   // Tab / shift+Tab back onto the plot
    const ev = new WheelEvent("wheel", { deltaY: -100, bubbles: true, cancelable: true });
    Object.defineProperties(ev, {
      ctrlKey: { value: false }, metaKey: { value: false },
      clientX: { value: px(3, [2, 4]) }, clientY: { value: py(50, Y) },
    });
    act(() => { surface().dispatchEvent(ev); });
    expect(ev.defaultPrevented).toBe(true);
  });

  it("zooms, pans and resets from the keyboard; arrows step the readout", () => {
    const onViewChange = vi.fn();
    render(<Plot xDomain={X} yDomain={Y} series={SERIES} onViewChange={onViewChange} aria-label="curves" />);
    const fig = screen.getByRole("figure", { name: "curves" });
    fig.focus();
    fireEvent.keyDown(fig, { key: "+" });
    expect((onViewChange.mock.lastCall![0] as PlotView).x).toEqual([1, 9]);
    fireEvent.keyDown(fig, { key: "ArrowRight", shiftKey: true });
    expect((onViewChange.mock.lastCall![0] as PlotView).x![0]).toBeGreaterThan(1);
    fireEvent.keyDown(fig, { key: "0" });
    expect(onViewChange).toHaveBeenLastCalledWith(null);
    fireEvent.keyDown(fig, { key: "ArrowRight" });
    expect(tooltip()).toBeTruthy();
    expect(screen.getByRole("status").textContent).toMatch(/mean.*0.*10/);
  });

  it("steps the keyboard readout over values a log axis cannot draw (no NaN overlay)", () => {
    const err = vi.spyOn(console, "error").mockImplementation(() => {});
    render(<Plot xDomain={X} yDomain={[1, 100]} yScale="log" aria-label="log"
      series={[{ x: [0, 5, 10], y: [0, 10, 50], color: "red", name: "a" }]} />);
    const fig = screen.getByRole("figure", { name: "log" });
    act(() => { fig.focus(); });
    fireEvent.keyDown(fig, { key: "ArrowRight" });                 // x 0 (y 0) is a gap: start at x 5
    expect(screen.getByRole("status").textContent).toBe("a: x 5, y 10");
    const tipStyle = (tooltip() as HTMLElement).style;
    expect(tipStyle.top || tipStyle.bottom).not.toBe("");          // vertically placed (not a dropped NaN)
    fireEvent.keyDown(fig, { key: "ArrowLeft" });                  // nothing drawable to the left: stay
    expect(screen.getByRole("status").textContent).toBe("a: x 5, y 10");
    fireEvent.keyDown(fig, { key: "ArrowRight" });
    expect(screen.getByRole("status").textContent).toBe("a: x 10, y 50");
    expect(err).not.toHaveBeenCalled();
  });

  it("does nothing on drag when zoom is off but still reports clicks", () => {
    const onPlotClick = vi.fn();
    render(<Plot xDomain={X} yDomain={Y} series={SERIES} zoom={false} onPlotClick={onPlotClick} />);
    const c = surface();
    fireEvent.pointerDown(c, { clientX: px(2, X), clientY: py(80, Y), button: 0, pointerId: 1 });
    fireEvent.pointerMove(c, { clientX: px(6, X), clientY: py(20, Y), buttons: 1, pointerId: 1 });
    expect(document.querySelector(".plot__box")).toBeNull();
    fireEvent.pointerUp(c, { clientX: px(6, X), clientY: py(20, Y), pointerId: 1 });
    fireEvent.click(c, { clientX: px(5, X), clientY: py(50, Y) });
    const pt = onPlotClick.mock.lastCall![0];
    expect(pt.x).toBeCloseTo(5, 5);
    expect(pt.y).toBeCloseTo(50, 5);
  });

  it("maps clicks through a log y axis", () => {
    const onPlotClick = vi.fn();
    render(<Plot xDomain={X} yDomain={[1, 1000]} yScale="log" series={SERIES} onPlotClick={onPlotClick} />);
    fireEvent.click(surface(), { clientX: px(5, X), clientY: T + IH / 3 });   // 2/3 of 3 decades
    expect(onPlotClick.mock.lastCall![0].y).toBeCloseTo(100, 3);
  });

  it("reports heat cells on click", () => {
    const onHeatClick = vi.fn();
    render(<Plot xDomain={[0, 2]} yDomain={[0, 2]} series={[]} onHeatClick={onHeatClick}
      heat={{ z: [[1, 2], [3, 4]], xEdges: [0, 1, 2], yEdges: [0, 1, 2] }} />);
    fireEvent.click(surface(), { clientX: L + 0.75 * 524, clientY: T + 0.25 * IH });
    expect(onHeatClick).toHaveBeenCalledWith({ i: 1, j: 1 });
  });
});

describe("Plot v2 export and redraw", () => {
  it("exports the visible series as CSV", () => {
    render(<Plot xDomain={X} yDomain={Y} series={SERIES} exportName="Knee PSNR" legend="auto" />);
    fireEvent.click(screen.getByRole("button", { name: "mean" }));        // hide mean
    fireEvent.click(screen.getByRole("button", { name: "Download CSV" }));
    expect(downloads.text[0].name).toBe("knee-psnr.csv");
    expect(downloads.text[0].text).toBe("series,x,y\r\nsr,0,20\r\nsr,5,30\r\nsr,10,40\r\n");
    expect(screen.getByRole("button", { name: "Download PNG" })).toBeTruthy();
  });

  it("redraws only when the drawn inputs change", () => {
    const spy = vi.spyOn(HTMLCanvasElement.prototype, "getContext");
    const x = [0, 5, 10], y = [1, 2, 3];
    const { rerender } = render(<Plot xDomain={[0, 10]} yDomain={[0, 5]} series={[{ x, y, color: "red" }]} />);
    const n = spy.mock.calls.length;
    expect(n).toBeGreaterThan(0);
    rerender(<Plot xDomain={[0, 10]} yDomain={[0, 5]} series={[{ x, y, color: "red" }]} onPlotClick={() => {}} />);
    expect(spy.mock.calls.length).toBe(n);
    rerender(<Plot xDomain={[0, 10]} yDomain={[0, 5]} series={[{ x, y: [1, 2, 4], color: "red" }]} />);
    expect(spy.mock.calls.length).toBeGreaterThan(n);
    spy.mockRestore();
  });

  it("redraws when a drawn function changes: heat.color, and the formatters of zoomed ticks", () => {
    const spy = vi.spyOn(HTMLCanvasElement.prototype, "getContext");
    const z = [[1, 2], [3, 4]], e = [0, 1, 2];
    const red = () => "rgb(255, 0, 0)";
    const { rerender } = render(<Plot xDomain={[0, 2]} yDomain={[0, 2]} series={[]}
      heat={{ z, xEdges: e, yEdges: e, color: red }} />);
    let n = spy.mock.calls.length;
    rerender(<Plot xDomain={[0, 2]} yDomain={[0, 2]} series={[]} heat={{ z, xEdges: e, yEdges: e, color: red }} />);
    expect(spy.mock.calls.length).toBe(n);                      // same function: no redraw
    rerender(<Plot xDomain={[0, 2]} yDomain={[0, 2]} series={[]}
      heat={{ z, xEdges: e, yEdges: e, color: () => "rgb(0, 0, 255)" }} />);  // a new tint
    expect(spy.mock.calls.length).toBeGreaterThan(n);

    // zoomed: generated ticks are labeled by xFormat; a new formatter giving the
    // same labels costs nothing, one giving new labels redraws
    const view: PlotView = { x: [2, 4], y: null };
    rerender(<Plot xDomain={X} yDomain={Y} series={SERIES} view={view} xFormat={(v) => `${v} e`} />);
    n = spy.mock.calls.length;
    rerender(<Plot xDomain={X} yDomain={Y} series={SERIES} view={view} xFormat={(v) => `${v} e`} />);
    expect(spy.mock.calls.length).toBe(n);
    rerender(<Plot xDomain={X} yDomain={Y} series={SERIES} view={view} xFormat={(v) => `${v} dB`} />);
    expect(spy.mock.calls.length).toBeGreaterThan(n);
    spy.mockRestore();
  });

  it("labels both axes and draws their grid lines when the caller passes no ticks", () => {
    const canvas = recordCanvas();
    try {
      render(<Plot xDomain={X} yDomain={Y} series={SERIES} />);
      for (const label of ["0", "2", "4", "6", "8", "10", "20", "40", "60", "80", "100"]) {
        expect(canvas.texts).toContain(label);
      }
      // a horizontal grid line across the plot at y = 20, a vertical one at x = 4
      expect(canvas.lines.some(([x0, y0, x1, y1]) => x0 === L && x1 === L + IW && Math.abs(y0 - py(20, Y)) < 0.01 && y1 === y0)).toBe(true);
      expect(canvas.lines.some(([x0, y0, x1, y1]) => Math.abs(x0 - px(4, X)) < 0.01 && x1 === x0 && y0 === T && y1 === T + IH)).toBe(true);
    } finally { canvas.restore(); }
  });

  it("labels generated ticks with xFormat / yFormat, decades on a log axis, and keeps an explicit empty tick list empty", () => {
    const canvas = recordCanvas();
    try {
      const { unmount } = render(<Plot xDomain={X} yDomain={[1, 1e4]} yScale="log" series={SERIES}
        xFormat={(v) => `${v} e⁻`} />);
      expect(canvas.texts).toContain("4 e⁻");
      // powers of ten are drawn as "10" and a raised exponent
      for (const label of ["1", "10", "2", "3", "4"]) expect(canvas.texts).toContain(label);
      expect(canvas.texts.join("")).not.toContain("²");
      unmount();
      canvas.texts.length = 0;
      render(<Plot xDomain={X} yDomain={Y} series={SERIES} xTicks={[]} yTicks={[]} />);
      expect(canvas.texts.filter((t) => /^\d/.test(t))).toEqual([]);
    } finally { canvas.restore(); }
  });

  it("sizes generated ticks to a small plot: x labels never overlap, y ticks stay a line apart", () => {
    const canvas = recordCanvas();
    const cw = vi.spyOn(HTMLElement.prototype, "clientWidth", "get").mockReturnValue(200);
    try {
      render(<Plot xDomain={[0, 70_000]} yDomain={[0, 1]} height={120} series={[{ x: [0, 70_000], y: [0, 1], color: "red" }]} />);
      // the last paint (the first one ran at the 640 px default, before the width was read)
      const last = canvas.texts.slice(canvas.texts.lastIndexOf("0"));
      const xs = last.filter((t) => /^\d{1,3}(,\d{3})*$/.test(t));
      // inner width 200 − 42 − ~27 ≈ 131 px: 0, 20,000 … 60,000 would sit 37 px apart
      // for ~40 px labels, so fewer are drawn (never fewer than 2)
      expect(xs.length).toBeGreaterThanOrEqual(2);
      expect(xs.length).toBeLessThan(4);
      const ys = last.filter((t) => /^\d\.\d$/.test(t));
      // inner height 120 − 12 − 38 = 70 → at most 4 y ticks (≥ 22 px apart), not 6
      expect(ys.length).toBeGreaterThanOrEqual(2);
      expect(ys.length).toBeLessThanOrEqual(4);
    } finally { cw.mockRestore(); canvas.restore(); }
  });

  it("has an accessible name and a text summary", () => {
    render(<Plot xDomain={X} yDomain={Y} series={SERIES} title="Knee PSNR" xLabel="knee" />);
    const fig = screen.getByRole("figure", { name: "Knee PSNR" });
    expect(fig.textContent).toMatch(/2 series/);
    act(() => { fig.focus(); });
    expect(document.activeElement).toBe(fig);
    expect(W).toBe(640);
  });
});
