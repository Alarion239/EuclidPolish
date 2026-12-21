/* What the canvas writes: the tick font, raised exponents, labels that stay
   readable and do not collide, the minimum height and point labels. */
import { fireEvent, render } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { categorical } from "../colors";
import Plot, { modelColor } from "./Plot";
import { seriesToCSV } from "./plotModel";

type Drawn = { text: string; x: number; y: number; font: string; fill: string };
type Op = { op: "text"; text: string } | { op: "rect"; fill: string; x: number; y: number; w: number; h: number } | { op: "stroke"; color: string };

function record() {
  const texts: Drawn[] = [];
  const ops: Op[] = [];
  const store: Record<string | symbol, unknown> = { font: "", fillStyle: "", strokeStyle: "" };
  const ctx = new Proxy(store, {
    get: (t, k) => {
      if (k === "fillText") return (s: string, x: number, y: number) => {
        texts.push({ text: String(s), x, y, font: String(t.font), fill: String(t.fillStyle) });
        ops.push({ op: "text", text: String(s) });
      };
      if (k === "measureText") return (s: string) => ({ width: String(s).length * 6.6 });
      if (k === "fillRect") return (x: number, y: number, w: number, h: number) => { ops.push({ op: "rect", fill: String(t.fillStyle), x, y, w, h }); };
      if (k === "stroke") return () => { ops.push({ op: "stroke", color: String(t.strokeStyle) }); };
      if (k in t) return t[k];
      return () => {};
    },
    set: (t, k, v) => { t[k] = v; return true; },
  });
  const spy = vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue(ctx as never);
  /** The last paint only (a plot may paint again once it has read its width). */
  const last = () => texts.slice(texts.map((t) => t.text).lastIndexOf(texts[0]?.text ?? ""));
  return { texts, ops, last, restore: () => spy.mockRestore() };
}

let canvas: ReturnType<typeof record> | null = null;
let widthSpy: { mockRestore: () => void } | null = null;
const start = () => (canvas = record());
const width = (w: number) => { widthSpy = vi.spyOn(HTMLElement.prototype, "clientWidth", "get").mockReturnValue(w); };
afterEach(() => {
  canvas?.restore(); canvas = null;
  widthSpy?.mockRestore(); widthSpy = null;
});

const LINE = [{ x: [0, 10], y: [0, 100], color: "red", name: "mean" }];
const named = (texts: Drawn[], text: string) => texts.find((t) => t.text === text);

describe("chart text", () => {
  it("draws tick labels at 12 px in the sans font", () => {
    const c = start();
    render(<Plot xDomain={[0, 10]} yDomain={[0, 100]} series={LINE} />);
    const tick = named(c.texts, "40")!;
    expect(tick.font).toMatch(/12px .*Plex Sans/);
    expect(tick.font).not.toMatch(/Mono/);
  });

  it("draws a power of ten as 10 with a smaller, raised exponent", () => {
    const c = start();
    render(<Plot xDomain={[0, 10]} yDomain={[1e-3, 1]} yScale="log" series={[]}
      yTicks={[{ v: 1e-3, label: "10⁻³" }]} xTicks={[]} />);
    expect(c.texts.map((t) => t.text).join("|")).not.toContain("⁻");
    const base = named(c.texts, "10")!, exp = named(c.texts, "−3")!;
    expect(base.font).toMatch(/12px/);
    expect(exp.font).toMatch(/9px/);
    expect(exp.y).toBeLessThan(base.y);                  // raised
    expect(exp.x).toBeCloseTo(base.x + 2 * 6.6, 1);      // no gap after "10"
  });

  it("writes a guide label in the dim ink, after the series, on a backing", () => {
    const c = start();
    render(<Plot xDomain={[0, 10]} yDomain={[0, 100]} series={LINE}
      guides={[{ axis: "x", v: 5, label: "median" }]} />);
    const label = named(c.texts, "median")!;
    expect(label.font).toMatch(/11px .*Plex Sans/);
    expect(label.fill).toBe("#4a566a");                  // --text-dim, not the grid stroke
    const at = c.ops.findIndex((o) => o.op === "text" && o.text === "median");
    const series = c.ops.findIndex((o) => o.op === "stroke" && o.color === "red");
    expect(series).toBeGreaterThanOrEqual(0);
    expect(at).toBeGreaterThan(series);
    expect(c.ops[at - 1]).toMatchObject({ op: "rect", fill: "#ffffff" });
  });

  it("keeps a readable guide color for its label and replaces a pale one", () => {
    const c = start();
    render(<Plot xDomain={[0, 10]} yDomain={[0, 100]} series={[]}
      guides={[{ axis: "y", v: 20, label: "strong", color: "#b12a2a" }, { axis: "y", v: 80, label: "pale", color: "#c2ccd9" }]} />);
    expect(named(c.texts, "strong")!.fill).toBe("#b12a2a");
    expect(named(c.texts, "pale")!.fill).toBe("#4a566a");
  });

  it("moves guide labels that would print on each other, and drops a band label wider than its band", () => {
    const c = start();
    render(<Plot xDomain={[0, 100]} yDomain={[0, 1]} series={[]}
      guides={[{ axis: "x", v: 50, label: "p5" }, { axis: "x", v: 51, label: "median" }]}
      bands={[{ axis: "x", from: 0, to: 2, color: "#2563eb", label: "Q1 count support to turnover" },
        { axis: "x", from: 60, to: 100, color: "#2563eb", label: "fit" }]} />);
    // the fake measurer gives 6.6 px per character
    const p5 = named(c.texts, "p5")!, median = named(c.texts, "median")!;
    const apartX = median.x + 6 * 6.6 <= p5.x || p5.x + 2 * 6.6 <= median.x;
    expect(apartX || Math.abs(median.y - p5.y) >= 14).toBe(true);
    expect(named(c.texts, "fit")).toBeTruthy();
    expect(named(c.texts, "Q1 count support to turnover")).toBeUndefined();
  });

  /** The backing of a label and whether it covers the pixel (x, y). */
  const backing = (c: ReturnType<typeof record>, text: string) => {
    const at = c.ops.map((o) => o.op === "text" && o.text === text).lastIndexOf(true);
    return c.ops[at - 1] as Extract<Op, { op: "rect" }>;
  };

  it("keeps a guide label off a bar that stands under its first place", () => {
    const c = start();
    // one tall bar from x = 5 to 5.2, just right of the guide, up to the top of the plot
    render(<Plot xDomain={[0, 10]} yDomain={[0, 100]} guides={[{ axis: "x", v: 5, label: "p5" }]}
      series={[{ x: [4.9, 5.1, 5.3], y: [0, 100, 0], color: "red", mode: "histogram" }]} />);
    const box = backing(c, "p5");
    // the plot is 576 px wide from x = 42: the bar covers 42 + 576 * [0.5, 0.52]
    expect(box.x + box.w <= 330 || box.x >= 42 + 576 * 0.52).toBe(true);
  });

  it("keeps a guide label off a curve that crosses its first place", () => {
    const c = start();
    render(<Plot xDomain={[0, 10]} yDomain={[0, 100]} guides={[{ axis: "x", v: 5, label: "median" }]}
      series={[{ x: [0, 10], y: [90, 90], color: "red" }]} />);
    const box = backing(c, "median");
    const curve = 12 + 0.1 * 270;                      // the pixel row of y = 90
    expect(curve < box.y || curve > box.y + box.h).toBe(true);
  });

  it("skips caller tick labels that would print on each other", () => {
    const c = start();
    render(<Plot xDomain={[0, 100]} yDomain={[0, 100]} height={120} series={[]}
      yTicks={[0, 10, 20, 30, 40, 50].map((v) => ({ v, label: `y${v}` }))}
      xTicks={[0, 1, 2, 100].map((v) => ({ v, label: `tick ${v}` }))} />);
    const ys = c.texts.filter((t) => t.text.startsWith("y")).map((t) => t.y);
    expect(ys.length).toBeGreaterThanOrEqual(2);
    expect(ys.length).toBeLessThan(6);
    for (let i = 1; i < ys.length; i++) expect(Math.abs(ys[i] - ys[i - 1])).toBeGreaterThanOrEqual(14);
    expect(c.texts.filter((t) => t.text.startsWith("tick")).map((t) => t.text)).toEqual(["tick 0", "tick 100"]);
  });
});

describe("chart height", () => {
  const height = () => (document.querySelector("canvas") as HTMLCanvasElement).style.height;

  it("is at least 220 px on a narrow screen when no height is given", () => {
    start(); width(300);
    render(<Plot xDomain={[0, 1]} yDomain={[0, 1]} aspect={0.34} series={[]} />);
    expect(height()).toBe("220px");
  });

  it("follows an explicit height", () => {
    start(); width(300);
    render(<Plot xDomain={[0, 1]} yDomain={[0, 1]} height={90} series={[]} />);
    expect(height()).toBe("90px");
  });
});

describe("scatter point labels", () => {
  const SC = [{ x: [2, 8], y: [20, 80], color: "red", name: "models", mode: "scatter" as const, pointLabels: ["257", null] }];

  it("draws them beside their point and names the point in the readout", () => {
    const c = start();
    render(<Plot xDomain={[0, 10]} yDomain={[0, 100]} series={SC} />);
    expect(named(c.texts, "257")).toBeTruthy();
    fireEvent.pointerMove(document.querySelector("canvas")!, { clientX: 42 + 0.2 * 576, clientY: 12 + 0.8 * 270 });
    expect(document.querySelector(".plot__tip-head")!.textContent).toBe("257 · models");
  });

  it("adds them to the CSV only when a series has them", () => {
    expect(seriesToCSV(SC).split("\r\n")[0]).toBe("series,x,y,label");
    expect(seriesToCSV(SC).split("\r\n")[1]).toBe("models,2,20,257");
    expect(seriesToCSV(LINE).split("\r\n")[0]).toBe("series,x,y");
  });
});

describe("modelColor", () => {
  const ids = ["member_279", "member_257", "member_291"];

  it("gives a model the same categorical color whatever the order of the list", () => {
    expect(modelColor("member_257", ids)).toBe(categorical(0));
    expect(modelColor("member_279", [...ids].reverse())).toBe(categorical(1));
    expect(modelColor("member_291", ids)).toBe(categorical(2));
  });

  it("keeps the others' colors when a newer model appears, and places an unlisted one", () => {
    expect(modelColor("member_257", [...ids, "member_300"])).toBe(categorical(0));
    expect(modelColor("member_1000", ids)).toBe(categorical(3));
  });
});
