/* Plot — the one reusable canvas chart. Every figure in the app is
   {domain, ticks, bands, series, guides, heat}; no page hand-rolls axes.

   Beside the drawing: hover crosshair +
   tooltip (nearest series + every line at that x), legend click-to-toggle
   and hover-emphasis, box-zoom / wheel-zoom / pan / reset (mouse and
   keyboard), log y, linked cursors (`syncKey`), PNG/CSV export, an ARIA
   figure with a text summary, and redraws only when the drawn inputs change
   (structural compare, so inline `series={[…]}` literals are free).
   The pure maths lives in plotModel.ts; layout.ts, paint.ts and
   paintSeries.ts draw, Legend.tsx and PlotTooltip.tsx are the DOM parts. */
import {
  useEffect, useLayoutEffect, useMemo, useRef, useState,
  type FocusEvent, type KeyboardEvent, type MouseEvent, type PointerEvent as ReactPointerEvent,
} from "react";
import { useResolvedTheme } from "../state/prefs";
import { downloadBlob, downloadText, safeFileName } from "../ui/download";
import { Icon } from "../ui/icons";
import { cssVar, fonts, measurer } from "./canvasEnv";
import { tickWidth } from "./chartText";
import { computeLayout } from "./layout";
import { Legend, autoLegend } from "./Legend";
import { paint } from "./paint";
import {
  clampView, drawable, formatValue, nearestIndex, nearestPoint, panDomain, readoutAt, sameInputs,
  sameValue, seriesKey, seriesName, seriesToCSV, stepDrawable, tooltipReadout, thinnedViewTicks, viewTicks,
  zoomDomain, type Hit,
} from "./plotModel";
import { PlotTooltip, binOf, heatAt } from "./PlotTooltip";
import { publishCursor, subscribeCursor } from "./sync";
import type { PlotProps, PlotView, Tick } from "./types";
import "./plot.css";

export type {
  AxisScale, Band, Cell, Guide, Heat, LegendItem, PlotProps, PlotView, Series, Tick,
} from "./types";
export { Legend, useLegend } from "./Legend";
export { modelColor } from "./modelColor";

/** Bumps when the drawn inputs change (structural compare, handlers ignored). */
function useInputVersion(p: PlotProps): number {
  const ref = useRef<{ p: PlotProps; v: number }>({ p, v: 0 });
  if (ref.current.p !== p && !sameInputs(ref.current.p, p)) ref.current = { p, v: ref.current.v + 1 };
  else ref.current.p = p;
  return ref.current.v;
}

/** The previous value while the new one is structurally equal (a stable
 *  identity for memo deps, e.g. tick arrays rebuilt on every render). */
function useStable<T>(value: T): T {
  const ref = useRef(value);
  if (ref.current !== value && !sameValue(ref.current, value)) ref.current = value;
  return ref.current;
}

/** Without `height`, a narrow plot is never a strip. */
const MIN_HEIGHT = 220;
/** Tooltip rows before "+N more". */
const TIP_ROWS = 8;

type Drag = { mode: "box" | "pan"; x0: number; y0: number; x1: number; y1: number; view: PlotView };
const DRAG_PX = 4;

export default function Plot(p: PlotProps) {
  const wrap = useRef<HTMLDivElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const me = useRef<symbol>(Symbol("plot"));
  const theme = useResolvedTheme();
  const version = useInputVersion(p);
  const tooltipOn = p.tooltip !== false;
  const zoomOn = p.zoom !== false;
  const zoomAxes = p.zoomAxes ?? "xy";
  const xScale = p.xScale ?? "linear", yScale = p.yScale ?? "linear";

  /* size (one ResizeObserver for the component's life) */
  const [width, setWidth] = useState(0);
  useLayoutEffect(() => {
    const el = wrap.current;
    if (!el) return;
    setWidth(el.clientWidth);
    if (typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver((entries) => {
      const w = Math.round(entries[0]?.contentRect.width ?? el.clientWidth);
      setWidth((old) => (w > 0 && w !== old ? w : old));
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  const W = width || 640;
  const H = p.height ?? Math.max(MIN_HEIGHT, Math.round(W * (p.aspect ?? 0.5)));

  /* hidden series (controlled or not) */
  const [hiddenInner, setHiddenInner] = useState<string[]>([]);
  const hiddenList = p.hidden ?? hiddenInner;
  const hiddenSig = hiddenList.join("\u0000");
  // eslint-disable-next-line react-hooks/exhaustive-deps
  const hidden = useMemo(() => new Set(hiddenList), [hiddenSig]);
  const toggleKey = (key: string) => {
    const next = hidden.has(key) ? hiddenList.filter((k) => k !== key) : [...hiddenList, key];
    if (p.hidden === undefined) setHiddenInner(next);
    p.onHiddenChange?.(next);
  };

  /* zoom view (controlled or not); an uncontrolled zoom resets when the domains change */
  const [viewInner, setViewInner] = useState<PlotView | null>(null);
  const view = p.view !== undefined ? p.view : viewInner;
  const domSig = `${p.xDomain[0]},${p.xDomain[1]},${p.yDomain[0]},${p.yDomain[1]},${xScale},${yScale}`;
  useEffect(() => { setViewInner(null); }, [domSig]);
  const setView = (v: PlotView | null) => {
    const norm = v && (v.x || v.y) ? v : null;
    if (p.view === undefined) setViewInner(norm);
    p.onViewChange?.(norm);
  };
  const xDom = view?.x ?? p.xDomain, yDom = view?.y ?? p.yDomain;

  /* hover / keyboard readout / linked cursor */
  const [hover, setHover] = useState<{ x: number; y: number } | null>(null);
  const [kb, setKb] = useState<{ series: number; index: number } | null>(null);
  const [remoteX, setRemoteX] = useState<number | null>(null);
  const [drag, setDragState] = useState<Drag | null>(null);
  // The live drag also sits in a ref: pointer events can arrive faster than
  // React re-renders, and a handler must never see a stale (null) drag.
  const dragRef = useRef<Drag | null>(null);
  const setDrag = (d: Drag | null) => { dragRef.current = d; setDragState(d); };
  const [legendEmph, setLegendEmph] = useState<string | null>(null);
  const suppressClick = useRef(false);
  useEffect(() => {
    if (!p.syncKey) return;
    return subscribeCursor(p.syncKey, (x, from) => { if (from !== me.current) setRemoteX(x); });
  }, [p.syncKey]);

  /* effective (drawn) props + layout. An axis whose caller passed no ticks
     (`xTicks`/`yTicks` undefined; `[]` means none) and a zoomed axis get
     generated ticks, labeled by xFormat/yFormat, with their grid lines;
     they are compared by their output, so an inline formatter costs nothing
     and a changed one redraws. */
  const emphasis = p.emphasis ?? legendEmph;
  const xGen = Boolean(view?.x) || p.xTicks === undefined, yGen = Boolean(view?.y) || p.yTicks === undefined;
  // Generated ticks are sized to the plot (thinnedViewTicks): a first layout
  // with the unthinned ticks gives the pixel scale; x labels keep their own
  // width + 12 px apart, y ticks a 22 px text line.
  const xRaw = xGen ? viewTicks(p.xTicks, xDom, xScale, p.xFormat) : p.xTicks;
  const yRaw = yGen ? viewTicks(p.yTicks, yDom, yScale, p.yFormat) : p.yTicks;
  const pre = xGen || yGen
    ? computeLayout(W, H, { ...p, xDomain: xDom, yDomain: yDom, xTicks: xRaw, yTicks: yRaw }, fonts())
    : null;
  const tickPx = (t: Tick[]) => { const m = measurer(); return Math.max(0, ...t.map((x) => tickWidth(m, x.label, fonts()))); };
  const xTicks = useStable(xGen && pre
    ? thinnedViewTicks(p.xTicks, xDom, xScale, p.xFormat, pre.x.toPx, (t) => tickPx(t) + 12) : p.xTicks);
  const yTicks = useStable(yGen && pre
    ? thinnedViewTicks(p.yTicks, yDom, yScale, p.yFormat, pre.y.toPx, () => 22) : p.yTicks);
  const eff = useMemo<PlotProps>(() => ({ ...p, xDomain: xDom, yDomain: yDom, xTicks, yTicks }),
  // `version` stands for every drawn prop (structural compare)
  // eslint-disable-next-line react-hooks/exhaustive-deps
    [version, xDom[0], xDom[1], yDom[0], yDom[1], xTicks, yTicks]);
  const layout = useMemo(() => computeLayout(W, H, eff, fonts()),
    // theme: token fonts could differ per theme; cheap either way
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [W, H, eff, theme]);
  const visibleEntries = useMemo(
    () => p.series.map((s, i) => ({ s, key: seriesKey(s, i) })).filter((e) => !hidden.has(e.key)),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [version, hidden]);
  const visible = useMemo(() => visibleEntries.map((e) => e.s), [visibleEntries]);
  // Emphasis (legend hover / `emphasis` prop): dim every other visible series.
  const dimSet = useMemo(() => {
    if (!emphasis || !visibleEntries.some((e) => e.key === emphasis)) return undefined;
    const out = new Set<number>();
    visibleEntries.forEach((e, i) => { if (e.key !== emphasis) out.add(i); });
    return out;
  }, [visibleEntries, emphasis]);

  /* paint: only when layout / drawn inputs / visibility / emphasis / theme change */
  useEffect(() => {
    const cv = canvas.current;
    if (!cv) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    cv.width = Math.round(layout.W * dpr);
    cv.height = Math.round(layout.H * dpr);
    cv.style.width = `${layout.W}px`;
    cv.style.height = `${layout.H}px`;
    const ctx = cv.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    paint(ctx, layout, eff, visible, { fonts: fonts(), dim: dimSet });
  }, [layout, eff, visible, dimSet, theme]);

  /* geometry helpers */
  const local = (e: { clientX: number; clientY: number }) => {
    const r = canvas.current?.getBoundingClientRect();
    return { x: e.clientX - (r?.left ?? 0), y: e.clientY - (r?.top ?? 0) };
  };
  const inside = (pt: { x: number; y: number }) =>
    pt.x >= layout.m.l && pt.x <= layout.m.l + layout.iw && pt.y >= layout.m.t && pt.y <= layout.m.t + layout.ih;
  const currentView = (): PlotView => ({ x: view?.x ?? null, y: view?.y ?? null });
  const zoomAbout = (fx: number, fy: number, factor: number) => {
    const v = currentView();
    const nx = zoomAxes !== "y" ? clampView(zoomDomain(xDom, xScale, fx, factor), xScale) : v.x;
    const ny = zoomAxes !== "x" ? clampView(zoomDomain(yDom, yScale, fy, factor), yScale) : v.y;
    setView({ x: nx ?? v.x, y: ny ?? v.y });
  };
  const panBy = (fx: number, fy: number) => {
    const v = currentView();
    setView({
      x: zoomAxes !== "y" && fx ? clampView(panDomain(xDom, xScale, fx), xScale) ?? v.x : v.x,
      y: zoomAxes !== "x" && fy ? clampView(panDomain(yDom, yScale, fy), yScale) ?? v.y : v.y,
    });
  };

  /* pointer interaction */
  const onPointerDown = (e: ReactPointerEvent<HTMLCanvasElement>) => {
    if (!zoomOn || e.button !== 0) return;
    const pt = local(e);
    if (!inside(pt)) return;
    try { e.currentTarget.setPointerCapture?.(e.pointerId); } catch { /* not an active pointer */ }
    setDrag({ mode: e.shiftKey ? "pan" : "box", x0: pt.x, y0: pt.y, x1: pt.x, y1: pt.y, view: currentView() });
  };
  const onPointerMove = (e: ReactPointerEvent<HTMLCanvasElement>) => {
    const pt = local(e);
    setKb(null);
    const drag = dragRef.current;
    if (drag) {
      if (drag.mode === "pan") {
        const dx = (pt.x - drag.x0) / layout.iw, dy = (pt.y - drag.y0) / layout.ih;
        const baseX = drag.view.x ?? p.xDomain, baseY = drag.view.y ?? p.yDomain;
        setView({
          x: zoomAxes !== "y" ? clampView(panDomain(baseX, xScale, -dx), xScale) : drag.view.x,
          y: zoomAxes !== "x" ? clampView(panDomain(baseY, yScale, dy), yScale) : drag.view.y,
        });
      }
      setDrag({ ...drag, x1: pt.x, y1: pt.y });
      return;
    }
    if (!tooltipOn && !p.syncKey) return;
    if (inside(pt)) {
      setHover(pt);
      if (p.syncKey) publishCursor(p.syncKey, layout.x.fromPx(pt.x), me.current);
    } else if (hover) {
      setHover(null);
      if (p.syncKey) publishCursor(p.syncKey, null, me.current);
    }
  };
  const endDrag = (e: ReactPointerEvent<HTMLCanvasElement>) => {
    const drag = dragRef.current;
    if (!drag) return;
    const pt = local(e);
    const moved = Math.abs(pt.x - drag.x0) > DRAG_PX || Math.abs(pt.y - drag.y0) > DRAG_PX;
    if (moved) suppressClick.current = true;
    if (drag.mode === "box" && moved) {
      const x = zoomAxes !== "y" && Math.abs(pt.x - drag.x0) > DRAG_PX
        ? clampView([layout.x.fromPx(drag.x0), layout.x.fromPx(pt.x)], xScale) : drag.view.x;
      const y = zoomAxes !== "x" && Math.abs(pt.y - drag.y0) > DRAG_PX
        ? clampView([layout.y.fromPx(drag.y0), layout.y.fromPx(pt.y)], yScale) : drag.view.y;
      setView({ x, y });
    }
    setDrag(null);
  };
  const onPointerLeave = () => {
    setHover(null);
    if (p.syncKey) publishCursor(p.syncKey, null, me.current);
  };
  const onClick = (e: MouseEvent<HTMLCanvasElement>) => {
    if (suppressClick.current) { suppressClick.current = false; return; }
    if (!p.onHeatClick && !p.onPlotClick) return;
    const pt = local(e);
    if (!inside(pt)) return;
    const dataX = layout.x.fromPx(pt.x), dataY = layout.y.fromPx(pt.y);
    if (p.onHeatClick && p.heat) {
      const i = binOf(p.heat.xEdges, dataX), j = binOf(p.heat.yEdges, dataY);
      if (i >= 0 && j >= 0) p.onHeatClick({ i, j });
    } else p.onPlotClick?.({ x: dataX, y: dataY });
  };

  /* wheel zoom: Ctrl/⌘ held, or the plot focused FROM THE KEYBOARD (Tab, or
     a key the plot acts on pressed since the last pointer-down). A mouse click
     also focuses the tabIndex=0 frame; that must not turn the page wheel into
     zoom, and neither may the Ctrl of a Ctrl-wheel or a key the plot ignores. */
  const kbFocus = useRef(false);
  const pointerFocus = useRef(false);
  const onFramePointerDown = () => { pointerFocus.current = true; kbFocus.current = false; };
  const onFrameFocus = (e: FocusEvent<HTMLDivElement>) => {
    // Any focus inside the frame (the frame, or a tool button) consumes the
    // pointer-down flag, so a later Tab into the plot reads as keyboard focus.
    const fromPointer = pointerFocus.current;
    pointerFocus.current = false;
    if (e.target === e.currentTarget) kbFocus.current = !fromPointer;
  };
  const onFrameBlur = (e: FocusEvent<HTMLDivElement>) => {
    if (e.target !== e.currentTarget) return;
    kbFocus.current = false;
    pointerFocus.current = false;
  };
  const wheelRef = useRef<(e: WheelEvent) => void>(() => {});
  wheelRef.current = (e: WheelEvent) => {
    if (!zoomOn) return;
    const focused = kbFocus.current && document.activeElement === wrap.current;
    if (!(e.ctrlKey || e.metaKey || focused)) return;
    const pt = local(e);
    if (!inside(pt)) return;
    e.preventDefault();
    const factor = Math.exp(Math.max(-1, Math.min(1, e.deltaY * 0.0025)));
    zoomAbout((pt.x - layout.m.l) / layout.iw, 1 - (pt.y - layout.m.t) / layout.ih, factor);
  };
  useEffect(() => {
    const cv = canvas.current;
    if (!cv) return;
    const fn = (e: WheelEvent) => wheelRef.current(e);
    cv.addEventListener("wheel", fn, { passive: false });
    return () => cv.removeEventListener("wheel", fn);
  }, []);

  /* keyboard: +/- zoom, shift+arrows pan, 0/Esc reset, arrows step the readout */
  /* The readout visits drawable points only: a gap (null, or ≤ 0 on a log
     axis) has no pixel position for the marker and the tooltip. */
  const stepReadout = (dir: 1 | -1, dSeries = 0) => {
    const vis = p.series.map((_, i) => i)
      .filter((i) => !hidden.has(seriesKey(p.series[i], i)) && stepDrawable(p.series[i], 0, 0, layout) >= 0);
    if (!vis.length) return;
    setHover(null);
    if (!kb || !vis.includes(kb.series)) {
      setKb({ series: vis[0], index: stepDrawable(p.series[vis[0]], 0, 0, layout) });
      return;
    }
    if (dSeries) {
      const next = vis[(vis.indexOf(kb.series) + dSeries + vis.length) % vis.length];
      const at = nearestIndex(p.series[next].x, p.series[kb.series].x[kb.index]);
      setKb({ series: next, index: stepDrawable(p.series[next], Math.max(0, at), 0, layout) });
      return;
    }
    const i = stepDrawable(p.series[kb.series], kb.index, dir, layout);
    if (i >= 0) setKb({ series: kb.series, index: i });
  };
  const onKeyDown = (e: KeyboardEvent<HTMLDivElement>) => {
    if (e.target !== e.currentTarget) return;
    // Ctrl/⌘/Alt combinations are browser shortcuts (Ctrl + = − 0 zoom the page).
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    // Only a key the plot acts on makes this keyboard focus (plain wheel zooms).
    const take = () => { e.preventDefault(); kbFocus.current = true; };
    const zoomed = !!(view?.x || view?.y);
    if (zoomOn && (e.key === "+" || e.key === "=")) { take(); zoomAbout(0.5, 0.5, 0.8); return; }
    if (zoomOn && (e.key === "-" || e.key === "_")) { take(); zoomAbout(0.5, 0.5, 1.25); return; }
    if (e.key === "0" || (e.key === "Escape" && (zoomed || kb))) {
      take();
      if (zoomed) setView(null);
      setKb(null);
      return;
    }
    if (e.key.startsWith("Arrow")) {
      if (e.shiftKey && zoomOn) {
        take();
        const d = 0.1;
        if (e.key === "ArrowRight") panBy(d, 0);
        if (e.key === "ArrowLeft") panBy(-d, 0);
        if (e.key === "ArrowUp") panBy(0, d);
        if (e.key === "ArrowDown") panBy(0, -d);
        return;
      }
      if (!tooltipOn) return;
      take();
      if (e.key === "ArrowRight") stepReadout(1);
      if (e.key === "ArrowLeft") stepReadout(-1);
      if (e.key === "ArrowUp") stepReadout(1, -1);
      if (e.key === "ArrowDown") stepReadout(1, 1);
    }
  };

  /* hit + readout for the overlay */
  let hit: Hit | null = null;
  if (kb) {
    const s = p.series[kb.series];
    const y = s?.y[kb.index];
    if (s && y != null && drawable(s, kb.index, layout)) {
      const x = s.x[kb.index];
      hit = { series: kb.series, index: kb.index, x, y, px: layout.x.toPx(x), py: layout.y.toPx(y), dist: 0 };
    }
  } else if (hover && tooltipOn) {
    hit = nearestPoint(p.series, hidden, hover, layout);
  }
  const cursorX = hit ? hit.x : hover ? layout.x.fromPx(hover.x) : null;
  // The hovered series is always a row; the others are the lines nearest the cursor.
  const readout = cursorX != null && tooltipOn
    ? tooltipReadout(p.series, hidden, cursorX, {
      limit: TIP_ROWS, y: layout.y, first: hit?.series ?? null,
      cursorPy: hover ? hover.y : hit ? hit.py : layout.m.t + layout.ih / 2,
    })
    : { rows: [], more: 0 };
  const heatCell = hover && tooltipOn && p.heat ? heatAt(p.heat, layout.x.fromPx(hover.x), layout.y.fromPx(hover.y)) : null;
  const remoteMarks = remoteX != null && !hover ? readoutAt(p.series, hidden, remoteX, 12) : [];
  const fx = p.xFormat ?? formatValue, fy = p.yFormat ?? formatValue;

  const crossX = hover ? (hit && hit.series >= 0 && p.series[hit.series]?.mode !== "scatter" ? hit.px : hover.x)
    : kb && hit ? hit.px : remoteX != null ? layout.x.toPx(remoteX) : null;
  const showTip = tooltipOn && (hit || heatCell) && (hover || kb);
  const tipAt = hover ?? (hit ? { x: hit.px, y: hit.py } : null);

  const legendItems = p.legend === "auto" ? autoLegend(p.series) : p.legend;
  const zoomed = !!(view?.x || view?.y);
  const label = p["aria-label"] ?? p.title ?? "Chart";
  const summary = `${visible.length} series${p.xLabel ? `; x: ${p.xLabel}` : ""} ${fx(xDom[0])}–${fx(xDom[1])}`
    + `${p.yLabel ? `; y: ${p.yLabel}` : ""} ${fy(yDom[0])}–${fy(yDom[1])}${zoomed ? " (zoomed)" : ""}.`;
  const interactive = tooltipOn || zoomOn;

  const exportPng = () => {
    const off = document.createElement("canvas");
    const scale = 2;
    off.width = layout.W * scale; off.height = layout.H * scale;
    const ctx = off.getContext("2d");
    if (!ctx) return;
    ctx.scale(scale, scale);
    paint(ctx, layout, eff, visible, { fonts: fonts(), background: cssVar("--surface-1", "#ffffff") });
    off.toBlob((b) => { if (b) downloadBlob(`${safeFileName(p.exportName ?? "plot")}.png`, b); }, "image/png");
  };
  const exportCsv = () => downloadText(`${safeFileName(p.exportName ?? "plot")}.csv`, seriesToCSV(visible), "text/csv;charset=utf-8");

  const kbText = kb && hit ? `${seriesName(p.series[hit.series], hit.series)}: x ${fx(hit.x)}, y ${fy(hit.y)}` : "";

  return (
    <div className="plot" data-zoomed={zoomed || undefined}>
      <div ref={wrap} className="plot__frame" role="figure" aria-label={label}
        tabIndex={interactive ? 0 : undefined} onKeyDown={onKeyDown}
        onPointerDownCapture={onFramePointerDown} onFocus={onFrameFocus} onBlur={onFrameBlur}>
        <canvas ref={canvas} aria-hidden="true"
          style={interactive || p.onHeatClick || p.onPlotClick ? { cursor: zoomOn ? "crosshair" : "pointer" } : undefined}
          onPointerDown={onPointerDown} onPointerMove={onPointerMove} onPointerUp={endDrag}
          onPointerCancel={() => setDrag(null)} onPointerLeave={onPointerLeave}
          onClick={onClick} onDoubleClick={() => { if (zoomOn && zoomed) setView(null); }} />
        <span className="sr-only">{summary}{interactive ? " Arrow keys read values; + and − zoom; shift+arrows pan; 0 resets." : ""}</span>
        <span className="sr-only" role="status" aria-live="polite">{kbText}</span>

        {crossX != null && Number.isFinite(crossX) && (
          <span className="plot__cross-x" style={{ left: crossX, top: layout.m.t, height: layout.ih }} />
        )}
        {hover && !drag && (
          <span className="plot__cross-y" style={{ top: hover.y, left: layout.m.l, width: layout.iw }} />
        )}
        {hit && Number.isFinite(hit.px) && Number.isFinite(hit.py) && (
          <span className="plot__mark" style={{ left: hit.px, top: hit.py, borderColor: p.series[hit.series]?.color }} />
        )}
        {remoteMarks.map((r) => {
          const x = layout.x.toPx(r.x), y = layout.y.toPx(r.y);
          return Number.isFinite(x) && Number.isFinite(y)
            ? <span key={r.series} className="plot__mark plot__mark--remote" style={{ left: x, top: y, borderColor: p.series[r.series].color }} />
            : null;
        })}
        {drag && drag.mode === "box" && (
          <span className="plot__box" style={{
            left: zoomAxes === "y" ? layout.m.l : Math.min(drag.x0, drag.x1),
            top: zoomAxes === "x" ? layout.m.t : Math.min(drag.y0, drag.y1),
            width: zoomAxes === "y" ? layout.iw : Math.abs(drag.x1 - drag.x0),
            height: zoomAxes === "x" ? layout.ih : Math.abs(drag.y1 - drag.y0),
          }} />
        )}
        {showTip && tipAt && (
          <PlotTooltip p={p} at={tipAt} W={layout.W} H={layout.H} hit={hit} heatCell={heatCell} readout={readout}
            cursorX={cursorX} fx={fx} fy={fy} />
        )}
        {(zoomed || p.exportName) && (
          <div className="plot__tools">
            {zoomed && (
              <button type="button" className="plot__tool" aria-label="Reset zoom" title="Reset zoom (double-click, 0)"
                onClick={() => setView(null)}><Icon name="zoomOut" size={14} /></button>
            )}
            {p.exportName && <>
              <button type="button" className="plot__tool" aria-label="Download PNG" title="Download PNG" onClick={exportPng}>
                <Icon name="image" size={14} />
              </button>
              <button type="button" className="plot__tool" aria-label="Download CSV" title="Download CSV (visible series)" onClick={exportCsv}>
                <Icon name="table" size={14} />
              </button>
            </>}
          </div>
        )}
      </div>
      {legendItems && legendItems.length > 0 && (
        <Legend items={legendItems} hidden={hiddenList}
          onToggle={p.legendToggle === false ? undefined : toggleKey} onHover={setLegendEmph} />
      )}
    </div>
  );
}

