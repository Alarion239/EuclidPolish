/* Paints a whole Plot on a canvas (also used for the PNG export). */
import { viridis } from "../colors";
import { formatPow10 } from "../format";
import { cssVar, type Fonts } from "./canvasEnv";
import { drawTick, tickWidth } from "./chartText";
import { paintLabels } from "./labels";
import type { Layout } from "./layout";
import { paintSeries } from "./paintSeries";
import type { Band, PlotProps, Series, Tick } from "./types";

/** Caller y ticks closer than this are not all labeled. */
const MIN_Y_GAP = 14;

type PaintOpts = { background?: string; fonts: Fonts; dim?: ReadonlySet<number> };

export function paint(ctx: CanvasRenderingContext2D, L: Layout, p: PlotProps, series: Series[], o: PaintOpts) {
  const { W, H, m, iw, ih } = L;
  const tx = L.x.toPx, ty = L.y.toPx;
  const ink = cssVar("--text", "#17202e");
  const dim = cssVar("--text-dim", "#4a566a");
  const faint = cssVar("--text-faint", "#5f6a79");
  const grid = cssVar("--border", "#e2e2e6");
  const gridS = cssVar("--border-strong", "#c9c9d0");
  const sans = o.fonts.sans;
  const clipPlot = () => { ctx.beginPath(); ctx.rect(m.l, m.t, iw, ih); ctx.clip(); };

  if (o.background) { ctx.fillStyle = o.background; ctx.fillRect(0, 0, W, H); }
  else ctx.clearRect(0, 0, W, H);

  if (p.title) {
    ctx.fillStyle = ink;
    ctx.font = `600 13px ${sans}`;
    ctx.textAlign = "left";
    ctx.textBaseline = "alphabetic";
    ctx.fillText(p.title, m.l, 16);
  }

  // density heatmap (under everything)
  let heatNorm: { zmin: number; zmax: number; denom: number; scale: "log" | "linear";
    color: (t: number) => string; ticks?: Tick[]; label?: string } | null = null;
  if (p.heat && p.heat.z.length && p.heat.z[0]?.length) {
    const { z, xEdges, yEdges } = p.heat;
    const color = p.heat.color ?? viridis;
    const scale = p.heat.scale ?? "log";
    let zmin = p.heat.min ?? Infinity, zmax = p.heat.max ?? -Infinity;
    for (const row of z) for (const v of row) if (isFinite(v)) {
      if (p.heat.min == null && v < zmin) zmin = v;
      if (p.heat.max == null && v > zmax) zmax = v;
    }
    if (!isFinite(zmin)) zmin = 0;
    if (!isFinite(zmax)) zmax = scale === "log" ? 1 : zmin + 1;
    const denom = scale === "log" ? Math.log10(Math.max(zmax, 2)) : Math.max(zmax - zmin, 1e-12);
    heatNorm = { zmin, zmax, denom, scale, color, ticks: p.heat.colorTicks, label: p.heat.colorLabel };
    ctx.save(); clipPlot();
    for (let i = 0; i < z.length; i++) {
      const x0 = tx(xEdges[i]), x1 = tx(xEdges[i + 1]);
      if (!Number.isFinite(x0) || !Number.isFinite(x1)) continue;
      for (let j = 0; j < z[i].length; j++) {
        const c = z[i][j];
        if (!isFinite(c) || (scale === "log" && !(c > 0))) continue;
        const t = scale === "log"
          ? (denom > 0 ? Math.min(1, Math.log10(c) / denom) : 1)
          : Math.max(0, Math.min(1, (c - zmin) / denom));
        const y0 = ty(yEdges[j]), y1 = ty(yEdges[j + 1]);
        if (!Number.isFinite(y0) || !Number.isFinite(y1)) continue;
        ctx.fillStyle = color(t);
        // +0.6 overlap kills seams between adjacent cells on retina.
        ctx.fillRect(x0, Math.min(y0, y1), x1 - x0 + 0.6, Math.abs(y1 - y0) + 0.6);
      }
    }
    ctx.restore();
  }

  // bands (below grid and data); hatching keeps them legible without color
  const bandRect = (band: Band) => {
    const a = band.axis === "x" ? tx(band.from) : ty(band.from);
    const b = band.axis === "x" ? tx(band.to) : ty(band.to);
    if (!Number.isFinite(a) || !Number.isFinite(b)) return null;
    return {
      a, b,
      x: band.axis === "x" ? Math.min(a, b) : m.l, y: band.axis === "y" ? Math.min(a, b) : m.t,
      w: band.axis === "x" ? Math.abs(b - a) : iw, h: band.axis === "y" ? Math.abs(b - a) : ih,
    };
  };
  for (const band of p.bands ?? []) {
    const r = bandRect(band);
    if (!r) continue;
    ctx.save(); clipPlot();
    ctx.fillStyle = band.color;
    ctx.globalAlpha = band.alpha ?? 0.08;
    ctx.fillRect(r.x, r.y, r.w, r.h);
    if (band.hatch && r.w > 0 && r.h > 0) {
      ctx.beginPath(); ctx.rect(r.x, r.y, r.w, r.h); ctx.clip();
      ctx.strokeStyle = band.color;
      ctx.globalAlpha = Math.max(0.15, (band.alpha ?? 0.08) * 2.2);
      ctx.lineWidth = 0.8;
      for (let offset = -r.h; offset < r.w; offset += 9) {
        ctx.beginPath(); ctx.moveTo(r.x + offset, r.y + r.h); ctx.lineTo(r.x + offset + r.h, r.y); ctx.stroke();
      }
    }
    ctx.restore();
  }

  // grid + ticks (a label that would print on its neighbor is left out; its grid line stays)
  const measure = (text: string, font: string) => { ctx.font = font; return ctx.measureText(text).width; };
  const placedTicks = (ticks: Tick[], toPx: (v: number) => number, lo: number, hi: number) =>
    ticks.map((t) => ({ t, at: toPx(t.v) })).filter((e) => Number.isFinite(e.at) && e.at >= lo - 1 && e.at <= hi + 1)
      .sort((x, y) => x.at - y.at);
  let lastRight = -Infinity;
  for (const { t, at } of placedTicks(p.xTicks ?? [], tx, m.l, W - m.r)) {
    ctx.strokeStyle = grid; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(at, m.t); ctx.lineTo(at, m.t + ih); ctx.stroke();
    const w = tickWidth(measure, t.label, o.fonts);
    if (at - w / 2 < lastRight + 4) continue;
    lastRight = at + w / 2;
    ctx.fillStyle = faint;
    drawTick(ctx, t.label, at, m.t + ih + 7, "center", "top", o.fonts);
  }
  let lastY = -Infinity;
  for (const { t, at } of placedTicks(p.yTicks ?? [], ty, m.t, m.t + ih)) {
    ctx.strokeStyle = grid;
    ctx.beginPath(); ctx.moveTo(m.l, at); ctx.lineTo(m.l + iw, at); ctx.stroke();
    if (!t.label || at - lastY < MIN_Y_GAP) continue;
    lastY = at;
    ctx.fillStyle = faint;
    drawTick(ctx, t.label, m.l - 8, at, "right", "middle", o.fonts);
  }

  // guide lines
  for (const g of p.guides ?? []) {
    const v = g.axis === "x" ? tx(g.v) : ty(g.v);
    if (!Number.isFinite(v)) continue;
    ctx.save(); clipPlot();
    ctx.globalAlpha = g.alpha ?? 1;
    ctx.strokeStyle = g.color ?? gridS;
    ctx.lineWidth = g.width ?? 1;
    ctx.setLineDash(g.dash ?? []);
    ctx.beginPath();
    if (g.axis === "x") { ctx.moveTo(v, m.t); ctx.lineTo(v, m.t + ih); }
    else { ctx.moveTo(m.l, v); ctx.lineTo(m.l + iw, v); }
    ctx.stroke();
    ctx.restore();
  }

  // series (clipped to the plot area)
  paintSeries(ctx, L, series, { sans, dim: o.dim, clipPlot });
  paintLabels(ctx, L, p, series, { sans, background: o.background, dim: o.dim, bandRect, clipPlot });

  // picked-cell outline (heat plots)
  if (p.heat && p.highlight) {
    const { xEdges, yEdges } = p.heat;
    const { i, j } = p.highlight;
    if (i >= 0 && i < xEdges.length - 1 && j >= 0 && j < yEdges.length - 1) {
      const x0 = tx(xEdges[i]), x1 = tx(xEdges[i + 1]), y0 = ty(yEdges[j]), y1 = ty(yEdges[j + 1]);
      ctx.save(); clipPlot();
      ctx.strokeStyle = ink; ctx.lineWidth = 1.5; ctx.setLineDash([]);
      const pad = 1.5;
      ctx.strokeRect(Math.min(x0, x1) - pad, Math.min(y0, y1) - pad, Math.abs(x1 - x0) + 2 * pad, Math.abs(y1 - y0) + 2 * pad);
      ctx.restore();
    }
  }

  // axis frame
  ctx.globalAlpha = 1;
  ctx.setLineDash([]);
  ctx.strokeStyle = gridS;
  ctx.lineWidth = 1;
  ctx.strokeRect(m.l, m.t, iw, ih);

  // density colorbar
  if (heatNorm) {
    const bx = W - m.r + 14, bw = 12, bt = m.t, bh = ih, steps = 48;
    for (let s = 0; s < steps; s++) {
      const t = s / (steps - 1);
      ctx.fillStyle = heatNorm.color(t);
      const yy = bt + (1 - t) * bh;
      ctx.fillRect(bx, yy - bh / steps - 0.5, bw, bh / steps + 1);
    }
    ctx.strokeStyle = gridS; ctx.lineWidth = 1; ctx.strokeRect(bx, bt, bw, bh);
    ctx.fillStyle = faint;
    ctx.strokeStyle = faint;
    const colorTicks = heatNorm.ticks ?? (() => {
      const ticks: Tick[] = [];
      for (let e = 0; 10 ** e <= heatNorm!.zmax + 0.5; e++) ticks.push({ v: 10 ** e, label: formatPow10(e) });
      return ticks;
    })();
    for (const tick of colorTicks) {
      const t = heatNorm.scale === "log"
        ? (heatNorm.denom > 0 ? Math.log10(Math.max(tick.v, 1)) / heatNorm.denom : 1)
        : (tick.v - heatNorm.zmin) / heatNorm.denom;
      if (t < 0 || t > 1) continue;
      const yy = bt + (1 - t) * bh;
      ctx.beginPath(); ctx.moveTo(bx + bw, yy); ctx.lineTo(bx + bw + 3, yy); ctx.stroke();
      drawTick(ctx, tick.label, bx + bw + 5, yy, "left", "middle", o.fonts);
    }
    ctx.save();
    ctx.translate(bx + bw + 38, bt + bh / 2); ctx.rotate(-Math.PI / 2);
    ctx.fillStyle = dim; ctx.font = `500 11px ${sans}`;
    ctx.textAlign = "center"; ctx.textBaseline = "middle";
    ctx.fillText(heatNorm.label ?? "Pixels per cell", 0, 0);
    ctx.restore();
  }

  // axis labels
  ctx.fillStyle = dim;
  ctx.font = `500 12px ${sans}`;
  if (p.xLabel) { ctx.textAlign = "center"; ctx.textBaseline = "bottom"; ctx.fillText(p.xLabel, m.l + iw / 2, H - 6, W - 8); }
  if (p.yLabel) {
    ctx.save(); ctx.translate(14, m.t + ih / 2); ctx.rotate(-Math.PI / 2);
    // squeezed rather than cut when the plot is shorter than the title
    const room = 2 * Math.min(m.t + ih / 2, H - (m.t + ih / 2)) - 4;
    ctx.textAlign = "center"; ctx.textBaseline = "top"; ctx.fillText(p.yLabel, 0, 0, room); ctx.restore();
  }
}
