/* Paints a whole Plot on a canvas (also used for the PNG export). */
import { viridis } from "../colors";
import { cssVar, type Fonts } from "./canvasEnv";
import type { Layout } from "./layout";
import { paintSeries } from "./paintSeries";
import type { Band, PlotProps, Series, Tick } from "./types";

const SUP_DIGITS = ["⁰", "¹", "²", "³", "⁴", "⁵", "⁶", "⁷", "⁸", "⁹"];
const supN = (n: number) => String(n).split("").map((d) => SUP_DIGITS[+d] ?? d).join("");

export type PaintOpts = { background?: string; fonts: Fonts; dim?: ReadonlySet<number> };

export function paint(ctx: CanvasRenderingContext2D, L: Layout, p: PlotProps, series: Series[], o: PaintOpts) {
  const { W, H, m, iw, ih } = L;
  const tx = L.x.toPx, ty = L.y.toPx;
  const ink = cssVar("--text", "#17202e");
  const dim = cssVar("--text-dim", "#4a566a");
  const faint = cssVar("--text-faint", "#5f6a79");
  const grid = cssVar("--border", "#e2e2e6");
  const gridS = cssVar("--border-strong", "#c9c9d0");
  const mono = o.fonts.mono, sans = o.fonts.sans;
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

  // grid + ticks
  ctx.font = `11px ${mono}`;
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  for (const t of p.xTicks ?? []) {
    const x = tx(t.v);
    if (!Number.isFinite(x) || x < m.l - 1 || x > W - m.r + 1) continue;
    ctx.strokeStyle = grid; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(x, m.t); ctx.lineTo(x, m.t + ih); ctx.stroke();
    ctx.fillStyle = faint;
    ctx.fillText(t.label, x, m.t + ih + 7);
  }
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  for (const t of p.yTicks ?? []) {
    const y = ty(t.v);
    if (!Number.isFinite(y) || y < m.t - 1 || y > m.t + ih + 1) continue;
    ctx.strokeStyle = grid;
    ctx.beginPath(); ctx.moveTo(m.l, y); ctx.lineTo(m.l + iw, y); ctx.stroke();
    if (t.label) { ctx.fillStyle = faint; ctx.fillText(t.label, m.l - 8, y); }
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

  // in-plot band and guide labels
  for (const band of (p.bands ?? []).filter((b) => b.label)) {
    const r = bandRect(band);
    if (!r) continue;
    ctx.save(); clipPlot();
    ctx.font = `600 10px ${sans}`;
    ctx.fillStyle = band.color;
    ctx.globalAlpha = 0.9;
    ctx.textBaseline = "top";
    if (band.axis === "x") { ctx.textAlign = "center"; ctx.fillText(band.label!, (r.a + r.b) / 2, m.t + 7); }
    else { ctx.textAlign = "left"; ctx.fillText(band.label!, m.l + 7, Math.min(r.a, r.b) + 7); }
    ctx.restore();
  }
  for (const g of (p.guides ?? []).filter((c) => c.label)) {
    const side = g.labelSide ?? "after";
    const v = g.axis === "x" ? tx(g.v) : ty(g.v);
    if (!Number.isFinite(v)) continue;
    ctx.save(); clipPlot();
    ctx.font = `600 10px ${sans}`;
    ctx.fillStyle = g.color ?? gridS;
    ctx.globalAlpha = Math.max(0.8, g.alpha ?? 1);
    ctx.textBaseline = "top";
    if (g.axis === "x") {
      ctx.textAlign = side === "before" ? "right" : "left";
      ctx.fillText(g.label!, v + (side === "before" ? -6 : 6), m.t + 20);
    } else {
      ctx.textAlign = "left";
      ctx.fillText(g.label!, m.l + 7, v + (side === "before" ? -15 : 5));
    }
    ctx.restore();
  }

  // series (clipped to the plot area)
  paintSeries(ctx, L, series, { sans, dim: o.dim, clipPlot });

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
    ctx.font = `10px ${mono}`;
    ctx.fillStyle = faint; ctx.textAlign = "left"; ctx.textBaseline = "middle";
    ctx.strokeStyle = faint;
    const colorTicks = heatNorm.ticks ?? (() => {
      const ticks: Tick[] = [];
      for (let e = 0; 10 ** e <= heatNorm!.zmax + 0.5; e++) ticks.push({ v: 10 ** e, label: e === 0 ? "1" : `10${supN(e)}` });
      return ticks;
    })();
    for (const tick of colorTicks) {
      const t = heatNorm.scale === "log"
        ? (heatNorm.denom > 0 ? Math.log10(Math.max(tick.v, 1)) / heatNorm.denom : 1)
        : (tick.v - heatNorm.zmin) / heatNorm.denom;
      if (t < 0 || t > 1) continue;
      const yy = bt + (1 - t) * bh;
      ctx.beginPath(); ctx.moveTo(bx + bw, yy); ctx.lineTo(bx + bw + 3, yy); ctx.stroke();
      ctx.fillText(tick.label, bx + bw + 5, yy);
    }
    ctx.save();
    ctx.translate(bx + bw + 34, bt + bh / 2); ctx.rotate(-Math.PI / 2);
    ctx.fillStyle = dim; ctx.font = `500 11px ${sans}`;
    ctx.textAlign = "center"; ctx.textBaseline = "middle";
    ctx.fillText(heatNorm.label ?? "Pixels per cell", 0, 0);
    ctx.restore();
  }

  // axis labels
  ctx.fillStyle = dim;
  ctx.font = `500 12px ${sans}`;
  if (p.xLabel) { ctx.textAlign = "center"; ctx.textBaseline = "bottom"; ctx.fillText(p.xLabel, m.l + iw / 2, H - 6); }
  if (p.yLabel) {
    ctx.save(); ctx.translate(14, m.t + ih / 2); ctx.rotate(-Math.PI / 2);
    ctx.textAlign = "center"; ctx.textBaseline = "top"; ctx.fillText(p.yLabel, 0, 0); ctx.restore();
  }
}
