/* The series of a Plot: bands of uncertainty, lines, histograms, scatters
   and the contour-style labels on lines. */
import type { Layout } from "./layout";
import type { Series } from "./types";

export const fin = (v: number | null | undefined): v is number => v != null && Number.isFinite(v);

function drawMarker(ctx: CanvasRenderingContext2D, x: number, y: number, radius: number,
  marker: Series["marker"] = "filled") {
  ctx.beginPath();
  if (marker === "diamond") {
    ctx.moveTo(x, y - radius); ctx.lineTo(x + radius, y); ctx.lineTo(x, y + radius); ctx.lineTo(x - radius, y);
    ctx.closePath(); ctx.stroke();
  } else {
    ctx.arc(x, y, radius, 0, 2 * Math.PI);
    if (marker === "ring") ctx.stroke(); else ctx.fill();
  }
}

export function paintSeries(ctx: CanvasRenderingContext2D, L: Layout, series: Series[],
  o: { sans: string; dim?: ReadonlySet<number>; clipPlot: () => void }) {
  const tx = L.x.toPx, ty = L.y.toPx;
  const okx = (v: number) => Number.isFinite(tx(v)), oky = (v: number) => Number.isFinite(ty(v));
  const { sans, clipPlot } = o;

  ctx.save(); clipPlot();
  const alphaOf = (s: Series, si: number, base: number) => (o.dim?.has(si) ? base * 0.22 : base);
  series.forEach((s, si) => {
    if (!s.low || !s.high || s.mode === "histogram" || s.mode === "scatter") return;
    ctx.fillStyle = s.color;
    ctx.globalAlpha = alphaOf(s, si, s.fillAlpha ?? 0.1);
    const ok = (i: number) => fin(s.low![i]) && fin(s.high![i]) && okx(s.x[i]) && oky(s.low![i]!) && oky(s.high![i]!);
    let start = 0;
    while (start < s.x.length) {
      while (start < s.x.length && !ok(start)) start++;
      if (start >= s.x.length) break;
      let end = start + 1;
      while (end < s.x.length && ok(end)) end++;
      ctx.beginPath();
      ctx.moveTo(tx(s.x[start]), ty(s.high[start]!));
      for (let i = start + 1; i < end; i++) ctx.lineTo(tx(s.x[i]), ty(s.high[i]!));
      for (let i = end - 1; i >= start; i--) ctx.lineTo(tx(s.x[i]), ty(s.low[i]!));
      ctx.closePath(); ctx.fill();
      start = end;
    }
  });
  series.forEach((s, si) => {
    const baseAlpha = alphaOf(s, si, s.alpha ?? 1);
    ctx.globalAlpha = baseAlpha;
    ctx.strokeStyle = s.color;
    ctx.fillStyle = s.color;
    ctx.lineWidth = s.width ?? 2;
    ctx.setLineDash(s.dash ?? []);
    ctx.lineJoin = "round"; ctx.lineCap = "round";
    if (s.mode === "histogram") {
      const floor = L.y.domain[0];
      const baseline = ty(L.y.scale === "log" ? floor : Math.max(0, floor));
      for (let i = 0; i < s.x.length; i++) {
        const yv = s.y[i];
        if (!fin(yv) || !oky(yv)) continue;
        const left = i > 0 ? (s.x[i - 1] + s.x[i]) / 2 : s.x[i] - ((s.x[i + 1] ?? L.x.domain[1]) - s.x[i]) / 2;
        const right = i < s.x.length - 1 ? (s.x[i] + s.x[i + 1]) / 2 : s.x[i] + (s.x[i] - (s.x[i - 1] ?? L.x.domain[0])) / 2;
        const x0 = tx(left), x1 = tx(right), top = ty(yv);
        if (!Number.isFinite(x0) || !Number.isFinite(x1)) continue;
        const inset = Math.min(0.6, Math.max(0, (x1 - x0) * 0.08));
        const barX = x0 + inset, barW = Math.max(0, x1 - x0 - 2 * inset), barH = baseline - top;
        ctx.globalAlpha = alphaOf(s, si, s.fillAlpha ?? 0.18);
        ctx.fillRect(barX, top, barW, barH);
        if (s.hatch && barW > 0 && barH > 0) {
          ctx.save();
          ctx.beginPath(); ctx.rect(barX, top, barW, barH); ctx.clip();
          ctx.globalAlpha = alphaOf(s, si, Math.max(0.26, s.alpha ?? 1));
          ctx.lineWidth = 0.8;
          ctx.setLineDash([]);
          for (let x = barX - barH; x < barX + barW; x += 6) {
            ctx.beginPath(); ctx.moveTo(x, baseline); ctx.lineTo(x + barH, top); ctx.stroke();
          }
          ctx.restore();
        }
        ctx.globalAlpha = baseAlpha;
        ctx.setLineDash(s.dash ?? []);
        ctx.strokeRect(barX, top, barW, barH);
      }
      return;
    }
    if (s.mode === "scatter") {
      ctx.setLineDash([]);
      const cap = 3.5;
      if (s.errorLow && s.errorHigh) {
        ctx.lineWidth = Math.max(1, (s.width ?? 1.5) * 0.8);
        for (let i = 0; i < s.x.length; i++) {
          const low = s.errorLow[i], high = s.errorHigh[i];
          if (!fin(low) || !fin(high) || !fin(s.x[i]) || !okx(s.x[i])) continue;
          const x = tx(s.x[i]), yLow = ty(low), yHigh = ty(high);
          if (!Number.isFinite(yLow) || !Number.isFinite(yHigh)) continue;
          ctx.beginPath();
          ctx.moveTo(x, yLow); ctx.lineTo(x, yHigh);
          ctx.moveTo(x - cap, yLow); ctx.lineTo(x + cap, yLow);
          ctx.moveTo(x - cap, yHigh); ctx.lineTo(x + cap, yHigh);
          ctx.stroke();
        }
      }
      for (let i = 0; i < s.x.length; i++) {
        const yv = s.y[i];
        if (!fin(yv) || !fin(s.x[i]) || !okx(s.x[i]) || !oky(yv)) continue;
        ctx.lineWidth = Math.max(1.2, s.width ?? 1.5);
        drawMarker(ctx, tx(s.x[i]), ty(yv), (s.width ?? 2) + (s.marker === "diamond" ? 2 : 0.9), s.marker);
      }
      return;
    }
    ctx.beginPath();
    let started = false;
    for (let i = 0; i < s.x.length; i++) {
      const yv = s.y[i];
      if (!fin(yv) || !okx(s.x[i]) || !oky(yv)) { started = false; continue; }
      const X = tx(s.x[i]), Y = ty(yv);
      if (!started) { ctx.moveTo(X, Y); started = true; } else ctx.lineTo(X, Y);
    }
    ctx.stroke();
    if (s.dots) {
      ctx.setLineDash([]);
      const every = Math.max(1, s.markerEvery ?? 1);
      for (let i = 0; i < s.x.length; i++) {
        const yv = s.y[i];
        if (!fin(yv) || !okx(s.x[i]) || !oky(yv) || (i % every !== 0 && i !== s.x.length - 1)) continue;
        ctx.lineWidth = Math.max(1.2, s.width ?? 1.5);
        drawMarker(ctx, tx(s.x[i]), ty(yv), (s.width ?? 2) + (s.marker === "diamond" ? 1.7 : 0.6), s.marker);
      }
    }
  });

  // contour-style labels sitting on their line (erase the segment beneath)
  series.forEach((s) => {
    if (!s.label) return;
    const points = s.x.flatMap((x, i) => {
      const y = s.y[i];
      return fin(x) && fin(y) && okx(x) && oky(y) ? [{ x: tx(x), y: ty(y) }] : [];
    });
    if (points.length < 2) return;
    const lengths = points.slice(1).map((pt, i) => Math.hypot(pt.x - points[i].x, pt.y - points[i].y));
    const total = lengths.reduce((a, b) => a + b, 0);
    if (!(total > 0)) return;
    const target = total * Math.max(0.05, Math.min(0.95, s.labelAt ?? 0.55));
    let cum = 0, seg = lengths.length - 1;
    for (let i = 0; i < lengths.length; i++) {
      if (cum + lengths[i] >= target) { seg = i; break; }
      cum += lengths[i];
    }
    const a = points[seg], b = points[seg + 1];
    const f = lengths[seg] > 0 ? (target - cum) / lengths[seg] : 0.5;
    const x = a.x + f * (b.x - a.x), y = a.y + f * (b.y - a.y);
    let angle = Math.atan2(b.y - a.y, b.x - a.x);
    if (angle > Math.PI / 2) angle -= Math.PI;
    if (angle < -Math.PI / 2) angle += Math.PI;
    ctx.save();
    ctx.translate(x, y); ctx.rotate(angle);
    ctx.font = `600 10px ${sans}`;
    ctx.textAlign = "center"; ctx.textBaseline = "middle";
    const w = ctx.measureText(s.label).width;
    ctx.globalCompositeOperation = "destination-out";
    ctx.globalAlpha = 1;
    ctx.fillRect(-w / 2 - 3, -6, w + 6, 12);
    ctx.globalCompositeOperation = "source-over";
    ctx.fillStyle = s.color;
    ctx.fillText(s.label, 0, 0);
    ctx.restore();
  });
  ctx.restore();
}
