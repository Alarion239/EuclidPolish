/* The legend: the component, the hook that wires it to plots, and the
   entries a Plot builds from its series. */
import { useCallback, useState } from "react";
import { seriesKey } from "./plotModel";
import type { LegendItem, Series } from "./types";

const legendKey = (it: LegendItem) => it.key ?? it.label;

function Swatch({ it }: { it: LegendItem }) {
  return (
    <span aria-hidden="true" style={it.line ? { position: "relative", width: 22, height: 12 } : it.marker ? {
      width: 9, height: 9, boxSizing: "border-box", borderRadius: it.marker === "diamond" ? 1 : "50%",
      border: `2px solid ${it.color}`, background: it.marker === "filled" ? it.color : "transparent",
      transform: it.marker === "diamond" ? "rotate(45deg)" : undefined,
    } : it.histogram ? {
      width: 18, height: 9, boxSizing: "border-box", border: `2px ${it.dash ? "dashed" : "solid"} ${it.color}`,
      background: it.hatch ? `repeating-linear-gradient(135deg, transparent 0 3px, ${it.color} 3px 4px)`
        : it.filled ? it.color : "transparent",
      opacity: it.filled && !it.hatch ? 0.55 : 1,
    } : { width: 18, height: 0, borderTop: `${it.dash ? "2.5px dashed" : "3px solid"} ${it.color}` }}>
      {it.line && <>
        <span style={{ position: "absolute", left: 0, right: 0, top: 5, borderTop: `${it.dash ? "2.5px dashed" : "3px solid"} ${it.color}` }} />
        <span style={{
          position: "absolute", left: 8, top: 2, width: 7, height: 7, boxSizing: "border-box",
          borderRadius: it.marker === "diamond" ? 1 : "50%", border: `2px solid ${it.color}`,
          background: it.marker === "filled" ? it.color : "var(--surface-1)",
          transform: it.marker === "diamond" ? "rotate(45deg)" : undefined,
        }} />
      </>}
    </span>
  );
}

/** Legend. Static by default. With `onToggle`, entries are toggle
 *  buttons (aria-pressed = shown); `onHover` reports the hovered/focused key
 *  (for emphasis). Keys default to labels. */
export function Legend(
  { items, hidden, onToggle, onHover, className }: {
    items: LegendItem[]; hidden?: readonly string[]; onToggle?: (key: string) => void;
    onHover?: (key: string | null) => void; className?: string;
  },
) {
  return (
    <div className={`plot-legend${className ? ` ${className}` : ""}`}>
      {items.map((it, i) => {
        const key = legendKey(it);
        const off = hidden?.includes(key) ?? false;
        const body = <><Swatch it={it} /><span className="plot-legend__label">{it.label}</span></>;
        if (!onToggle) {
          return (
            <span key={i} className="plot-legend__item"
              onMouseEnter={onHover ? () => onHover(key) : undefined}
              onMouseLeave={onHover ? () => onHover(null) : undefined}>{body}</span>
          );
        }
        return (
          <button key={i} type="button" className="plot-legend__item plot-legend__item--toggle"
            aria-pressed={!off} data-off={off || undefined} title={off ? `Show ${it.label}` : `Hide ${it.label}`}
            onClick={() => onToggle(key)}
            onMouseEnter={() => onHover?.(key)} onMouseLeave={() => onHover?.(null)}
            onFocus={() => onHover?.(key)} onBlur={() => onHover?.(null)}>
            {body}
          </button>
        );
      })}
    </div>
  );
}

/** Wire an external <Legend> to one or more <Plot>s:
 *    const lg = useLegend();
 *    <Plot {...props} {...lg.plotProps} />  <Legend items={…} {...lg.legendProps} /> */
export function useLegend(initialHidden: string[] = []) {
  const [hidden, setHidden] = useState<string[]>(initialHidden);
  const [emphasis, setEmphasis] = useState<string | null>(null);
  const toggle = useCallback((key: string) =>
    setHidden((h) => (h.includes(key) ? h.filter((k) => k !== key) : [...h, key])), []);
  return {
    hidden, setHidden, toggle, emphasis, setEmphasis,
    plotProps: { hidden, onHiddenChange: setHidden, emphasis },
    legendProps: { hidden, onToggle: toggle, onHover: setEmphasis },
  };
}

export function autoLegend(series: Series[]): LegendItem[] {
  const seen = new Set<string>();
  const out: LegendItem[] = [];
  series.forEach((s, i) => {
    if (!s.name) return;
    const key = seriesKey(s, i);
    if (seen.has(key)) return;
    seen.add(key);
    out.push({
      key, label: s.name, color: s.color, dash: !!s.dash?.length,
      histogram: s.mode === "histogram", filled: s.mode === "histogram" && !s.hatch, hatch: s.hatch,
      marker: s.mode === "scatter" ? (s.marker ?? "filled") : s.dots ? s.marker : undefined,
      line: s.mode !== "scatter" && s.mode !== "histogram" && !!s.dots,
    });
  });
  return out;
}
