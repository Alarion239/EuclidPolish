/* The magnifier lens: the SAME sky region of every ready frame (a shared
 * selection matched in arcsec across pixel scales). While hovering, one popup
 * per frame floats at the source crop's corners without collisions; a frozen
 * crop is a strip under the frames, in tier order, at one size, each crop
 * named. Drawn with nearest-neighbour sampling from each frame's
 * natural-resolution canvas. */
import { useEffect, useRef } from "react";
import { createPortal } from "react-dom";
import { Button } from "../ui/Button";
import { shortTierLabel } from "./barModel";
import { useController, useViewer } from "./hooks";
import { LENS_CANVAS, currentViewport, lensSide, receptiveFieldLabels, type Selection } from "./selection";
import type { LensPlacement } from "./types";

/** The CSS width of a crop in the strip (viewer.css .cv-strip__crop). */
const STRIP_CROP_PX = 200;

/** The crop of `selection` on one tier, drawn into a canvas. */
function CropCanvas({ tier, selection, className }: { tier: string; selection: Selection; className: string }) {
  const ctrl = useController();
  const drawn = useViewer((s) => s.drawn);
  const shown = useViewer((s) => s.shown[tier]);
  const ref = useRef<HTMLCanvasElement>(null);
  // The shared selection resolved on this tier (center matched through the WCS).
  const crop = ctrl.cropOf(tier, selection);

  useEffect(() => {
    const cv = ref.current, h = ctrl.frames.get(tier);
    const ctx = cv?.getContext("2d");
    if (!cv || !ctx || !h || !crop) return;
    ctx.clearRect(0, 0, cv.width, cv.height);
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(h.source, crop.x, crop.y, crop.side, crop.side, 0, 0, cv.width, cv.height);
  });
  void drawn; void shown;
  return <canvas ref={ref} className={className} width={LENS_CANVAS} height={LENS_CANVAS} />;
}

/** "16.0× · 1.2″ RF" of a tier's crop, drawn `side` px wide. */
function useCropNotes(selection: Selection): (tier: string, side: number) => string[] {
  const ctrl = useController();
  const meta = useViewer((s) => s.meta);
  return (tier, side) => {
    const crop = ctrl.cropOf(tier, selection);
    return crop ? [`${(side / crop.side).toFixed(1)}×`,
      ...receptiveFieldLabels(crop.angularSideArcsec, meta?.receptive_fields).map((l) => `${l} RF`)] : [];
  };
}

function LensPopup({ tier, placement, selection, order }: {
  tier: string; placement: LensPlacement; selection: Selection; order: number;
}) {
  const ctrl = useController();
  const notes = useCropNotes(selection);
  const vp = currentViewport();
  const side = lensSide(vp);
  if (!ctrl.cropOf(tier, selection)) return null;
  const style = { position: "fixed" as const, left: placement.left - vp.scrollX, top: placement.top - vp.scrollY, width: side, height: side, zIndex: 1000 + order };
  return (
    <div className="cv-lens" style={{ ...style, display: "block" }} aria-hidden="true" data-tier={tier}>
      <CropCanvas tier={tier} selection={selection} className="cv-lens__canvas" />
      <span className="cv-lens__label">{[shortTierLabel(ctrl.tierShort(tier)), ...notes(tier, side)].join(" · ")}</span>
    </div>
  );
}

/** The frozen crop of every frame, docked under the frames. */
export function FrozenStrip() {
  const frozen = useViewer((s) => s.frozen);
  return frozen ? <Strip selection={frozen} /> : null;
}

function Strip({ selection }: { selection: Selection }) {
  const ctrl = useController();
  const saving = useViewer((s) => s.saveInFlight);
  useViewer((s) => s.status);
  useViewer((s) => s.shown);
  const notes = useCropNotes(selection);
  const ref = useRef<HTMLElement>(null);
  const keys = ctrl.frameKeys().filter((k) => ctrl.cropOf(k, selection));
  // Freezing shows the strip: bring it into view if the frames fill the screen.
  useEffect(() => { ref.current?.scrollIntoView?.({ block: "nearest", behavior: "smooth" }); }, [selection.revision]);
  return (
    <section ref={ref} className="cv-strip" aria-label="Frozen crop">
      <div className="cv-strip__bar">
        <span className="cv-strip__title">Frozen crop</span>
        <Button size="sm" variant="primary" disabled={saving} onClick={() => { void ctrl.saveCropToResults(); }}>
          {saving ? "Saving…" : "Save crop"}
        </Button>
        <Button size="sm" onClick={() => ctrl.onExportFigure?.()}>Export</Button>
        <Button size="sm" onClick={() => ctrl.clearAllLenses()}>Unfreeze</Button>
        {ctrl.jwstSaveNote() && <span className="cv-strip__note">{ctrl.jwstSaveNote()}</span>}
      </div>
      <div className="cv-strip__crops">
        {keys.map((k) => (
          <figure key={k} className="cv-strip__crop" data-tier={k}>
            <figcaption title={ctrl.tierLabel(k)}>{ctrl.tierLabel(k)}</figcaption>
            <CropCanvas tier={k} selection={selection} className="cv-strip__canvas" />
            <span className="cv-strip__note">{notes(k, STRIP_CROP_PX).join(" · ")}</span>
          </figure>
        ))}
      </div>
    </section>
  );
}

export function LensLayer() {
  const ctrl = useController();
  const hover = useViewer((s) => s.hover);
  const frozen = useViewer((s) => s.frozen);
  const lens = useViewer((s) => s.lens);
  const selection = frozen ? null : hover;

  // Hover popups follow page scroll and resize (fixed → recompute placements).
  useEffect(() => {
    if (!selection) return;
    const onChange = () => requestAnimationFrame(() => ctrl.refreshLenses());
    window.addEventListener("resize", onChange);
    window.addEventListener("scroll", onChange, { passive: true, capture: true });
    return () => {
      window.removeEventListener("resize", onChange);
      window.removeEventListener("scroll", onChange, { capture: true });
    };
  }, [ctrl, selection]);

  if (!selection || typeof document === "undefined") return null;
  const keys = ctrl.frameKeys().filter((k) => lens[k]);
  return createPortal(
    <>{keys.map((k, i) => <LensPopup key={k} tier={k} placement={lens[k]} selection={selection} order={i} />)}</>,
    document.body,
  );
}
