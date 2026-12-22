/* Saving the frozen crop to the saved results. A save that cannot happen says
 * why at once (the readout's status and `saveBlocked`, which <ImageViewer>
 * shows as a toast with the frames that can be saved instead). */
import { apiPost, isAbortError } from "../../api/client";
import { figureLayout } from "../fit";
import { shortTierLabel } from "../barModel";
import { serializeSelection } from "../selection";
import type { SaveChoice, SaveStatus } from "../types";
import { errMessage, NATIVE_F200W_SAVE_REASON, RESULT_MAX_TIERS, RESULT_SAVEABLE_TIERS } from "./shared";
import { EngineLens } from "./lens";

/** A real-collection model tier (m:<spec>): saved as that model's SR. */
const isModelTier = (t: string) => String(t).startsWith("m:");
const saveable = (t: string) => isModelTier(t) || RESULT_SAVEABLE_TIERS.has(String(t).toLowerCase());
/** "LR", "LR and HR", "LR, HR and BHR". */
const listed = (names: string[]) => (names.length < 2 ? names.join("") : `${names.slice(0, -1).join(", ")} and ${names[names.length - 1]}`);

export abstract class EngineSave extends EngineLens {
  private saveSeq = 0;

  // ---- save crop to results -----------------------------------------------------------
  /** Why the crop of `frames` cannot be saved now ("" when it can). */
  saveBlockReason(frames: string[] = this.frameKeys()): string {
    const s = this.s;
    if (s.saveInFlight) return "A crop is already being saved.";
    if (!s.frozen) {
      return this.getState().tool === "lens" ? "Click an image to freeze a matched crop first."
        : "Turn on the magnifier lens (L), then click an image to freeze a matched crop.";
    }
    if (!frames.length) return "No image frames are open.";
    const unsupported = frames.find((t) => !saveable(t));
    if (unsupported) return `${this.tierLabel(unsupported)} is a display-only tier and cannot be saved.`;
    if (frames.length > RESULT_MAX_TIERS) return `Select at most ${RESULT_MAX_TIERS} result tiers.`;
    if (this.collection === "jwst-euclid" && frames.some((t) => String(t).toLowerCase() === "jwst")
      && String(s.params.jwst_band || "").toUpperCase() !== "F200W") return NATIVE_F200W_SAVE_REASON;
    if (frames.some((t) => s.status[t]?.kind !== "ready" || !s.shown[t])) return "Wait for every selected image cube to finish loading.";
    return "";
  }
  /** Smaller sets of the shown frames that can be saved: the images with one
   *  model each, or without the frames that cannot be saved. */
  private saveChoices(): SaveChoice[] {
    const frames = this.frameKeys();
    const images = frames.filter((t) => saveable(t) && !isModelTier(t));
    const models = frames.filter(isModelTier);
    const sets = models.length
      ? models.map((m) => ({ label: this.tierShort(m), tiers: frames.filter((t) => images.includes(t) || t === m) }))
      : [{ label: listed(images.map((t) => shortTierLabel(this.tierShort(t)))), tiers: images }];
    return sets.filter((c) => c.tiers.length < frames.length && !this.saveBlockReason(c.tiers));
  }
  /** What a saved crop holds in place of the JWST frame shown ("" when the
   *  same): of a cube with every NIRCam filter only its native F200W plane. */
  jwstSaveNote(frames: string[] = this.frameKeys()): string {
    const shown = this.s.shown.jwst;
    if (!frames.includes("jwst") || shown?.kind !== "cube") return "";
    const { bands, directRgb } = shown.rec;
    return !directRgb && bands.length > 1 && bands.includes("F200W") ? "JWST is saved as native F200W." : "";
  }
  protected setSaveStatus(save: SaveStatus) { this.set({ save }); }
  private reportBlocked(reason: string) {
    this.setSaveStatus({ text: reason, tone: "error", kind: "save-blocker" });
    this.set({ saveBlocked: { seq: ++this.saveSeq, reason, choices: this.saveChoices() } });
  }
  updateSaveControls() {
    const reason = this.saveBlockReason();
    if (reason === NATIVE_F200W_SAVE_REASON) this.setSaveStatus({ text: reason, tone: "error", kind: "save-blocker" });
    else if (this.s.save.kind === "save-blocker" && this.s.save.text !== reason) this.setSaveStatus({ text: "", tone: "" });
  }
  /** Save the frozen crop of the shown frames, or of `tiers` (a choice). */
  async saveCropToResults(tiers?: string[]): Promise<void> {
    const frames = tiers ?? this.frameKeys();
    const blocked = this.saveBlockReason(frames);
    if (blocked) { this.reportBlocked(blocked); return; }
    const s = this.s;
    const st = this.getState();
    const payload = {
      collection: this.collection,
      index: s.index,
      tiers: frames,
      params: { ...s.params },
      selection: serializeSelection(s.frozen),
      // `layout` has two values ("one-row" | "two-rows": the arrangement
      // on screen); the backend refuses unknown display fields (viewer_results._display).
      display: { color: st.color, layout: figureLayout(s.fit, frames.length), knee: st.knee, gain: st.gain, transfers: st.transfers },
    };
    const note = this.jwstSaveNote(frames);
    const controller = new AbortController();
    this.saveController = controller;
    this.set({ saveInFlight: true, saveBlocked: null });
    this.setSaveStatus({ text: "Saving matched raw cubes…", tone: "busy" });
    try {
      const result = await apiPost<{ result_id?: string; id?: string; result?: { regime?: string; recipes?: string[] } }>(
        "/viewer/results", payload, { json: true, signal: controller.signal });
      const id = result.result_id || result.id;
      if (!this.destroyed) {
        this.setSaveStatus({ text: `Saved ${id || "result"}`, tone: "saved" });
        const regime = result.result?.regime ?? (s.meta?.real_sky ? "real" : "synthetic");
        if (id) this.set({ saved: { seq: ++this.saveSeq, id, regime, recipes: result.result?.recipes ?? [], note } });
      }
    } catch (e) {
      if (!this.destroyed && !isAbortError(e)) {
        const reason = `Save failed: ${errMessage(e)}`;
        this.setSaveStatus({ text: reason, tone: "error" });
        this.set({ saveBlocked: { seq: ++this.saveSeq, reason, choices: [] } });
      }
    } finally {
      if (this.saveController === controller) { this.saveController = null; this.set({ saveInFlight: false }); }
      if (!this.destroyed) this.updateSaveControls();
    }
  }
}
