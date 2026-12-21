/* Saving the frozen crop to the saved results. */
import { apiPost, isAbortError } from "../../api/client";
import { figureLayout } from "../fit";
import { serializeSelection } from "../selection";
import type { SaveStatus } from "../types";
import { RESULT_MAX_TIERS, RESULT_SAVEABLE_TIERS, NATIVE_F200W_SAVE_REASON, errMessage } from "./shared";
import { EngineLens } from "./lens";

export abstract class EngineSave extends EngineLens {
  // ---- save crop to results -----------------------------------------------------------
  saveBlockReason(): string {
    const s = this.s;
    if (s.saveInFlight) return "A crop is already being saved.";
    if (!s.frozen) return "Click an image (lens tool) to freeze a matched crop first.";
    const frames = this.frameKeys();
    if (!frames.length) return "No image frames are open.";
    if (frames.length > RESULT_MAX_TIERS) return `Select at most ${RESULT_MAX_TIERS} result tiers.`;
    // A real-collection model tier (m:<spec>) saves as the SR panel; the server takes one.
    const isModelTier = (t: string) => String(t).startsWith("m:");
    const unsupported = frames.find((t) => !RESULT_SAVEABLE_TIERS.has(String(t).toLowerCase()) && !isModelTier(t));
    if (unsupported) return `${unsupported} is a display-only tier and cannot be saved.`;
    if (frames.filter(isModelTier).length > 1) return "Save one model tier at a time (it becomes the SR panel).";
    if (this.collection === "jwst-euclid" && frames.some((t) => String(t).toLowerCase() === "jwst")
      && String(s.params.jwst_band || "").toUpperCase() !== "F200W") return NATIVE_F200W_SAVE_REASON;
    if (frames.some((t) => s.status[t]?.kind !== "ready" || !s.shown[t])) return "Wait for every selected image cube to finish loading.";
    return "";
  }
  protected setSaveStatus(save: SaveStatus) { this.set({ save }); }
  updateSaveControls() {
    const reason = this.saveBlockReason();
    if (reason === NATIVE_F200W_SAVE_REASON) this.setSaveStatus({ text: reason, tone: "error", kind: "save-blocker" });
    else if (this.s.save.kind === "save-blocker") this.setSaveStatus({ text: "", tone: "" });
  }
  async saveCropToResults(): Promise<void> {
    if (this.saveBlockReason()) { this.updateSaveControls(); return; }
    const s = this.s;
    const st = this.getState();
    const payload = {
      collection: this.collection,
      index: s.index,
      tiers: this.frameKeys(),
      params: { ...s.params },
      selection: serializeSelection(s.frozen),
      // `layout` has two values ("one-row" | "two-rows": the arrangement
      // on screen); the backend refuses unknown display fields (viewer_results._display).
      display: { color: st.color, layout: figureLayout(s.fit, this.frameKeys().length), knee: st.knee, gain: st.gain, transfers: st.transfers },
    };
    const controller = new AbortController();
    this.saveController = controller;
    this.set({ saveInFlight: true });
    this.setSaveStatus({ text: "Saving matched raw cubes…", tone: "busy" });
    try {
      const result = await apiPost<{ result_id?: string; id?: string }>("/viewer/results", payload, { json: true, signal: controller.signal });
      if (!this.destroyed) this.setSaveStatus({ text: `Saved ${result.result_id || result.id || "result"}`, tone: "saved" });
    } catch (e) {
      if (!this.destroyed && !isAbortError(e)) this.setSaveStatus({ text: `Save failed: ${errMessage(e)}`, tone: "error" });
    } finally {
      if (this.saveController === controller) { this.saveController = null; this.set({ saveInFlight: false }); }
      if (!this.destroyed) this.updateSaveControls();
    }
  }
}
