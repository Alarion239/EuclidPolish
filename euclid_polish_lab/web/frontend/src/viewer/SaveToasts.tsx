/* Says what a save did: why it could not happen (with the frames that can be
 * saved instead), or that the crop is saved, with the way to its sheet. */
import { useEffect } from "react";
import { useInRouterContext, useNavigate, type NavigateFunction } from "react-router-dom";
import { Button } from "../ui/Button";
import { toast } from "../ui/toast";
import { gridHref } from "../workspaces/figures/model";
import type { ViewerController } from "./controller";

function Toasts({ ctrl, navigate }: { ctrl: ViewerController; navigate: NavigateFunction | null }) {
  useEffect(() => {
    let { saveBlocked, saved, frozen } = ctrl.store.getState();
    // Each refusal is a toast of its own: one raised under the id of a toast
    // that is closing would close with it.
    let blockedToast: string | null = null;
    const dismissBlocked = () => { if (blockedToast) toast.dismiss(blockedToast); blockedToast = null; };
    return ctrl.store.subscribe(() => {
      const s = ctrl.store.getState();
      if (s.saveBlocked && s.saveBlocked !== saveBlocked) {
        const { seq, reason, choices } = s.saveBlocked;
        dismissBlocked();
        blockedToast = `crop-save-blocked-${seq}`;
        toast.error(reason, {
          id: blockedToast,
          description: choices.length ? (
            <span className="cv-savewith">Save with: {choices.map((c) => (
              <Button key={c.label} size="sm" onClick={() => { void ctrl.saveCropToResults(c.tiers); }}>{c.label}</Button>
            ))}</span>
          ) : undefined,
        });
      }
      // a new frozen crop answers what the toast asked for
      if (s.frozen && !frozen) dismissBlocked();
      if (s.saved && s.saved !== saved) {
        const { id, regime, recipes, note } = s.saved;
        dismissBlocked();
        toast.success("Crop saved to results", {
          description: note || undefined,
          ...(navigate ? {
            action: { label: "Open in Figures > Sheet", onClick: () => navigate(gridHref([id], regime, recipes)) },
            duration: 10000,
          } : {}),
        });
      }
      ({ saveBlocked, saved, frozen } = s);
    });
  }, [ctrl, navigate]);
  return null;
}

function Routed({ ctrl }: { ctrl: ViewerController }) {
  return <Toasts ctrl={ctrl} navigate={useNavigate()} />;
}

export function SaveToasts({ ctrl }: { ctrl: ViewerController }) {
  return useInRouterContext() ? <Routed ctrl={ctrl} /> : <Toasts ctrl={ctrl} navigate={null} />;
}
