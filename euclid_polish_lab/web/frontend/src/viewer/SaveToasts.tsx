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
    let { saveBlocked, saved } = ctrl.store.getState();
    return ctrl.store.subscribe(() => {
      const s = ctrl.store.getState();
      if (s.saveBlocked && s.saveBlocked !== saveBlocked) {
        const { reason, choices } = s.saveBlocked;
        toast.error(reason, {
          id: "crop-save-blocked",
          description: choices.length ? (
            <span className="cv-savewith">Save with: {choices.map((c) => (
              <Button key={c.label} size="sm" onClick={() => {
                toast.dismiss("crop-save-blocked");
                void ctrl.saveCropToResults(c.tiers);
              }}>{c.label}</Button>
            ))}</span>
          ) : undefined,
        });
      }
      if (s.saved && s.saved !== saved) {
        const { id, regime } = s.saved;
        toast.dismiss("crop-save-blocked");
        toast.success("Crop saved to results", navigate ? {
          action: { label: "Open in Figures > Sheet", onClick: () => navigate(gridHref([id], regime)) },
          duration: 10000,
        } : undefined);
      }
      ({ saveBlocked, saved } = s);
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
