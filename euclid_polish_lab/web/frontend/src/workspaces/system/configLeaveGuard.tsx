/* Unsaved edits of System › Config are not lost silently: leaving the page in
   the app asks first, and closing or reloading the tab gets the browser's own
   question. */
import { useContext, useEffect } from "react";
import { UNSAFE_DataRouterContext, useBlocker } from "react-router-dom";
import { confirm } from "../../ui";

function Blocker({ edits }: { edits: number }) {
  // A filter change keeps the path: only leaving the page is asked about.
  const blocker = useBlocker(({ currentLocation, nextLocation }) => edits > 0 && currentLocation.pathname !== nextLocation.pathname);
  useEffect(() => {
    if (blocker.state !== "blocked") return;
    void confirm({
      title: `Discard ${edits} unsaved change${edits === 1 ? "" : "s"}?`, confirmLabel: "Discard", cancelLabel: "Stay", tone: "danger",
    }).then((ok) => (ok ? blocker.proceed() : blocker.reset()));
  }, [blocker.state]); // eslint-disable-line react-hooks/exhaustive-deps
  return null;
}

export function LeaveGuard({ edits }: { edits: number }) {
  // `useBlocker` needs the app's data router (an isolated page has none).
  const dataRouter = useContext(UNSAFE_DataRouterContext) != null;
  useEffect(() => {
    if (!edits) return;
    const warn = (e: BeforeUnloadEvent) => { e.preventDefault(); e.returnValue = ""; };
    window.addEventListener("beforeunload", warn);
    return () => window.removeEventListener("beforeunload", warn);
  }, [edits]);
  return dataRouter ? <Blocker edits={edits} /> : null;
}
