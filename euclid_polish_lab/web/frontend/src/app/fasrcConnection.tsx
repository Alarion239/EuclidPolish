/* The one FASRC connect control: the button (top-bar popover, job tray, the
 * ConnectionBar of pages that run cluster steps) and the popover's panel.
 * Nothing here connects without the click; a disconnect asks first. */
import { useState } from "react";
import { Link } from "react-router-dom";
import { apiPost } from "../api/client";
import { invalidate } from "../api/query";
import { refreshJobsFeed } from "../api/jobs";
import { formatDateTime, formatRelative } from "../format";
import { readStorage } from "../state/storage";
import { Badge, Button, Callout, Tooltip, confirm, toast } from "../ui";
import { pagePath } from "./nav";
import { FASRC_LAST_SEEN_KEY, FASRC_STATUS_URL, useFasrcStatus, type FasrcStatus } from "./status";
import "./connection.css";

/** The state in words, for the top-bar pill and the panel. */
export function fasrcState(data: FasrcStatus | null, loading: boolean): { state: "on" | "off" | "unknown"; word: string } {
  if (!data) return { state: "unknown", word: loading ? "…" : "unknown" };
  return data.ssh_connected ? { state: "on", word: "connected" } : { state: "off", word: "offline" };
}

/** Connect (or, after a confirmation, disconnect) on request. `failed` is why
 *  this control's last attempt did not work. */
function useFasrcToggle() {
  const status = useFasrcStatus();
  const [busy, setBusy] = useState(false);
  const [failed, setFailed] = useState<string | null>(null);
  const connected = !!status.data?.ssh_connected;
  async function toggle() {
    if (connected && !(await confirm({ title: "Disconnect from FASRC?",
      message: "Closes the shared SSH session; running SLURM jobs keep running.", confirmLabel: "Disconnect" }))) return;
    setBusy(true);
    setFailed(null);
    try {
      await apiPost(connected ? "/api/fasrc/disconnect" : "/api/fasrc/connect");
      toast.success(connected ? "Disconnected from FASRC" : "Connected to FASRC");
    } catch (e) {
      const why = e instanceof Error ? e.message : String(e);
      setFailed(why);
      toast.error(why);
    } finally {
      setBusy(false);
      void invalidate(FASRC_STATUS_URL);
      void invalidate("/api/fasrc/");
      void refreshJobsFeed();
    }
  }
  return { status, connected, busy, failed, toggle };
}

function ToggleButton({ connected, busy, onClick }: { connected: boolean; busy: boolean; onClick: () => void }) {
  return (
    <Button size="sm" variant={connected ? "ghost" : "primary"} loading={busy} onClick={onClick}>
      {connected ? "Disconnect" : "Connect"}
    </Button>
  );
}

/** A lone Connect / Disconnect button (the job tray). */
export function FasrcConnectButton() {
  const { status, connected, busy, toggle } = useFasrcToggle();
  if (!status.data) return null;
  return <ToggleButton connected={connected} busy={busy} onClick={() => void toggle()} />;
}

/** The chip + button of a page that needs the cluster. The full editor is
 *  System › Connections. */
export function ConnectionBar() {
  const { status, connected, busy, toggle } = useFasrcToggle();
  const s = status.data;
  // Until the first status answer nothing is claimed: no "offline" flash.
  if (!s) {
    return (
      <span className="runs-conn" aria-busy="true">
        <Badge tone="neutral">FASRC …</Badge>
      </span>
    );
  }
  const tip = connected ? `Connected${s.socket ? ` · ${s.socket}` : ""}` : (s.last_error || "Not connected");
  return (
    <span className="runs-conn">
      <Tooltip content={tip}>
        <Link to={pagePath("system", { tab: "connections" })} className="runs-conn__chip"
          aria-label={`FASRC ${connected ? "connected" : "offline"}`}>
          <Badge tone={connected ? "good" : "warn"} dot>{connected ? "FASRC" : "FASRC offline"}</Badge>
        </Link>
      </Tooltip>
      <ToggleButton connected={connected} busy={busy} onClick={() => void toggle()} />
    </span>
  );
}

/** A message the server keeps as `last_error` although nothing was tried. */
const notAnAttempt = (error: string) => error.startsWith("auto-connect disabled");

function lastSeenText(): string {
  const seen = Number(readStorage(FASRC_LAST_SEEN_KEY));
  return seen > 0 ? `Last seen connected ${formatRelative(seen)} (in this browser).`
    : "Not seen connected in this browser yet.";
}

/** What the top-bar pill opens: the state, since when, the last error, the
 *  button and the way to the settings. */
export function FasrcPanel({ onClose }: { onClose?: () => void }) {
  const { status, connected, busy, failed, toggle } = useFasrcToggle();
  const s = status.data;
  const { state, word } = fasrcState(s, status.loading);
  const error = connected ? null : failed ?? s?.last_error ?? null;
  return (
    <div className="conn-panel">
      <p className="conn-panel__state" data-state={state}>FASRC {word}</p>
      {s && (
        <p className="conn-panel__since">
          {connected
            ? <span title={s.connected_at ? formatDateTime(s.connected_at) : undefined}>
              {s.connected_at ? `Connected ${formatRelative(s.connected_at)}.` : "Connected."}
            </span>
            : lastSeenText()}
        </p>
      )}
      {!s && status.error && <p className="conn-panel__since">{status.error.message}</p>}
      {error && (
        <Callout dense tone={notAnAttempt(error) ? "info" : "bad"} title="Last error">
          <pre className="conn-panel__error">{error}</pre>
        </Callout>
      )}
      <div className="conn-panel__foot">
        {s && <ToggleButton connected={connected} busy={busy} onClick={() => void toggle()} />}
        <Link to={pagePath("system", { tab: "connections" })} onClick={onClose}>Connection settings</Link>
      </div>
    </div>
  );
}
