/* The workspace rail: brand, the nine workspaces from the route
 * manifest with their icons (Home, Synthetic, Models, Sky, Figures, Files,
 * Runs, Notebook, System), a badge on Home that counts the rows of its
 * "Needs you" list (workspaces/home/needs.ts), a running-jobs badge on Runs (it lands on Runs ›
 * Live, which lists the jobs it counts) and a "restart the server" badge on
 * System (a loaded backend file changed on disk, C3 `behind`), and the
 * collapse toggle (persisted in prefs). Hovering or focusing an item says
 * what the workspace is for.
 * Below 900 px the shell shows it in a drawer instead. */
import { Link, useLocation } from "react-router-dom";
import { useJobsFeed } from "../api/jobs";
import { usePrefs } from "../state/prefs";
import { Icon, IconButton, Tooltip } from "../ui";
import { MANIFEST, matchPage } from "./manifest";
import { WORKSPACE_META, landingPath } from "./nav";
import { useVersion } from "./status";
import { needsBadge, useNeeds } from "../workspaces/home/needs";

export function Rail({ collapsed = false, inDrawer = false, onNavigate }: {
  collapsed?: boolean; inDrawer?: boolean; onNavigate?: () => void;
}) {
  const { pathname } = useLocation();
  const current = matchPage(pathname)?.workspace ?? null;
  const running = useJobsFeed().runningCount;
  const behind = !!useVersion().data?.behind;
  const health = needsBadge(useNeeds().rows);
  const toggleRail = usePrefs((s) => s.toggleRail);
  const badges: Record<string, { text: string; label: string; tone?: "warn" | "bad" } | null> = {
    home: health ? { text: String(health.count), label: health.label, tone: health.tone } : null,
    runs: running > 0 ? { text: String(running), label: `${running} running job${running === 1 ? "" : "s"}` } : null,
    system: behind ? { text: "!", label: "Backend code changed — restart the server", tone: "warn" } : null,
  };
  return (
    <nav className="rail" aria-label="Workspaces" data-collapsed={collapsed || undefined}>
      <Link to="/" className="rail__brand" onClick={onNavigate} aria-label="EuclidPolish home">
        <span className="rail__logo" aria-hidden="true">◎</span>
        <span className="rail__name">
          <span className="rail__title">EUCLID<span>POLISH</span></span>
          <span className="rail__tag">super-resolution console</span>
        </span>
      </Link>
      <ul className="rail__list">
        {MANIFEST.workspaces.map((ws) => {
          const meta = WORKSPACE_META[ws.id];
          const active = current === ws.id;
          const badge = badges[ws.id] ?? null;
          const link = (
            <Link to={landingPath(ws.id)} className="rail__item" data-active={active || undefined}
              aria-current={active ? "page" : undefined} onClick={onNavigate}>
              <Icon name={meta.icon} size={17} />
              <span className="rail__label">{ws.label}</span>
              {badge && (
                <span className="rail__badge" title={badge.label} data-tone={badge.tone}>
                  <span aria-hidden="true">{badge.text}</span>
                  <span className="sr-only">{badge.label}</span>
                </span>
              )}
            </Link>
          );
          // In the drawer (narrow screens) a tooltip would cover the list.
          return (
            <li key={ws.id}>
              {inDrawer ? link : (
                <Tooltip side="right" content={(
                  <span className="rail__tip">
                    {collapsed && <strong>{ws.label}</strong>}
                    <span>{meta.description}</span>
                  </span>
                )}>{link}</Tooltip>
              )}
            </li>
          );
        })}
      </ul>
      {!inDrawer && (
        <div className="rail__foot">
          <IconButton icon="sidebar" size="sm" label={collapsed ? "Expand navigation" : "Collapse navigation"}
            tooltipSide="right" onClick={toggleRail} />
        </div>
      )}
    </nav>
  );
}
