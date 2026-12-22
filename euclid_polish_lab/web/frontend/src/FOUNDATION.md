# EuclidPolish SPA foundation

This is the shared frontend API that every workspace builds on. `C1` … `C8` name the contracts between
the server and the frontend and between its parts; each is described where it is used.

Rules that apply everywhere:

- Every color comes from a CSS token (`theme/tokens.css`). Never hard-code a hex value in a
  component.
- GET through `useResource` (or `apiGet`). POST through `apiPost` or `useJob`. Never call raw
  `fetch` from a page.
- Put shareable view state in the URL (`useUrlState`). Use `localStorage` only through
  `state/storage.ts` (every access is wrapped in try/catch).
- A shared primitive that is missing is added to `ui/`, not copied into a page.

---

## 1. Layout of `src/`

| Path | What it holds |
|---|---|
| `api/client.ts` | `apiGet`, `apiGetText` (a CSV body; refusals still throw `ApiError`), `apiPost`, `ApiError`, `isFasrcOffline`, `toFormData` |
| `api/query.ts` | `queryClient`, `useResource`, `invalidate`, `get/setResourceData` |
| `api/jobs.ts` | `useJob`, `useJobsFeed`, `useTrackedJob`, `cancelJob`, `cancelSlurmJob`, `useJobsStore` |
| `app/manifest.ts` | Typed route manifest (C1) and page matcher (mirrors `spa_routes.py`) |
| `app/devProxy.ts` | Decides which server answers a dev-server request (Vite / SPA / Flask) |
| `app/routes.ts` | `buildRoutes()`: the data router's route table from the manifest; `workspaceComponents` (lazy workspace imports) |
| `app/App.tsx` | `createBrowserRouter` + `<RouterProvider>` (main.tsx renders it inside `QueryClientProvider`) |
| `app/nav.ts` | Workspace metadata (icon, description, go-key, tab labels) and path helpers: `pagePath`, `landingPath`, `describePath`, `pageTitle`, `pageHeading`, `allPages` |
| `app/workspace.tsx` | The workspace contract: `defineTabs`, `<Workspace>`, `<WorkspaceTabs>`, `<WorkspaceActions>`, `TabSkeleton` |
| `app/glossary.ts` | The console's words, defined once (`<Term>`, the palette, the ? sheet) |
| `app/palette.css` | The palette and ? sheet styles |
| `app/Shell.tsx` | Root layout: rail, top bar, stage, inspector, palette, ? sheet, Display panel, global shortcuts, `UiProvider` |
| `app/Rail.tsx`, `TopBar.tsx`, `JobTray.tsx`, `InspectorPanel.tsx`, `CommandPalette.tsx`, `ShortcutSheet.tsx`, `DisplayPanel.tsx`, `GlobalShortcuts.tsx` | The shell's parts |
| `app/inspector.ts` | Inspector registry (`registerInspector`, `openInspector`, `closeInspector`) and the `?inspect=` sync |
| `app/inspectors/` | Built-in inspector kinds (`job`) |
| `app/palette.ts` | `usePageActions` (palette actions) and `paletteSuggestions` |
| `app/paletteRank.ts` | `rankPalette` / `scoreEntry`: the palette's ranking (pure) |
| `app/tabFit.ts` | `fitTabs`: the stable leading run + active slot of a workspace strip, the rest in "More" (pure) |
| `app/displaySections.ts` | `registerDisplaySection` (the Display panel's extension point) |
| `app/shellStore.ts` | `useShellUi`: open/closed palette, ? sheet, Display panel, job tray, rail drawer |
| `app/fasrcConnection.tsx` | The one FASRC connect control: `FasrcPanel` (the pill's popover), `FasrcConnectButton` (job tray, Home), `ConnectionBar`, `fasrcState` |
| `app/status.ts` | `useVersion` (C3), `useFasrcStatus` (C4), `useSystemAlerts`, `bannerKey`, `buildKey`, `useConsoleBuild` / `useConsoleUpdate` |
| `app/inspectorWidth.ts` | The docked inspector's opening width (`defaultInspectorWidth`, `dockedInspectorWidth`, `useWindowWidth`; §10.4) |
| `app/ErrorBoundary.tsx`, `NotFound.tsx`, `useStageScroll.ts` | Per-tab error boundary, 404 page, stage scroll management |
| `state/display.ts` | Display (color) settings store (C7) |
| `state/prefs.ts` | Theme, accent, density, rail collapsed, inspector width |
| `state/inspector.ts` | Inspector target, history and pins |
| `state/selection.ts` | Cross-view selection sets |
| `state/storage.ts` | try/catch-guarded `localStorage` (`safeJSONStorage`, `readStorage`, `writeStorage`) |
| `hooks/` | `useUrlState`, `useShortcut` / `bindShortcut`, `useMediaQuery`, `arrival.ts` |
| `format.ts` | Number, SI, bytes, duration, magnitude, RA/Dec and date formatting; `parseSkyCoord` |
| `ticks.ts` | Linear, log, decade and magnitude ticks; `extent`, `paddedDomain`, `unionDomain` |
| `colors.ts` | Canvas color readers: `C.*`, `categorical`, `LOSS_COLOR`, `bandColor`, `statusColor`, `viridis` |
| `theme/` | `tokens.css` (the token contract), `base.css` (element styles, `.muted`, `.eyebrow` — a sentence-case small label —, `.sr-only`), `index.css` (entry point); `tokens.test.ts` and `chrome.test.ts` (§8) |
| `ui/` | UI kit v2 on Radix (§9): controls, overlays, `confirm`, `toast`, display primitives, `Toolbar`, `DataTable`, `LogView`, `JsonTree`, `JobProgress`, `Icon`, download/clipboard helpers, `UiProvider` |
| `charts/` | `Plot` v2, `Legend`, `useLegend`, `modelColor` (§9.4); the pure maths is in `plotModel.ts`, the canvas drawing in `paint.ts`, `paintSeries.ts`, `labels.ts`, `chartText.ts` |
| `viewer/` | Viewer engine v2 (§12): `<ImageViewer>`, `ViewerApi`, the color core, WCS, cube transport; `viewer/README.md` |
| `workspaces/<id>/` | One folder per workspace: `index.tsx` + lazy `tabs/<Tab>.tsx` (§11); `workspaces/shared/` the pieces several use (§11.6) |
| `fasrc.tsx` | The public facade of the FASRC step card and SLURM monitor (§11.5) |

---

## 2. Tooling

Run all of these from `euclid_polish_lab/web/frontend`:

| Command | Does |
|---|---|
| `npm run typecheck` | `tsc --noEmit` over `src` (`tsconfig.json`), `test/` + `vitest.config.ts` (`tsconfig.test.json`), and `vite.config.ts` (`tsconfig.node.json`) |
| `npm run lint` | ESLint flat config (`eslint.config.js`): typescript-eslint + react-hooks. It must report 0 errors |
| `npm test` | `vitest run` (happy-dom + Testing Library; setup in `test/setup.ts`) |
| `npm run build` | `tsc --noEmit && vite build` into the **committed** `../static/dist`. CI fails when the committed build does not match the source. To check a build without touching dist, run `npx vite build --outDir <tmp> --emptyOutDir` |
| `npm run dev` | Vite on :5173 |

How the dev server works (`vite.config.ts`):

- Vite serves page paths from the manifest, and old page URLs, as `index.html`. The SPA then
  redirects the old ones client-side.
- Everything else goes to `FLASK_ORIGIN || http://localhost:9777`. The Host header is kept
  (`changeOrigin: false`), so Flask's same-origin POST guard accepts dev mutations.
- `base` is `/` in dev and `/static/dist/` in build.

Chunking:

- `manualChunks` splits the bundle into `react` (react, react-dom, router) and `vendor` (all
  other `node_modules`).

Aladin Lite (the Sky atlas map):

- It is not in the bundle (it is GPL-3.0 and 2.4 MB). `src/sky/engine.ts` imports the pinned
  build `https://cdn.jsdelivr.net/npm/aladin-lite@3.8.2/dist/aladin.js` (`ALADIN_URL`) at run
  time, the same build the public viewer uses.
- That code runs at the console's own origin, so it could call every console API. The import
  map in `index.html` therefore pins the file's sha384 hash, taken from the npm package; a
  browser that checks import-map integrity (current Chromium, Firefox and Safari) refuses any
  other file. Older browsers load the URL without the check; there the trust rests on jsDelivr
  and on the pinned version. To upgrade, change the version in both places and
  put the new file's hash in the import map; `engine.test.ts` checks that the URLs match.
- Without the CDN (offline, or a blocked host) only the map fails: the atlas shows "The sky
  engine failed to load" with the reason and a Retry button, and the layers, selection and
  cards still work from the panel. A browser may keep a failed module fetch until the page
  reloads, so the message also says to reload the page when Retry does not help. Every other
  page loads offline as before. The HiPS images
  (`src/sky/surveys.ts`) come from outside hosts too, so the map was never usable offline.
- Tests never load the real library: they pass a fake through `__setSkyEngineTestHooks`.

How to write tests:

- Put a test next to the module it covers (`src/**/*.test.ts[x]`). `test/` holds the suites
  about several modules.
- Mock `fetch` with `vi.stubGlobal("fetch", …)`. Call `queryClient.clear()` between tests.
  `focusManager.setFocused(false)` simulates a hidden tab. To simulate the browser going
  offline, call `queryClient.mount()` (as `QueryClientProvider` does), dispatch a window
  `offline` event, and restore with `online` + `queryClient.unmount()` afterwards.
- To test a persisted store's first load (hydration), seed `localStorage`, call
  `vi.resetModules()`, then `await import("./store")` for a fresh module instance.
- happy-dom `localStorage` is cleared after every test (`test/setup.ts`).
- Time budgets: `findBy*`/`waitFor` wait 3 s (`test/setup.ts`) and a test gets 15 s
  (`vitest.config.ts`), because a loaded machine makes waits 20–50× slower. Pass a longer
  `{ timeout }` only for a fixed delay on top (a retry backoff); never a shorter one.
- A failure that only shows under load and still fails with much longer budgets is a race, not
  a budget: a poller (`JOBS_FEED_TIMING`, `refetchInterval`) or a debounce writing state
  between `act()` and the assertion, or a fake that does not behave like the real thing. Freeze
  the poller, hold the response in a deferred, or make the fake realistic. Note that `waitFor`
  rethrows its callback's last error when it times out, so a budget overrun can look like a
  failed assertion.
- pytest never reads `frontend/src`. The frontend's behavior is tested here.

Dependencies are pinned to exact versions in `package.json`. `package-lock.json` is what CI installs.

---

## 3. Route manifest (C1): `app/manifest.ts`

```ts
import { MANIFEST, matchPage, isPagePath, redirectTarget, workspace, pagePaths } from "./app/manifest";
matchPage("/models/train")          // {workspace:"models", tab:"train", base:"/models"}
isPagePath("/ensemble/members.json")  // false (data URL sharing an old page prefix)
redirectTarget("/config", "?x=1")     // "/system/config?x=1"
redirectTarget("/ensemble/starless/curves", "?layout=time")   // "/runs/history?step=ensemble_train"
redirectTarget("/app/ensemble")      // "/models/universal" (the /app prefix and the old path, one hop)
redirectTarget("/models/starfull/train", "?mode=fork")  // "/models/train?mode=fork"
redirectTarget("/app//evil.example")  // "/evil.example" (never protocol-relative)
```

The manifest file is `euclid_polish_lab/web/spa_routes.json`. `manifest.test.ts` mirrors `tests/test_spa_routes.py`, so Flask and the SPA agree on
what counts as a page. The router (`app/routes.ts`, §10.1), the rail, the breadcrumbs, the palette
and `document.title` are all built from `MANIFEST` + `app/nav.ts`.

Redirects are query-aware. `redirectRules` are tried first, in
order, first match wins: `from` is a path pattern (`:name` binds one segment, restricted by
`params`), `query` requires keys (`"*"`, a value or a list of values), and the target query is the
original pairs after `drop`, `rename`, `map`, `prefix` and `set`, form-encoded exactly like
`URLSearchParams`. Then the exact-path `redirects` map (query appended untouched). An old URL
under `/app/` resolves once more after the prefix goes, so it lands in one hop. A target is never
itself a redirect, and never carries a `#fragment` (the server cannot see one): a section is a
query key (`?section=census`). `euclid_polish_lab/web/spa_redirect_cases.json` lists every old URL
with its expected target; `manifest.test.ts` and `tests/test_spa_routes.py` both run it, so the
SPA's `<Navigate>` and Flask's 308 give byte-identical targets. Add a case there with every new
rule.

The `/app/<rest>` redirect collapses every leading `/`, `\`, space or control character of
`<rest>` into one `/`, as `spa_routes._same_host_path` does. `//host` and `/\host` are
protocol-relative to a browser, so the target can never leave the host. Use `redirectTarget` for
the client-side `<Navigate replace>`, and do not rebuild the target by hand.

---

## 4. Data layer (C8)

### 4.1 `api/client.ts`

```ts
const data = await apiGet<MembersPayload>("/ensemble/members.json", { signal });
await apiPost("/api/config/save", { knee: 100, skip: null });            // form-encoded; null/undefined dropped
await apiPost("/api/experiments", { tiles, models }, { json: true });   // JSON body
try { … } catch (e) {
  if (e instanceof ApiError) e.status; e.message /* server {error} text */; e.code; e.body;
  if (isFasrcOffline(e)) { /* 503 {code:"fasrc_offline"} (C4) */ }
}
```

- A network failure is an `ApiError` with `status: 0`. An abort is rethrown untouched.
- A 200 that isn't JSON is an `ApiError` (`apiGet`).
- `apiPost` returns a 200 `{error}` body as-is. `useJob` reports it.

### 4.2 `api/query.ts`: `useResource`

```ts
const { data, loading, error, reload, fetching, staleError, updatedAt } =
  useResource<Evals>(url /* null or "" = idle */, [dep1, dep2], { ttl: 60_000, poll: 5_000 });
```

- A falsy URL (`null`, `undefined` or `""`) is idle: no request, `{data: null, loading: false,
  error: null}`. Idle hooks share no cache entry with any URL.
- Offline-first: the client uses `networkMode: "always"` (queries and mutations). Every request
  goes to the local Flask server, so a browser `offline` event (a Wi-Fi drop, which is exactly
  when FASRC disconnects) never pauses fetches, polls or retries.

- The shared TanStack Query cache is keyed by URL. Concurrent requests are deduped and every
  subscriber sees the same result.
- A cached copy is served until `ttl` runs out (default 5 min). After that it revalidates in the
  background while still showing the stale copy.
- A change in `deps` forces a refetch even while the URL is cached and fresh. The old hook
  ignored `deps` here.
- `deps` are compared **by value**, not by identity, so an inline `[{mode}]`,
  `[data?.x ?? []]` or `[asArray(y)]` rebuilt on every render cannot start a refetch loop:
  - primitives compare with `Object.is` (`NaN` equals itself, and `null` → `undefined` counts
    as a change);
  - arrays, plain objects and `Map` values compare element by element, recursively;
  - `Map` keys and `Set` members compare with `has`, and `Date`s compare by time;
  - functions are ignored, because a callback is never a refetch trigger;
  - class instances and typed arrays compare by identity. Keep those stable (`useMemo`), or pass
    the primitive that actually changes (an id, a counter).

  Prefer primitives: a counter bumped after a submit, a mode string or an id. Every refetch
  triggered by `deps` cancels the request in flight and starts a new one.
- `poll` pauses while the tab is hidden and refreshes on return.
- It retries network failures and 5xx up to 2 times. It never retries 4xx, a 501 or a 503
  (the FASRC gate). Each of those is fetched exactly once (tested).
- When the last subscriber of a URL unmounts, its in-flight request is aborted (the fetch
  `signal` fires). Another subscriber still mounted keeps it alive.
- `error` is an `ApiError | null`, and it is set only when there is no data. A failed refresh while data is shown lands in `staleError` instead.
- After a mutation, call `invalidate("/ensemble/")` to refetch every mounted resource under that
  URL prefix. `invalidate()` with no argument refetches everything.
- **Server health** (`serverHealth`, `useServerHealth()` → `{down, lastOkAt, downSince,
  lastError}`): every query outcome in the shared cache feeds one tracker. Any answer the server
  chose to send (a success, a 4xx, a 501, the 503 FASRC gate, and any 5xx whose body is the
  app's JSON — e.g. the deliberate `{ok:false,error}` 502 of a failed SSH/FASRC call, or the JSON
  500 of a crashed route) means it is up; it is `down` after a request got no response at all
  (status 0, after the retries) or when two DIFFERENT resources failed with a body-less
  (non-JSON) 500/502/504 (Vite's dev proxy answers an empty 500 when Flask is gone; one route's
  500 is that route's bug). A `setQueryData` is not an answer. Stale data stays on screen; the top bar
  marks it (§10.2). When the server answers again, every active resource whose refresh failed is
  refetched. `isServerDownError(e)` is the rule; `serverHealth.reset()` for tests.
- `main.tsx` provides `QueryClientProvider`, so components may also call `useQuery` directly with
  `queryClient`.

### 4.3 `api/jobs.ts`: local and SLURM jobs (C2)

```ts
const score = useJob("universal:score");          // key optional: re-attach after navigation
score.run("/ensemble/universal/score", { force: 1 }, { onDone: (j) => j.status === "done" && invalidate("/ensemble/") });
<JobProgress job={ev.job} error={ev.error} />       // from "../ui" (Cancel button for cancellable jobs)
ev.busy; ev.reset(); await ev.cancel();

const feed = useJobsFeed();   // {jobs, running, slurm, cli, squeueError, slurmQueue, fasrcOffline, runningCount, …}
await cancelJob(id);          // {ok} | {ok:false, error}; the job becomes "cancelled" at its next tick
await cancelSlurmJob(jobid);  // POST /api/fasrc/cancel; {ok} | {ok:false, error} (a body refusal or the C4 503)
const score = useTrackedJob("universal: score");   // attach by label (feed-based, no idle poller)
```

- `run` POSTs a form. A `{job_id}` reply is polled at `/api/jobs/<id>` with a 0.5 → 2 s backoff
  until it ends (skipped while the tab is hidden), and `onDone` fires once. A non-job reply
  calls `onDone` at once.
- Every started job is registered in `useJobsStore` (`started`), so it stays in the job tray
  after navigating away.
- The feed runs one shared poll per source:
  - local `/api/jobs?summary=1`: every 2 s while anything runs, 15 s when idle;
  - SLURM `/api/fasrc/current-submission`: every 10 s while a job is live, 30 s when idle,
    60 s while FASRC is offline;
  - `squeue` `/api/fasrc/queue`, only while connected: every 20 s. `cli` holds the jobs it lists and
    the console does not know (`api/squeue.ts`); Home, the tray and Runs › Live show them, and while
    `squeue` fails (`squeueError`) they say that jobs submitted from a shell are unknown.

  All pause while the tab is hidden. The cadences are in `JOBS_FEED_TIMING`.
- FASRC offline (C4) shows up as `fasrcOffline: true` with an empty `slurm` list. It is not an
  error.
- SLURM rows come from `live` (C5) when present, else from the single `current.job`.
- The store merges snapshots, with three guarantees: a summary never erases a known log, a late
  "running" snapshot never regresses a finished job, and it never withdraws a cancel request
  (the server's flag is one-way, so a snapshot without it was read before the cancel landed).

### 4.4 Endpoint modules

Each workspace types the endpoints it reads in its own `api.ts` (`workspaces/models/api.ts`,
`workspaces/runs/api.ts`, …); `api/` holds only the shared client, query layer and jobs feed.

---

## 5. Stores (`state/`)

Every store is zustand v5. The persisted ones use `safeJSONStorage`, so a storage failure never
breaks the UI; they sanitise on load.

### 5.1 Display settings (C7): `state/display.ts`

```ts
const { color, stretch, groups, colormap, set, setGroup, reset } = useDisplay();
useDisplay.getState().set({ color: "lupton", invert: true });
useDisplay.getState().setGroup("euclid", { knee: 250 });            // knee in e⁻
const effective = mergeDisplay(useDisplay.getState(), viewerOverride); // per-viewer override (linked:false)
transferFor(effective, "jwst");                                    // {knee, gain, black}, falls back to "default"
```

- The types are exactly those of C7: `ColorMode`, `Stretch`, `Colormap`, `TransferGroup`,
  `DisplaySettings`.
- Defaults:
  - `color`: `VIS`
  - `rgb`: `[H_E, J_E, VIS]`
  - `stretch`: **`asinh-abs`** (the locked default)
  - `groups`: `default`, `euclid` and `jwst`, each `{knee: 100, gain: 1, black: 0}`
  - `colormap`: `gray`
  - `residualColormap`: `rdbu`
  - `invert`: `false`
  - `nanColor`: `#404040` (neutral dark gray; a saved state before v3 that holds the default of its version,
    `#ff00ff` or `#5b6475`, gets it too)
  - `matchSurfaceBrightness`: `null` (not chosen: e⁻ tiers are scaled by (ref / pixscale)² before the stretch
    on real sky, `meta.real_sky`, and not elsewhere; a state before v4 that holds `false` becomes `null`)
  - `linked`: `true`
  - `wheel`: `zoom-when-focused`
- It persists to `"ep-display"`. The option lists are exported as `COLOR_MODES`, `STRETCHES`,
  `COLORMAPS` and `WHEEL_MODES`.
- `DEFAULT_DISPLAY` is deeply frozen (the groups record, each group and the `rgb` tuple), so a
  stray write throws instead of changing every later `reset()`. `reset()` and
  `sanitizeDisplay()` return fresh, editable copies.
- On load the saved value is sanitised field by field; with nothing saved the store keeps its
  initial (default) state.

### 5.2 Prefs: `state/prefs.ts`

```ts
const theme = useResolvedTheme();                 // "light" | "dark" (follows "system" + OS changes)
usePrefs.getState().setTheme("system");            // "light" | "dark" | "system"
usePrefs.getState().set({ accent: "teal", density: "compact" });
usePrefs.getState().toggleTheme(); usePrefs.getState().toggleRail();
```

- It persists to `"ep-prefs"`. When nothing is saved yet, the store starts from the earlier
  `"ep-theme"` key (`light` | `dark`), the same value the `index.html` pre-paint script applies,
  so there is no flash (tested at store level, through a fresh module load). Saved prefs win
  over it.
- `bindPrefsToDocument()` runs once in `main.tsx`. It writes these attributes to `<html>`:
  - `data-theme`: the resolved theme;
  - `data-theme-pref`;
  - `data-accent`: one of `blue`, `violet`, `teal`, `amber`, `rose`;
  - `data-density`: `comfortable` or `compact`.
- The pre-paint script in `index.html` applies the same attributes before first paint.
  `state/prePaint.test.ts` runs that script against seeded storage and a stubbed
  `prefers-color-scheme`, then checks it writes exactly what `bindPrefsToDocument()` writes
  after a fresh start from the same storage. The cases cover every theme, accent and density,
  invalid and corrupt values, the `"ep-theme"` key and throwing storage or `matchMedia`. Adding a
  preset to `ACCENTS` without updating the script's regex fails that test.
- The fields are `inspectorWidth` (clamped to 260–1200 px, default 380) and `railCollapsed`.

### 5.3 Inspector state: `state/inspector.ts`

```ts
useInspector.getState().show({ kind: "member", id: "member_196" });  // opens; pushes history
useInspector.getState().goBack(); goForward(); hide(); clear(); togglePin();
parseInspectParam("tile:nexus/123")  // {kind:"tile", id:"nexus/123"} (splits at the first colon)
formatInspectParam({ kind, id })     // "kind:id" for ?inspect=
```

This module is state only: the current target, the open flag, back/forward history (capped at 50)
and pins (persisted to `"ep-inspector"`). The kind → component registry, the `?inspect=` URL sync
and the panel itself are in `app/inspector.ts` / `app/InspectorPanel.tsx` (§10.4).

The store is the source of truth, and some callers write it directly (`DataTable`'s `inspect`
prop calls `useInspector.getState().show(target)`). The shell's `?inspect=` sync runs both ways,
so a row opened that way is shareable and survives a reload.

### 5.4 Selection: `state/selection.ts`

```ts
const ids = useSelected("member");
useSelection.getState().toggle("member", "member_196");
useSelection.getState().select("tile", ["nexus/1", "nexus/2"]);  // add / remove / clear(scope?)
```

- Each scope holds an ordered, de-duplicated id list (`member`, `tile`, `star`, …). The ids are
  the same ones the inspector uses.
- The lists are `readonly string[]` and are frozen at runtime. Copy a list (`[...ids]`) before
  editing it, and write changes back through the actions.
- It is session-only: nothing is persisted.

---

## 6. URL state: `hooks/useUrlState.ts`

```ts
const [tab, setTab] = useUrlState("tab", "overview");
const [i, setI] = useUrlState("v.main.i", 0);                    // number codec
const [tiers, setTiers] = useUrlState<string[]>("tiers", ["lr", "sr"]); // comma list
const [box, setBox] = useUrlState("box", { x: 0, y: 0 });         // JSON codec
useUrlState("k", def, { parse, serialize, replace: false });     // custom codec / push history
```

- The codec is inferred from the default value.
- A value equal to the default is removed from the URL.
- Unparseable values read as the default.
- Writing the value the hook already reads does nothing, and in push mode it adds no duplicate
  history entry. "The value it reads" is compared by serialization, so this also covers an
  explicit default such as `?a=0`, an unparseable param that reads as the default, and a
  non-canonical spelling such as `t=lr,sr`. A real change still writes.
- Several setters called in one tick are coalesced. Each setter builds on the search the
  previous one wrote, and the tick records **at most one** new history entry. One Back undoes
  the whole tick, **whatever order the setters ran in**:
  - With only replace-mode setters (the default), the tick edits the current entry in place
    and keeps its history `state`.
  - With a push-mode (`replace: false`) setter, all of the tick's changes land in one pushed
    entry. The first push-mode setter restores the original entry, undoing earlier in-place
    writes of the tick, and then pushes. Later setters in the tick replace the pushed entry.

  This holds under `BrowserRouter`/`MemoryRouter` and under a data router
  (`createBrowserRouter`) without loaders. Both orders are tested under both routers.
- Other params keep their exact spelling. Only the key's own segment is rewritten, so
  `?inspect=member:m_1` is never re-encoded to `member%3Am_1`. The key keeps its position,
  duplicates of it collapse into one, and the hash is kept.
- A setter builds on the router's **latest** location (a data router's committed state, else
  the history's), not the one its component last rendered: setters called from different
  macrotasks before React re-renders (two viewers answering their fetches, the `?inspect=`
  sync) merge instead of dropping each other's params. A setter whose page the router has
  already left writes nothing.

Keyboard shortcuts: `hooks/useShortcut.ts` (§10.3).

---

## 7. Formatting and ticks

### 7.1 `format.ts`

Every formatter returns `"—"` for null, NaN or ±∞. The output is locale-independent.

| Function | Example |
|---|---|
| `formatNumber` | `formatNumber(3.14159, {digits: 2})` → `"3.14"`, `formatNumber(2.5e-5)` → `"2.5e-5"`, `{signed, unit}` |
| `formatCount` | `43401` → `"43,401"` |
| `formatApprox` | `403069.7` → `"≈403k"`, `16.6e6` → `"≈16.6M"` (expected or modeled counts, ≈3 significant figures) |
| `formatPercent` | `0.1234` → `"12.3%"` |
| `formatSI` | `(2.5e6, {unit: "e⁻"})` → `"2.5 Me⁻"` |
| `formatBytes` | `1536` → `"1.5 KiB"` (binary units) |
| `formatDuration` | `185` → `"3m 05s"` |
| `formatMagnitude` | `(19.234, {sigma: 0.05})` → `"19.23 ± 0.05"` |
| `superscript`, `formatPow10` | `-3` → `"10⁻³"` |
| `formatRA` | hours: `"17h49m41.50s"`, or `{style: "colon"}` |
| `formatDec` | always signed: `"+64°53′14.3″"` |
| `formatDeg` | decimal degrees |
| `formatRaDec` | `mode`: `sexagesimal`, `degrees` or `both` |
| `parseSkyCoord(text)` | degrees or sexagesimal "RA Dec" → `{ra, dec}` degrees, or null |
| `formatDate`, `formatDateTime`, `formatRelative`, `parseTimestamp` | accept epoch s, epoch ms, ISO or `Date`; `{utc}` |

### 7.2 `ticks.ts`

Every generator returns `Tick[] = {v, label}`, the shape `Plot` takes.

| Function | Gives |
|---|---|
| `linearTicks([lo, hi], {count})`, `linearTickValues`, `niceStep`, `formatTick` | linear ticks on a 1-2-5 step |
| `fitLinearTicks([lo, hi], {min, max, format})` | a chart's automatic axis: 4–6 ticks (3 or 7 when no nice step lands there) on a 1-2-2.5-5 step, 2.5 only when it is the one that fits |
| `logTicks([lo, hi], {space: "value"\|"log10", maxTicks})` | 1-2-5 mantissas over a few decades, decades over wide ranges |
| `decadeTicks` | integer decades labeled 10ⁿ |
| `magnitudeTicks([lo, hi], {invert})` | whole, half or tenth magnitudes |
| `extent`, `paddedDomain(values, {pad, minSpan, includeZero})`, `unionDomain` | domains |

`space: "log10"` is for axes whose data were already transformed with log10: the positions are
exponents and the labels are physical values.

Pathological domains never hang and never give NaN or ±∞ positions. This covers spans that
overflow to ∞, subnormal spans, steps that overflow, offsets past 2⁵³ steps, and a
non-positive or fractional `decadeTicks` `step`. Every generator loops over a bounded counter
capped at `MAX_TICKS` (1000). When the arithmetic breaks down, it falls back to the domain's
end points. `magnitudeTicks` switches to a nice step when the span is beyond 10-mag steps.
`paddedDomain` stays finite.

---

## 8. Theme tokens: `theme/tokens.css`

The contract is enforced by `theme/tokens.test.ts`. It covers:

- surfaces (`--bg-0/1`, `--surface-1/2/3`, `--border*`, `--overlay`, `--tooltip-*`,
  `--scroll-shade` — a table's "more columns this way" edge, a darkening in both themes, never
  mixed from `--text`, which would be a light haze in dark), and two
  theme-independent ones that are the same in dark: `--paper` (the white inset of a
  server-rendered matplotlib PNG) and `--image-ink` (the neutral near-black behind an astronomy
  image, e.g. a thumbnail's letterbox);
- ink (`--text`, `--text-dim`, `--text-faint`);
- accent;
- status (`--good/--warn/--bad/--info` + `-soft`);
- chart series (`--series-*`), categorical (`--cat-0…7`), losses (`--loss-l1/l2/l3/mse`) and
  **bands** (`--band-vis/-y/-j/-h`);
- type (`--fs-2xs…3xl`, `--lh-*`, `--fw-*`, `--font-sans/mono`);
- space (`--s1…s8`) and radius (`--r-*`);
- shadows (`--shadow-1…3`) and focus (`--ring`);
- z-index (`--z-*`) and motion (`--dur-*`, `--ease-*`; zeroed under reduced motion);
- layout (`--rail-w*`, `--topbar-h`, `--inspector-w`, `--ctl-h`, `--row-h`, `--card-pad`).

The theme selectors:

- Light is `:root` (the default). Dark is `:root[data-theme="dark"]`.
- Accent presets use `[data-accent]`. Compact density uses `[data-density="compact"]`.

The test also enforces WCAG AA (≥ 4.5:1) in both themes:

- `--text`, `--text-dim` and `--text-faint` on `--surface-1/-2/-3` and `--bg-0/-1`;
- `--good`, `--warn`, `--bad` and `--info`:
  - as text on every opaque surface (`--surface-1/-2/-3`, `--bg-0/-1`);
  - on their `-soft` tint over each of those surfaces. This covers badges on cards, on the
    rail (`--bg-1`) and on inputs or active rows (`--surface-3`). The tightest pairing is the
    tint over `--surface-3`, at 4.65–4.89;
- `--accent`, for the default blue and for every `[data-accent]` preset:
  - as text on every opaque surface (`--surface-1/-2/-3`, `--bg-0/-1`);
  - with `--accent-press`, on the `--accent-soft` tint over `--surface-1/-2` and `--bg-0/-1`
    (the selected chip, tab or rail item);
- `--on-accent` on a filled `--accent`.

Keyboard focus shows a `--ring` box-shadow. Box-shadows are not painted in forced-colors mode
(Windows High Contrast), so `base.css` also sets a transparent outline, which forced colors
repaint. A `@media (forced-colors: active)` rule then forces a `CanvasText` outline on every
`:focus-visible`, including components that set `outline: none`.

A second test fails when any `var(--x)` used in `src` has no definition (variables that Radix
sets at runtime, `--radix-*`, are exempt).

`theme/chrome.test.ts` checks the kit's own stylesheets (`ui/*.css`, `charts/*.css`,
`app/*.css`, `theme/base.css`):

- no raw color (hex, `rgb()`, `hsl()`): every color is a token;
- no `text-transform` (labels are sentence case as authored — ALL-CAPS turned "σ" into "Σ") and
  no letter-spaced eyebrow (`--ls-eyebrow` stays defined only for old workspace CSS);
- table headers, field labels, segmented choices, badges, tabs, chips and menu labels use
  `--font-sans`; the statistics styles (`ui/facts.css`: summary line, facts titles, labels and
  values) use the body face with tabular numerals, and a fact's value never wraps apart from its
  unit; numeric table cells stay tabular mono (they are data). Names that older CSS
used without defining (`--line`, `--muted`, `--mono`, `--panel`, `--bg`, `--surface`, …) are
aliases now. The `.muted` class is defined in `base.css`.

To read a token in canvas code, use the `colors.ts` readers (`C.main`, `categorical(i)`,
`LOSS_COLOR.l1`, `bandColor("VIS")`, `statusColor("bad")` — the last only for a mark that means
the state, e.g. an out-of-memory run, with a marker shape and a legend label beside it). To redraw on a theme flip, add `useResolvedTheme()` to the
figure's dependencies. A theme or accent flip also re-renders the active workspace tab and the
inspector content (`useTokenRerender`, §11.1), so a token read during render (`color: C.muted`
in JSX) picks up the new theme; memoized values and effects still need the dependency.

---

## 9. UI kit v2, DataTable and charts

Import everything from `"../ui"` (the barrel `ui/index.tsx`; it also loads the kit CSS) and
charts from `"../charts/Plot"`. Never import a part module (`ui/controls`, …) directly.

The C8 names are all exported: `Button, IconButton, Tooltip, Popover, Dialog, confirm, Menu,
ContextMenu, Tabs, Segmented, Switch, Checkbox, Slider, RangeSlider, NumberField, Input, Select,
Field, Card, CardHead, CardBody, Section, Badge, Chip, DefList, Callout, EmptyState,
Skeleton, ProgressBar, LogView, JsonTree, CopyButton, Kbd, DataTable, toast`, plus the statistics
components `SummaryLine` (+ `Num`), `FactsList` (+ type `Fact`), `Caption` and `Details` (§9.2
*Statistics*). The small parts are `Page, Empty,
Spinner, Table`/`Column`, `LogTail, Gallery, PngFigure, Textarea` and `JobProgress`. `Toolbar` (+ `ToolbarGroup`, `ToolbarText`, `ToolbarSpacer`,
`ToolbarSeparator`) is below. Extras: `MultiSelect`, `Toaster`,
`UiProvider`, `ConfirmHost`, `TooltipProvider`, `DialogClose`, `PopoverClose`, `Icon`,
`copyText`, `downloadText`, `downloadBlob`, `safeFileName`, `cx`, `useFieldAria`.

Conventions for every component:

- Change handlers take the value, not the DOM event: `onChange(value)`.
- Buttons are `type="button"` unless you pass `type="submit"`.
- Every control forwards its `ref` and accepts `aria-label`, so it can be a Tooltip or Popover
  trigger.
- Focus shows the shared `--ring`. Colors come from tokens only.
- `tone` is one of `neutral | good | warn | bad | info | accent`.
- Labels (field and fact labels, table headers, segmented choices, badges, tabs, chips, menu
  labels, eyebrows) are drawn in the UI face (`--font-sans`) exactly as authored: no
  `text-transform`, no letter-spacing. Write them in sentence case ("Holes >100σ", "HR").
  Statistics in prose and facts lists use the body face with tabular numerals; data values in
  numeric table cells, readouts and chart ticks stay tabular mono.
- Headings: the page's one h1 is the workspace's visually hidden heading (`<Workspace>`, §11);
  a `CardHead` title is an h2, a `Section` title an h3 (a collapsible one wraps its toggle in the
  h3). Each keeps its own look.

### 9.1 Hosts: `UiProvider`

`main.tsx` wraps the app in `<UiProvider>`. It mounts three things: the shared tooltip
provider, the toast stack (`<Toaster/>`, which follows the resolved theme) and the `confirm()`
dialog host. Components also work without it:

- A `Tooltip` outside the provider brings its own provider.
- The first `confirm()` with no host mounts one into `document.body`.

Tests can therefore render a component alone.

**Placement.** `UiProvider` is mounted exactly once, by the shell (`app/Shell.tsx`), INSIDE the
data router's root layout route and inside `<QueryClientProvider>` (main.tsx), so toast, confirm
and tooltip content can use a router `<Link>`, `useNavigate` or a query hook (e.g. the job toasts'
"Log" action opens the inspector). Never mount a second one, and never wrap `<RouterProvider>` in
it. The automatic `confirm()` host (no `UiProvider` mounted:
tests, isolated widgets) is a separate React root with no app context, so keep `confirm()` titles
and messages context-free (text and plain elements), and prefer callbacks to context in toast
content.

### 9.2 Components

**Actions**

```tsx
<Button variant="primary" icon="download" loading={job.busy} onClick={run}>Evaluate</Button>
<Button href="/api/x.csv" download size="sm">CSV</Button>             // an <a> with button styles (external / download)
<Button asChild variant="ghost" icon="globe"><Link to="/sky">Open sky</Link></Button> // router link, icon inside
<IconButton icon="reset" label="Reset zoom" onClick={reset} />         // label = aria-label + tooltip
<IconButton icon="columns" label="Columns" pressed={open} />           // aria-pressed toggle
```

- `Button` variants are `default`, `primary`, `ghost`, `subtle` and `danger`; sizes are `sm`,
  `md` and `lg`.
- `loading` shows a spinner, sets `aria-busy` and ignores clicks, in all three modes (a
  `<button>`, `href` → `<a>`, `asChild`). With `asChild` the guard also blocks a `<Link>`'s
  navigation.
- The `ref` points at the rendered element (the `<a>` or the child in the link modes). Other
  props (`data-*`, `aria-*`, handlers) are forwarded in every mode; `href` mode drops the
  button-only attributes (`type`, `form*`, `name`, `value`).
- `icon` and `iconRight` take an `IconName` or any node. With `asChild` they (and the loading
  spinner) are drawn inside the child, around its own content (`.ui-btn__label`); without an
  icon or spinner the child renders as authored.
- Icons come from `ui/icons.tsx` (inline SVG, `currentColor`). Add a path there when you need a
  new glyph.

**Overlays** (Radix; portalled; Escape closes; focus is trapped and then restored)

```tsx
<Tooltip content="Knee-integrated PSNR"><span tabIndex={0}>ΣPSNR</span></Tooltip>
<Popover trigger={<Button size="sm">Filters</Button>} label="Filters">…</Popover>
<Dialog open={open} onOpenChange={setOpen} title="Compare models" description="…" size="lg"
  footer={<><Button variant="ghost" onClick={close}>Cancel</Button><Button variant="primary">Fit</Button></>}>
  …body…
</Dialog>
<Menu label="Model actions" trigger={<IconButton icon="more" label="Actions" />} items={[
  { label: "Continue", shortcut: "C", onSelect: cont },
  { type: "checkbox", label: "Show archived", checked, onCheckedChange: setChecked },
  { type: "separator" },
  { type: "sub", label: "Fork", items: [...] },
  { label: "Archive", tone: "danger", onSelect: archive },
]} />
<ContextMenu items={[{ label: "Copy coordinates", onSelect: copy }]}><div>…target…</div></ContextMenu>
```

Opening a `Popover` focuses the panel itself (a panel that starts with a text field, the
field), so a first icon button never opens its tooltip and one Escape closes the panel.

**Fields.** An editable `.ui-input` / `.ui-select` / `.ui-textarea` sits on `--surface-1` with a
`--border-field` edge (3:1); the grey `--surface-3` fill means disabled.

A `Tooltip` or `Popover` trigger must be ONE element that forwards refs. Kit controls and DOM
elements do. `Dialog` takes `trigger` for uncontrolled use.

**`confirm()` replaces `window.confirm`**

```ts
if (!(await confirm({ title: "Archive 3 models?", message: "They move to tracking.",
                      tone: "danger", confirmLabel: "Archive" }))) return;
await confirm("Push to origin?");                                      // string shorthand
await confirm({ title: "Sync with --delete-after?", requireText: "sync" }); // type-to-confirm
```

- It resolves `true` on confirm and `false` on Cancel, Escape or a click outside.
- Concurrent requests queue and are shown one at a time.
- `tone: "danger"` focuses Cancel first; otherwise Confirm has the initial focus.
- The dialog is a `role="alertdialog"`; `message` is its accessible description
  (`aria-describedby`), so the question and its consequence are announced together.
- `resetConfirm()` cancels everything pending (use it in test teardown).

`Dialog` takes `role="alertdialog"` too, and renders `description` as the accessible
description (a `<div>`, so rich content nests validly).

**Toasts**

```ts
toast("Saved"); toast.success("Evaluation finished"); toast.error(err.message);
toast.warning("Stale"); toast.info("FYI"); toast.promise(p, { loading: "…", success: "done", error: "failed" });
```

**Form controls**

```tsx
<Field label="Knee" hint="Asinh knee in e⁻ (popover)" description="0.1–1e4" error={err}>
  <Input value={q} onChange={setQ} icon="search" clearable onEnter={submit} />
</Field>
<NumberField label="Stars" value={n} onChange={setN} min={1} unit="rows" hint="per tile" />  // onChange gets the raw string
<Select value={loss} onChange={setLoss} options={[{ value: "l1", label: "L1" }]} />  // native <select>
<Select searchable value={model} onChange={setModel} options={models} />        // filterable list
<MultiSelect value={bands} onChange={setBands} options={BANDS} />                  // searchable checklist
<Checkbox checked={on} onChange={setOn} indeterminate={some}>Include training</Checkbox>
<Switch checked={linked} onChange={setLinked}>Link viewers</Switch>
<Segmented value={axis} onChange={setAxis} aria-label="X axis" options={[{ value: "steps", label: "Steps" }, …]} />
<Slider value={knee} onChange={setKnee} onCommit={save} min={0.1} max={1e4} scale="log" showValue />
<RangeSlider value={[lo, hi]} onChange={setRange} min={14} max={26} step={0.1} />
```

- `Field` renders `<span class="ui-field">` holding a `<label class="ui-field__main">` (the
  label text and the control) and, below it, the `description` and the `error`. The label
  wraps the control, so any child is associated with it, raw elements too. The `hint` "?"
  opens a popover and does not toggle the control. `inline` puts the label beside the control.
- `description` (inline help) and `error` sit OUTSIDE the label, so they are never part of the
  control's accessible name. They are its description (`aria-describedby`: the caller's own
  ids first, then the description, then the error), and `error` also sets `aria-invalid`. Kit
  `Input`, `Textarea`, `Select`, `MultiSelect` and `NumberField` read this from context. A
  single raw `<input>`, `<select>` or `<textarea>` child is wired directly. A custom control
  spreads `useFieldAria(ownDescribedBy?, ownInvalid?)` (from the barrel) onto its focusable
  element. `Popover` and `Dialog` content resets the context, so a control inside an overlay
  opened from a Field is not described by that Field's error. The error is `role="alert"`.
  The markup inside the label never depends on `error`, so an error appearing while the user
  types does not remount (or blur) the control.
- `NumberField`'s `hint` is the `description` of its Field.
- `Select` shows an unknown current value as a disabled option (`placeholder` or the value),
  rather than silently showing the first option.
- A searchable `Select` or a `MultiSelect` is a button named "label + current value"
  (`aria-labelledby` over the label and the value text, e.g. "Model Universal 279"), so the
  value is announced. The label is its `aria-label`, or the surrounding `Field`'s label. A
  plain `aria-label` or `<label>` alone would replace the button's text.
- On a log `Slider`, `min` and `max` must be > 0 and differ. The track has 1000 steps, and
  values snap to 3 significant digits. A range log cannot map (e.g. from data) falls back to a
  linear track with one `console.warn` instead of crashing the page. The pure mapping is
  `effectiveScale` / `toSliderPos` / `fromSliderPos` (`ui/scale.ts`).
- `Tabs` comes in two modes:
  - with `onChange`, ARIA tabs (arrow keys; pass the active panel as `children` to link it —
    without `children` the tabs carry no `aria-controls`, so nothing points at a missing panel);
  - with `to` on the items, a `<nav>` of router links with `aria-current="page"`, for
    router-linked tabs.

  Both modes take `variant="pill" | "line"` and a `badge` per tab.

**Display**

```tsx
<Card><CardHead eyebrow="Models" title="Universal" sub="3 models" right={<Button>…</Button>} /><CardBody>…</CardBody></Card>   // title: h2
<Section title="Calibration" sub="z-pdf" collapsible defaultOpen={false}>…</Section>
<Badge tone="good" dot>current</Badge>   <Chip on={shown} dot={color} onClick={toggle}>mean</Chip>
<DefList items={[["loss", "l1"], cond && ["knee", "100"]]} />            // falsy rows are skipped
<Callout tone="warn" title="Stale" action={<Button size="sm">Refresh</Button>}>…</Callout>
<EmptyState icon="table" title="No experiments yet" action={<Button>Run one</Button>}>Pick tiles…</EmptyState>
<Skeleton lines={3} />  <Spinner label="Loading models" />  <ProgressBar value={3} max={10} label="3/10" />
<Kbd keys="mod+k" />  <CopyButton value={() => `${ra} ${dec}`} label="Copy coordinates" />
<LogView text={job.log} title="evaluate" exportName="evaluate" />       // search, follow, wrap, copy, download
<JsonTree data={origin} expandDepth={1} />                              // collapsible, paged, copy value/path
<JobProgress job={ev.job} error={ev.error} />                           // + Cancel when job.cancellable
```

- `Segmented` shows each option's label as written (no lowercasing: an "HR" choice reads "HR").
- `Callout` with tone `bad` or `warn` has `role="alert"`; the other tones are a polite status.
  Its action (and dismiss button) move below the text when the text would get under 220 px.
  `dense` makes it a compact one-line strip (~32 px with `size="sm"` buttons), the shell's
  notice strip (§10.2).
- A collapsible `Section` does not render its body while closed (its children do no work), so
  the toggle has `aria-controls` only while open.
- `JsonTree` is nested plain lists of disclosure buttons (`aria-expanded`, `aria-controls` while
  open): Tab + Enter/Space. It deliberately has no ARIA `tree` roles, which would promise
  arrow-key navigation.
- `ProgressBar` is a real `role="progressbar"`. `value={null}` makes it indeterminate.
- `LogView` search is case-insensitive:
  - Enter / Shift+Enter step through the matches;
  - "only matching lines" filters the log.

  Follow keeps the view at the end while you are at the end. Scrolling up pauses it, and "Jump
  to end" resumes it.
- `LogTail` is the same follow logic with no toolbar.

**Statistics: readable, informative, nothing useless** (`ui/facts.tsx`)

The user's rule: *"Make it in a format that is readable and informative. Do not show useless
numbers, but show all the necessary information in an accessible and nice way."* There are no
stat tiles: no `Stat`, `StatStrip` or `Kpi`, and no page-local tile grid (`src/ui/noCards.test.ts`
fails on any tile element or `ui-stat` / `ui-kpi` / `rl-stats` / `ens-kpis` / `ops-kpis` class outside tests).
A page presents its numbers like this:

1. **Summary line.** Where a page has an answer, one body-size `SummaryLine` above the primary
   figure states it as a comparison with units and a reference (synthetic vs prior or Q1, one model vs
   production, SR vs LR). Key numbers are wrapped in `Num` (bold, tabular); the delta is
   `tone="warn"` when outside tolerance. At most one per page.
2. **Facts list.** The necessary supporting numbers stay VISIBLE in a `FactsList`: label left,
   value + unit right, one row each, grouped under a plain `title` ("Sample", "Fit",
   "Coverage"). The Q1 area, the matched-star count and the fit window live here, never in a
   collapsed block.
3. **Comparison table.** When two or more things are compared (models, samples, bands), use a
   small `Table` / `DataTable`: the reference row first, numbers right-aligned (`numeric`), the
   unit in the column header, not in every cell.
4. **Counts on the controls that use them.** Sample sizes go in legend labels, chip counts and
   segmented options, each count once per screen.
5. **Captions.** Normalization area, release, retrieval date, model version: one muted
   `Caption` under the figure it qualifies.
6. **Details.** Only provenance-level numbers (fingerprints, hashes, bin counts, tree counts,
   query configuration, bytes) are collapsed in `Details`. A necessary number never hides there.
7. **Status.** A badge appears only on a problem; the OK state is one quiet line or nothing.
   Progress counters appear only inside a running job (`JobProgress`).
8. **Rounding.** Counts are integers (`formatCount`); expected or modeled counts ≈3 significant
   figures (`formatApprox`: "≈403k", never "403,069.7"); slopes and scatters 2 significant
   figures in prose; dB 2 decimals; one unit per quantity everywhere (the Q1 deep-field area is
   63.1 deg² on every page).
9. **Numbers about an image** stay in the viewer readout.
10. **Delete** a number only when it is useless: false precision, a duplicate of a number beside
    it, a hard-coded constant, an implementation detail, or a physically meaningless quantity.

```tsx
<SummaryLine>
  Generated <Num>5.03</Num> vs prior <Num>5.08</Num> arcmin⁻² (<Num tone="warn">−1%</Num>)
</SummaryLine>
<FactsList title="Sample" facts={[
  { label: "Q1 area", value: "63.1", unit: "deg²" },
  { label: "Matched stars", value: formatCount(n), hint: "Gaia × Euclid in the fixed fields" },
  fit && { label: "Fit window", value: "17–23.5", unit: "VIS mag", tone: fit.ok ? undefined : "warn" },
]} />                                                                   // falsy rows are skipped
<Caption>NOISE_MODEL v5 · Q1_R1 · retrieved 2026-09-19</Caption>
<Details summary="Query configuration">…fingerprint, bins, bytes…</Details>
```

- `SummaryLine({children, className})` is a `<p>` at body size (max 80ch). `Num({children,
  tone})` is a `<strong>` with tabular numerals that never wraps; `tone` other than `neutral`
  sets `data-tone` and colors it.
- `FactsList({title, facts, className})` renders a `<section>` with an optional h3 `title` and a
  `<dl>`; each `Fact` (`{label, value, unit?, hint?, tone?}`) is one `role="group"` row. The
  value and unit never wrap apart (on a row too narrow for both the value drops to its own
  right-aligned line). A `hint` makes the label a focusable tooltip trigger (dotted underline);
  a `tone` colors the value. Falsy entries are skipped, and a list with no rows renders nothing.
  Rows flow into as many ~16rem columns as fit.
- `Caption({children, className})` is one muted `<p>` at `--fs-xs`.
- `Details({summary, children, className})` is a closed native `<details>`: provenance only.

**Toolbar** (a tab's control bar: a calm rounded strip at the top of the page that scrolls away with it and
wraps onto more lines when narrow; never sticky)

```tsx
<Toolbar label="Curves controls">                       // role=toolbar, named
  <ToolbarGroup label="Show"><Segmented … /></ToolbarGroup> // role=group, named by its visible label
  <ToolbarSeparator />                                   // thin vertical rule
  <ToolbarGroup label="Smooth" hideLabel><Select … /></ToolbarGroup>  // label for screen readers only
  <ToolbarSpacer />                                      // pushes the rest right
  <ToolbarText>3 models</ToolbarText>                   // dim free text
</Toolbar>
<Toolbar label="Filters" plain>…</Toolbar>                 // no box (a bar inside a card)
```

Page teams adopt it in place of their own bar CSS; labels are sentence case as authored.

### 9.3 `DataTable`

```tsx
const COLUMNS: DataColumn<Model>[] = [                      // define once (module scope or useMemo)
  { id: "name", header: "Model" },
  { id: "psnr", header: "PSNR", numeric: true, cell: (r) => r.psnr?.toFixed(2) ?? "—" },
  { id: "loss", header: "Loss", accessor: (r) => r.origin.loss, cell: (r) => <Badge>{r.origin.loss}</Badge> },
  { id: "seed", header: "Seed", hidden: true },               // off by default, in the Columns menu
  { id: "actions", header: "", sortable: false, filterable: false, csv: false, hideable: false, cell: … },
];
<DataTable rows={models} columns={COLUMNS} rowKey={(r) => r.name} aria-label="Models"
  selectable selected={sel} onSelectedChange={(keys, rows) => setSel(keys)}
  inspect={(r) => ({ kind: "member", id: r.name })}          // row click / Enter → inspector
  exportName="models" urlKey="m" height={520} toolbar={<Button size="sm">Fork</Button>} />
```

**Columns.** A column is identified by `id`. `accessor` defaults to `row[id]` and supplies the
value used for sort, filter, CSV and the default cell. `cell` renders the cell. The other
fields:

- `headerText`: the plain-text name, used in CSV, the filter prefix and ARIA;
- `sortFn`;
- `filterText`;
- `csv`: a function, or `false` to leave the column out;
- `align` or `numeric`;
- `width`: px or any CSS width. Default widths are estimated from the header and the first 200
  rows, so virtual scrolling never reflows the table;
- `minWidth`: the narrowest the column may get — px (the whole column) or `"<n>ch"` (n tabular
  digits of content plus the cell padding), e.g. `minWidth: "19ch"` for "269.27120 +65.09876".
  It floors the estimate and the CSS width (`max(<width>, calc(19ch + 20px))`, `colWidthCss`);
- `priority`: drop order for narrow tables (below). Columns without one never drop;
- `hidden`, `hideable`, `className`.

Headers are labels: the UI face at `--fs-sm`, sentence case as written (no ALL-CAPS mono); an
unsorted header gives the sort arrow's room to its label. Numeric cells stay tabular mono.

**Narrow widths.** When the visible columns need more width than the table has (its box's
`clientWidth`, re-read on resize), columns with a `priority` drop out — the largest number first,
the rightmost on a tie — until the rest fit (`fitColumns`, pure). The column button then reads
"N hidden" (named "Columns: N hidden to fit"), and its menu lists each dropped column unchecked
as "<name> (hidden to fit)"; checking one shows it again (it is kept and no longer counted, so
it is added and the table scrolls sideways rather than pushing other columns out). The CSV still
exports every wanted column, dropped ones included. A table wider than its box shades the edge
that has more (`.ui-dt__frame[data-more-left|right]`, following the scroll), so a sideways
scroll is never hidden (macOS overlay scrollbars). Page teams set `minWidth` / `priority` on
their own columns, e.g. `{ id: "ra", header: "RA, Dec", numeric: true, minWidth: "19ch",
priority: 2 }`, `{ id: "field", header: "Field", priority: 3 }`.

**Sort.** Click a header for asc → desc → none. Shift-click adds a secondary key. The sort is
natural (`member_2` < `member_10`), case-insensitive and stable, and empty values always go
last. Use `sort`/`onSortChange` to control it, or `defaultSort` to start from one.

**Filter.** One search box. Tokens are ANDed:

| Token | Matches |
|---|---|
| `text` | substring in any column |
| `"two words"` | the quoted phrase |
| `-text`, `!text` | rows without the text |
| `-0.3`, `-1e3` | the negative number as text (a `-` before a number is not a negation; use `!0.3`) |
| `col:text` | substring in one column |
| `col=v` | equal (numeric when both sides parse as numbers) |
| `col>n`, `col>=n`, `col<n`, `col<=n` | numeric comparison |

`col` is a column `id`, or its header with spaces removed. An unknown prefix is searched as
plain text. The toolbar shows "n of m rows". Use `filter`/`onFilterChange` to control it, or
`defaultFilter` to start from one.

**Selection** (`selectable`):

- Checkbox click toggles. Shift-click selects or deselects the range from the anchor, in the
  current sorted and filtered order.
- The anchor is the row last clicked or activated (a plain click or Enter, including rows that
  open the inspector or call `onRowClick`), ⌘/Ctrl-clicked, or toggled (checkbox, Space).
  Moving the cursor with the arrow keys alone does not move it.
- A shift range (Shift-click on a row, Shift + navigation keys) is rebuilt from the anchor on
  every move, on top of the selection that existed when the range started: moving back shrinks
  it. Moving the anchor starts a new range, so e.g. click r1, Shift-click r3, click r6,
  Shift-click r8 selects r1–r3 and r6–r8.
- Selected keys whose row has left `rows` (a data refresh) are ignored for the checkboxes and
  the "N selected" count, and dropped from the reported keys on the next change.
- The header checkbox covers the filtered rows and shows the mixed state.
- On a row: ⌘/Ctrl-click toggles, Shift-click extends.
- `onSelectedChange(keys, rows)` lists the keys in view order, then any selected keys that are
  filtered out; `keys` and `rows` always have the same length.
- It is controlled with `selected`, or starts from `defaultSelected`.

**Keyboard** (focus the grid):

| Key | Action |
|---|---|
| ↑ ↓, PageUp, PageDown, Home, End | move the row cursor (`aria-activedescendant`) |
| Shift + those keys | extend the selection |
| Space | toggle the cursor row |
| Enter | activate the cursor row (`onRowClick` / `inspect`) |
| ⌘/Ctrl-A | select all filtered rows |
| Esc | clear the selection |

**Row activation.** A plain click or Enter calls `onRowClick(row, index)`, where `index` is the
row's index in `rows`, and/or opens the inspector with `inspect(row)` (it writes the inspector
store; the shell mirrors it to `?inspect=`, see §5.3). The inspected row is
highlighted (`data-active`); `activeKey` overrides that. With neither prop, a click on a
selectable table toggles the row. Clicks on buttons, links and inputs inside cells never
activate the row.

**Other props:**

- `exportName` adds a CSV button, over the visible columns:
  - with no selection, it exports the filtered, sorted rows shown;
  - with a selection, it exports EVERY selected row (the button reads "CSV (n)" with the same
    n), including selected rows the filter hides, in the current sort order. The tooltip says
    how many of them are hidden.

  The CSV follows RFC 4180, and spreadsheet formulas in text cells are defused. The pure
  function is `toCSV`.
- `urlKey` keeps the filter and sort in the URL as `<key>.q` and `<key>.sort` (`-psnr,name`).
  It needs a router.
- The header is sticky. `height` is the viewport's max-height (default 560). `height="auto"`
  means no inner scroll and no virtualization.
- Rows are virtualized above `virtualize` rows (default 150; `true`/`false` force it). They are
  measured, and `rowHeight` is only the estimate.
- `empty` sets the no-rows message (with no rows the toolbar shows no "0 rows" beside it). A
  filter that matches nothing shows "Clear filter". `loading` shows a skeleton.
- `countText` replaces the toolbar's "N rows": a string for a server-capped list ("showing
  1,000 of 11,345", System › Lineage), `null` when the page's own chips already carry the count
  (Runs › History's Source chips, Notebook › Backups' kind chips). A filter that narrows the
  rows always shows "N of M rows".
- `dense`, `hideToolbar`, `rowClassName`, `caption`, `searchable`, `filterPlaceholder`,
  `columnVisibility`/`onColumnVisibilityChange`.

Memoize `columns`: sorting and filtering re-run when `rows`, `columns`, `sort` or `filter`
change. Rows must be distinct objects, or unique primitives, with unique keys. The pure model
(`parseFilter`, `filterRows`, `sortRows`, `nextSort`, `toCSV`, `rangeKeys`, `estimateWidths`,
`parseSort`/`serializeSort`) is in `ui/tableModel.ts` and unit-tested.

`Table` is for small static tables. Its clickable rows are reachable by
keyboard: Tab, then Enter or Space.

### 9.4 Charts: `Plot`, `Legend`, `useLegend`

What a plot draws comes from `xDomain, yDomain, xScale, xTicks, yTicks, xLabel, yLabel, title,
series, bands, guides, heat, onHeatClick, onPlotClick, highlight, height, aspect`. The rest:

```tsx
<Plot {...drawn}
  yScale="log"                       // log y (domain > 0; non-positive values are gaps)
  tooltip                            // default true: crosshair + nearest series + the lines at that x
  zoom zoomAxes="x"                  // default true / "xy"
  syncKey="train-curves"             // linked crosshair across plots with the same key
  legend="auto" legendToggle         // built-in legend (items or "auto" from named series); click toggles
  exportName="knee-psnr"             // PNG + CSV buttons (top-right, on hover/focus)
  xFormat={(v) => `${v} e⁻`} yFormat={(v) => v.toFixed(2)}
  aria-label="Knee PSNR, VIS"
  view={view} onViewChange={setView} // optional controlled zoom ({x, y} domains or null)
  hidden={hidden} onHiddenChange={setHidden} emphasis={key} />
```

Series take two new optional fields:

- `name`: the tooltip and auto-legend name (default: `label`). `label` is still the in-plot text
  drawn on the line.
- `key`: the visibility group (default `name`, then `label`, then `#index`). Series sharing a
  key toggle together, e.g. the lines of every model under one "models" legend entry.

**Tooltip.** The header is the x value; the rows are the line/histogram series at that x, in
series order, the hovered (nearest) one marked `data-nearest` and bold. With more than 8 visible
lines the rows are the hovered series plus the lines whose value lies nearest the cursor, and a
"+N more" line counts the rest (so hovering one highlighted curve over a cloud of 350 others
still names the mean). A scatter hit shows that point; a heat plot shows the cell count.

Mouse and keyboard controls. A plain wheel scrolls the page: a mouse click on the chart does not
change that, and neither does holding Ctrl/⌘ for a Ctrl-wheel.

`.plot` is `position: relative` (as is the shell's `.stage`): the visually hidden `.sr-only`
summary is absolutely positioned and would otherwise extend the document past the shell.

| Input | Action |
|---|---|
| hover | crosshair and tooltip |
| drag | box-zoom |
| Shift-drag | pan |
| wheel with Ctrl/⌘ held, or while the plot has keyboard focus | zoom about the cursor |
| double-click, `0`, Esc | reset the zoom |
| `+`, `−` (plot focused) | zoom |
| Shift+arrows | pan |
| ← → | step the value readout, announced in a live region (gaps — null, or ≤ 0 on a log axis — are skipped) |
| ↑ ↓ | switch series |

The plot has keyboard focus when it was tabbed to, or when one of its own keys (`+ = − _ 0`,
Esc, the arrows) was pressed on it since the last click. Bare modifiers (Ctrl, ⌘, Shift, Alt)
and keys the plot ignores (Space, PageDown, letters, …) do not count. Ctrl/⌘/Alt key
combinations are left to the browser: Ctrl/⌘ + `=` `−` `0` zoom the page, not the plot.

A click without a drag still fires `onPlotClick` / `onHeatClick`, mapped through the current
zoom and any log axis. Heat plots show the hovered cell's count in the tooltip.

**Ticks.** An axis whose caller passes no ticks (`xTicks` / `yTicks` undefined) gets generated
ticks with their grid lines, labeled by `xFormat` / `yFormat`: 4–6 on a nice linear step
(`fitLinearTicks`), or on a log axis 1-2-5 steps over a few decades and decades beyond (`logTicks`,
at most 6). The count is sized to the plot (`thinnedViewTicks`, pure): generated ticks are thinned
(down to 2) until neighboring x labels sit their own width + 12 px apart and y ticks 22 px apart,
so a small chart never overprints its labels; the caller's own ticks are kept (only labels that
would collide are not written). Pass `[]` for an axis without numbers. When zoomed, the caller's ticks are kept if at
least 3 remain in view; otherwise they are generated the same way (`viewTicks`, one path). An
uncontrolled zoom resets when `xDomain`/`yDomain` change.

The plot redraws only when the drawn inputs change. The inputs are compared structurally, and
handlers are ignored, so `series={[{ x: data.x, y: data.y, color: C.main }]}` rebuilt on every
render costs nothing. Two function-valued inputs are drawn:

- `heat.color` is compared by identity: a new closure redraws (a tint change shows at once), so
  memoize it when the parent re-renders often.
- `xFormat`/`yFormat` label the generated ticks (an axis without caller ticks, or a zoomed one);
  those ticks are compared by their labels, so an inline formatter is free and a changed one
  redraws.

The plot also redraws on a resize (one `ResizeObserver` for the plot's life), on a theme flip
(`useResolvedTheme`) and on a zoom, visibility or emphasis change. Hover never repaints the
canvas: the crosshair, marker, zoom box and tooltip are DOM overlays. The font is read from
`--font-sans`.

The chart is a keyboard-focusable `role="figure"` named by `aria-label ?? title`, with a
visually hidden text summary (series count and axis ranges). The canvas is `aria-hidden`.

**Legend.** A plot has a legend only when `legend` is given (`"auto"` builds it from the series
that have a `name`); `legendToggle={false}` makes it static. `<Legend items>` alone is a
static legend. To connect an external legend to one or more plots:

```tsx
const lg = useLegend();
<Plot {...props} {...lg.plotProps} />                       // hidden + onHiddenChange + emphasis
<Legend items={[{ label: "mean", color: C.main }, …]} {...lg.legendProps} />  // toggle + hover-emphasis
```

A legend item's `key` defaults to its `label` and matches `Series.key ?? name ?? label`.
Hovering or focusing an entry dims the other series.

**Text and size.** Ticks are 12 px sans; a power of ten in a tick label ("10⁻³") is drawn as
"10" with a raised exponent. Band and guide labels are 11 px, painted after the series on a
surface-colored backing, in the guide's or band's color when that reads at 3:1 and in
`--text-dim` otherwise; they move apart, take the first free place that covers no bar, point or line
(`labelData.ts`), and a band label wider than its band is left out.
Tick labels that would print on each other are left out (their grid lines stay). Without
`height` a plot is at least 220 px high. `Series.pointLabels` (by index) writes text beside
points, names the point in the readout and adds a `label` column to the CSV.
`Series.csv` (`{x, y}`) is what the CSV holds when a series is drawn transformed (the field
statistics in noise σ on asinh axes): export the stored values, draw the transformed ones.

**Model colors.** `modelColor(id, ids)` is the categorical color of a model: its place in the
natural order of the ids, so charts listing the same models agree.

The pure maths is in `charts/plotModel.ts`, unit-tested: `axis`, `zoomDomain`, `panDomain`,
`clampView`, `nearestPoint`, `readoutAt`, `tooltipReadout`, `drawable`, `stepDrawable`, `viewTicks`,
`seriesToCSV`, `sameInputs`, `sameValue`. The CSV export uses the DataTable cell encoder (`csvCell` from
`ui/tableModel.ts`: RFC 4180, spreadsheet formulas in series names defused). The types
are in `charts/types.ts`, re-exported by `Plot.tsx`.

### 9.5 Testing kit components

- happy-dom has no layout and no canvas: `getContext` returns null. The Plot still computes its
  geometry and handles pointer events at the default 640×320 size.
- A virtualized `DataTable` needs a viewport height. Stub
  `HTMLElement.prototype.offsetHeight` for `.ui-dt__scroll`, as `DataTable.test.tsx` does.
- Radix menus open on `pointerdown` (`fireEvent.pointerDown(trigger, { button: 0 })`). Tabs
  activate on `mouseDown`.
- A Plot tooltip is `aria-hidden`: query inside it with `{ hidden: true }`.
- happy-dom's `WheelEvent` drops `ctrlKey`/`clientX`. Define them on the event by hand.
- Plot keyboard focus: `fig.focus()` with no preceding `pointerDown` is keyboard focus (wheel
  zooms); `pointerDown` on the canvas then `focus()` is a mouse click (wheel scrolls). To
  switch a clicked plot to keyboard mode, press one of its keys (`ArrowRight`, `+`); a
  modifier such as `{ key: "Shift" }` does not.
- Accessible names: a Field's error and description are `aria-describedby` targets, not part
  of the control's name. Assert them through the ids in `aria-describedby` (`kit.test.tsx` has
  a `description()` helper).
- `confirm()` dialogs are `role="alertdialog"`: query them with `findByRole("alertdialog")`.
- Tokens: `theme/tokens.test.ts` accepts runtime Radix variables (`--radix-*`) as defined.
- To assert what a Plot draws (tick labels, grid lines), stub `getContext` with a recording
  context (`recordCanvas()` in `Plot.test.tsx`: `fillText` texts and `moveTo`→`lineTo` segments).
- happy-dom drops CSS `max()` / `min()` values set through `style` (a DataTable `<col>` with a
  `minWidth`, the table width): assert the layout maths (`colWidthCss`, `fitColumns`) instead.
  A DataTable's narrow-width behavior needs a `clientWidth` (and `scrollWidth` for the edge
  shade) stubbed for `.ui-dt__scroll`.

## 10. Shell, router, palette, shortcuts, inspector, jobs, display

### 10.1 Router: `app/routes.ts`, `app/App.tsx`

```ts
const router = createBrowserRouter(buildRoutes({ layout: Shell }), { future: ROUTER_FUTURE });
// tests: createMemoryRouter(buildRoutes({ components: fakes, layout? }), { initialEntries: [url], future: ROUTER_FUTURE })
```

`buildRoutes()` turns the manifest into one pathless root route (the shell, `errorElement`
`RouteError`) with these children:

| Route | Renders |
|---|---|
| `/` | the home workspace |
| `<workspace path>/*` (`/sky/*`, `/models/:mode/*`, `/files/*`, …) | the lazy workspace component (`workspaceComponents[id]`) inside a Suspense skeleton and a contained `ErrorBoundary` (reset on navigation): a workspace chunk that fails to load — the console was rebuilt under an open page — shows "Reload page" in the stage while the rail, top bar and other workspaces keep working |
| every `manifest.redirects` key, every `redirectRules` pattern, and `/app/*` | `RedirectRoute`: `<Navigate replace>` to `redirectTarget(pathname, search)` + the hash |
| `*` | `NotFound` |

The router only picks the workspace. The workspace validates the rest of the path with the
manifest matcher (`<Workspace>`, §11), so `/sky/unknown`, `/models/foo` and
`/models/train/x` show Not found — the same URLs Flask 404s. A bare workspace path
(`/sky`, `/models`) redirects to its default tab (or the workspace's `redirectTab`)
with query and hash kept.

Adding a workspace = a manifest entry + an `app/nav.ts` entry + one line in
`workspaceComponents` + the folder. `routes.test.tsx`, `nav.test.ts` and
`workspaces/workspaces.test.ts` fail while one of them is missing.

`ROUTER_FUTURE` opts into every v7 future flag (and `<RouterProvider future={{
v7_startTransition: true }}>`); use the same flags in tests to keep them quiet.

### 10.2 Shell: `app/Shell.tsx`

The root layout: rail | top bar, stage (`<main id="main" class="stage">`, the scroll container:
the "newer build" and restart strips, then `<div class="stage__page"><Outlet/></div>`) and the
docked inspector (a `react-resizable-panels` panel with a named separator, "Resize inspector";
width: §10.4). Below 900 px (`NARROW_QUERY`) the rail is a drawer
(top-bar menu button) and the inspector a bottom sheet. The stage is a flex column: each strip
takes its own height and `.stage__page` exactly the rest (`flex: 1 0 0; min-height: 0`), so a
page sized to the stage (`height: 100%`, the Sky atlas) fits under them; a longer page
overflows that box and the stage scrolls as before.

The drawer and the sheet are Radix dialogs whose scrim (`.shell__scrim`, z `--z-drawer` − 1)
sits UNDER their content (z `--z-drawer`); the kit's `.ui-dialog__overlay` (z `--z-dialog`) is
never used for them, so a click inside the sheet stays in it and a drawer link navigates
(Shell tests at a narrow width; checked at 720×720).

The shell mounts, exactly once: `UiProvider` (§9.1), `useInspectorUrlSync`, `useJobToasts`,
`useSlurmToasts` (§10.6), the global shortcuts, `<RunActions/>` (the palette's "Run a job"
group, §10.5), the command palette, the ? sheet, the Display panel, a skip link, and:

- `document.title` = `pageTitle(pathname)`, e.g. "Universal · Models · EuclidPolish";
- stage scrolling (`useStageScroll`): a new pathname scrolls to the top, back/forward restores
  that history entry's position, and a query-only change (a `useUrlState` write, `?inspect=`)
  keeps the scroll. This replaces react-router's `<ScrollRestoration>`, which only drives the
  window's scroll, not an inner scroll container.

Overlays open through `useShellUi` (`app/shellStore.ts`) from anywhere:

```ts
import { openPalette, openDisplayPanel, openShortcutSheet, openJobTray, useShellUi } from "../app/shellStore";
useShellUi.getState().openOnly("display");   // "palette" | "shortcuts" | "display" | "tray" | "drawer"
```

Top bar, left to right (one line at every width: the breadcrumbs take the free space and each
crumb ellipsizes — the inspected entity first, the tab last — with the full path as the nav's
tooltip; below 1200 px the search button is an icon + ⌘K, below 900 px an icon and the entity
crumb goes; the FASRC / server chips keep their words down to 600 px): menu (narrow
only), breadcrumbs (workspace › tab › the inspected entity's title, e.g. "Models ›
Universal"), the ⌘K search button, the FASRC pill (`/api/fasrc/status`; "FASRC offline" in words,
warn tone; a phone shows "offline"). Its popover gives the state, when this browser last saw
it connected, the real `last_error`, Connect / Disconnect and "Connection settings"; it never
connects without the click — or, while the local server is
not answering (`useServerHealth().down`, §4.2), the calm "Server not responding — retrying"
chip in its place (a warn line under the bar marks everything below as possibly stale; it asks
`/api/version` again every 5 s while the tab is visible, a click retries now, a polite live
region announces the outage and the recovery) — the job tray (its count grays and its popover
says "the job states it last sent" while the server is down), the "Open a file" icon (→ Files),
the Display button, the theme toggle and the ? sheet button.

The stage opens with ONE notice strip (`ShellNotices`, `.shell__banner`: static, scrolls away,
renders nothing while no notice applies). It holds up to two dense one-line notices
(`Callout dense`, 32 px; the strip is 36 px with its top padding), side by side on one line when
both apply and wrapping only on a narrow stage, so the first image still starts near the stage
top. The "newer build" notice (`BuildBanner`; calm info, `role=status`) appears only on a page served from the build, when `/api/version`'s
`dist.entry` — the entry script index.html names now — differs from the `<script type="module"
src>` this document was loaded from (`buildChanged`, exact even if the rebuild happened before
the first answer; without an entry, from an older server, it falls back to the first
`dist.index_hash` seen; `useConsoleBuild()` → `{updated, key}`). Text: "A newer console build is
available." with a Reload button. It never reloads by itself and is never pinned; a dismissal is
remembered in this browser for that build only (`ep.buildBanner.dismissed` = `buildKey(dist)`,
the served entry), so the next rebuild shows it again. The version is polled every 60 s while the
tab is visible and refetched when the tab comes back.

The restart notice (`VersionBanner`, next to it in the same strip) appears when
`/api/version` says `behind`: a backend `.py` file the server loaded changed on disk since
(C3; a commit of the code it already runs is not "behind", a new SPA build never needs a
restart). Text: "Backend code changed — restart the server to use it."; Details lists `changed_files` (+ "and N more", the start time and pid). A dismissal is
remembered in this browser (`ep.restartBanner.dismissed`) until the server restarts or the set
of changed files changes (`bannerKey`, keyed on the server's `changed_digest` of the whole set,
so re-saving an already-changed file — which reorders the capped list — does not bring it
back). The rail shows the nine workspaces (icons from
`nav.ts`), a badge on Home (the number of rows in Home's "Needs you",
`workspaces/home/needs.ts needsBadge`, red when a row is bad or blocks work, the problems in the
tooltip; a check that could not be read is a row, so it counts), a running-jobs badge on Runs (it lands on Runs › Live,
which lists the jobs it counts), a warn "!" on System ("Backend code changed — restart the server") and the collapse toggle (`prefs.railCollapsed`;
each item has a tooltip saying what the workspace is for, with its name when collapsed).

`app/status.ts` shares the status resources (one cache entry each):

```ts
const v = useVersion().data;        // C3: {boot_short, head_short, behind, changed_files, changed_count, changed_digest, dirty, started_at, pid, dist{built_at,index_hash,entry}}
bannerKey(v);                       // what a banner dismissal is tied to (process + changed_digest)
useConsoleBuild();                  // {updated, key}: a newer build is served than this document's entry script
useConsoleUpdate();                 // just `updated`
buildKey(v.dist);                   // what a "newer build" dismissal is tied to (the served entry, else index_hash)
buildChanged(documentEntry(), v.dist, firstSeenHash);   // the pure rule behind it
const f = useFasrcStatus().data;    // C4: {ssh_connected, connected_at, socket, last_error}
const a = useSystemAlerts().data;   // GET /api/system/alerts: {checks, alerts (warn/bad), counts, computed_at}
```

Nothing pins to the top of the page: the tab strip, each tab's toolbar and the restart banner
sit at the top of the scrolling stage and scroll away with it, so the stage height goes to the
images. Only table headers (inside their own scroll box) and side
panels (with `top: var(--s2)`) stick.

### 10.3 Keyboard shortcuts: `hooks/useShortcut.ts`

```ts
useShortcut("g s", () => navigate("/sky/atlas"), { description: "Go to Sky", scope: "Navigation" });
useShortcut("$mod+Enter", submit, { description: "Submit", allowInInputs: true });
useShortcut("ArrowRight", next, { description: "Next object", scope: "Viewer", target: viewerRef });
const off = bindShortcut("Shift+E", run, { description: "Evaluate" });   // imperative; off() unbinds
<Kbd keys={comboParts("$mod+k")[0]} />                                     // display
```

- Combos are tinykeys syntax: `$mod` (⌘ / Ctrl), `Shift+?`, `[Shift]+?` (optional modifier), a
  space between the presses of a sequence (`g s`).
- A shortcut does not fire while typing in an input, textarea, select or contenteditable, nor
  with focus inside a modal dialog, unless `allowInInputs`. It also skips an event another handler
  already `preventDefault()`ed: the image viewer (§12) consumes its keys (q–y, arrows, space, S,
  + − 0, L, B, Esc) on `document` for the hovered/focused viewer, which runs before these window
  listeners. Shift+letter acts as the letter there, except for the shell's
  Shift+D/J/T and any combo registered here (the viewer checks `useShortcutRegistry`).
- The handler is read from a ref (no rebinding on re-render). It `preventDefault()`s unless it
  returns `false` (return `false` when it did nothing, so the key keeps its default).
- `target` (an element or a ref) scopes it to that element, e.g. the focused viewer. `enabled:
  false` unbinds. `hidden: true` keeps it out of the ? sheet.
- Every bound shortcut is listed in `useShortcutRegistry` (the ? sheet reads it, grouped by
  `scope`, default "Global").

Global shortcuts (`app/GlobalShortcuts.tsx`): `$mod+k` palette (also in fields), `?` this
sheet, `g h/y/m/s/f/i/r/n/,` go to Home/Synthetic/Models/Sky/Figures/Files/Runs/Notebook/System,
`[` collapse the rail, `]` show/hide the inspector, `Shift+D` Display panel, `Shift+J` jobs,
`Shift+T` toggle the theme. Escape closes the inspector from anywhere — the page, a field, the
inspector itself — unless a dialog, popover, menu or listbox is open (it closes first) or
something nearer used the key and `preventDefault()`ed it (the viewer leaving focus mode or
unfreezing its lens, a zoomed chart, a table clearing its selection). Pages must not rebind
these.

### 10.4 Inspector: `app/inspector.ts`, `app/InspectorPanel.tsx`

```tsx
// a workspace module, at module scope (runs when the workspace loads):
registerInspector("member", MemberInspector, { title: (id) => `Model ${id}` });   // returns unregister
function MemberInspector({ id }: { id: string }) { … }   // lazy data via useResource

openInspector({ kind: "member", id: "member_196" });    // from anywhere
closeInspector();
<DataTable inspect={(r) => ({ kind: "member", id: r.name })} … />   // row click → inspector
const href = inspectHref({ kind: "tile", id: "nexus/12" }, location); // "/sky/atlas?…&inspect=tile%3Anexus%2F12"
```

- The panel shows the registered component for `current.kind` (a later registration of a kind
  wins until unregistered) under its kind in sentence case ("Star"; `member` reads "Model"; `kindLabel`), with
  back/forward (the store's history), pin (pinned targets are chips at the top), copy link and
  close. Its content has its own error boundary and Suspense.
- Focus: opening moves focus into the panel (the `<aside>`, `tabIndex=-1`), except away from a
  field being typed in or from a dialog; switching targets while it is open leaves focus where it
  is (a table's arrow keys and Enter keep working). Closing it while focus is inside hands focus
  back to what had it when the target opened (else the stage), so focus never drops to
  `<body>` — only once the panel has really left the page (StrictMode's simulated unmount in the
  dev build keeps it). In the narrow sheet the Radix dialog restores focus on close; on open it
  focuses the panel itself (`onOpenAutoFocus` → the `<aside>`), not the first enabled button —
  that was Pin, whose tooltip then took the first Esc.
- Width (docked): resizable by the "Resize inspector" separator (pointer or keyboard) and
  remembered per browser (`prefs.inspectorWidth`, saved after a drag; the store's storage is
  try/catch-guarded). Until the user drags it, it opens at a width fitted to the window
  (`app/inspectorWidth.ts`): 512 px — a ~480 px viewer inside — when the window allows, narrower so
  the main content keeps about 560 px, but never below 380 px (a ~348 px viewer)
  when the window cannot give both: the image wins, and the main content keeps only its
  hard 320 px minimum. E.g. 1440 px wide (expanded rail) → 512, 1280 → 482 (viewer 450, main 560),
  1024 collapsed rail → 402, 1024 expanded rail → 380 (viewer 348, main 406), 900 expanded → 342
  (main 320); a saved width is trimmed only so the stage keeps its 320 px minimum. The default preference value (380) stands
  for "never resized".
- An unregistered kind shows a "no inspector yet" card with the target; the URL keeps it, so
  the link works once the owning workspace registers the kind.
- `?inspect=kind:id` sync (`useInspectorUrlSync`, mounted by the shell): on load and on
  back/forward the URL wins; a navigation carrying the param opens it; a navigation without it
  keeps the open inspector and re-adds the param (inspection survives moving between workspaces);
  store changes are written in place (history replace), a malformed param is dropped.
- Built-in kind `job` (`app/inspectors/JobInspector.tsx`): `job:local/<job_id>` (status, cancel,
  full searchable log, JSON result) and `job:slurm/<jobid>` (the FASRC live monitor).
- Workspace kinds (registered at app start by side-effect imports in `app/Shell.tsx`; each
  module registers lazy components, so the cost is a few bytes):

  | Kind | Id | Registered by |
  |---|---|---|
  | `readiness`, `noisepos`, `archivefield` | Status row id · Q1 tile · archive field id | `workspaces/synthetic/register.ts` |
  | `star`, `truth`, `psf`, `tng` | catalog row · `<split>/<index>/<row>` · cluster index · subhalo id | `workspaces/synthetic/register.ts` |
  | `member` | `member_<n>` | `workspaces/models/register.ts` |
  | `tile`, `source` | `nexus/<n>` · `<layer>/<id>` | `workspaces/sky/atlas/inspectors/register.tsx` |
  | `realtile`, `experiment` | `<source>/<id>` · experiment id | `workspaces/sky/results/register.tsx` |
  | `figure` | saved result id | `workspaces/figures/register.tsx` |
  | `fits` | project-relative path | `workspaces/files/register.ts` |
  | `campaign` | campaign dir (`current`) | `workspaces/notebook/register.ts` |
  | `prov`, `commit`, `root` | record id · hash · data-root id | `workspaces/system/register.ts` |

  `tile:` and `realtile:` render the ONE real-tile card (`workspaces/sky/results/RealTileInspector.tsx`,
  titled "Tile <ref>"): image first — the `real` viewer with only that tile's own tiers
  (`models=<its outputs>`, "," when it has none) at the top of the inspector, with its flux
  footer (Δm vs LR, warn-toned past 0.1 mag) — then one status sentence, two headline metrics,
  "Compare models on this tile", "Open in Files" (the card's `files`, API.md) and a collapsed
  Details; "Delete model outputs" sits alone in a danger zone behind a typed confirmation. The
  atlas highlights either kind.

  A new workspace kind: register it in a `register.ts` in the workspace folder and add one
  side-effect import to `app/Shell.tsx`.
- The panel re-renders its content on a theme or accent flip (`useTokenRerender`, §11.1).
- A `job:local/<id>` inspector polls the job every 2 s while it runs (status from the detail,
  else the jobs feed) and stops once it has finished, on a 404 (a stale shared link after a
  server restart) or on an error with nothing to show.

### 10.5 Command palette: `app/palette.ts`, `app/CommandPalette.tsx`

```ts
usePageActions([
  { id: "score", label: "Score on the test fields", group: "Models", keywords: ["psnr"],
    shortcut: "Shift+E", disabled: !ready, run: () => score.run("/ensemble/universal/score", {…}) },
]);
```

- A page registers its actions while mounted, under their `group` (default "This page"); with
  nothing typed they are listed first. `run` is read from a ref, so inline closures are free; the registration
  changes only when an id, label, group, keyword, shortcut or `disabled` changes. A `shortcut` is
  bound for as long as the page is mounted (and listed in the ? sheet); a disabled action ignores
  it, and its `hint` says why.
- A cluster action has three states (`useCluster`, `useFasrcOnline`): connected, offline and
  unknown (the status was not read). Unknown is said as "FASRC state unknown", never as offline,
  and offers no Connect button.
- The palette also lists every page (`allPages()`: each workspace × tab) and
  the global commands (theme light/dark/system/toggle, Display panel, jobs, "Run a FASRC step…"
  (→ Runs › Steps), connections (→ System › Connections), open a file (→ Files), shortcuts, rail,
  close inspector, refresh all data, copy a link to this view). A tab's `keywords` in `nav.ts`
  keep the old names findable: "git" finds System › Code, "tracking" Notebook, "realism"
  Synthetic, "ensemble" Models.
  Also "Failed runs" (→ `/runs/history?state=FAILED`) and "What the console's words mean".
- **Models and words**, for typed text (two characters or more). "Models" lists the rows of
  `GET /api/models` (read when the palette opens), named by `modelName`, with a "production"
  badge and, per model, "Runs of …" (History filtered by `?model=`). "Words" lists `GLOSSARY` by
  term and alias; picking one opens the ? sheet at its definition (`useShellUi().openWord`).
  Both rank below pages and commands. An entry's description is its second line, never cut.
- **"Run a job"** (`app/RunActions.tsx`, mounted once by the shell): the local jobs started most
  often, listed after the page's own groups — disk usage, re-run the health checks — plus links
  to the knob-heavy runs (compare models on real tiles, train universal models). A heavy run
  `confirm()`s first; a started job is registered under its `run:*` key (tray, end toast, a
  second start while it runs is refused). Pages reuse the same runners:

  ```ts
  const run = useRunJobs();                 // {diskUsage, health}: {label, busy, run()}
  await startJob({ key: "check:disk", label, url, data, question }, { quiet: true });  // → job id | null
  ```
- **Ranking** (`app/paletteRank.ts`, cmdk's own filter is off): `rankPalette(query, groups)`
  scores each entry on its label, keywords and hint — exact label 100, label prefix 90, a label
  word starts with it 80, keyword exact 75 / prefix 65, label substring 60, every word of a
  multi-word query matches 50 (a number only as a whole number), keyword substring 45, hint 40/30,
  letters in order from a word start (3+ letters, never a query with a number) 10 — orders groups by their best item and items by score, and breaks ties
  toward pages (+2) and commands (+1) over the "Run a job" launchers (−1). So Enter does what
  was typed: "git" → System › Code, "noise" → Synthetic › Noise, "theme" → the theme commands.
- Free text adds `paletteSuggestions(text, parseSkyCoord)`: coordinates, models, tiles and
  FITS paths first ("Go to"); the sky-name lookup (`fallback: true`) last, under "Search the
  sky" (just above "Models" for an object name that names no model: `skyBeforeModels`), so it is the Enter target only when nothing else matches and the text looks like an
  object name (letters and digits). Other text (`weak: true`) is never preselected: a first
  "Nothing matches" item stands above it.

  | Typed | Offers |
  |---|---|
  | `269.27 66.1`, `17:57:04 +66:06:00` | `/sky/atlas?ra=<deg>&dec=<deg>` |
  | `279`, `model 279`, `member_279` (not "models") | inspector `member:member_279`, and its runs (`/runs/history?model=279`); "EuclidPOLISH 279" only if `/api/models` lists the number |
  | 6 or more digits, `#1833296` | `/runs/history?run=<id>` |
  | `nexus 12`, `tile 12` | inspector `tile:nexus/12` |
  | `data/…/x.fits` | `/files?fits=<path>` |
  | any other text | `/sky/atlas?goto=<text>` (the atlas resolves names with Sesame) |

  Otherwise "Nothing matches" shows only when there is nothing to pick.

  **URL contract for W-SkyAtlas:** the atlas tab reads `?ra&dec` (degrees; center the view) and
  `?goto=` (a name or coordinate string for `gotoObject`).

### 10.6 Jobs in the shell: `app/JobTray.tsx`

- The tray button shows `useJobsFeed().runningCount` (running local + live SLURM, shell jobs included). Its popover
  lists local jobs (running first, the newest 8) and live SLURM jobs (a shell job is marked CLI,
  with no cancel or inspector), with progress, ETA,
  cancel (SLURM cancels ask with `confirm()`), and a click on a job opens its log in the
  inspector. FASRC offline (the C4 503) reads "FASRC offline", never an error: the cluster's jobs
  are then "unknown", with the same Connect button and a link to Connections.
- `useJobToasts()` (the shell) toasts every local job this session saw running when it ends:
  success, error (first line of the error, 10 s) or cancelled, each with a "Log" action.
- `useSlurmToasts()` (the shell) toasts every SLURM job this session saw live when it leaves the
  live list, with its final state from `/api/fasrc/jobs/<id>/status` (completed / failed /
  timeout / cancelled, else "left the SLURM queue") and an "Open" action (`job:slurm/<id>`).
  Offline and `stale` snapshots of the feed are ignored, so a slow login node never reads as a
  finish.
- Reusable parts: `<JobList jobs limit? empty? onOpen?>`, `<JobRow job>`, `<SlurmRow job>`,
  `orderJobs(jobs, limit)`. More than 8 local jobs add "N older jobs in Runs › Live", a link that
  closes the tray; the rail's Runs badge, the tray and Home's Runs section all land on Runs ›
  Live, which lists every job they count.

### 10.7 Display panel: `app/DisplayPanel.tsx`, `app/displaySections.ts`

The Display panel (top-bar button, `Shift+D`, palette) edits the C7 store (`useDisplay`, §5.1).
It is a **non-modal side sheet** on the right under the top bar: no overlay, the page stays live
and clicking or dragging an image does not close it, so the images change as you adjust (Esc,
Done or × closes it). From 640 px up it takes its width (`--display-w`, 296–380 px) from the
stage — the shell sets `data-display` and the body shrinks — so the viewers refit beside it
instead of sitting half under it; below 640 px it overlays. Closing it returns focus to what
opened it (the Display settings button, or what had focus for `Shift+D`; else that button),
unless focus had already moved to the page. Sections: the current page's own first (registered below), then Image
(color mode, custom RGB bands, stretch, colormap, residual colormap, NaN color, invert, and the
knee (0.1–10⁴, log) / brightness / black point of one transfer group at a time — Default, Euclid
in e⁻, JWST in MJy/sr), then Viewers (link all viewers, mouse-wheel behavior); "Reset to
defaults". Labels are sentence case and match the viewer's Display menu. A workspace adds its
own section:

```ts
useEffect(() => registerDisplaySection({ id: "sky", title: "Sky", order: 10, Component: SkyDisplay }), []);
```

Registered sections render before the built-in ones, by `order` (default 100); registering an
existing `id` replaces it. **Extension point for W-SkyAtlas:** the "Sky" section (base HiPS colormap, stretch,
cuts…) is added this way.

### 10.8 Errors and not found: `app/ErrorBoundary.tsx`, `app/NotFound.tsx`

- Every tab renders inside `<ErrorBoundary resetKey={pathname} label="Workspace › Tab">`: a crash
  shows a contained card with Retry, Reload page and Copy details (message, URL, time, stacks);
  the rest of the console keeps working and navigating away resets it. A failed lazy chunk (the
  bundle was rebuilt under an open page: "A newer console build is available and this page's code
  is gone. Reload the page to use the new build.") offers only Reload. A whole workspace chunk failing is
  contained the same way (§10.1). `RouteError` is the root route's `errorElement`.
- `<NotFound/>`: the path, a link to the workspace the path starts with, Home, and the ⌘K hint.
  It renders outside `<Workspace>`, so it carries its own visually hidden h1, "Not found" (one h1
  per page, §9).

## 11. Workspaces

### 11.1 The contract (C8)

Each workspace is `src/workspaces/<id>/`:

```tsx
// src/workspaces/synthetic/index.tsx
import { Workspace, defineTabs } from "../../app/workspace";

export const TABS = defineTabs("synthetic", {         // exactly the manifest's tabs
  status: { load: () => import("./tabs/Status") },
  noise:  { load: () => import("./tabs/Noise") },     // label from nav.ts unless `label`
  …
});

export default function SyntheticWorkspace() {
  return <Workspace id="synthetic" tabs={TABS} />;     // aside={…}: controls right of the tabs
}
```

- `defineTabs` runs once at module scope (it creates the `React.lazy` components) and warns
  about a tab the manifest does not list. `workspaces.test.ts` checks every workspace declares
  exactly its manifest tabs and that each tab module loads to a component.
- `<Workspace>` renders the router-linked tab strip (`<WorkspaceTabs>`: kit `Tabs` with `to`,
  `aria-current="page"`, the links keep `?inspect=`) and the active tab in its error boundary and
  a `TabSkeleton` Suspense fallback. A tabless workspace (home, files) passes `children`.
- The strip is one line at every width and never cuts a label, and tabs never trade places: a
  fixed run of leading tabs (the longest prefix that leaves room for the widest tab after it) is
  shown whole, then ONE reserved slot that holds the active tab when it is past the run (empty
  otherwise), then "More". Choosing from More only changes the slot. The More button is inside
  the strip's `<nav>` landmark and its items are router links (middle-/⌘-click opens a new
  browser tab). `app/tabFit.ts` (`fitTabs`, unit-tested) does the maths;
  `WorkspaceTabs` measures the tabs before paint and re-fits on resize, density and font load.
- Under the strip one line says what the tab is for (the tab's `description` in `nav.ts`), so a
  page needs no lead sentence of its own. A tab puts its toolbar actions at the right of that
  line with `<WorkspaceActions>…</WorkspaceActions>` (from `app/workspace.tsx`; rendered in place
  outside a workspace with tabs).
- Every page gets a visually hidden h1, `pageHeading(pathname)` ("Scores, Models"),
  for screen readers and the outline; CSS drops it when the page renders its own
  h1 (`.ws:has(.ws__body h1)`), so there is always exactly one.
- A bare workspace path redirects to the manifest default tab, or to `redirectTab` when that is
  one of the workspace's tabs (the models workspace passes the last tab it showed, so the bare
  `/models` returns to it).
- `aside` is the workspace's and holds only workspace-wide controls (the Synthetic
  include-training toggle). Nothing a tab owns goes there, so the strip never reshapes.
- A theme or accent flip re-renders the active tab (and `children`, which `<Workspace>` clones
  for that reason): the route elements above a workspace are static, and some pages read
  color tokens during render. `bindPrefsToDocument` has already updated `<html data-theme>`
  when that render runs. `useTokenRerender()` (exported from `app/workspace.tsx`) gives the same
  behavior to other hosts; the inspector panel uses it.
- A tab module default-exports its component and owns its URL state (`useUrlState`), palette
  actions (`usePageActions`), inspector kinds (`registerInspector`), and its empty/loading/error
  states. Co-locate its CSS in the workspace folder, scoped by a workspace class (`.ws--<id>` is
  on the workspace root).
- Tab labels, descriptions, icons and the go-key live in `app/nav.ts` (`WORKSPACE_META`).

### 11.2 How to build a tab (example)

```tsx
// src/workspaces/models/tabs/Registered.tsx
import { useState } from "react";
import { useResource, invalidate } from "../../../api/query";
import { useJob } from "../../../api/jobs";
import { usePageActions } from "../../../app/palette";
import { useUrlState } from "../../../hooks/useUrlState";
import { Button, Card, CardBody, CardHead, DataTable, JobProgress, Page, confirm, toast, type DataColumn } from "../../../ui";

const COLUMNS: DataColumn<ModelRow>[] = [
  { id: "name", header: "Model" },
  { id: "depth", header: "Depth", numeric: true, cell: (m) => m.depth ?? "—" },
];

export default function Registered() {
  const [colorBy, setColorBy] = useUrlState("color", "depth");    // shareable view state (?color=)
  const models = useResource<UniversalPayload>("/ensemble/universal.json", [], { ttl: 60_000 });
  const archive = useJob("ensemble:archive");                     // survives navigation (job tray)
  const [sel, setSel] = useState<string[]>([]);
  usePageActions([{ id: "refresh", label: "Refresh models", group: "Models", run: models.reload }]);

  async function archiveSelected() {
    if (!(await confirm({ title: `Archive ${sel.length} models?`, tone: "danger", confirmLabel: "Archive" }))) return;
    await archive.run("/ensemble/archive-member", { member: sel.join(",") }, {
      onDone: (j) => { invalidate("/ensemble/"); if (j.status === "done") toast.success("Archived"); },
    });
  }

  return (
    <Page>
      <Card>
        <CardHead title="Registered models" right={<Button disabled={!sel.length} onClick={archiveSelected}>Archive</Button>} />
        <CardBody>
          <DataTable rows={models.data?.models ?? []} columns={COLUMNS} rowKey={(m) => m.name}
            selectable selected={sel} onSelectedChange={setSel} urlKey="m"
            inspect={(m) => ({ kind: "member", id: m.name })} exportName="models" loading={models.loading} />
          <JobProgress job={archive.job} error={archive.error} />
        </CardBody>
      </Card>
    </Page>
  );
}
```

Charts: `import Plot, { Legend, useLegend } from "../../../charts/Plot"` (§9.4). Formatting:
`format.ts` / `ticks.ts` (§7), never a local tick helper.

### 11.3 Where every tab lives (the Loop console)

The rail: Home · Synthetic · Models · Sky ·
Figures · Files · Runs · Notebook · System. Every tab name is unique across the rail. Each
workspace has its own subsection below (§11.7–§11.15).

| Workspace | Tabs → modules | Inspector kinds |
|---|---|---|
| `/` Home | `workspaces/home/Dashboard.tsx` (+ `Verdict.tsx`, `RunsNow.tsx`, `NeedsYou.tsx`, `needs.ts` the problem rows and rail badge, `homeModel.ts` score, ranking, real benchmark and the notebook catch-up entry, `loop.ts` Loop strip / running jobs / thumbnails) | — |
| `synthetic` | `tabs/{Status,Records,Galaxies,Stars,Noise,Psf,Fields}.tsx` (+ `galaxies/`, `stars/`, `psf/`, `fields/`, `statusModel.ts`, `recordsModel.ts`, `noiseModel.ts`, `generate.tsx`, `header.tsx`) | `readiness`, `noisepos`, `archivefield`, `star`, `truth`, `psf`, `tng` |
| `models` | `tabs/{Universal,Knees,Spectra,Train}.tsx` (+ `attribution/`, `MilestonesSection.tsx`, `MemberInspector.tsx`, `model.ts`, `universal.ts`, `scores.ts`, `scoresView/`, `realFacts.ts`, `ProductionCompare.tsx`, `knees.ts`, `spectra.ts`, `trainModel.ts`, `trainParts.tsx`, `jobs.ts`, `notes.ts`, `common.tsx`, `testing/` the payload fixtures) | `member` |
| `sky` | `tabs/{Atlas,Targets,Compare}.tsx` (+ `atlas/`, `targets/`, `compare/`, `results/` the tile card and model picker, `src/sky/` Aladin engine) | `tile`, `source`, `realtile`, `experiment` |
| `figures` | `tabs/{Plates,Sheet,Studies}.tsx` (+ `plates/`, `sheet/`, `grid/`, `studies/`) | `figure` |
| `files` | `FilesPage.tsx` (`?fits=`, `?path=`, `dir`, `q`, `hdu`, `slice`, `view`) | `fits` |
| `runs` | `tabs/{Live,History,Resources,Steps}.tsx` (+ `steps/` the FASRC step card behind `src/fasrc.tsx`, `resourcesModel.ts`, `Connection.tsx`, `Queue.tsx`, `LogViewer.tsx`, `LocalJob.tsx`) | (`job`, built in) |
| `notebook` | `tabs/{Log,Backups,Sandboxes}.tsx` (+ `NotebookView.tsx`, `CampaignBar.tsx`, `Backups.tsx`, `Archive.tsx`, `TimeTravel.tsx`, `TrackedJobs.tsx`) | `campaign` |
| `system` | `tabs/{Connections,Config,Lineage,Code,Storage,Appearance}.tsx` (+ `configFields.ts`, `configModel.ts`, `git/`, `provenance/`) | `prov`, `commit`, `root` |
| (shared) | `workspaces/shared/`: `LogToNotebook.tsx`, `ConfigKnobsLink.tsx`, `PageLead.tsx`, `ResourceAdvice.tsx` (+ `resourceAdviceModel.ts`), `noteText.ts` (§11.6) | — |

Old URLs: every page of the previous console (`/realism/*`, `/data/*`, `/ensemble/:mode/*`,
`/inspect`, `/ops/*`, `/settings/*`) redirects to its new home with its
query translated (§3); `spa_redirect_cases.json` lists them all.

### 11.4 Adding or replacing a tab

1. Add the tab to the manifest, its label to `app/nav.ts` (unique across the
   rail) and its module to the workspace's `defineTabs`.
2. Write the tab in `src/workspaces/<id>/tabs/<Tab>.tsx` (your folder) on the foundation;
   `workspaces.test.ts` keeps the contract.
3. When a tab moves or a page is retired, add a redirect (rule) for its old URL and a line in
   `spa_redirect_cases.json` (§3); `app/noOldPageLinks.test.ts` fails on a link to an old page.
4. Add a missing shared primitive to `ui/`; do not copy one into the workspace.

### 11.5 The shared FASRC step card: `src/fasrc.tsx` (Runs)

`src/fasrc.tsx` is the public facade of `workspaces/runs/steps/` and the Runs live panel —
import from it, not from the Runs folder:

```tsx
import { StepById, SlurmMonitor, useStepsStatus } from "../../../fasrc";
<StepById stepId="euclid_query" />                                // the whole card, looked up by id
<StepById stepId="ensemble_train" extraParams={{ mode: "continue", members: names }} embedded />
<StepById stepId="tng_grid" hideParams={["mode"]} onSubmitted={(r) => …} />
<SlurmMonitor jobid="12345" compact />                              // live monitor (job:slurm/<id> uses the full one)
```

- The card renders the step's `task_params` (C5) generically — int/float (range), str, bool
  (switch), choice (segmented ≤ 3 short choices, else select), json — each with a help popover,
  prefilled from `last_params` (the last successful run) or from a cloned past run (Runs ›
  History's "Clone"; Runs › Steps `?step=&clone=<jobid>`; a run with `settings_recorded: false`,
  imported without its settings, has no Clone anywhere; a clone holds the defaults and the run's
  own values only, and a fixed CPU / GPU count stays the step's), with "Defaults" / "Use last run"
  resets, the SLURM resources (partition fixed per step) and a confirmed submit (a danger
  confirm for `force`-style flags). Under the resources sits the resource advisor's
  `ResourceAdvice` (§11.6), asked with exactly the task params the submit posts
  (`stepForm.ts submitParams`); its Apply sets only the editable fields (`editableResources`,
  `applyAdvisedResources`: not a fixed CPU / GPU count, never the partition). A submit while another
  FASRC job runs is queued; the card says where. It re-attaches to the step's live job from the shared jobs feed after navigation and lists
  the step's known remote `outputs`.
- Props: `stepId`/`step`, `extraParams` (host-controlled params: posted as
  given and hidden from the form), `embedded`, `showHistory`, `submitDisabled`,
  `submitDisabledHint`, `hideParams`, `initial {params, resources?, jobid?}`, `onSubmitted`.
- Also exported: `StepCard` (for a step already loaded) and `ConnectionBar`.
- The ingredient tabs embed the steps that make their real reference data in their "How this is
  produced" drawers; Runs › Steps indexes every step by stage and links each to the tab that
  embeds it.

### 11.6 Pieces shared across workspaces: `workspaces/shared/`

A component or pure helper that more than one workspace uses, and that is not a kit primitive,
lives here (import it from the workspace; never from another workspace's folder).

```tsx
import { LogToNotebookButton, useLogToNotebook } from "../../shared/LogToNotebook";
<LogToNotebookButton note={() => markdown} from="Sky › Compare" />        // → Notebook › Log, prefilled
const log = useLogToNotebook("Home"); … log(markdown)                        // a menu item, a palette action
import { ConfigKnobsLink } from "../../shared/ConfigKnobsLink";
<ConfigKnobsLink groups={["scenes", "lenses"]} />                            // "2 settings changed · Edit"
import { modelName } from "../../shared/modelName";
modelName("milestone:member_257@200000")          // "EuclidPOLISH 257 at 200k steps"; "short": "257 @ 200k"
modelName("production", "long", { production: id })  // the resolved model; production is a badge, not a name
import { Term } from "../../../ui/Term";
<Term id="knee" />  <Term id="tier">BHR</Term>     // a word explained where it stands (app/glossary.ts)
import { PageLead } from "../../shared/PageLead";
<PageLead right={<Button …>Refresh</Button>}>What the page is for.</PageLead>
import { ResourceAdvice } from "../../shared/ResourceAdvice";
<ResourceAdvice stepId="ensemble_train" params={params} resources={res}      // "Recommended from N past runs"
  fields={["n_cpus", "memory", "time_limit"]} perTask="model" onApply={(r) => …} />
```

- **LogToNotebook**: every "Log to notebook" (Models › Universal, Sky › Compare,
  Home's "no notebook entry since" row and palette action) builds a markdown entry from the
  facts on the page and lands on Notebook › Log with it prefilled (`noteText.ts
  notebookEntryUrl`: `?entry=<markdown>&from=<page label>`). Nothing is appended from the page:
  the notebook's own "Append entry" does it, after the entry was read and edited there. A blank
  entry does nothing.
- **ConfigKnobsLink**: the back-link from a tab that judges a System › Config group to that group
  (`/system/config?group=<id>&changed=1`, or `?changed=1` for several groups). It counts the
  group's settings that differ from their defaults (`GET /api/config`, read-only) and renders
  nothing while the config loads, when it fails, or when every one is at its default. Synthetic ›
  Records passes `["scenes", "lenses"]` (in the caption under its viewer), Synthetic › PSF
  `["cutouts", "psf"]` (in its toolbar; System › Config's `groupHome` is the other direction); Models › Train shows its own "N settings changed · Edit" above the
  data options and the schedule.
- **PageLead**: a Notebook / System page's line of state under the tab's description line (it
  never repeats that line), with the page's own actions at its right. Those pages render no visible title or eyebrow: the breadcrumb and the
  active tab name the page, `<Workspace>` renders its visually hidden h1.
- **ResourceAdvice**: the compact "Recommended from N
  past runs (level) · confidence" callout under a submission form's resources — the FASRC step card
  (§11.5) and Models › Train's "Where and how long" card. It POSTs `{params, resources, partition?}` as JSON to
  `/api/fasrc/resources/<step>/recommend` from a debounced effect (400 ms; a read-only exemption
  from "no effect POSTs", like Train's command preview: the advisor reads the local job ledger and
  mutates nothing), lists current → recommended with the evidence for the fields the host edits
  (`fields`), keeps the notes and warnings in a disclosure, and changes nothing until Apply (disabled
  when there is nothing to change, and while an edit is being re-asked: the answer on screen is
  for the previous plan), which hands back the current resources with the recommended
  values in place. "Open usage" → Runs › Resources `?step=`. Loading, no history (`available:
  false`, or a 404 for a step the ledger never saw) and errors are one quiet muted line — never a
  big error inside a form. The pure part (types, labels, `adviceRows`, `appliedResources`,
  `rateText`) is `resourceAdviceModel.ts`; Runs › Resources' recommendation card reuses its
  `AdviceChanges` / `AdviceNotes`.
- **noteText**: `utcText` ("2026-09-25 23:32 UTC" for notebook entries) and `notebookEntryUrl`.

**Charts** (every workspace) pass no `xTicks`/`yTicks` unless they want specific ones: `Plot`
generates them (and their grid lines) itself (§9.4). The r(k) / T(k) y axis keeps `unitTicks`
(0, 0.25 … 1) with the horizontal grid; log axes pass `logTicks`/`decadeTicks`; categorical axes
their labels. **Statistics** follow the user's rule — readable and informative, no useless
numbers: one `SummaryLine` per page (with `Num` and its `unit`), `FactsList` / tables for the
rest, counts on the chips and controls they belong to (so a `DataTable` beside them passes
`countText={null}`), `Caption` for definitions and `Details` only for provenance.

### 11.7 Home: page notes

- `Dashboard.tsx` is a morning report, top to bottom: the verdict on production
  (`Verdict.tsx`: its integrated PSNR; its rank among the scored models, or why they are not
  ranked when the test fields predate the priors or the models trained on different noise; the
  worst-band real holes of the newest Sky › Compare run of THIS model, or "No real benchmark"
  with "Score it on real tiles"), with "Checked … ago" and a refresh that shows its progress;
  Runs (`RunsNow.tsx`: what runs now, or that cluster jobs are unknown while FASRC is offline;
  the last ended runs, failures first with their cause; the age of the job log); Needs you
  (`NeedsYou.tsx`: one row per problem with its consequence and a link naming the action, most
  serious first: not checked, blocks work, low space, wrong numbers, outdated); the compact Loop strip; up to six cached
  thumbnails. No KPI tiles and no job launchers: opening Home only reads.
- **Needs you** (`needs.ts`, pure but for its hook): the Loop stages that carry a `severity`,
  plus each warn/bad check of `/api/system/alerts` that no stage stands for. A disk that warns is
  "Low space" (it "Blocks work" only when the check is bad). FASRC offline and an old job log are
  one row. The rail's Home badge counts these rows.
- **A failed read is never good news** (`uncheckedSources`): when the alerts, the Loop, the FASRC
  status, a health check or a source of the Loop cannot be read, the list's first row names it
  ("Check again"), "Nothing needs you." is not shown and the header says "Check failed". The
  verdict likewise says that the score, the benchmark or the production model "could not be
  read", and Runs says that local or cluster jobs are unknown.
- **The Loop** (`loop.ts`, pure): Priors, Records, Models, Production, Real SR, Figures,
  each current / stale / blocked / unknown with ONE reason and the tab whose confirmed button
  fixes it. The verdicts come only from the backend staleness service `GET /api/system/loop`
  (`helpers/system_alerts.py`, shared with System › Lineage; its rules are pinned by
  `tests/test_system_alerts.py`); `loop.ts` holds no stage rules. Until it answers each chip reads
  "checking" (a cold server can take ~15–35 s: the alerts it reads are cold too), if it fails
  "not checked" — never "current". The Real SR chip lands on exactly the Sky › Targets sets it
  counted, filtered to stale.
- Thumbnails read caches only: the newest cached production SRs of real tiles (`GET
  /api/figures/real-sr`: the output store and the older SRs beside their tiles; a stale one
  names the model that made it), saved real crops and the newest plates; a list that could not
  be read is said.
- Home's Runs line, the
  rail's Runs badge and the job tray all land on Runs › Live.

### 11.8 Synthetic: page notes

- Every ingredient tab has the same layout, top to bottom: the check against real data (its
  verdict line), the prior (the Prior drawer, `?prior=1`: fit / activate, both confirmed), then
  "How this is produced" (`?how=1`) with the real reference data and its FASRC steps; Fields calls
  its drawer "Real reference" (`?ref=1`). The one header control beside the tabs is the
  include-training toggle (`header.tsx`, `?training=1`, sticky for the session), shown only on the
  tabs whose numbers the training split changes.
- **Status** (landing): a conclusion and the next step (`statusModel.ts statusLead`: Generate, or
  Connect while FASRC is offline; the confirmed submission is a dialog with the step card), then the
  rows of `GET /api/realism/overview` in three groups (`statusGroups`): "Must be ready to generate"
  (the two priors the gate requires), "Change what is drawn" and "Used by the realism checks". Each
  row has the ingredient's state (dot and word), ONE verdict number (`rowVerdict`), its confirmed
  fix, what the records were made with in its own column (`recordsCell`) and a link to its tab.
  Fingerprints are shortened and raw facts folded in the `readiness` inspector.
- The ingredient tabs put their page actions on the description line (`WorkspaceActions`); no
  heading repeats that line.
- **Records**: split switch (train disabled with its reason), the viewer (LR, HR at matched
  surface brightness, Blurred HR, Clean — each tier chip's tooltip is the backend's `hint`; the
  SR tier appears only once the production SR was generated over the split),
  truth-marker chips as legend and filter, the truth-source table, then the census (Σ VIS /
  brightest-star histograms, a click opens that record; sources per arcmin² generated · prior ·
  Q1). Under the viewer, one caption line: the button that generates the split's SR
  (`recordsModel.ts recordSrAction`) and "N settings changed · Edit" (§11.6;
  not in the bar, which stays one row). The "Generate and sync" drawer (`?gen=1`) holds the step,
  the sync and the generation settings read-only.
- **Data toolbars** compact by levels instead of wrapping (`dataCommon.tsx DataBar compactable`,
  `dataModel.ts compactLevelFor`; `synthetic/README.md`): Records keeps ONE row. In the compact
  levels the split's worst state keeps its word (`dataModel.ts worstToneIndex`) and the others
  show their dot. The `cutouts` collection is served in electrons (MAGZERO), so the PSF cutouts
  have no page-side stretch; the gallery asks `/cutout-image?stretch=star`.
- **Galaxies** views `distributions` (default) · `relations` · `joint` · `templates` (the TNG
  atlas); **Stars** is one view (the VIS density panel with the trusted window — Q1 point
  sources, Q1 PHZ, the law, the generated stars; no Gaia series — then six color PDFs over the Q1
  color sample's VIS window, forward-noised model draws); **Noise** leads with
  "How a scene gets its noise" and compares realized background σ per band; **PSF** is the chain
  catalog → cutouts → ePSF (`?view=`, switching drops the other view's `?band=`; the ePSF view
  leads with "Used by the last generation run", the `psf_kinds` the records' provenance
  recorded — `GET /api/euclid-psf/inventory` `generation`, `psf/psfModel.ts generationPsfLine` — and
  falls back to what the synced ePSFs say for records generated before that stamp); **Fields**
  views `look` (default; the shared row drives both lanes' zoom and magnifier) · `stats` ·
  `detection`; `stats` draws pixel brightness in units of each band's background σ on an asinh
  axis with a synthetic − real quantile panel (`fields/noiseAxis.ts`, display only; `?axis=e` is the
  linear e⁻ view), and a stale cache shows its last result behind a badge with an explicit Measure
  button — it never runs on a visit.
- Labels (check labels, kickers, curve-group titles, trust boxes) are the UI face in sentence
  case; data values stay tabular mono.

### 11.9 Models: page notes

- `/models/<tab>`: universal, knees, spectra, train. One model is one network trained at several
  knees at once with ONE output image. The stars are injected into starless scenes during
  training, so there is no switch between targets with and without stars. The old `/models/starfull|starless/<tab>`
  URLs redirect, `?inspect=` kept. A bare `/models` returns to the last tab visited. The
  data endpoints keep their `/ensemble/` prefix (API.md), and a model's checkpoint folder is
  `ckpt/ensemble/member_NNN`. `register.ts` registers the inspector kind `member`.
- Names come from `shared/modelName` (short "257", "257 @ 200k"; long "EuclidPOLISH 257");
  a model keeps one color (`modelColor`) on Scores, the milestone lines and Spectra.
- **Scores** (`/models/universal`; `universal.ts`, `scores.ts`, pure): page actions on the
  description line (Compare on real sky with the ticked rows, Log to notebook, Run); a sentence
  that does not rank models when the test fields are older than a prior (`test_fields.predates`,
  with a warning linking Synthetic › Records) or the scored models were trained on different
  noise, or nothing says when the fields were made. Then "vs prod. †" carries the reason under the table, the milestones
  sentence drops the dB difference and Spectra says the same in one line (`scores.ts rankNote`). A figure measured
  against production names the model that was production then (`milestoneReference.ts`: "238" when production has moved, "the
  production of <date>" when no file says which). Real holes and R̃ count for production only when a `production` run
  stood for that model (`realPicks.ts`), else "not measured" links to Compare on the last run's tiles. Callouts with confirmed jobs; ONE table of the models and the unscored milestones (each
  run's last, `?ml=all` every one) with per-band ∫PSNR, Δ vs production (stale `*`), noise,
  steps, status and a row menu (score, pull, copy the milestone scoring command, make
  production; the command is run with `--no-poster`); the plot by training time or length; the long runs' milestones (the longest run
  first); the models on FASRC. No console job scores a milestone
  (`scripts/process_milestones.py`). Opening it reads caches only.
- **Knees** (`?view=` the attribution | the pixel types): which input knees a model reads, for
  which pixels; a sentence per drawn model, a note when no run covers production, the view switch
  and "New run…" on the description line. A run is read without samples; the field explorer asks
  `GET /api/knee-attribution/<run>/samples` for the shown field. **Spectra** (`?s=` power |
  coherence with the truth | direction): the power spectra of up to eight models on the synthetic
  test fields; Power says the amplitude kept at the LR Nyquist, draws the transfer and keeps the
  radial power in a collapsed section. Both start their one job after a confirm.
- The model inspector (`member:member_279`) badges the production model, which cannot be
  archived (Archive is in the "…" menu); an archived model is restored from its zip. A registered
  model's inspector opens with "Compare with production…" and its per-band scores, real holes and
  noise beside production's.
- **Train** offers the two networks, POLISH and EuclidPOLISH, one row per model, then the data
  options and the schedule. Its fields, their help and the values it starts from come from the
  training recipe on the server (the `task_params` of `ensemble_train` and
  `GET /ensemble/train/recipes.json`); `trainModel.ts` holds no setting, default or rule of its own,
  and a bad value comes back from the preview in the words of the recipe. Settings of the network,
  the loss and the penalties travel per model in `member_spec`, the others hold for the job. A clone
  of a job that used a setting that is gone says so (`retired` of the job). A fork takes its network
  from its source: as the models here tell it, else as the job that trained it recorded it
  (`recordedKind`); without either the clone keeps every recorded setting and Submit waits for a
  known source.
- The page reads: what to train, its data options and schedule (folded), how it differs from the
  recipe or from the cloned job, where and how long, and beside it (under it when narrow) "What
  will be submitted": the estimate, the partition and resources, each model's resolved settings,
  the raw command folded, and the submit. The confirmation shows the same facts
  (`trainSummary.ts` pure, `trainReview.tsx`, `trainWhere.tsx`). Page actions (Repeat last batch,
  Clone a past job, Reset to recipe) are `WorkspaceActions`.
- A new model's number is a forecast ("next free number, probably 280") while FASRC is offline or
  unknown, the job log is older than 2 days, or the newest model has no run on record (which the
  History page's missing-runs callout then says here too). No duration is shown before the length is
  stated. An estimate says which runs its rate comes from ("rough" when their settings differ), and
  a run of the same plan that hit its time limit makes it "More than N h".
- A continued model resumes from its last validation, an older one from its best checkpoint
  (`trainContinue.tsx`: the preview's `from_step`, else the scored checkpoint): the card, the finished-run note, "Up to step N" (which
  lists what each model trains) and the advice count from there. A clone tells the advisor its job
  (`cloned_job`). While the past jobs cannot be read, a `?from=` link cannot be submitted; while the
  models cannot be read, Continue and Fork say so with Retry.
- The partition is the step's free `test_partition` until the billed one is chosen; a time nobody
  typed is cut to its 12 h there. CPUs / memory / time come from the newest COMPLETED job of the
  same kind (`trainModel.ts defaultResources`, else the step's defaults), or from the cloned job;
  `?cpus=`, `?memory=`, `?time_limit=` (or `?mem=`, `?time=`) override them from a link, and each
  field says which of these set it. A linked time over 12 h takes the billed partition and says so.
  Under them the `ResourceAdvice` for the built params and
  partition, per model = per array task. A continued finished model restarts the cosine: the page
  says so and offers a fork (`?mode=fork&member=`); only models that stopped short get their target
  filled in. The advisor is told the picked models' network from the model list, and is not asked
  while the run is incomplete or their networks differ.
- The preview is `POST /ensemble/train/preview` from a debounced effect, also on open: a
  read-only exemption from "no effect POSTs" (it builds the names, the command, each model's
  settings and the differences locally; nothing reaches FASRC or starts a job). `?from=<jobid>`
  sends `compare_to`, which never reaches the command.
- **Notebook entries** (`notes.ts`, pure): `universalNote` — it lands on Notebook › Log (§11.6).

### 11.10 Sky: page notes

- **Atlas** (`atlas/`): default framing is the Q1 deep fields or the last inspected tile. Layer
  groups (`GET /api/sky/layers` `groups`): Real tiles, Targets, Scene inputs (each layer links its
  owning tab via the row's `home` — e.g. PSF stars → Synthetic › PSF, population cones →
  Synthetic › Galaxies `?how=1`), Coverage; fill actions live on their tabs, not in the layer
  popovers. Coverage layers (`atlas/specs.ts coverageFill`) are outlines below
  `MOC_FILL_MIN_FOV` (2°) unless the user set a fill. `?inspect=<target>` without `ra`/`dec`
  frames the inspected feature (`urlState.ts featureView`). `?obs=1` opens the JWST observations. Status-bar labels are sentence case; the values stay tabular mono.
- **Targets** (`targets/`): by science target, not by store — NEXUS × JWST, Poster galaxy, Lens
  candidates, Q1 galaxies, Cached tiles, and under "More" the legacy field and JWST pairs (`?set=`,
  comma list). ONE state vocabulary through `targets/model.ts` (current / stale / missing, plus
  "made by <model>"); one sentence per set, the flux SR/LR strip, the table sorted by flux ratio.
  A row's flux, holes and R̃ come only from the SR it names (production, else the legacy SR standing
  in): without them it shows "—" and stays out of the medians and the strip, never another model's;
  "Run production on stale" (confirmed; with Sources, the definitions link and Refresh it is a
  `WorkspaceActions` page action). `?for=compare&models=a,b` (Compare's "Pick in Targets") says who
  the tiles are picked for and carries the models back. A link carrying the old Catalog-eval keys (`?g=` groups,
  `?st=`) or old store ids is rewritten once (`legacyTargetsPatch`).
- **The tile card** (`tile:` / `realtile:`, `results/RealTileInspector.tsx`, §10.4): viewer first,
  "Compare models on this tile", "Open in Files" (the card's `files`), a danger zone for "Delete
  model outputs". `results/snugStage.ts` keeps the card's viewer snug to its images. It shows
  production first, named by the model that made it (`results/names.ts cardName`), with a "Model
  shown" select; "Open large" adds the JWST frame on a tile that has one.
- **Compare** (`compare/`): a plain visit opens the newest finished run that compares two or more
  models, today's production first (`results/model.ts defaultExperimentId`; `?exp=` wins). The
  answer comes first (`Comparison.tsx`: sentence, a note when production has moved on, pivot,
  viewer). `results/names.ts` names a run's models from its `resolved` map: production is the model
  it ran, badged "production" or "production then" (the notebook note too), and running a run again
  runs that model, never today's `production` in its place (`rerunSpecs`). The viewer shows only SRs
  still cached and names the others under it, with why a model cannot run here
  (`CompareViewer.tsx`). A list or image load that failed says so with Retry; it is never shown as
  an empty set or a missing section (Targets and the New-comparison target sets too). The metric definitions live once in the info
  popover (`?defs=1`, Targets links there; holes and R open with the glossary's words). New
  comparison (`?new=1`, at the top) is filled so one confirmed click remains: `?like=<expId>` takes
  that run's tiles, a bare `?new=1` the newest run's; a target set that cannot be chosen says why.
  The model picker (`results/ModelPicker.tsx`) lists production, the models and the milestones
  (folded, one row per run), each with `results/model.ts universalDetailText` (depth · steps ·
  knee · training hours); production's row is the model's name with a "production" badge, and the
  model's own row says it is the same network (the two cannot both be ticked); quick picks "Production + all models" and "Add all models". Universal
  specs rank right after production
  (`specRank` 1), so the viewer opens on production plus the first three universal models; they
  share one viridis ramp (`compare/model.ts specColors`); the history headline adds the best of
  the other models; `?new=1&models=a,b` preselects the drawer. Finished comparisons of models
  that are no longer offered still open with the names they were saved with. It is the only
  producer of the real-holes numbers Universal and Home read.
- **Tier labels come from the backend in plain words** (API.md "Labels"): the chip is the part
  before " · " — "LR VIS · HDU 1", "SR 279", "JWST (native)". The `jwst` tier's frame, chip and crop name
  the filter being drawn ("JWST F200W"); production outputs of more than one model, or of no recorded one,
  are "Production SR (…)", never one model's name. The pixel readout names each tier
  once (`viewer/barModel.ts readoutTierNames`: two tiers that would both read "Universal" keep
  "EuclidPOLISH 279" whole, and a milestone's chip is "257 @ 4M", the tier's `short_label`).
- **Freezing a crop** docks one named crop per tier under the frames (`viewer/Lens.tsx FrozenStrip`: Save crop,
  Export, Unfreeze); floating popups are for hovering only. A save that cannot happen, or that the server
  refuses, is said at once (readout status and toast, `viewer/SaveToasts.tsx`); a saved crop's toast opens
  Figures › Sheet (one row per model when the crop holds several). Each refusal is a toast of its own and a new
  frozen crop takes it away. One crop holds up to eight tiers, several models among them.

### 11.11 Figures: page notes

- **Plates** (`?plate=`): Galaxy population calibration, Galaxy distributions, Stellar population
  calibration, NEXUS comparison, Synthetic poster scene. Each carries one caption line — made
  with, current / stale, when (`plates/plateStatus.ts`) — and a resolution (150 · 300 · 600 dpi,
  `?dpi=`) with PNG · PDF · SVG: the calibration plates render at it; a NEXUS run's sheet or tile
  re-draws from the cached outputs (`api.ts plateExportUrl`; a legacy run keeps its PNG); the
  poster scene is wrapped for print at it (`posterExportUrl`). The stellar plate draws no Gaia
  counts (the paper's `build_figures.py` asks for them). The NEXUS model defaults to production;
  Render stays disabled, naming the tiles, while it has not run on some ("Run in Sky ›
  Compare"). Every page names a model by `figures/names.ts` (the model behind `production`, never the role).
  Plates drawn with `production` use the stored production outputs: only current ones count as today's model,
  and the others are named by the model their label records, with a link to Sky › Targets.
- **Sheet**: the saved-crop pool (table or gallery, `?pool=`), the rows —
  recipes product × band, VIS · Y_E · J_E · H_E (one band in gray), VIS + H_E (VIS azure, H_E amber)
  or native — and the live A4 preview with its legend. A cell a column lacks does not blank the
  sheet: the preview, the full-size view and the downloads ask for `missing=blank`
  (`api.ts gridUrl(…, missing)`) and the server draws a gray "Not available" cell in place;
  `gridStatus` refuses only when no cell is available. The limits are named only once reached. A crop with
  several models adds one row product per model, "SR · EuclidPOLISH 279" (`sr@<spec>:<mode>`); "SR" is the
  crop's first SR, titled with its model when every column shares it, else "mixed models". "Common" lists each
  SR once and, past 16 rows, drops bands before products and says which. Downloads sit on the description
  line; an empty pool links to where a first crop is made (a list that did not load claims no emptiness).
- **Studies** (`?study=<id>`; `studies/`): saved comparisons of models (API.md "Model studies"). The list
  (an incomplete study says so; confirmed delete) and one study: what was frozen (summary line, facts, the
  sidecar note, provenance in Details), the selection (models, group by, color by, named selections
  saved to the study's sidecar), the six charts (`?chart=` knee · integrated · paired · gate · training ·
  real) and the attached fields. Every chart draws the backend's chart table (`…/figure/<chart>.csv`,
  `api.ts useStudyCsv`), the rows its PDF / PNG / SVG export draws, so the page never recomputes a
  statistic (the paired bootstrap included); each has Export (dpi · PDF · PNG · SVG · CSV, the links
  carry the selection, `model.ts figureUrl / csvUrl`) and "Log to notebook" citing the study id and the
  manifest sha256. Fields are fetched only by their buttons (one fetch at a time console-wide: the
  buttons wait while any `study-fetch` job runs); a fetched field opens in the `study` viewer, with
  chips for the SRs already fetched.
- `figures/model.ts viewerLink` sends a saved crop back to its source: a real tile to its Sky ›
  Targets card, a record to Synthetic › Records. A crop of a synthetic stamp or of a
  viewer collection that no longer exists keeps its card and has no link.

### 11.12 Files: page notes

- One page, also reachable from the top bar's "Open a file", ⌘K and every FITS
  action ("Open in Files"). A results FITS opens on LR color | SR color, drawn in color (a
  per-viewer Lupton override, `model.ts compareDisplay`; the Display panel stays VIS); a bright
  file's white point comes from the server and the page seeds the knee from its p99.9
  (`model.ts brightExposure`). Under about 240 px of title the file actions wrap below it. The HDU picker is labeled "HDU" (name first); the viewer's chips
  pick the images. A squeezed breadcrumb gives way in the middle (`model.ts middleSplit`). The
  per-frame statistics are one table.

### 11.13 Runs: page notes

- **Live**: one list of running local jobs and live SLURM jobs (`?scope=`), the selected job's
  monitor, the fail-stop submission queue. Nothing reads "FASRC offline" or "Nothing is running"
  before the status answers, and while cluster jobs cannot be seen the empty list says they are
  unknown, never that nothing runs; the same holds for local jobs when the job list fails.
- **History**: one ledger of the finished runs (SLURM + local), filtered by source / age
  (`?since=24h|7d`) / step / state / campaign (`?campaign=current` = the jobs the active campaign
  logged), sorted and dated by when each ended (submitted when it has no end), with labeled Clone
  (a training run opens Models › Train on `?from=<jobid>`) and Logs; a run submitted outside the
  console is marked CLI. Above the list: how old the job log is, how many runs have no end state,
  and a callout when a model on disk is newer than every recorded run. "Import runs from FASRC…"
  (header menu) confirms first and says what it reads. The selected run's card (`RunCard.tsx`)
  puts the failure first, offers "Repeat with …" (a Train link with `?from=<jobid>` and the larger
  `mem` or `time`) and shows the saved log lines offline. A training run is described by the
  server's resolved summary, not by its run-wide params (a model may override them). A run
  named in the address is brought into view once both the table and its card are on the page. `?model=279` keeps the runs
  whose params name that model (`modelNumbers`), never a text match. The pure rules are
  `historyModel.ts`.
- **Resources** (`?step=`, default `ensemble_train`):
  what past runs asked for vs used, from the local job ledger's sacct + Jobstats accounting (`GET
  /api/fasrc/resources[/<step>]`, offline; opening only reads). The step list (runs, completed
  share, OOM / timeout badges, median CPU efficiency and GPU utilization) beside the picked step: one
  `SummaryLine` (completed of finished, then what ran out of memory, timed out, failed…), the medians
  and the allocated-but-unused CPU / GPU / memory hours as `FactsList`s (no tiles: §9.2), the
  recommendation "For the next run like the last one" (the advisor on the latest counted run's
  params and the step defaults) with "Submit in <home>" (`resourcesModel.ts submitHome`: Models ›
  Train, Synthetic › Records' generate drawer, else Runs › Steps), the two per-run charts (peak
  memory vs requested, elapsed vs time limit: oldest → newest, the request dashed, OOM / TIMEOUT
  runs as status-coloured diamonds) and the recent runs with requested-vs-used bars (a row opens the
  `job:slurm/<id>` inspector). Every allocation is per array task; on GPU steps a caption says the
  GPU memory % is no usage number (TensorFlow preallocates the card).
- **Steps**: the step catalog grouped by stage (`?stage=`), one step's card (`?step=`,
  `?clone=`), each linking the tab whose drawer embeds it. Training is not set up here:
  `ensemble_train` shows a handover to Models › Train with its past runs
  (`steps/TrainingHandover.tsx`), and its `?clone=` opens `/models/train?from=`. Below 900 px a
  chosen step folds the catalog into a select. A clone lists what its run recorded that the form
  has no field for, and is not called a clone when nothing was taken over (`stepForm.ts
  cloneLoss`).

### 11.14 Notebook: page notes

- **Log**: the campaign bar (New campaign, Back up…, Push; Save snapshot in its menu), the New
  entry card — prefilled from `?entry=&from=` when a page's "Log to notebook" sent one; both leave
  the URL once the entry is added, and only its "Append entry" writes — then the notebook, newest
  entry first (`?nbnew=0` for oldest), a "Jump to a day" menu and, on a page ≥ 1100 px, the day
  outline (`model.ts notebookOrder / notebookDays`). With no active campaign there is no bar:
  `CampaignBar.tsx NoCampaign` (Log and Backups) says what a campaign is and holds the one New
  campaign… button, and links the archive only when something is in it.
- **Backups**: model, FITS and image backups (`?show=`, the kind chips carry the counts) and the
  archived campaigns (`?show=campaigns`), each with ⏱ time travel. **Sandboxes**: the running
  time-travel servers.

### 11.15 System: page notes

- **Connections**: FASRC, the Euclid archive session (`used_by` names the tabs that need it),
  FASRC-side credentials, the TNG token; single-column cards under one line stating the three
  sessions (unknown while offline).
- **Config**: the one editor of `job_config.json` (with the 409 conflict flow). The
  range and the choices of a training setting come from the server (`limits`). Each group header links
  the tab that judges it (`model.ts groupHome`), which links back with "N settings changed · Edit"
  (§11.6); `?group=&changed=1` opens on one group's changed settings. Unsaved edits show in a
  bottom bar (old → new, Discard, Save) and leaving the page asks first (`configLeaveGuard.tsx`);
  each training group says whether continued models keep their own values, from the
  `kept_by_continued` of `GET /api/config`; the plateau guard's settings fold while it is off. Star density is read-only (set by
  the active stellar prior).
- **Lineage**: a lookup — search a product, see its lineage in the side card; verdicts are the
  Loop's (`/api/system/loop`); the table says "showing 1,000 of N" when the server caps it. Models are named by `modelName`,
  production as a badge (`provenance/ModelsCell.tsx`).
- **Code**: are this laptop, the server and FASRC on the same commit (`model.ts codeSentence`);
  `?side=fasrc` opens on the FASRC checkout. **Storage**: the laptop disk and data roots, FASRC
  storage (`?side=fasrc`), the evaluation maintenance; one threshold sets the badge and Home's
  alert. **Appearance**: theme, accent, density, layout, and one line saying how images are shown
  (`model.ts imagesLine`) with "Open Display panel" — the panel is the one place they change.

## 12. Viewer engine: `viewer/`

The one image viewer of the console. Full reference: `src/viewer/README.md` (props, API,
URL keys, display binding, interactions, how each feature works, adding a collection tier).

```tsx
import { ImageViewer, type ViewerApi } from "../../viewer";
<ImageViewer collection="nexus-field" params={{ field }} tiers={["lr", "sr", "jwst"]} urlKey="nexus"
  toolbar="full" onReady={(api) => (ref.current = api)} onState={(s) => setIndex(s.index)} />
api.goToId("nexus-…/0200"); api.zoomTo(268.24, 65.19, 5); api.getReadout(); api.setView({ color: "lupton" });
api.zoomBy(1.5); api.setTool("lens"); api.setFocus(true);   // one integer-pixel zoom step, the magnifier, Open large
```

- **Fit.** The viewer fits its own frames under its own top: height = stage viewport − (viewer
  top − stage top + scroll) − its bar, Display row and readout − 8 px, clamped by 160 px
  (`fit.ts` `heightUnderTop`), refitting when anything above it changes height. Pages place the
  viewer directly; there is no page-side fit wrapper. "Auto" picks the arrangement whose rows fit, each empty cell costing 6 %, one row
  within 2 % of the best.
- **Look.** One dark light table: a bar of at most two rows (a narrow viewer, 300–480 px,
  collapses the band / tier chips and moves export, layout, tools, compare and zoom into a More
  menu; "Open large" is always visible), a Display row under the bar (knee, brightness,
  stretch; "More display settings" in a wide, short two-column popover whose histogram is a
  page of its own, so it never scrolls), the frames, and a readout of 1–4 reserved lines. A viewer narrower than 480 px opens with at most two tiers unless the URL names them.
  A tier the object lacks is dimmed with its reason; one with no coverage (< 1 % and < 1000
  finite values) shows "No JWST data here" and reads "no data"; a sparse one (< 1 % but a real
  corner of data) is painted with a quiet caption at its foot.
- **Pixel-exact fit**: the whole image is snapped to an integer multiple of native pixels in
  device pixels when that keeps ≥ 80 % of the cell (always with the layout menu's "Pixel-exact
  fit"); the zoom steps land on integer
  magnifications up to 64×, then go on continuously to the maximum (`draw.ts`).

- **Display binding (C7).** Effective settings are `mergeDisplay(useDisplay, override)`. A linked
  viewer's toolbar, keyboard and histogram edits write the Display panel store; fields a viewer
  overrides (`setView`, the `display` prop, `?v.<k>.c`) stay per-viewer; the viewer's link toggle
  copies the current settings into its own override. The default is the locked absolute asinh
  transfer, held to recorded outputs by golden tests; stretches, colormaps, black
  point and invert are opt-in. `matchSurfaceBrightness` (each e⁻ tier × (ref / pixscale)² before the
  stretch, ref = the coarsest shown; off = bit-identical) is on for real sky until the user chooses, with a
  switch on the Display row; readouts and exports stay in e⁻ per native pixel. NaN pixels
  take `nanColor` (a neutral dark gray by default). The per-viewer link switch reads "Use the
  page-wide display settings".
- **Color keys and linking**: while linked, a viewer's Q–Y keys and color chips set the Display panel color, so
  every linked viewer follows; unlink for per-viewer color. The JWST "temperature" chip is a
  per-viewer override.
- **Geometry**: pan/zoom, the lens and exported crops are matched across tiers through each
  tier's `X-Cube-WCS` (normalized position only without one); pointer coordinates are measured
  from the frame's padding box (inside its 1 px border).
- **URL state** (`urlKey`): `v.<k>.id` (or `.i`), `.t` tiers, `.r` residual tiers, `.z` view,
  `.c` color override; the default (mount-time) state is not written, nor a tier set the object
  has none of. The object is resolved before the tiers are filtered by its own `tiers`. All
  viewers flush their URL writes in one tick.
- **Prefetch**: only a navigating viewer (`nav`) warms its neighbors, each with its own
  `meta.objects[j].tiers`.
- **Wheel** follows `display.wheel` (default: zoom only when the viewer is focused or ⌘/Ctrl is held;
  a plain wheel scrolls the page).
- **Other surfaces** that need the viewer's color use `prepareCore` + `transferCore` from
  `viewer/color.ts`.
- **Backend contract**: `/viewer/meta` + `/viewer/cube` with the `X-Cube-*` headers of C6
  (`euclid_polish_lab/web/API.md`); errors are shown verbatim.
