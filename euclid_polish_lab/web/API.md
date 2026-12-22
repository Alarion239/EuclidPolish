# EuclidPolish web console — HTTP API

The Flask backend (`euclid_polish_lab/web/`) serves the React console (SPA) and
every endpoint it calls. This file is the reference for the frontend and for
changes of the server: **document each endpoint you add, change or
delete here**. `tests/test_api_docs.py` fails when the endpoint tables below
drift from `app.url_map` (a route missing or stale, different methods, or a
different FASRC gate mark).

`C1` … `C9` name the contracts between the server and the frontend;
each is described where it is used.

## Conventions

Text the server writes for a page is in American spelling. Labels and notes stored in cached
plots and fitted priors are respelled as they are served (`helpers/american.py`, display keys
only); files, keys, addresses and identifiers keep their spelling.

### Security boundary (loopback, zero login)

- The server binds to loopback only (`validate_bind_host`: `127.0.0.1`, `::1`,
  `localhost`).
- **Host allowlist.** `app.config["TRUSTED_HOSTS"] = ["localhost",
  "127.0.0.1", "[::1]", "::1"]` (Werkzeug compares the `Host` header without
  its port). Any other `Host` — a DNS-rebinding page, a LAN name — gets
  **400** before any other hook or handler runs:
  `{"ok": false, "error": "untrusted Host header", "code": "untrusted_host"}`
  for `/api/*` or JSON requests, plain text otherwise.
- **Mutations are POST-only** (or PUT/PATCH/DELETE), never GET, so a
  cross-site `<img src>` cannot trigger them. Unsafe methods are refused with
  **403** `{"ok": false, "error": "cross-origin request rejected"}` when
  `Sec-Fetch-Site: cross-site` or an `Origin` that differs from the request's
  own origin is sent. Bodies are form-encoded (`application/x-www-form-urlencoded`
  or multipart) unless an endpoint says it accepts JSON.
- **Work-doing GETs refuse cross-site requests.** A `<img src>` on a hostile
  page carries our `Host`, so the few GETs that still do work for the user —
  `?fresh=1` re-renders and the FASRC file pulls behind links — honor it only
  for a same-origin request (`security.is_same_origin_request`:
  `Sec-Fetch-Site` `same-origin`/`none` or absent, and a matching `Origin` when
  sent; `same-site` is another localhost port and is refused). Their POST
  forms are the state-changing way (`POST /api/evaluation/angular-power-spectrum`,
  `POST /api/fasrc/file/fetch`). A cross-site GET of a figure/payload that
  is not cached yet gets **404** `{"ok": false, "error": "not rendered yet …"}`
  instead of a render (`security.refuse_cross_site_cache_fill`: the
  evaluation PNGs). Queue promotion is never a GET side
  effect (server-side ticker, see `/api/fasrc/current-submission`).
- **Security headers on every response** (errors and refusals included):
  `X-Frame-Options: DENY`, `Content-Security-Policy: frame-ancestors 'none'`
  (a framed console would make the frame's POSTs same-origin),
  `X-Content-Type-Options: nosniff`, `Referrer-Policy: same-origin`
  (`security.register_security_headers`).
- Hook order in `create_app`: Host allowlist → cross-origin mutation guard →
  SPA shell / redirects → FASRC gate → handler; after the handler the static
  caching and then the security headers.

### Static assets

- Content-hashed Vite chunks under `/static/dist/assets/` (`<name>-<hash>.<ext>`)
  are served `Cache-Control: public, max-age=31536000, immutable`; the SPA shell
  (`index.html`, answered for page paths) and unhashed files keep `no-cache`.
- Text assets (JS, CSS, JSON, SVG, WASM) ≥ 1 KB are gzip-compressed when the
  request accepts `gzip` (`Content-Encoding: gzip`, `Vary: Accept-Encoding`,
  ETag `"<etag>-gzip"`, a matching `If-None-Match` → 304); compressed bytes are
  memoized per file (path, mtime, size). Range requests are sent uncompressed
  (`static_assets.py`).

### Errors

- JSON endpoints report failures as `{"ok": false, "error": "<message>",
  "code"?: "<machine code>"}` with a 4xx/5xx status. Known codes:
  `fasrc_offline` (503, below), `untrusted_host` (400) and `busy` (409: a
  single-run job of that kind is already running for another request; the
  body carries the running `job_id`).
- **Every HTTP error under `/api/`** (routing 404/405, `abort()`, an unhandled
  exception's 500) is JSON `{"ok": false, "error": "<description>"}` with its
  status — `create_app` registers the whole `/api/` prefix. A few older
  handlers still answer `{"error": ...}` without `ok` on purpose-built
  failures; new endpoints must use the shape above. Everything under
  `/viewer/` is JSON the same way (collection errors, unknown routes,
  unhandled exceptions — contract C6).
- **Integer query arguments** go through `errors.int_arg`: a malformed value
  (`limit=abc`, `skip=1.5`) is a 400 `{ok:false, error}` — never a silent
  fallback to the default. Page offsets / limits are clamped to their range.
- **Single-run jobs** (`jobs.start_exclusive`): posting the same request while
  its job runs re-attaches — 200 `{ok, job_id, already_running: true}`; a
  different request of a kind that must not overlap is 409
  `{ok:false, code:"busy", error, job_id}`.
- **Prefix-wide JSON errors** (`euclid_polish_lab/web/errors.py`): Flask keeps
  one handler per exception class, so a route module must **never** register
  its own `@app.errorhandler(HTTPException)` (it would silently replace
  another module's). Call `errors.json_errors_for(app, "/prefix/")` from the
  module's `register(app)` instead: the first call installs the app's single
  path-dispatching handler (`errors.json_http_error`), later calls add
  prefixes (idempotent). Under a registered prefix every HTTP error — routing
  404/405 and an unhandled exception's 500 included — is `{ok: false, error}`
  with its status; other paths keep Flask's default. Registered today: `/api/`
  (`app.py`; covers every `/api/*` below), `/viewer/`,
  `/api/real/`, `/api/models`, `/api/experiments` (`routes/real.py`),
  `/api/knee-attribution` (`routes/knee_attribution.py`),
  `/api/sky/` (`routes/sky_atlas.py`), `/api/system` (`routes/system.py`),
  `/api/inspect`, `/inspect/` (`routes/files.py`), `/api/evaluation/`,
  `/eval-files/` (`routes/evaluation.py`), `/api/figures/` (`routes/figures.py`),
  `/ensemble/` (`routes/ensemble.py`), `/api/provenance` (`routes/provenance.py`) and
  `/view/` (`routes/galaxy_distributions.py`; the plates answer a reason such as "format
  must be png, pdf or svg" or which fit is missing).
  `tests/test_web_errors.py` fails if any other HTTPException handler exists.
- Other codes: `config_conflict` (409, `/api/config/save`), `refused_files`
  (409) / `no_selection` (400) (`/git/commit`), `confirm_required` (400,
  `/api/evaluation/sync`).

### FASRC gate (contract C4)

The console is **offline-first**: every endpoint works with FASRC
disconnected, except the handlers marked with
`@requires_fasrc` (`euclid_polish_lab/web/fasrc_gate.py`; the **Gate** column
below says `fasrc`). While the shared SSH session is down a marked handler is
never entered; the request gets **503**

```json
{"ok": false, "error": "FASRC not connected", "code": "fasrc_offline"}
```

- Mark a handler that needs `STATE.ssh`, `remote.*`, a `fasrc_fetcher` pull,
  rsync or another SSH helper **and has no local fallback**. Decorator order
  does not matter (`@app.route(...)` then `@requires_fasrc`, or the reverse).
- Handlers that degrade gracefully offline (report `connected: false`, serve
  the local cache, or run a job that self-connects via `ensure_ssh_connected`
  and reports failure in the job) stay unmarked and are listed with their
  reason in `GRACEFUL` in `tests/test_fasrc_gate.py`. Two checks there keep
  the marks honest: an AST audit that follows every helper chain across all
  `euclid_polish` modules (calls *and* job targets handed to `spawn`) fails on
  any SSH-reaching handler that is neither marked nor listed, and a runtime
  sweep requests every argument-free GET offline with ssh/rsync/scp blocked
  (marked → the offline 503; unmarked → no SSH attempt, answers promptly).
- Always reachable offline: `GET /api/fasrc/status` (with `last_error`: the
  startup auto-connect error or the last failed connect, `null` after a
  successful connect or a manual disconnect), `GET/POST /api/fasrc/config`,
  `POST /api/fasrc/connect`, `POST /api/fasrc/disconnect`,
  `POST /api/connection/retry` (which answers its own 502 error, never the
  gate's), the jobs and version endpoints, and every local-data endpoint.
- Nothing redirects to a connection-error page: a GET of `/connection-error`
  308s to `/system/connections` (C1). Connect with `POST /api/fasrc/connect`
  or `POST /api/connection/retry`.

### Local background jobs (contract C2)

Long-running work runs in the in-process job registry
(`euclid_polish_lab/web/jobs.py`, `REGISTRY.spawn(label, target, kind=None)`).
An endpoint that starts one returns `{"ok": true, "job_id": "<8 hex>"}` (older
endpoints return just `{"job_id": ...}`); the client then polls
`GET /api/jobs/<job_id>` (or the list).

Job dict:

```jsonc
{
  "job_id": "3f9c2a1b", "label": "FASRC: update conda environment",
  "kind": "fasrc-env-update",          // free-form tag or null
  "status": "running",                 // running | done | failed | cancelled
  "started": 1790000000.0, "finished": null, "duration": 12.3,
  "error": null,                       // message + traceback when failed
  "cancellable": true,                 // running and no cancel requested yet
  "cancel_requested": false,
  "result": null,                      // done only: JSON-safe return value ≤ 64 KB, else null
  "log": "…last 4000 chars…",          // null in ?summary=1 listings
  "log_truncated": false,
  "progress": {"current": 3, "total": 10, "pct": 30.0, "label": "…",
               "stage_elapsed": 4.2, "rate_per_second": 0.7,
               "eta_seconds": 10.0, "updated_ago_seconds": 0.4}
}
```

- **Cancel** is cooperative: `POST /api/jobs/<id>/cancel` flags the job; it
  becomes `cancelled` when its target next calls `cap.tick(...)` (or a tqdm
  update inside `cap.tqdm_hook`), which raise `JobCancelled` (a
  `BaseException`, so a target's `except Exception` cannot swallow it).
  Long targets should tick (or call `cap.check_cancelled()`) regularly.
- The registry keeps at most **200 finished jobs** (oldest evicted); running
  jobs are never evicted. Jobs do not survive a server restart.
- Known kinds: `fasrc-env-update`, `fasrc-accounting` (reconcile / re-pull
  sacct), `fasrc-mirror` (pull the model checkpoints), `tng-radii`, `real-tile` (cache a 25.6″
  tile, optionally + models), `real-experiment`, `jwst-discover`, `jwst-pair`
  (contract C9), `system-disk-usage` (`helpers/system_facts.py`), `nexus-inference`
  (`routes/jwst_euclid.py`), `figure-nexus-plates` (`routes/figures.py`), `study-fetch` (`routes/studies.py`), `sky-sync`,
  `sky-generate-sr`, `psf-sync`, `tng-properties`, `tng-result` (the Synthetic and Models record routes),
  `storage-purge-stale` ("Storage: delete stale cubes", `helpers/stale_purge.py`),
  `member-restore`, `universal-score`, `universal-pull` (`routes/ensemble.py`; the
  last two one at a time each).
- **Stale-cube purge.** Archiving or pulling a model, the FASRC mirror and a
  records sync request a purge (`<vis>/ensemble/stale_purge_pending.json`);
  when no job runs, a registry finish hook starts one `storage-purge-stale` job.
  It deletes the entries of the experiments' SR cache that their model can no
  longer reuse (another checkpoint than its current one, or a model that is
  gone; milestones are kept) and returns `{member_sr_cache{bytes_freed,
  files_deleted, members[]}, bytes_freed, files_deleted}`. No HTTP route
  starts it.

### Pages and redirects (contract C1)

`euclid_polish_lab/web/spa_routes.json` (version 2, the "Loop console" rail:
`/`, `/synthetic/<tab>`, `/models/<tab>`, `/sky/<tab>`, `/figures/<tab>`,
`/files`, `/runs/<tab>`, `/notebook/<tab>`, `/system/<tab>`) is the single
source of truth for page URLs (`euclid_polish_lab/web/spa_routes.py`:
`load_manifest`, `is_page_path`, `redirect_target`; the SPA's
`app/manifest.ts` mirrors it). A GET/HEAD of a **page path** — a workspace
path, optionally followed by one `/<tab>` from
its tabs — serves `static/dist/index.html` (503 plain-text build hint when the
bundle is missing). A GET/HEAD of a **redirect source** answers **308** to its
target. Redirects are tried in this order, first match wins:

- `redirectRules` (query-aware): `from` is a path pattern whose `:name`
  segments bind one segment each, restricted to `params[name]`; `query`
  requires keys (`"*"` any value, a string, or a list of allowed values). The
  target is `to` with `:name` substituted; its query is the original pairs
  (order kept) after `drop`, `rename`, `map` (value per key), `prefix` and
  `set` (replace or append), form-encoded like the browser's
  `URLSearchParams` (e.g. `/ensemble/starless/curves?layout=time` →
  `/runs/history?step=ensemble_train`, `/sky/results?source=tile` →
  `/sky/targets?set=cached`).
- `redirects` (exact path, trailing slash ignored): the query string is
  appended untouched (`/inspect?fits=a.fits` → `/files?fits=a.fits`).
- `/app/<rest>` → `/<rest>` with every leading slash, backslash or control
  character of `<rest>` collapsed into one `/` (so `/app//evil.example` →
  `/evil.example`, never the protocol-relative `//evil.example`: no open
  redirect).

No target is itself a redirect, and `spa_redirect_cases.json` (next to the
manifest) pins Flask and the SPA to byte-identical targets for every old
URL. Other methods never get the shell or a redirect, and non-page paths that
share a prefix with a page or an old page (`/ensemble/members.json`,
`/inspect/preview.png`) reach their own handlers; backend URLs never move
with the pages.

### Route modules

`euclid_polish_lab/web/routes/__init__.py` exposes `MODULES`, the tuple of route
modules `create_app` registers (each has `register(app)`). Adding a route
group is one import + one tuple entry; `tests/test_route_registry.py` fails
when a `routes/*.py` file is not registered.

### FASRC step task parameters (contract C5)

Every registered FASRC step (`euclid_polish_lab/web/steps/`) declares
`task_params`: the knobs its `build_command` reads, as
`{name, type, default, help, min?, max?, choices?, required?}` with `type` ∈
`int | float | str | bool | choice | json`. A `default` of `null` means
"unset" (the step's own fallback / no CLI flag). Resources (`partition`,
`n_cpus`, `n_gpus`, `memory`, `time_limit`) and the knobs `/config` injects
(`job_config.FASRC_STEP_PARAMS`: scene counts, densities, PSF warp, LR
schedule, `vis_pixels` …) are not task params.

The fields of the training settings in `ensemble_train` follow from the training
recipe (`steps/training_settings.py`) and carry four more keys: `group`, the group
of the setting in the recipe (`network`, `loss`, `penalties`, `observation`,
`scene`, `schedule` or `execution`), `unset`, as text, the value that a run has
when the field stays empty, `kept`, whether a continued model keeps the value it
was trained with, and `list`, whether the text is a comma list. A bad value is
refused in the words of the recipe.

- `GET /api/fasrc/steps/status` publishes `task_params` and `last_params` (the
  typed task params of the step's newest `COMPLETED` run in the job log;
  blank values → `null`; `null` when it never completed). Fresh-entropy
  seeds — `ensemble_train.base_seed`, `psf_rotation_pool.seed`,
  `poster_cutout.seed` ("blank = random") — are **always** `null` there: the
  job DB stores the number drawn at submit, and prefilling it would replay
  the previous run's seeds (members are seeded `base_seed + i`).
- `POST /api/fasrc/steps/<id>/submit` fills **absent** task params with their
  defaults and validates present ones (type, range, choices); the first
  invalid one is **400** `{ok:false, error:"<name>: …"}`. An explicitly
  **blank** value (empty or whitespace — what a generic form posts for a
  cleared field) is treated like an absent one and takes the default, except
  where blank has its own documented meaning: a param with a `null` default,
  and the `euclid_query` cuts `magnitude_min`, `magnitude_limit`, `snr_min`
  ("blank = no cut"); those are stored as `""` (unset). A `required` param
  refuses a blank value. So a blank `num_stars` asks for 10,000 stars, never
  200. Before submitting **or queueing**, the route renders the job exactly
  as promotion will (prepare, payload staging, command — no SSH); a spec that
  cannot be built is **400** `{ok:false,error}` and is never enqueued (a
  build failure at promotion would halt the whole queue). The job DB/history
  keep the posted form strings plus the values a step resolves at submit
  (member names, a drawn base seed, the array width, filled defaults …).
  `euclid_query` defaults to the last real catalog run:
  `num_stars=10000, magnitude_min=18, magnitude_limit=19, snr_min=50`.
- `ensemble_train` also takes the multi-knee knobs `asinh_knees` (CSV of
  e⁻), `output_knee`, `knee_loss` (`plain|balanced`) and `evaluate_every`.
  A `member_spec` entry with `learn_output_knee: true` learns its output
  knee per band, starting at `output_knee` (default 0.1 e⁻) and bounded to
  0.01–10⁴ e⁻. A head saved before 2026-10-17 keeps its 0.1 e⁻ floor:
  checkpoints with no stored bounds are read with it.

### Viewer collections (contract C6)

Collections (`helpers/viewer_data.py`; one module each in `viewer/`): `sky`, `cutouts`, `evaluation`,
`archive-fields`, `real-field`, `jwst-euclid`, `nexus-field`,
`psfs`, `real` (contract C9, see *Real tiles* below), `fits` (any
inspectable FITS file, see *Files workspace* below), `study` (a model study's
attached fields, see *Model studies* below).

- **Study.** `?study=<id>`; objects = the study's uploaded fields (`id` = the
  field id, `kind`, `fetched`, `bytes`, `tiers`), tiers `lr`, `sr` (the
  study's frozen `gate` product), `mean`, `hr`, `bhr` (blurred on the fly with the field's
  target FWHM), `mask` (blackout holes, `arb`) and `member<i>` (hidden; the
  study's member order, `meta.member_labels`). Served from the fetched-field
  cache only: an object is `fetched` once its core products are, and lists
  `fetched_members` (member indices); its `tiers` hold every product tier it
  has but only the fetched `member<i>` tiers — the others are dimmed by the
  viewer with `meta.missing_tier_labels["member<i>"]` = "fetch member <N>
  first". An unfetched field's cube is 404
  "fetch the field first", an unfetched member tier 404 "fetch member <N>
  first" (the viewer never fetches). Real-tile fields carry `X-Cube-WCS`
  (SR grid = LR ×2).

- **Objects.** Every `meta.objects[i]` has a stable string `id` (`sky`:
  `"<subset>:<record index>"`; `cutouts`: star id; `evaluation`:
  the object sub-directory; `archive-fields`: sample id; `real-field`:
  `"<field_id>/<tile:03d>"`; `nexus-field`: `"<field_id>/<tile:04d>"`;
  `jwst-euclid`: pair id; `psfs`: `"cluster-NNN"`) and `ra`/`dec` (deg) when
  the object is on the sky and its position is finite (every real
  collection; `cutouts` from the star's `stars.csv` row, plus its `mag` —
  the navigator reads the synchronized FASRC mirror only, no SSH). Synthetic
  `sky` records have none. The `sky` collection's tiers are
  `dirty` (LR), `hr`, `bhr`, `clean` ("Clean (starless)", the starless scene
  — its own tier, never HR) and `sr` (listed only once the production SR was
  generated over the split, Synthetic › Records); each carries a one-sentence
  `hint` (what the tier is: the chip's tooltip; any collection's tier may);
  records are read by position through a
  header-scanned TFRecord offset index (`helpers/sky_records.py`), O(1) per
  cube. `archive-fields` objects carry the
  position-derived `field` and the manifest's `stored_field`.
- **`?id=` lookup.** `GET /viewer/cube/<collection>?id=<id>&tier=…` serves the
  object whose meta `id` matches (same collection params) instead of a
  positional index; `GET /viewer/meta/<collection>?id=<id>` adds `index` (its
  position). Unknown id → 404 `{"error": "unknown object id: <id>"}`; the
  cube route without `id` → 400. Every cube also sends `X-Cube-Index` (the
  resolved position, exposed).
- **Units.** Tiers may carry `unit` (`"e-"`, `"MJy/sr"`, `"ADU/s"`, `"arb"`)
  in the meta; each cube repeats it as `X-Cube-Unit` (PSF kernels
  and JWST color composites are `arb`; NEXUS/JWST native tiers
  are `MJy/sr`). The archive star cutouts (`cutouts`, ADU/s on disk) are
  served in electrons over each band's stack via their `MAGZERO` (label
  `… · e- via MAGZERO`), so the console's absolute e⁻ transfer shows them; a
  cutout without `MAGZERO` stays `ADU/s` with an `X-Cube-Display-Scale`.
  The meta's `unit` is the collection's usual unit (it does not open every
  cutout, so `cutouts` always says `e-`); a cube's `X-Cube-Unit` is the
  authority for that cube, and the viewer reads it first.
- **White point.** `meta.color.default_asinh` (K0; white at 30·K0 e⁻) is
  `Config.STRETCH_SCALE_E` for every collection except a bright `fits` file:
  when the selected plane's 99.99th percentile (e⁻) exceeds the default
  white (3000 e⁻), K0 = that percentile ÷ 30, shared by every tier of the
  file (the poster galaxy's core, 1.0 × 10⁵ e⁻, keeps its structure).
- **Labels.** Tier labels are plain words: the part before the first ` · `
  (or ` (`) is the chip ("LR VIS · HDU 1", "JWST (native)"); regime names are lower case ("starfull").
- **WCS.** `X-Cube-WCS` is compact JSON of the celestial WCS of *that tier's*
  pixel grid — `CTYPE1/2, CRVAL1/2, CRPIX1/2, CD1_1, CD1_2, CD2_1, CD2_2`
  (always the CD form), FITS 1-based convention, axis 1 = column (x), row 0
  of the cube = FITS y = 1. Present for every real tier: `evaluation`
  (`original_stack.fits`), `archive-fields` (VIS HDU), `real-field`
  (`original_stack.fits` shifted by the tile offset), `nexus-field` /
  `jwst-euclid` (the tile / product FITS), `cutouts` (VIS cutout). SR-grid
  tiers (SR and the saved planes of earlier runs) are the LR WCS magnified ×2:
  `CD/2`, `CRPIX → 2·CRPIX − 0.5`. Synthetic tiers (records, HR, PSFs) have
  none. Both headers are listed in `Access-Control-Expose-Headers`. The WCS
  is per cube only: it differs per object *and* tier, and computing it for
  every object at meta time would open every FITS, so `meta.tiers` carries
  no `wcs` (spec §9.4 "+ meta" is deliberately not implemented — a client
  learns a tier's WCS from the first cube it loads).
- **Channels.** FITS cubes are read channel-first, `.npy`/records
  channel-last, so cubes with more than four channels (multi-knee heads) are
  served as `(H, W, C)` with `C` channels (`X-Cube-Bands` = `ch0…` when the
  channels are not the four Euclid bands).
- **Saved combinations.** Runs saved while several networks were combined
  still open from disk. `evaluation`: tiers `LR, SR, mean, HR, BHR`, where
  `mean` ("Mean of members") exists only on the objects whose folder holds
  `mean.fits` (404 on the others). `real-field`: the saved `sr`, `comb_*` and
  `member<N>` planes of a field.
- **Evaluation geometry.** `eval/catalog_runner.enforce_object_sizes` crops
  every object FITS to the canonical 53² LR / 106² SR-grid stamp keeping the
  sky under each pixel: each file's `CRPIX1/2` moves by its crop offset and a
  2×-grid plane exactly twice the LR stack is cut at twice the LR offset, so
  the SR tiers stay the LR WCS ×2. Objects cropped before this fix keep a WCS
  off by their crop offset (≤ 1 LR px) until regenerated.

### Real tiles, model catalog, experiments (contract C9)

`routes/real.py` over `eval/{real_tiles,stored_models}/`, `eval/tile_experiments.py`
and `eval/real_metrics.py`.
Everything is local (the tile download talks to the public Euclid archive from
a local job): **nothing is FASRC-gated**.

- **Real tile** = four-band Euclid LR (`(H, W, 4)` electrons, bands
  `VIS,Y_E,J_E,H_E`) on a celestial grid, addressed `source/id` (ids never
  contain `/` or `,`). Sources: `nexus` (445 NEXUS × Euclid 255² tiles, JWST
  F200W; id `f200w-NNNN` = source index), `tile` (user-cached 25.6″ tiles,
  `data/euclid_inference/real_tiles/<id>/`: `lr_e.npy` (256, 256, 4) float32,
  `lr.fits` (4, 256, 256) with the VIS WCS, `raw/<band>.fits`,
  `manifest.json`; id `ra…_dec…`), `field` (every legacy 100-tile real field;
  id `<field id>-NNN`), `archive` (220 archive samples, ADU/s → e⁻ via
  MAGZERO; id `NNN`), `eval` (real evaluation objects; id = `out_subdir`),
  `poster` (one tile per target: `poster/<target>_lr.fits`, LR only, id
  `<target>`; the poster script's `*_results.fits` runs are never listed;
  WCS **constructed** north-up TAN from `RA/DEC/PIXSCALE`), `pair` (saved JWST × Euclid pairs; four-band once the
  pair's LR input exists, VIS-only before). Field labels are
  position-derived (`q1_field_for`).
- **Tile entry** (list rows and the card's base):
  `{source, id, ref:"source/id", label, ra, dec, field, shape:[H,W], pixscale,
  bands, model_ready, tiers:["lr", "jwst"?], has_jwst, polygon:[[ra,dec]×4],
  extras{…source specific: legacy_sr, grade, field_id, position_name…}}`. `extras.legacy_sr` is the SR the pre-C9 production
  pipeline wrote for the tile (a *legacy record*, below; `null` when none):
  NEXUS whole-field inference `tiles/starfull_combiner_NNNN.fits`, pair
  inference `starfull_inference/starfull_combiner.fits`, the evaluation
  `SR.fits` (no recorded model: listed, never a tier).
  Every legacy SR that names a C9 spec (NEXUS / pair `inference` + pair
  `model_inference`) is one of the tile's model outputs (the `models`
  rows below); the entry keeps them internally (`extras.legacy_outputs`, not
  serialized).
- **Model specs** (`eval/stored_models/model_list.list_specs`; every spec
  below resolves — experiments, `?models=` — but `GET /api/models` lists only
  production and the universal models / milestones numbered
  `panel.PANEL_FIRST_MODEL` (257) or later, `panel.panel_specs`).
  A spec is always one network:
  - `production`: the universal model the registry's `production` entry names;
    unavailable, with a `reason`, while none is chosen or its checkpoint
    cannot run. It has the fingerprint of that model's own spec.
  - `universal:member_<N>` (kind `universal`): each registered universal model,
    a single-image multi-knee model (aliases `universal:279`,
    `universal:279·psnr`); available while it has a checkpoint and an
    `origin.json` with a STARFULL recipe, otherwise unavailable with `reason`.
  - `milestone:member_<N>@<step>` (kind `milestone`): each pulled milestone of
    a long run; `details{milestone, member, step, target_steps,
    num_res_blocks}`.
  - `member:member_<N>` (kind `member`): each active registry member that is
    not universal (aliases `member:170`, `member:170·psnr`).

  `details{universal, class: "universal"|"member", num_res_blocks, steps,
  target_steps, batch_size, crops_per_field, knee: "learned"|"fixed",
  output_knee, jit_compile, mixed_precision, train_hours}` come from
  `origin.json` and `training_log.csv` only. A spec's `fingerprint` hashes the
  checkpoint fingerprint of its network.
- **Output store**: one SR per (tile, spec) at
  `data/euclid_inference/experiments/outputs/<source>/<id>/<slug>.fits`
  (`(4, 2H, 2W)` electrons, WCS = LR WCS ×2: `CD/2`, `CRPIX → 2·CRPIX − 0.5`)
  + `<slug>.json` `{spec, label, fingerprint, member_labels,
  member_fingerprints, lr_sha, shape, created, experiment_id, metrics}`; `slug` = spec with `:` → `-`. An output
  is `current` while its fingerprint equals the spec's now, `stale` when not,
  `unavailable` when the spec cannot run now. A saved output of a spec that no
  longer exists (`mean`, `rbf`, `gate:<name>`) is listed as `unavailable` and
  still opens as an image. The SRs of the networks are cached per tile
  under `experiments/cache/<source>/<id>/member_<N>.npy` keyed by checkpoint
  fingerprint + LR hash — **bounded**: ≤ 4 GiB over all tiles
  (`sr_cache.BUDGET_BYTES`), least-recently-used entries
  evicted, and no cache write while the data disk keeps less than
  `MIN_FREE_BYTES` (5 GiB) + the budget free (the SR is then used from memory
  for that tile only).
- **Model outputs of a tile** = the output store merged with the tile's
  **legacy records** (read in place, never copied; the store wins for a spec
  unless only the legacy SR is current): `{spec, slug, kind, label,
  fingerprint, member_labels, member_fingerprints, member_count,
  combiner_kind, combiner_fingerprint, identity{combiner_kind,
  combiner_fingerprint, member_fingerprints}|null, shape, file, path,
  created, origin: "nexus-field"|"pair", legacy: true,
  experiment_id: null, lr_sha: null}`. Its spec is the recorded `spec`
  (records since C9) else what the `combiner_kind` names (`spatial_gate` →
  `production`, `raw_incremental_minmeanmax_rbf` → `rbf`); its fingerprint is
  the recorded `spec_fingerprint`, else that of the one network it names (`null`
  for several networks, so never current), and
  its state is decided exactly like a store output's. A legacy
  SR is always served on the LR WCS ×2 (`CRPIX → 2·CRPIX − 0.5`), never its
  file's own header (older NEXUS SR files carry `2·CRPIX − 1`). The 445 cached
  NEXUS SRs (RBF era) therefore appear as `m:rbf` (`unavailable`) and the
  tiles' `production_state` is `stale` until the production model runs on them.
- **Production state** of a tile (`production_state`): `current` (its
  `production` output — store or legacy — carries the production fingerprint
  now), `stale` (that output is older, or only a legacy SR of the production
  pipeline exists, e.g. the RBF-era NEXUS SRs), `missing`.
- **Metrics** (`real_metrics.tile_metrics`, per band; version 1):
  `hole_pct` = % of the SR pixels under the brightest 1 % of LR pixels with
  `SR < 0.5 × LR/4` (`hole_pct_100sigma`, `n_bright_100sigma_px`: the same over
  the bright-1 % pixels that are also > 100 σ — on faint tiles the top 1 % is
  noise); enclosed-flux R around bright (> 100 σ, σ = 1.4826·MAD,
  background = median), locally dominant (brightest within ±1.5″) LR peaks
  that pass the central-pixel-fraction cut `F(1px)/F(3×3) ≤ 0.25` (VIS) /
  `≤ 0.14` (NISP): per peak `R = min over odd boxes 3–17 LR px (0.3–1.7″) of
  F_SR/F_LR` (background-subtracted); `n_peaks, n_artifacts, n_edge,
  pct_R_lt_0p8, pct_R_lt_0p5, median_R, min_R`; `flux_ratio = ΣSR/ΣLR`,
  `lr_flux_e, sr_flux_e, background_e, sigma_e, n_bright_px`; undefined →
  `null`. `peaks[band] = [[x, y, peak_e, cpf, R], …]` (LR px, ≤ 200).
  `summary` pools bands; experiment
  `summary[spec]` pools tiles (`real_metrics.aggregate`: holes weighted by
  bright pixels, R over the union of peaks).
- **Experiment record** (`GET /api/experiments/<id>`, id
  `YYYYMMDD-HHMMSS-xxxxxx`): `{version, id, label, created, finished,
  duration_s, status: running|done|failed|cancelled, job_id, tiles:["src/id"],
  models, skipped:{spec: reason}, fingerprints:{spec}, model_labels,
  resolved_models?:{spec: member name} (the networks of the run; records made
  since 2026-12-21), resolved,
  definitions, results:{"src/id":{spec:{state: computed|reused, fingerprint,
  file, metrics:{per_band, summary}}}}, summary:{spec:
  aggregate}, errors:{"src/id|spec": msg}, counts:{members_computed,
  members_reused, members_not_cached, members_evicted, outputs_computed,
  outputs_reused}}` — written progressively. `resolved` is added on read, not
  stored: `{spec:{model_id ("member_257")|null, current_production: bool|null}}`
  for every spec of `models` (`eval/experiment_models.py`). `model_id` comes
  from the spec itself, or for `production` from `resolved_models`, else the
  record's label (`Production · Universal 257`), else an output sidecar with
  the record's fingerprint; never from dates. `current_production` is true only
  for the checkpoint that is production now (a retrained model and another
  milestone are false; the milestone at production's served step is true);
  null when nothing says. One experiment computes at a
  time; a second waits (cancellable). A current output is `reused` without a
  model run: a store output with current metrics as is; a store output
  without metrics, or a current legacy SR, is scored (a legacy SR is then
  copied into the store with its metrics, `from_legacy` = its path). The
  runner (`stored_models.prediction.CheckpointRunner`) restores only the
  networks of the specs that will actually run; a spec already current on
  every tile restores none.
- **Viewer collection `real`**: `GET /viewer/meta/real?source=<source>&models=<spec,…>`
  (default models: production and the universal models / milestones the
  panel lists — numbered `panel.PANEL_FIRST_MODEL` (257) or later —
  with an output in that source; `?models=` still names any spec). Tiers `lr`
  (e⁻, LR WCS), `jwst` ("JWST (native)", for `source=nexus` "JWST · the filter matched to the shown band (native)", MJy/sr, its own WCS; `?jwst_band=`
  picks a pair filter; for `source=nexus` ONE cube of every cached NIRCam
  filter on the tile's F200W grid in Euclid band order — F090W, F115W, F150W,
  F200W — with color-meta entries `{display_only, pivot_um, euclid_band}`,
  so the band switch shows the filter matched to the shown Euclid band) when
  any tile has JWST, and `m:<spec>` (e⁻, SR WCS;
  models are named as on the page (`viewer/model_names.py`: "EuclidPOLISH 279",
  "EuclidPOLISH 257 at 4M steps", `short_label` "257 @ 4M"); a `production`
  tier and cube are named by the model that made them, with "· production"
  while current or "· stale", and the cube meta adds `made_by`
  (`universal:member_NNN`); production outputs that are not all of one
  recorded model make a tier "Production SR (279 on 12 tiles, 257 on 433)"
  (or "(model not recorded)"), `short_label` "Production SR";
  the tier label names what is served: the model, or — when
  every output of the spec in the source is a legacy SR that is not current
  — the kind, member count(s) and "legacy" (`RBF (10 or 20 members,
  legacy)`, `Mean (4 members, legacy)`), or the catalog label with
  `(a legacy SR on n of m tiles)` when only some are; the cube label gets
  ` · legacy` for a legacy SR and ` · stale` when not current; cube meta adds
  `model_state`, `legacy`; 404 "has not been run" when missing). Objects:
  `{id, label, ra, dec, field, ref, tiers, model_states:{spec: state},
  legacy_models:[spec…], model_ready}`; default models = production and the
  panel's universal models / milestones with an output (store or legacy) in
  the source; `?id=` works as for every
  collection.

| Methods | Path | Gate | Notes |
|---|---|---|---|
| GET, POST | `/api/experiments` |  | GET: `{experiments:[{id, label, created, finished, status, job_id, tiles, models, skipped, summary, errors, counts, resolved}]}` newest first. POST: start an experiment (local job `real-experiment`): `tiles` = comma list of `source/id`, `models` = comma list of specs, `label?`. `{ok, job_id, experiment_id, tiles, models (runnable), skipped:{spec: reason}}`. 400 bad/unknown spec (`unknown model spec 'x'`) or no runnable model; 404 unknown tile; 409 tile without four-band LR; **507** `{ok:false, code:"insufficient_storage", needed_bytes, free_bytes}` when the new outputs (`(4, 2H, 2W)` float32 per (tile, spec) not yet in the store) would leave < 5 GiB free. Job result: `{experiment_id, status, tiles, models, errors, counts}`. |
| GET | `/api/experiments/<experiment_id>` |  | The experiment record (above), with `resolved`; 404 unknown. |
| GET, POST | `/api/knee-attribution` |  | Knee attribution (`routes/knee_attribution.py`, spec `docs/superpowers/specs/2026-10-15-knee-attribution-design.md`). GET: `{runs:[{id, created, finished, status, models, synthetic, tiles, per_class, sampling, per_band, seed, version}]}` newest first. POST (form): `models` (comma list of `universal:`/`member:` specs, multi-knee only), `synthetic` (test fields, 0–100, default 20), `tiles` (comma list of `source/id`), `per_class` (1–256, default 24), `sampling` (`class` default: `per_class` pixels of each class; `uniform`: `per_band` pixels per band; `mixed`: both pooled, weights halved), `per_band` (1–8192, default 512), `seed`, `ablation?` (default on) → local job `knee-attribution`, `{ok, job_id, run_id}`; 400 `{ok:false, error}` (no model, a single-knee or unavailable model, out-of-range numbers, unknown tile, no fields). Job result `{run_id, status, errors}`. |
| GET | `/api/knee-attribution/models` |  | `{models:[{spec, label, kind, knees, depth, available, reason}]}`: the catalog's universal and member specs; `available` only for multi-knee ones (`reason` otherwise). |
| GET | `/api/knee-attribution/<run_id>` | `fields=1` | The run record. By default each field carries `n_samples` and no `samples` (under 1 MB; `/samples` gives one field, `fields=1` the whole record, tens of MB): `params`, `models:{spec:{knees, bands, depth, aggregate:{synthetic?, real?}, fields:[{ref, kind, shape, image, samples:{band, y, x, class, value_e, weight, knee_share, knee_share_own, knee_share_own_local, knee_share_local, ablation_share, band_share, sensitivity}}]}}` (record version 4: `weight` = field pixels a sample stands for, `knee_share_own*` = the split of the sample's own input band), `errors`; aggregates `{by_class:{band:{class:{knee_share, ablation_share, band_share, n}}}, by_brightness:{edges_e, bands:{band:{knee_share, n}}}, cross_band, n_samples}` (band keys `"0"`–`"3"`); 404 unknown. |
| GET | `/api/knee-attribution/<run_id>/samples` | `model` (spec), `field` (ref, e.g. `test/0`) | One field of one model with its samples: `{model, ref, kind, shape, image, noise_sigma_e, n_samples, samples{…}}`; 404 unknown run, model or field. |
| GET | `/api/knee-attribution/<run_id>/field/<model_slug>/<ref_slug>.png` | `band` (VIS/Y_E/J_E/H_E), `layer` (sr/lr) | One stored field as an asinh-scaled 8-bit PNG (rows as stored, so the samples' `y, x` index it); 404 unknown run/field, 400 bad band/layer. |
| GET | `/api/knee-attribution/pixel-types` |  | Pixel types (`helpers/knee_pixel_types/`): `{analyses:[{folder, run_id, model, created, kinds, files, params}], comparisons:[{folder, models:{name: spec}, runs:{name: run_id}, created, kinds, files, tag}]}`, newest first; `folder` is `<run_id>/<model_slug>` or `compare_<A>_vs_<B>[_<tag>]`. |
| GET | `/api/knee-attribution/pixel-types/file/<path:rel>` | `v` (ignored: a cache-buster) | `rel` = `<folder>/<name>`: one figure (`.png`) or `summary.json` of an analysis or comparison; 404 for anything outside the pixel-types folder. |
| POST | `/api/knee-attribution/pixel-types/analyse` |  | Form `run_id` (a finished run), `models?` (comma list of the run's specs; default all) → local job `knee-pixel-types` (~2 min per model), `{ok, job_id, run_id}`; 400 `{ok:false, error}`. |
| POST | `/api/knee-attribution/pixel-types/compare` |  | Form `a`, `b` (`<run_id>\|<model spec>`: two models, or one model in two runs; the runs must share a seed so they sampled the same pixels), `tag?` → local job `knee-pixel-types`, `{ok, job_id}`; 400 on a bad pair or different seeds. |
| GET | `/api/models` |  | `{regime:"starfull", production_kind ("universal", or null while no model is production), production{kind: "universal"\|null, spec (the model production runs: "universal:member_279", or "production" while none is chosen), name\|null, label, available, reason}, first_model (= `PANEL_FIRST_MODEL`, 257), models:[{spec, kind, label, slug, members, member_names, reads, n_members, available, reason, fingerprint, member_fingerprints, details (the Model specs bullet)}]}` — only the specs the panel lists (`panel.panel_specs`): production, then the universal models (`universal:member_<N>`, kind `universal`; `details` as in the Model specs bullet) and milestones numbered `first_model` or later; active members are left out (they still resolve as specs). `mean`, `rbf` and `gate:<variant>` name saved results only: asking to run one is refused with that sentence. `reads` = the checkpoint the spec runs (empty while no model is production), `members` the same, `n_members` = `len(reads)`. |
| GET | `/api/real/<source>` |  | `{source, label, description, count, tiles:[tile entry + models:{spec:{state, legacy, label, fingerprint, created, experiment_id, file, origin, summary, flux_ratio?{band: ΣSR/ΣLR}}} + production_state]}` (models = the tile's merged outputs; `flux_ratio` only on a scored output, so Sky › Targets plots and sorts the flux ratio without opening every card. An output that stores no metrics of its own, the whole-field NEXUS SR, takes `summary` and `flux_ratio` from the newest finished comparison that scored the same tile, spec and fingerprint). 404 unknown source. |
| GET | `/api/real/<source>/<identifier>` |  | Card: tile entry + `models:{spec:{state, legacy, label, kind, fingerprint, created, experiment_id, file, member_labels, combiner_kind, lr_sha, shape, origin, metrics{per_band, summary}, image_url}}` (store + legacy outputs; `metrics` as in the listing: the output's own, else the comparison's), `production_state`, `legacy` (= `extras.legacy_sr`: the pre-C9 production-pipeline SR record or `null`), `runnable_models`, `experiments:[ids]`, `disk{tile_bytes, output_bytes, cache_bytes (member-SR cache), legacy_bytes (NEXUS / pair legacy SR files), total_bytes}`, `q1_tile` (the containing Q1 tile), `image_urls{tier: url}` (one per `m:<spec>` with an output), `files{lr?, sr?, "m:<spec>"?: project-relative FITS path}` (what the card's "Open in Files" opens — `/files?fits=<path>`; only files inside the inspectable roots; `sr` is a catalog object's own evaluation SR), `viewer{collection:"real", params{source}, id}`. |
| POST | `/api/real/<source>/<identifier>/delete-outputs` |  | Delete the tile's cached model outputs and member-SR cache (never the LR itself): `{ok, ref, removed:[paths], removed_count, cache_bytes_freed}`. |
| GET | `/api/real/<source>/<identifier>/image.fits` |  | 2-D float32 FITS of one plane with its celestial WCS (CD form) for sky overlays: `tier` = `lr` (default) \| `jwst` \| `m:<spec>` (store output or legacy SR; SR WCS = LR WCS ×2), `band` = `VIS` (default) \| `Y_E` \| `J_E` \| `H_E` (JWST: its filter, or a Euclid band for the filter matched to it — VIS → F090W … H → F200W — default the first). Header `BUNIT` (`electron` / `MJy/sr`), `TIER`, `BAND`, `REALTILE` (+ `LEGACYSR` for a legacy SR). 400 bad tier/band; 404 missing tier. |
| GET | `/api/real/sources` |  | `{sources:[{id, label, description, count, model_ready, has_jwst, ready, reason}]}` for `nexus, tile, field, archive, eval, poster, pair`. |
| POST | `/api/real/tiles` |  | Cache a 25.6″ four-band tile at `ra`, `dec` (local job `real-tile`; Euclid archive, not FASRC): Q1 coverage is checked first against the committed MER polygons (400 `{ok:false, code:"outside_q1"}`; 400 `{ok:false, code:"unobserved_q1", tile}` when every containing tile is `rejected` — measured unobserved by the noise campaign — unless `force=1`); each band is cut from the Q1 tile whose polygon CONTAINS the point (observed tiles first, deepest inside), VIS cropped to the exact 256² grid, NISP registered onto its WCS, electrons via MAGZERO. Optional `run=production` then runs an experiment on it. `{ok, job_id, id, ref:"tile/<id>", experiment_id|null}`; job result `{tile, ref, experiment?}`. One job per tile id: the same position again while it caches re-attaches (`already_running: true`, `experiment_id: null`); other positions cache concurrently. |

### Sky atlas (contract C9, `routes/sky_atlas.py`)

`helpers/sky_atlas.py`; every layer is built from local files (memoized on
their mtimes, ≤ 30 s) and works offline. Layer groups, in the Layers panel's
order (`GROUPS`): `real` — the real tiles SR runs on (`nexus-tiles`,
`real-tiles`, `real-fields`, `poster`, `pairs` — polygons with `state` =
production state; `experiments`, the comparison tiles — points), `targets` —
the science targets (`eval-objects`, the reconstructed lens candidates and Q1
galaxies, colored by flux SR/LR; `lens-candidates`; `galaxies`), `inputs` — the
real data behind the synthetic scenes, each owned by a Synthetic tab (`stars`,
the FASRC-mirror `stars.csv`, 43k rows `[ra, dec, mag, flags]`, `flags` bit
`2^b` = valid cutout in band `b` ∈ VIS,Y_E,J_E,H_E; `psf-clusters`;
`noise-positions`; `population-cones`; `archive-fields`) and `coverage`
(`q1-tiles` 352 MER polygons with `levels_e`/`rejected`/`state`, `q1-fields`
cones, `nexus-footprint` hull of the NEXUS tile cells, `jwst-mast`). Each layer
row names its `home` — `{path, label}`, the tab that owns (and fills) its data,
e.g. `stars` → `/synthetic/psf?view=catalogue` "Synthetic › PSF",
`nexus-tiles` → `/sky/targets?set=nexus` "Sky › Targets".

Feature shapes (`GET /api/sky/layer/<id>`, always with `id, label, group, kind, count`):
`points` → `{columns:[…], rows:[[ra, dec, …]], inspect:{kind, prefix, id_column}}`
(row inspector entity `{kind}:{prefix}{row[id_column] or row index}`);
`polygons` → `{features:[{id, polygon:[[ra,dec],…], props, inspect:{kind, id}}]}`;
`circles` → `{features:[{id, ra, dec, radius_deg, props, inspect}]}`. Real
tiles inspect as `realtile:<source>/<id>`, others as `source:<layer>/<id>`.

| Methods | Path | Gate | Notes |
|---|---|---|---|
| GET | `/api/sky/at` |  | (Memoized: the real-tile listings are cached on the on-disk stamp of what they read — manifests and tile directories (for evaluation objects: `manifest.csv` and each `<sub>/` directory) — never on a timer, so a warm click answers in ~10 ms however long the server idled; any change is seen on the next request.) What covers `ra`, `dec`: `{ra, dec, field, in_q1, q1_observed (a containing tile is not rejected), q1_verdict: "observed"\|"unobserved"\|"outside", q1_tiles:[tile (incl. rejected) + margin_arcsec] (observed tiles first, each deepest first), best_tile, real_tiles:[{source, id, ref, label, has_jwst, state, inspect}], unreadable_sources:{source: reason} (a source whose list failed), nexus, pairs, jwst:[discovered footprints containing the point], jwst_discovered}`. 400 bad/missing coordinates. |
| POST | `/api/sky/jwst/discover` |  | JWST × Euclid discovery (local job `jwst-discover`; MAST, not FASRC): works like `euclid_polish_lab.catalog.jwst_overlap.discover`, which `scripts/find_jwst_euclid_overlap.py` runs (the same MAST cone query and cache in `data/jwst_euclid_overlap/mast/` — `jwst_overlap.mast_rows_for_scope` — plus its direct-imaging + public filters and CSV rows), with the exact test MAST `s_region` ∩ committed Q1 polygon done locally. Scope: `fields` (comma list: `EDF-N,EDF-S,EDF-F,LDN1641`) and/or `region=ra,dec,radius_deg` (≤ 10°); both empty = all Q1; `refresh=1` ignores the MAST cache. Results MERGE into `overlap.csv`/`overlap.json` (pairing input) and `jwst_footprints.json`. `{ok, job_id, tile_count, fields, region}`; job result = the discovery manifest + `footprint_count`. |
| GET | `/api/sky/jwst/footprints` |  | Cached MAST footprints near `ra`, `dec` within `r` deg (default 0.5, ≤ 5): `{ra, dec, r, ready, updated_utc, fields, count, truncated, footprints:[{obs_id, instrument, filters, target, proposal_id, exptime_s, ra, dec, polygons:[[[ra,dec],…]], status, euclid_tiles, fields}]}` (nearest first, ≤ 2000). |
| POST | `/api/sky/jwst/pair` |  | Download + align one JWST × Euclid pair, then build its four-band LR input (local job `jwst-pair`): `obs_id` (a discovered MAST observation → its location group) or `ra`, `dec` (inside one of the NEXUS × Euclid tile cells — their polygons, not the hull → a NEXUS cutout, `filter` F200W\|F444W; else the nearest discovered location within max(size/2, 15″)); `size_arcsec` (1–120, default 30); optional `run=<specs>`. 404 `code:"not_discovered"` when nothing covers it. `{ok, job_id, pair_id, ref:"pair/<id>", mode:"nexus"\|"archive"}`. NEXUS mode is a single-run job of kind `nexus-mosaic` (shared with `/api/jwst-euclid/nexus/download` and `/download-field`): the same pair again re-attaches (`already_running`), any other NEXUS mosaic job running → 409 `code:"busy"`. The crop streams only the mosaic rows it spans (`io/fits_plane.py`; tens of MB, never the 4.46 GB plane). The Euclid VIS box comes from the committed Q1 tiles containing the point (observed first, deepest inside first; the archive INTERSECTS search only outside every committed polygon) and must be ≥ 99.5 % observed, else the job fails (no partial pair is published); the pair manifest records `euclid_vis_tile_index` and `euclid_selection{method: q1_polygon\|archive_intersects, tile, coverage, tried}`. The pair becomes real source `pair`. |
| GET | `/api/sky/layer/<layer_id>` |  | One layer's features (shapes above); 404 unknown layer. |
| GET | `/api/sky/layers` |  | `{groups, layers:[{id, label, group, kind, count, bbox{ra_min, ra_max, dec_min, dec_max}\|null, style{color?, color_by?, colors?, shape?, size?, opacity?}, ready, reason, fill_action{method, url, label, requires_fasrc?, self_connects?, sync?}\|null, description, home{path, label}\|null, url}]}` (`groups` = the group ids in panel order). `requires_fasrc`: needs the console's FASRC connection; `self_connects`: the job opens its own FASRC connection (works from an offline console); `sync`: the POST answers the result directly (no `job_id`) — refresh right away. Layers are memoized on the stamp of their inputs (for results layers: the source listing, `outputs/<source>/<id>/` directories and the production fingerprint), never on a timer. |

### Files workspace (`routes/files.py`, `helpers/paths.py`, `helpers/fits_inspect/`, `helpers/fits_render.py`)

- **Roots** (`paths.inspect_roots()`, computed per request): evaluation
  results, Euclid inference, JWST × Euclid, Euclid sky, star cutouts, band
  PSFs, viewer results, population comparison, TNG SKIRT, `data/vis`, the
  FASRC cache, synthetic records, the repo's `poster/` and `output/`, and
  `tracking/`. Every path (`?fits=`, `?dir=`, the viewer's `path`) must
  resolve — symlinks expanded — inside one of them (403 otherwise). Browse
  entries resolving outside are dropped; hidden names are skipped. FITS names:
  `.fits .fit .fts` (+ `.gz`), `.fz`. All `/api/inspect*` and `/inspect/*`
  errors are JSON `{error}` with the status.
- **HDU summary** (headers only; a 1 GB mosaic lists at once): `index, name,
  ver, kind, type ("image"|"vector"|"table"|"empty"|"other"), shape (numpy
  order), dtype (from BITPIX), scaling{bscale,bzero}?, ndim, planes,
  plane_axes, bunit (inherited from the primary), wcs{ctype, ra, dec,
  pixscale_arcsec, width_arcsec, height_arcsec, fov_deg, corners,
  constructed}, bands (a 3-D cube's `BANDS` card, or the four Euclid bands
  for an unlabelled 4-plane cube: `bands_assumed`), band (2-D: `FILTER` or a
  `…VIS/Y_E/J_E/H_E` name; bare NISP letters `Y`/`J`/`H`, `…_Y`, `…NISP_Y`
  and a `FILTER` of `NISP_Y`/`J` map to `Y_E`/`J_E`/`H_E`), compressed,
  size_bytes, viewable, reason`;
  tables add `columns, nrows, ncols`. A header without a celestial WCS whose
  primary has `RA`/`DEC` + a `PIXSCALE` gets a constructed north-up TAN
  (`constructed: true`, the poster convention). `band_groups`: 2-D HDUs named
  `<prefix><band>` covering the four bands with one shape →
  `{id: "b:<prefix>", label, hdus, bands, shape, wcs, bunit}`. A `.gz` over
  256 MB lists only its primary (`scan_truncated`).
- **Track** (`POST /api/tracking/backup kind=fits|image path=`): the path check
  (`helpers/paths.resolve_trackable_file`) answers 400 / 403 / 404 with a JSON
  `{ok: false, error}` body even though `/api/tracking` is not a JSON-error prefix.
- **Planes** are memory-mapped (never whole-file reads) and binned for display
  (auto: longer side ≤ 2048; never above 4096): a block mean up to 4096² source
  pixels, a strided sample beyond. Served pixel `j` is centered on source pixel
  `bin·j + offset` and the served WCS is adjusted to match. `BSCALE`/`BZERO`
  are applied, `BLANK` → NaN. A gzip / tile-compressed plane over 512 MB is 413.
- **Viewer collection `fits`**: params `path` (required), `hdu` (an image HDU
  index or `b:<prefix>`; default the first band group, else the first viewable
  image), `stack`
  (`bands` default | `planes`), `bin` (1–256, default auto), `render`
  (`log`). Objects = the selected HDU's planes (`id` `p<k>`, label `VIS` /
  `plane k` / `[i, j]`; one object for a band cube or band group); tiers =
  every viewable image HDU (`h<index>`, label `<name in words> · HDU <index>`:
  "LR VIS · HDU 1", "SR Y · HDU 6"; beyond 12 hidden) + every band group
  (`b:<prefix>`, "LR colour · VIS Y J H"), so HDUs compare side by side. A
  bright file moves `meta.color.default_asinh` (White point, above). A
  non-selected HDU serves its own plane `k` (a 2-D HDU its only plane).
  `meta.fits = {path, hdu, planes, planes_truncated, stacked}`. Cubes carry
  `X-Cube-WCS` (binned), `X-Cube-Unit` (from `BUNIT`), channel names (bands,
  else the HDU name) and, for units other than e⁻, `X-Cube-Display-Scale`
  (robust bright end → white; values stay native). An archive-rate band
  (`BUNIT` ADU/s + `MAGZERO`) displays as its electrons instead (display
  scale = the MAGZERO factor, readout native); a band group of such HDUs is
  served in electrons (`e-`, label `… · e- via MAGZERO`) so its color
  composites are physical. Without any WCS or `PIXSCALE` the pixel scale is
  assumed to be the VIS 0.1″. A plane is picked with the viewer's object id
  (`initialId="p<k>"`, `?id=p<k>`); the Files page maps its one-shot
  `?slice=` (flat index, `i,j` multi-index or band name) to it.

## Endpoints

Gate `fasrc` = `@requires_fasrc` (503 `fasrc_offline` while disconnected).
"Local job" = returns a `job_id` for the jobs API above. Paths use Flask rule
syntax. Flask's own `/static/<path:filename>` is omitted.

No page of the console calls these addresses. They stay for scripts and for links that were saved:

- `/api/status`, `/inference-files/<path:relpath>`, `/api/fasrc/file/fetch`
- `/api/fasrc/mirror/status`, `/api/fasrc/mirror/trigger`
- `/api/evaluation/transformation`, `/api/evaluation/angular-power-spectrum`,
  `/api/evaluation/angular-power-spectrum.json`
- `/api/galaxy-distributions/fit-q1-counts`
- `/api/jwst-euclid/field/<identifier>/download/<kind>`

### Platform (`app.py`)

| Methods | Path | Gate | Notes |
|---|---|---|---|
| POST | `/api/connection/retry` |  | Retry the startup auto-connect. `{ok:true}` or 502 `{ok:false,error}`; the error is also kept as `last_error`. Works offline (never gated). |

### Jobs, version, files, inspector (`routes/files.py`)

| Methods | Path | Gate | Notes |
|---|---|---|---|
| GET | `/api/inspect` |  | FITS inspector payload for `?fits=<project-relative path>` (headers only, no pixels): `{file{basename,size,size_kb,mtime,compressed}, hdus:[HDU summary + cards], band_groups, scan_truncated, stamp, rel, root, roots, allowed_roots}` (see *Files workspace* below). |
| GET | `/api/inspect/browse` |  | File browser: no `dir` → the existing roots as entries; `dir` → its sub-directories + FITS files (`{dir, root, crumbs, entries, other, truncated}`); `q` → a bounded FITS-name search under `dir` (or every root). 403 outside the roots, 404 missing. |
| GET | `/api/inspect/image/stats` |  | Statistics + histogram of one plane (`hdu`, `plane`) at full resolution (`sampled` = stride above 4096² px); a 1-D HDU returns its `series` instead. |
| GET | `/api/inspect/table` |  | One page of a table HDU: `hdu`, `offset`, `limit` (1–2000, default 200), `sort` (column), `desc`. `{total, columns[{name,format,unit,dim,null,kind}], rows, row_index}`. |
| GET | `/api/inspect/table/stats` |  | Per-column statistics of a table HDU (numeric: moments, percentiles, histogram, nulls; text: unique + top values; bool: counts). |
| GET | `/api/inspect/provenance` |  | `{stamp, sidecars[{file,id,kind,current,record}], related[{role,id,file,kind,record}], stale_sidecars}` for a FITS file. |
| GET | `/api/jobs` |  | Local background jobs, newest first (C2). `?summary=1` → same with `log: null`. |
| GET | `/api/jobs/<job_id>` |  | One job dict with the full log tail (C2); JSON 404 `{ok:false,error}` when unknown. |
| POST | `/api/jobs/<job_id>/cancel` |  | Cooperative cancel (C2): `{ok:true}`; the job turns `cancelled` at its next `cap.tick`. 404 unknown, 409 already finished. |
| GET | `/api/status` |  | Local status summary `{catalog, psfs, tfrecords, checkpoints}` — cache-only and cheap: no SSH, no rsync (`catalog.cached: true`, the last synchronized `stars.csv`). |
| POST | `/api/status/refresh-catalog` | fasrc | Explicitly re-pull the FASRC `stars.csv` (forced rsync): `{ok:true, catalog}`. |
| GET | `/api/version` |  | Server version (C3): boot and HEAD commits (informational), `behind` = a backend `euclid_polish/**/*.py` module the server loaded changed on disk since it was loaded (stat, then content hash; `web/frontend` and `web/static` excluded; checked at most every 10 s), `changed_files` (newest first, the first 8, repo-relative), `changed_count` and `changed_digest` (short hash of the whole changed set, null when none — a stable dismissal key), `dirty`, `started_at`, `pid`, `dist{built_at,index_hash,entry}` (`entry` = the build's `<script type="module" src>`). A module first seen after boot is checked against its `.pyc` source stamp, so an edit between its lazy import and the first check is still reported. Committing the code the server already runs is not `behind`. Safe to poll: the git probes are read-only (`--no-optional-locks`), so they never take `.git/index.lock` from a concurrent commit. |
| POST | `/api/fasrc/file/fetch` | fasrc | Pull one FASRC file (`remote_path`) into the local cache (the POST form of the two link GETs below): `{ok, path (project-relative), inspect_url:"/files?fits=…", download_url}`; 400 without `remote_path`; a failed fetch is JSON 502 `{ok:false,error}`. |
| GET | `/fasrc/file/download` | fasrc | Fetch one FASRC file (cached) and send it. A cross-site request is refused (403 JSON): the SPA's link is same-origin. |
| GET | `/fasrc/file/inspect` | fasrc | Fetch one FASRC file (`?remote_path=`, cached) and 302 to `/files?fits=<project-relative path>`; a failed fetch is JSON 502 `{ok:false,error}`; a cross-site request is refused (403 JSON). |
| GET | `/inference-files/<path:relpath>` |  | Serve FITS/PNG from `data/euclid_inference/` (jailed). |
| GET | `/inspect/download` |  | Download the inspected FITS (`?fits=`), jailed to project data roots. |
| GET | `/inspect/preview.png` |  | PNG thumbnail of one plane of the inspected FITS (`?fits=`, `hdu`, `plane`; default the first image HDU's first plane), longer side `size` px (16–2048), aspect kept, data-adaptive stretch. |
| GET | `/vis/<path:relpath>` |  | Serve a PNG from `data/vis/` (jailed; 403 outside, 404 missing). |

### FASRC connection and cluster (`routes/fasrc.py`)

The checkpoint mirror is **manual only** (a confirmed `rsync --delete-after`
job). Each step owns its resources: `FasrcConfig` has no sbatch defaults, and a
key of `fasrc.json` that it does not know is ignored. The progress of a SLURM
job comes from its `.events` stream, `/api/fasrc/jobs/<jobid>/status`.

| Methods | Path | Gate | Notes |
|---|---|---|---|
| POST | `/api/fasrc/bootstrap-data` | fasrc | Re-create the netscratch → holylabs data symlinks on FASRC. |
| GET | `/api/fasrc/files` | fasrc | Remote file browser. No `dir` → the allowed roots (data dir, checkpoint dir, `<repo>/logs`); `dir` → `{dir, crumbs[{name,path}], entries[{name, path, type: dir\|file\|link\|other, size\|null, mtime, inspectable}], truncated}` (dirs first, ≤ 2000 entries). A `dir` outside the roots (or with `..`) is **403**. Inspect/download a file with `/fasrc/file/inspect` / `/fasrc/file/download` (`?remote_path=`). |
| GET | `/api/fasrc/history` |  | Run history across **every** step: the local job ledger (CSV) joined with the DB, newest first, each row compacted (`params` parsed, with `params_omitted` `{key: size}` for embedded payload blobs such as `_star_prior_json`; the raw `params_json` column is dropped so the params ship once), plus `db_state` and `state_display` (`fasrc_jobs.display_state`: sacct's final ledger verdict, else the DB state when live or finalized — a stale RUNNING/PENDING ledger snapshot never outranks a DB CANCELLED/DONE — else the speculative state). Filters `step` (comma list), `state` (comma list of display states, or `unresolved` = `fasrc_jobs.is_unresolved`: a blank/UNKNOWN/DONE ledger, or a stale live ledger state the DB has finalized, and not live in the DB), `q` (jobid/label/step); `offset`/`limit` (≤ 2000, default 500). `{total, offset, limit, rows, facets{steps, states}, unresolved, unknown_end, log_updated_at}`. `unknown_end` is the number of runs with no known end; `log_updated_at` (ISO, or null) is up to when the job log is known to be complete: its newest submission or end time, or the last completed import. An answer of `squeue` does not move it, because it lists only live jobs. Each row also has `summary` (the models, the steps and only what differs from the recipe of Models › Train, from the resolved settings of each model, then the retired settings it trained with; of the schedule and execution settings only the batch size is named; for other steps the step and the task params that differ from their defaults; `…, settings not recorded` for an imported run without them), `settings_recorded` (false for such a run), `failure` (one plain sentence without a final period, or null when the run completed or the cause is unknown), `source` (`console`, or `cluster` for an imported run) and `saved_logs` (error logs of a failed run kept here). Local, works offline. |
| POST | `/api/fasrc/history/import` | fasrc | `confirm=1` (else 400 `confirm_required`). A local job (`kind: fasrc-history-import`) that only reads the cluster: `sacct` of the user's jobs of the last 400 days, the `origin.json` of the model folders and a listing of the log files. It adds the finished runs of the console's step job names that the log lacks (`source: cluster`; a queued or running job is left to Live), brings imported rows up to date, never changes a row the console wrote, and remembers the model folders so their names are not given out again. A model is credited to a training job only when its folder was made while exactly one training job ran; an imported run without a credited model has no recorded settings: it is not cloned and it is no evidence for the resource advice. No imported run fills a step's form (`last_params`). Result `{added, updated, live, other_jobs, members, members_without_a_job}`. |
| POST | `/api/fasrc/cancel` | fasrc | `scancel` one SLURM job (`jobid`). |
| GET, POST | `/api/fasrc/config` |  | GET the FASRC connection settings; POST (form) patches them. Works offline. |
| POST | `/api/fasrc/connect` |  | Open the SSH ControlMaster from the saved settings. `{ok:true,status}` or 400 `{ok:false,error,status}`; failures are kept as `last_error`. Works offline. |
| GET | `/api/fasrc/current-submission` | fasrc | Newest PENDING/RUNNING submission (`current: {job, status, array, accounting}` or `null`) reconciled against `squeue`, the local `queue`, `stale`, and `live`: **every** PENDING/RUNNING job (newest first, same row shape as `current.job`: DB row + squeue `start_time/reason/nodes/time/time_limit`) — C5. Read-only for the queue: it reconciles the job DB against `squeue` but never promotes (a GET must not `sbatch`); the server-side queue ticker (`fasrc_queue.TICKER`, every 20 s while items are queued; started by the server and poked by the queueing / resume POSTs) reconciles and promotes; it keeps reconciling after the queue empties until the last promoted job ends, so `active_jobid` clears — or the queue halts when that job failed. The time-travel sandbox launcher starts it too (`start_background_services`). |
| GET | `/api/fasrc/data-listing` | fasrc | Sizes and entries of the FASRC data directories. |
| POST | `/api/fasrc/disconnect` |  | Close the session and clear `last_error`. |
| POST | `/api/fasrc/env-update` | fasrc | Start `yes \| mamba env update` on FASRC as a local job (`kind="fasrc-env-update"`): `{ok:true, job_id}`; the remote output streams into the job log; the job ends `done` with `result={exit_code, lines}` or `failed` on a non-zero exit. Cancellable: the remote command prints a filtered heartbeat every 2 s, so a cancel lands within one heartbeat even while mamba is silent; the remote side (no pty, so no SIGHUP) is then killed by its heartbeat watchdog when the closed channel makes a write fail. A cancel can leave the env half-updated; re-run to finish. POST-only (was a GET SSE stream). |
| POST | `/api/fasrc/git-pull` | fasrc | `git pull` on FASRC; `env_update_needed` when `environment.yml` changed (the UI then starts `POST /api/fasrc/env-update`). |
| GET | `/api/fasrc/git-status` | fasrc | The FASRC checkout after a `git fetch`: `{repo, branch, ahead, behind (vs its upstream), head (full hash), local_head (this laptop's HEAD), relation {relation: same\|remote_behind\|remote_ahead\|diverged\|unknown, ahead, behind} (FASRC HEAD vs local HEAD; unknown when the local repo lacks that commit), dirty, dirty_files (≤ 50 porcelain lines), last{hash,subject,relative}}`. |
| GET | `/api/fasrc/jobs/<jobid>/status` |  | Structured status from one job's `.events` stream; an empty status offline (never gated). |
| GET | `/api/fasrc/mirror/status` |  | The last checkpoint pull `{last_run_at, last_rc, last_error, last_stdout, remote_dir, local_dir, job_id}` (`job_id` of a pull running now, else null). Manual only: there is no periodic mirror. Local. |
| POST | `/api/fasrc/mirror/trigger` | fasrc | Pull the remote network checkpoints into the local mirror as a local job (`kind="fasrc-mirror"`): `{ok, job_id}` (a running pull's id with `already_running`). `rsync --delete-after` removes local files the FASRC copy lacks, so `confirm=1` is required (else 400 `code:"confirm_required"`). Universal models the job log created on FASRC (forks of universal models included) that are neither active, registered universal, archived nor read by a local gate or cube manifest are excluded (`--exclude`), so the registry bootstrap never makes them ensemble members. |
| GET | `/api/fasrc/queue` | fasrc | The user's live `squeue` rows. |
| POST | `/api/fasrc/queue/clear` |  | Clear the local submission queue. |
| POST | `/api/fasrc/queue/remove` |  | Remove one queued submission (`id`): `{ok, queue}`. |
| GET | `/api/fasrc/queue/state` |  | The local submission queue `{ok, queue{count, names, items[{id, label, step, queued_at, position}], active_jobid, halted, halted_reason}}` (the stored specs stay server-side). Local, works offline (`current-submission` carries the same block but needs SSH). |
| POST | `/api/fasrc/queue/resume` |  | Clear a halt so the queue continues past the job that stopped it (a failed active job leaves the lane; a running one stays): `{ok, queue}`. The server-side queue ticker promotes the head item right after (it skips while FASRC is offline). Local. |
| POST | `/api/fasrc/refresh-accounting` | fasrc | Re-pull Jobstats + sacct as a local job (`kind="fasrc-accounting"`, cancellable between jobs): `scope=unresolved` (default) reconciles the jobs whose outcome is unknown (ledger state blank/UNKNOWN/DONE or a stale RUNNING/PENDING snapshot the DB has finalized — the history's `unresolved`; live jobs skipped) and writes sacct's verdict into the ledger **and**, when final, over a speculative DB state (an authoritative DB state is never overwritten; a still-live sacct verdict resolves nothing); `scope=all` re-pulls every finished job (any recorded non-live ledger state plus the stale live ones; backfill). `{ok, job_id}` (a running one's id with `already_running`); result `{ok, updated, total, scope, resolved{jobid: state}}`. 400 on another scope. |
| GET | `/api/fasrc/runs` | fasrc | Log files of recent runs on FASRC (reconciled against `squeue`). A console-submitted run's `state` follows the same rule as the history's `state_display` (its raw DB state is `db_state`), so a job reads the same in Logs and History. |
| GET | `/api/fasrc/runs/log` |  | One FASRC log file under `<repo>/<logs_subdir>/` ending `.out`/`.err` (`path`). `page`/`page_size` → a window counted from the end `{total_lines, start_line, end_line, has_older, has_newer, content}` (page 0 = newest; the SPA's follow mode re-polls it); `grep=<text>` → case-insensitive fixed-string search over the whole file `{matches[{line, text}] (≤ 500), truncated}` (400 when blank); neither → the legacy tail (`lines`). Offline, a log in a history row's `saved_logs` is served from its kept last 60 lines, with `saved: true` and `saved_at` (same three shapes); any other path answers the offline 503. The lines are kept when the accounting records a failed job. |
| GET | `/api/fasrc/runs/training-curve.json` | fasrc | Per-step training records for one run's wall-time window (JSON, ≤ ~600 points); `full_loss` only for a run that has it. |
| GET | `/api/fasrc/status` |  | Connection state `{ssh_connected, connected_at, socket, last_error}` (C4). `last_error` = startup auto-connect error or last failed connect; null after a successful connect or manual disconnect. |
| GET, POST | `/api/fasrc/steps/<step_id>/history` |  | Per-step run history (newest first, every state) + best-match prefill suggestion `match` (local job ledger). Rows are compacted like `/api/fasrc/history` (`params` without the embedded payload blobs, listed in `params_omitted`; no `params_json`), each with its `summary` and `settings_recorded`. A CPU or GPU count that the step fixes replaces the recorded one in `match`. |
| POST | `/api/fasrc/steps/<step_id>/submit` | fasrc | Submit (or queue behind the running job) one pipeline step: `confirm=yes`, resources (`n_cpus`, `n_gpus`, `memory`, `time_limit`; partition is fixed per step, except that `partition=<test_partition>` picks a step's test partition — `ensemble_train` → `gpu_test`: MIG slices, free in fairshare; the server books ⌈n_cpus / 7⌉ slices (gpu_test allows fewer than 8 CPUs per GPU), keeps only the first visible to the job, and refuses a time limit over 12:00:00 with **400**) and task params. Absent (and blank, unless blank means "unset") task params take the schema defaults; an invalid one, or a spec that cannot be rendered, is refused **400** `{ok:false,error}` before anything reaches FASRC or the queue (C5, see *FASRC step task parameters*). `{ok, jobid}` or `{ok, queued:true, queue}`. |
| GET | `/api/fasrc/steps/status` |  | `{ssh_connected, steps[], artifacts, remote_paths}`; each step: `step_id, label, needs_gpu, fixed_cpus, fixed_gpus, test_partition` (a second partition the submit accepts, or `null`), `test_cpus_per_gpu` (the CPUs that partition gives per GPU, or `null`), `defaults` (resources), `task_params` (schema) and `last_params` (typed task params of the newest COMPLETED run, or `null`) — C5 — and `outputs[{key, path, exists}]` (the remote artifacts the step is known to write; `exists` null offline). Offline it skips the artifact probes (never gated). |

### Resource advisor (`routes/resources.py`, `observability/resource_advisor/`)

What past FASRC runs asked for vs used, and what to ask for next (Runs ›
Resources, the step cards' "Recommended from N past runs" callout). All local
and offline: the job ledger CSV is re-read per request (parsed rows cached on
the file's `(mtime_ns, size)`); nothing is gated and nothing starts a job.
Evidence runs: `COMPLETED`, `OUT_OF_MEMORY` (memory lower bound), `TIMEOUT`
(time lower bound) with an elapsed time; failed / cancelled runs are counted in
the summaries only. Per array task (the ledger's allocation fields are per task).
Match levels: `exact` (same settings key and CPU count; steps whose memory
scales with CPUs, i.e. `synthetic_generate`) → `similar` (same key) → `step`;
the first with ≥ 3 runs wins (else the most specific non-empty, low confidence),
its 20 newest runs are the `basis`. A CPU change re-matches the runs at the
recommended count until the rule holds there, so memory and time come from runs
like the recommendation and re-asking with it (after Apply) changes nothing; a
starved GPU step gets 1.5× the CPUs its runs had (not 1.5× the form's). Time per
unit of work is the p90 over the runs within 4× of the planned work (all sizes
when none is: a smoke run's rate is mostly startup); on `synthetic_generate`
(one worker per CPU) a run measured at more CPUs than planned counts as
`elapsed × its CPUs / planned CPUs`.

| Methods | Path | Gate | Notes |
|---|---|---|---|
| GET | `/api/fasrc/resources` |  | `{ok, steps[StepSummary]}` — every step in the ledger, `ensemble_train` and `synthetic_generate` first, then by `last_submitted_at` desc. StepSummary: `{step_id, label (registry title, else the id), needs_gpu, registered (the console still submits it; false for a historical step), runs, states{completed, oom, timeout, failed, cancelled, running}, success_rate (completed / finished), last_submitted_at, cpu_efficiency, gpu_util, mem_ratio, time_ratio (medians over the evidence runs), peak_mem_p90_mb, cpu_hours_alloc, cpu_hours_used, gpu_hours_alloc, gpu_hours_used, mem_gb_hours_alloc, mem_gb_hours_used}` (hours over every finished run; `null` when unknown). |
| GET | `/api/fasrc/resources/<step_id>` |  | `{ok, step_id, summary, runs[RunUsage] (newest first, ≤ 200), recommendation}`; `recommendation` is for the latest evidence run's params and resources (the step defaults fill blanks) — "the next run like the last one". RunUsage: `{jobid, submitted_at, state, partition, cpus, gpus, req_memory, req_memory_mb, req_time_limit, req_time_s, elapsed_s, cpu_efficiency, cores_used, peak_mem_mb, mem_ratio, time_ratio, gpu_util, gpu_mem_used_mb (display only: TensorFlow preallocates the card), units, units_label, key_label, label, summary}`. The recommendation is for the latest run's partition, or `?partition=`. 404 `{ok:false,error}` for a step neither registered nor in the ledger (a historical step with rows answers). |
| POST | `/api/fasrc/resources/<step_id>/recommend` |  | Read-only (a POST for the payload size). JSON `{params, resources{n_cpus, n_gpus, memory, time_limit}}` or form fields (resource keys split out, the rest are params), the `partition` of the planned run and, in the params, the job it repeats (`cloned_job`). Memory is at least 1.25× the request of every out-of-memory run of the same plan and of `cloned_job`, whatever basis they are in, and the reason names them. On `gpu_test` the time is at most 12:00:00, with a warning; an `ensemble_train` plan whose steps are unknown (a continue up to step N) gets no time advice. The time comes from the runs on that partition when there are two or more (every run at least a quarter of the planned work, their median s/unit when fewer than five; `basis.time_runs` is how many; a rate from fewer than three lowers the confidence one step); otherwise the confidence is one step lower and `measured_on` names the partitions it was measured on (else null). Memory and CPUs use every partition. The params are completed as the submit completes them before the run reaches the ledger: schema defaults for absent / blank task params (a value the schema refuses keeps the posted params), then `/config`'s injected params (`job_config.with_fasrc_params`: `synthetic_generate`'s scene counts and image size, which no card posts). → `{ok, step_id, available, confidence (high\|medium\|low), resources{n_cpus, n_gpus, memory ("36G"), time_limit (SLURM H:MM:SS / D-HH:MM:SS)}, current{…} (what was sent; null = blank), changes[{field, current, recommended, reason}], basis{level, level_label, n_runs, jobids, units, units_label, rate_s_per_unit, partition, time_runs, time_level, lower_bound}, measured_on, notes[], warnings[]}`. `basis.time_level` (`exact` | `similar` | `step`, null without a timed run) says how alike the runs the time comes from are; `level` is that of the memory and CPU basis. `basis.lower_bound` (`{jobid, seconds}` or null) is the longest run of the same plan (same settings, at most the planned steps) that hit its time limit, on any partition: a limit not longer than it is raised to 1.5× it. `available:false` (current values echoed, defaults filling blanks) without evidence runs; 404 as above; 400 for a non-object JSON body. |

### Euclid archive auth (`routes/auth.py`)

| Methods | Path | Gate | Notes |
|---|---|---|---|
| POST | `/auth/login` |  | Log in to the ONE laptop-side Euclid archive session (`username`, `password`; the password is never stored). `{ok:true, user}` (the session's details: `/auth/status`); 400 missing field; 500 `{ok:false,error}` (the archive's refusal) — a failed login keeps the previous state. |
| POST | `/auth/logout` |  | Log out of the laptop-side session: `{ok:true}`. |
| GET | `/auth/status` |  | The laptop-side Euclid archive session every local archive query reads (System › Connections): `{authenticated, user, logged_in_at (ISO)\|null, used_by:[{id, label, to}]}` — `used_by` names the console features that need it (Synthetic › Galaxies / Stars / Fields, Sky › Targets). |
| POST | `/euclid-auth/save` | fasrc | Write Euclid archive credentials to `~/.euclid_credentials` on FASRC. |
| GET | `/euclid-auth/status` |  | Whether a credentials file exists on FASRC (username only); `connected:false` offline (never gated). |

### System and Home health checks (`routes/system.py`, `helpers/system_facts.py`, `helpers/health.py`)

All local (never gated); JSON errors under `/api/system` (`errors.json_errors_for`).

| Methods | Path | Gate | Notes |
|---|---|---|---|
| GET | `/api/system` |  | System › Code and System › Storage facts, cheap (nothing is walked): `{python{version, implementation, executable}, platform{system, release, machine, platform}, packages{flask, werkzeug, numpy, scipy, astropy, tensorflow, photutils: version\|null}, node (node --version, when Node is on the server PATH)\|null, pid, cwd, data_dir, noise_model, disk{path, total_bytes, free_bytes, used_bytes, used_fraction, level: ok\|warn\|bad\|unknown, warn_below_bytes (25 GiB), bad_below_bytes (10 GiB), warn_used_fraction (0.95)}, roots{items:[{id ("data/<dir>", "ckpt", "tracking", "poster", "output"), label, path, group, bytes, files, exists}] (biggest first), computed_at\|null, total_bytes, stale (never measured or > 6 h old), ttl_s, refresh_job\|null, experiments{cache_bytes, outputs_bytes}} (the `data/_fasrc_cache` item also carries `pinned_bytes`, `evictable_bytes`), experiments{cache_budget_bytes, min_free_bytes, cache_bytes, outputs_bytes, measured_at}, fasrc_cache{path, budget_bytes, total_bytes, pinned_bytes, evictable_bytes, pinned:[{id, label, path, bytes, files}], measured_at}}` (the fetch cache's last measured split: pinned = the synced dataset mirrors, never evicted; only evictable bytes count against `budget_bytes`; null until a refresh has measured it). The disk usage is the last measurement (memory, else `~/.euclid_polish/system_disk_usage.json`); clients POST the refresh when `stale && !refresh_job`. |
| POST | `/api/system/disk-usage/refresh` |  | Measure every data root (apparent size, symlinks not followed) + the experiments' member cache and outputs in a local job (`kind="system-disk-usage"`, one at a time — a running one's id is returned): `{ok, job_id}`; job result `{computed_at, roots, total_bytes, fasrc_cache}` (also measures the FASRC fetch cache's pinned / evictable split). |
| GET | `/api/system/alerts` |  | The Home health checks, memoized 30 s (`?fresh=1` recomputes): `{computed_at, ttl_s, counts{bad, warn, ok, unknown}, checks:[{id, label, state: ok\|warn\|bad\|unknown, title, detail\|null, to (SPA path)\|null, action?{label, method, url, params, confirm}, facts?{…}}], alerts:[the warn/bad checks, bad first]}`. Checks: `disk` (free space, thresholds above), `real-sr` (production state of NEXUS / cached / legacy-field / poster / pair tiles from the sky layers: warn when any is `stale`; `facts{current, stale, missing, sources[]}`), `production` (`check_production`: `ok` "Production is <label>" when the registry's production is a universal model that can run; `warn` with the catalog's `reason` when it cannot, and `warn` "No universal model is production" when production is not a universal model; `to` = `/models/universal`, `facts{model (its spec), label}`), `records-noise` (each local `dirty_*.tfrecord`'s generation run noise model, from its provenance stamp, vs `sky.observation.noise.NOISE_MODEL`: `bad` on a mismatch, `unknown` when the run is not in the local provenance store), `tracking` (the newest `## <ISO>` heading of `tracking/current/log.md` vs the universal scores (the scores store's `index.json`) and experiment records written after it). A check that raises reads `unknown` with its error. |
| GET | `/api/system/loop` |  | The staleness service (`helpers/system_alerts.py`): one verdict per Loop stage, read by Home's Loop strip and System › Lineage, memoized 60 s (`?fresh=1` recomputes it and the alerts it reads): `{computed_at, ttl_s, stages:[{id: priors\|records\|models\|production\|real-sr\|figures, label, state: current\|stale\|blocked\|unknown\|loading, reason (one short line), detail\|null (the tooltip), to (the SPA tab whose confirmed button fixes it), severity: blocks\|numbers\|display\|null, action_label\|null (the words of the link to `to`)}] (loop order), counts{current, stale, blocked, unknown}, errors{<source>: message}}`. Six stages. `models`: stale "N new on FASRC" when universal models the panel lists finished on FASRC (last 14 days) and are not pulled, else unknown "FASRC runs not read since <date>" (`to` = `/runs/history`, the action imports them) when the job log is known to be complete only up to more than two days ago, else current "N universal model(s)" (the registered universal models the panel lists), `to` = `/models/universal`; `production`: the `production` check (current = its label, stale when it warns), `to` = `/models/universal`. It reads the existing read-only checks — the Synthetic › Status overview, the registry and the local `ensemble_train` log, the `production` / `real-sr` / `records-noise` alerts, the newest NEXUS plate render and the galaxy-plot cache; a source that raises is named in `errors` and its stage reads `unknown`. Read-only: never starts a job. |

### TNG (`routes/tng.py`)

| Methods | Path | Gate | Notes |
|---|---|---|---|
| GET | `/api/tng/radii/status` |  | Read-only (never starts a job): the last TNG radius-manifest validation from the local cache — the validator payload (`valid`, `expected_count`, `valid_count`, `reasons`, `checked_at`, `failed?`) + `cached`, `stale` (cache missing, > 1 h old, or a failure > 5 min old), `connected`, `refresh_job` (id of a running validation job, else null). Clients POST `/api/tng/radii/refresh` when `stale && connected && !refresh_job`. |
| POST | `/api/tng/radii/refresh` | fasrc | Re-validate the remote manifest now (local job, `kind="tng-radii"`, at most one at a time — a running one's id is returned): `{ok, job_id}`; the result lands in the status cache (failures too, with `failed: true`). |
| POST | `/tng-auth/save` | fasrc | Write the TNG API token to FASRC. |
| GET | `/tng-auth/status` |  | Whether a TNG token file exists on FASRC (presence + length only); `connected:false` offline. |
| GET | `/api/tng/properties` |  | Synthetic › Galaxies TNG-template explorer, local CSVs only (`helpers/tng_explorer.py`; no SSH, no TNG API, no writes; memoized per file state): `{present, files{properties, atlas: {present, name, rows, mtime, size_bytes}}, atlas_meta (the atlas CSV's `.meta.json`)\|null, columns: [id, sfr (M☉/yr), mass_stars (M☉), m_halo (total bound mass, M☉), reff (group-catalogue stellar half-mass radius, kpc), re_kpc (mean measured VIS R_e over the viewpoints), re_kpc_min, re_kpc_max, n_orient, local (SKIRT FITS frames of that galaxy under data/tng_skirt/<id>/)], rows, orientations{<id>: [[orientation, native_re_px, native_re_kpc], …]}, summary{n, n_quenched (SFR = 0), n_missing_sfr, n_in_atlas, n_local}}`. Galaxies measured in the atlas but missing from `tng_properties.csv` use the atlas copy of their properties. |
| POST | `/api/tng/properties/refresh` | fasrc | Re-query the TNG API for downloaded galaxies missing from `tng_properties.csv` (local job `kind="tng-properties"`, one at a time): ids from the FASRC `.done` markers, the token from `$TNG_API_KEY` or the FASRC token file (in memory only). `{ok, job_id}`; result `{n_ids, n_resolved}`. Replaces the removed `GET /tng/histograms.png` (which wrote the cache from a GET). |
| GET | `/api/tng/results` |  | Which `tng_grid` / `tng_stack` results were pulled (local): `{grid: {present, pulled_at, size_bytes}, stack: {…}, pull_job}`. |
| POST | `/api/tng/result/pull` | fasrc | Pull the latest job result(s) from FASRC (`kind=grid\|stack\|all`, default all; local job `kind="tng-result"`, force-fetched; the stack with the large ePSF cap). A new grid image is archived into `data/vis/tng/` (Figures gallery). `{ok, job_id}`; result `{grid?: {ok, size_bytes\|error}, stack?: …}` (the job fails when nothing was pulled). 400 bad kind. |
| GET | `/tng/result/grid.png` |  | The last pulled `tng_grid` image — cache-only (never pulls, never writes); 404 `{ok:false, error}` until pulled. |
| GET | `/tng/result/stack.fits` |  | The last pulled `tng_stack` FITS as a download (`TNG_stack.fits`) — cache-only; 404 until pulled. |

### Job config (`routes/config.py`)

| Methods | Path | Gate | Notes |
|---|---|---|---|
| GET | `/api/config` |  | The universal job config (`~/.euclid_polish/job_config.json`): `{ok, config, version, defaults, types, used_by, steps, limits}` — `version` is a content hash of the effective config; `defaults` every field's default (a reset = saving the default), `types` `{field: "int"\|"float"\|"str"}`, `used_by` `{field: [step_id…]}` (the FASRC steps its value is injected into, `job_config.FASRC_STEP_PARAMS` inverted; a field that no step reads is absent), `steps` `{step_id: label}`, `limits` `{field: {type, optional, min, above_min, max, choices}}` for the fields that are training settings (`training.settings.setting_limits`; `null` = no limit, `above_min` = `min` itself is not allowed), `kept_by_continued` `[field]`: the training settings a continued model takes from its own record, not from here. |
| POST | `/api/config/save` |  | Persist ONLY the posted job-config fields (unknown keys and blanks ignored) → `{ok, config, version, note}`. A value that cannot be read is refused **400** with the field and the rule (that of a training setting in the words of the training recipe), and nothing is saved. With `base_version` (the `version` the client loaded) a posted field changed server-side since then is refused **409** `{ok:false, code:"config_conflict", conflicts:{field:{base,current}}, config, version}`; fields the server did not change merge. An unknown `base_version` conflicts on every posted field whose value differs now. Without `base_version`: last write wins (legacy). |

### Local git (`routes/git.py`)

| Methods | Path | Gate | Notes |
|---|---|---|---|
| GET | `/api/git/commit/<rev>` |  | One commit (`rev` = 4–40 hex): `{ok, full, hash, author, email, date, subject, body, stat, patch (≤ 60 k chars), truncated}`; 400 for anything else. |
| GET | `/api/git/diff` |  | Local diff `{diff, staged, path}`: `?staged=1` for the index, `?path=` for one file/dir (taken literally; an untracked file's unstaged diff is its content; a path outside the repo gives ''). |
| GET | `/api/git/log` |  | One page of the history: `?skip=&limit=` (1–500, default 50; a non-integer is 400) → `{commits[{hash, full, author, date, relative, subject}], total, skip, limit, has_more}`. |
| GET | `/api/git/status` |  | `{status, log}`: local repo status + last 15 commits. `status.files` is `[{xy, path, orig, staged, unstaged, untracked, size, guard}]` from NUL-separated porcelain v1: `path` is the raw (unquoted) path — the **new** path of a rename, whose source is `orig` (else `null`); a wholly untracked directory is one `dir/` entry. `staged`/`unstaged` split the index and worktree columns; `guard` is the reason `/git/commit` would refuse the file without `force` (`file > 10 MB`, `untracked binary > 1 MB`) or `null`. Every listed `path` can be posted back to `/git/commit`, `/git/stage` and `/git/unstage` unchanged. |
| POST | `/git/commit` |  | Commit in the local repo: `message` + `paths` (repeatable; one value may hold several newline-separated paths; files or directories, taken literally — commas, spaces and non-ASCII are part of a name, exactly as `/api/git/status` lists them) **or** `all=1` — never an implicit `git add -A`. Exactly the selection is committed (`git commit --only -- <selection>`, literal pathspecs): a file staged earlier but outside `paths` stays staged and is **not** committed; with `all=1` every changed file, staged or not, is the selection and the fully staged index is committed as is (this also concludes a merge; a `paths` commit is refused by git mid-merge); a staged rename brings its source path. Files > 10 MB and new (untracked or staged-new) `.fits/.npy/.zip/.jpg/.png` > 1 MB are refused **409** `{ok:false, code:"refused_files", refused:[{path,size,reason}]}` unless `force=1`. 400 `no_selection` without paths/all; 400 `nothing_selected` when no changed file matches. `{ok, stdout, committed:[paths]}`. |
| POST | `/git/fetch` |  | `git fetch` in the local repo. |
| POST | `/git/pull` |  | `git pull` in the local repo. |
| POST | `/git/push` |  | `git push` from the local repo. |
| POST | `/git/stage` |  | `git add -A` exactly the changed files covered by `paths` (repeatable / newline-separated, literal): `{ok, staged}`; 400 `no_selection` / `nothing_selected`. |
| POST | `/git/unstage` |  | `git restore --staged` `paths` (the working-tree edits stay): `{ok, unstaged}`; 400 without paths or outside the repo. |

### Tracking / time-travel (`routes/tracking.py`)

| Methods | Path | Gate | Notes |
|---|---|---|---|
| POST | `/api/tracking/backup` |  | Back up a model (`kind=model`, `ckpt_dir` under the checkpoint root) / FITS (`kind=fits`, `path`) / image (`kind=image`) into the active campaign with `comment`, optional `name`: `{ok, record, warning (dirty commit), sync}`; best-effort push. |
| GET | `/api/tracking/campaign/<name>` |  | One campaign (`current` or an archived campaign's dir): `{ok, dir, active, metadata, backups{models, fits, images}, log_md, jobs_count}`; 404 unknown. |
| GET | `/api/tracking/jobs` |  | One page of a campaign's FASRC job records, newest first, **without** embedded payload blobs (`params` compacted, `params_omitted` `{key: size}`): `campaign` = `current` (default), an archived dir or `unassigned`; `q` (jobid/label/step/time); `offset`/`limit` (≤ 500, default 50) → `{ok, campaign, total, offset, limit, jobs}`; `ids=1` answers every job id of the campaign instead, unpaged, deduplicated, newest first (`{ok, campaign, total, jobids}`: Runs › History's campaign filter); 404 unknown campaign. |
| POST | `/api/tracking/log` |  | Append to / replace the active campaign's log (`text`, `mode`). |
| POST | `/api/tracking/new` |  | Create a campaign (`title`, `description`). |
| POST | `/api/tracking/save` |  | Archive the active campaign; best-effort holylabs push (`sync`). |
| GET | `/api/tracking/state` |  | Tracking store state: `{active, archived (each with its model backups), backups, jobs_count, unassigned_count, log_md, remote_dir, tracking_dir, ssh_connected, sandboxes}`. The job records are paged by `/api/tracking/jobs` (they embed ~200 KB of calibration JSON each). |
| POST | `/api/tracking/sync` | fasrc | Push the tracking store to holylabs (400 with the sync error). |
| POST | `/api/tracking/timetravel/open` |  | Start a time-travel sandbox server for a backup (`short`: the sandbox id — a hex commit short hash of an existing sandbox, else 400 JSON, for open / stop / remove alike). |
| POST | `/api/tracking/timetravel/remove` |  | Remove a time-travel sandbox (`short`; validated as for `open`: an empty or `.` id would name the whole time-travel root). |
| POST | `/api/tracking/timetravel/restore` |  | Create a sandbox worktree at a campaign's (`campaign` = `current` or an archived dir) or one model backup's (`model`; a retired `.zip` restores its commit without seeding a checkpoint) commit and start its second console; the remote half (`remote=1`: FASRC worktree + netscratch sandbox) is optional (never gated). `{ok, short, url, spawn, remote, commit, warning}`. |
| POST | `/api/tracking/timetravel/stop` |  | Stop a time-travel server (`short`). |

### Provenance (`routes/provenance.py`, `helpers/provenance_index.py`)

A read-only lineage browser (System › Lineage) over every provenance record
found locally: `data/_prov` (flat), `<id8>.<kind>.json` sidecars under the
data dir, and checkpoint stamps (`<ckpt root>/[*/]*/provenance.json`, shown as
`checkpointartifact` entries named by their member). Upstream edges are
`parents`, `produced_by` and a process's `inputs`. The **verdict** of an
`srcutoutartifact` / `inferencerun` compares its model(s) (model-kind
parents/inputs, one hop through the producing run) with the networks the
registry lists on this machine: `current`, `stale`, or `unknown` (no model recorded — every legacy
product). The index is cached ~5 min (rebuilt early when `data/_prov`
changes). Local; JSON errors under `/api/provenance` (`errors.json_errors_for`).

| Methods | Path | Gate | Notes |
|---|---|---|---|
| GET | `/api/provenance/record/<pid>` |  | One record (`pid` = 8 hex; 400 otherwise, 404 unknown): `{entry (listing row), record (the stored JSON), upstream[{id, role: parent\|produced_by\|input, exists, kind, label, member}], downstream[…role child] (≤ 300), ancestors{total, items[… depth]}, descendants{total, items}, models[{id, member}], current_models, inspect_path (FITS path for /files, the SPA Files page; /inspect 308s there; else null)}`. |
| GET | `/api/provenance/records` |  | Search, newest first: `q` (whitespace tokens ANDed over id/kind/label/path/git/member/config type/status), `kind` (comma list), `verdict` (current\|stale\|unknown; 400 otherwise), `source` (prov\|sidecar\|checkpoint), `offset`/`limit` (≤ 1000, default 200) → `{total, offset, limit, records[{id, kind, category, source, file, created_at, status, path, format, label, git, dirty, config_type, seed, produced_by, parents, inputs, outputs, ra, dec, member, verdict, models, n_upstream, n_downstream}]}`. |
| POST | `/api/provenance/rebuild` |  | Re-scan every root now (synchronous); answers the new summary. |
| GET | `/api/provenance/summary` |  | `{total, counts{kinds, verdicts}, roots[{path, role: index\|data\|checkpoints, records}], current_models[{id, member, regime, dir}], truncated (the walk hit its 500 k-file cap), duplicates, built_at, build_seconds, building}`. The GETs never wait for a re-scan: after ~5 min (or when `data/_prov` changes) the previous index keeps being served while one background thread rebuilds it (`building: true`); only the first build blocks. |

### Cutouts (`routes/cutouts.py`)

| Methods | Path | Gate | Notes |
|---|---|---|---|
| GET | `/api/catalog/stars` |  | Synthetic › PSF star-catalogue explorer over the **FASRC-mirror** `stars.csv` (the synchronized `data/_fasrc_cache/…/euclid_stars/stars.csv`, 43 k stars) — never the stale 200-row `data/euclid_stars` copy; cache-only (no SSH), memoized per file state; the explicit pull is `POST /api/status/refresh-catalog`. `{present, source: "fasrc-mirror", path (remote), local_path, size_bytes, mtime (= last pull), age_s, columns: [id, ra, dec, mag, flux_uJy, fluxerr_uJy, field (EDF-N\|EDF-S\|EDF-F from the position, "" outside), b_VIS, b_Y_E, b_J_E, b_H_E, nav], rows, bands, sizes (cutout sides seen, ascending), bits{valid: 1, corrupted: 2, failed: 4, size_shift: 3}, summary{total, valid, corrupted, failed, pending (a star's overall state = its best band; the four sum to total), valid_all4, navigator{size, count}, mag_min, mag_max}, band_stats:[{band, valid, corrupted, failed, pending (exclusive: valid > corrupted > failed > pending, each row sums to total), by_size{<size>: valid count}}]}`. Band code `b_*`: bit 0 = a cutout at some size passed validation, bit 1 = downloaded but rejected (NaN/Inf, all-zero or constant, unopenable), bit 2 = download failed (no mosaic tile / bad coordinates), bit `3+i` = valid at `sizes[i]`; no bit = pending. `nav` = in the cutouts navigator (valid in all four bands at the navigator size). `present:false` with empty rows when the mirror was never pulled. |
| GET | `/api/cutouts/<band_name>/list.json` |  | Paginated per-band cutout files of the local cache (`page`, `per_page` 12–240, default 60): `{band, files, items:[{file, id, size, ra, dec, mag}] (star from the mirror; null when unknown), total, page, n_pages, per_page, output_dir}`. `output_dir` (default `Config.DEFAULT_OUTPUT_DIR`) must resolve inside the inspectable data roots (the Files jail), else 403 JSON. |
| GET | `/api/star-cutouts/totals` |  | Count/size of the stars valid in all four bands (the cutouts navigator) from the synchronized mirror — cache-only, works offline: `{count, size, cached: true, catalog{present, path, mtime, age_s}}`. |
| GET | `/cutout-image/<band_name>/<path:filename>` |  | One cutout FITS rendered as PNG (`size` 16–2048); `stretch=band` (default: the band's shared stretch) or `stretch=star` (the cutout's own min–max under a soft asinh: the Synthetic › PSF cutout gallery; any other value is 400); `output_dir` jailed like the listing (403 JSON outside the roots). |

### PSFs (`routes/psfs.py`)

| Methods | Path | Gate | Notes |
|---|---|---|---|
| GET | `/api/euclid-psf/inventory` |  | Synthetic › PSF ePSF inventory, local cache only (headers read, memoized per file state): `{bands:[{name, fwhm (config Gaussian fallback, ″), oversampling, epsf_pixel_scale, state: "empirical"\|"no_empirical"\|"not_cached", empirical, path?, size_bytes?, synced_at?, n_psf?, shape?, pixel_scale?, measured_fwhm?, error?, last_sync{ok, error?, missing_remote?, checked_at}\|null}], clusters:[{index, id: "cluster-NNN", ra, dec, n_stars, fwhm_by_band{band: ″\|null}}], clusters_source: "metadata"\|"vis_headers"\|null, clusters_meta{present, synced_at}, last_sync, generation{subset, kind, run, created, psf_kinds{band: "empirical"\|"gaussian"}}\|null}`. `generation` is what the last generation run recorded in its records' provenance (the newest local split whose pulled `<id>.skytfrecordartifact.json` sidecar carries `psf_kinds`; `null` for records generated before the stamp or none synced). `no_empirical` = the last sync found no ePSF for that band on FASRC (generation uses the Gaussian fallback); `not_cached` = not synchronized yet or the last sync failed otherwise (`error`). The per-band outcomes live in `<FASRC_CACHE_DIR>/euclid_psf_sync.json`. |
| POST | `/api/euclid-psf/sync` | fasrc | Force a re-rsync of the four band ePSFs (large ePSF cap) + the cluster metadata from FASRC — a local job (`kind="psf-sync"`, one at a time; a running sync's id comes back with `already_running`): `{ok, job_id}`; result `{ok, files{band: {ok, remote_path, size_bytes, error?, missing_remote?}}, clusters_meta}`; each band's outcome is recorded for the inventory. |
| POST | `/api/euclid-psf/sync-meta` | fasrc | Metadata-only sync (job, `kind="psf-sync"`): dump the per-cluster centroids, star counts and per-band FWHM (`fwhm_arcsec` = VIS, `fwhm_by_band`) from the ePSF headers on the login node, rsync the kilobyte JSON: `{ok, job_id}`; result `{ok, n_clusters, local_path}`. |

### Sky records, figures, diagnostics (`routes/views.py`)

| Methods | Path | Gate | Notes |
|---|---|---|---|
| POST | `/api/sky/generate-sr` |  | Run the production model over the local dirty records (local job `kind="sky-generate-sr"`, one at a time). `subsets` (comma list; default every split with dirty records; 400 unknown / no records), `overwrite=1` (deletes the split's cubes first; without it a split that has SR is skipped). Writes `<vis>/sky_sr/sr_<split>_NNNN.npy` + `sr_<split>.json` (model identity, `model_label`, the input records' size/mtime, `count`, `generated_at`). `{ok, job_id, subsets, overwrite}`, or `already_running` with the running job's id; result `{generated{split: n}, skipped, model, identity}`. 400 without records or a production model. |
| GET | `/api/sky/records/source` |  | Every column of one truth source (`subset`, `index` = record position, `row` = its position among the record's sources): `{subset, field_index, row, source (the compact row), values{column: number\|string\|null; JSON trace columns decoded}}`; 404 `{ok:false, error}` when absent, 400 bad arguments. |
| GET | `/api/sky/records/sources` |  | Truth sources from the generator's `sources_<subset>.csv` (local). With `index` (record position = the CSV's `field_index`): `{subset, field_index, present, sources:[{row, type: galaxy\|star\|lens\|other, render, x_pix, y_pix (HR pixels, 0-based, pixel centres at integers), off_field, flux_vis_e, flux_y_e, flux_j_e, flux_h_e, mag_vis (a star's sampled magnitude, a galaxy's achieved 2FWHM magnitude, else its target), mag_y_e, mag_j_e, mag_h_e, target_vis_mag, z, re_arcsec, theta_E_arcsec, orientation, temperature_k, subhalo_id, source_subhalo_id, sfr_class}], counts{galaxy, star, lens, other, off_field}, geometry}`; without it the split census `{subset, present, fields:[{field_index, galaxy, star, lens, other, off_field, n, brightest_star_mag, brightest_galaxy_mag, total_vis_e}], geometry}`. `geometry{hr{height, width, pixscale}\|null, lr{…}\|null}` from the first hr (else clean) / dirty record. 400 bad subset/index. |
| GET | `/api/sky/sr-status` |  | Synthetic › Records state (local, headers only): `{records, checkpoint, can_generate, subsets (splits with dirty records), sr{split: n cubes}, records_dir, splits{split: {files{dirty\|hr\|clean: {name, size_bytes, mtime, count (null = truncated/corrupt)}\|null, sources: {name, size_bytes, mtime}\|null}, count, present, sr{state: current\|stale\|partial\|missing\|unknown, reasons[], count, records_count, manifest\|null}}}, model (the identity an SR run would load now)\|null, sync_job, generate_job}`. `unknown` = SR cubes without a manifest (made before model tracking). The records half of `stale` compares a content fingerprint (SHA-1 over every frame header + payload CRC, recorded in the manifest's `records.fingerprint`), never the mtime: a re-sync of unchanged records keeps the SR `current`; a legacy manifest without a fingerprint compares the size only. |
| POST | `/api/sky/sync` | fasrc | Rsync the synthetic records from FASRC into the local cache as a local job (`kind="sky-sync"`, one at a time — a running sync's id comes back with `already_running`). `subsets` (comma list; default `test,validate`, `include_train=1` adds `train`), `kinds` (comma list of `dirty,hr,clean,sources`; default all). Each pulled record file's provenance sidecar (`<id>.skytfrecordartifact.json`, beside it on FASRC) is pulled too, best-effort (`files.<key>.provenance`). 5 GB pull cap; the requested files are protected from the cache LRU during the sync. `{ok, job_id, subsets, files}`; result `{ok, files{<kind>_<split>: {ok, size_bytes, error?}}, subsets, include_train}` (the job fails when nothing was pulled). 400 bad subsets/kinds. |
| GET | `/api/vis/list.json` |  | The `data/vis/` PNG gallery (newest first). |

### Synthetic status (`routes/realism.py`, `helpers/realism_overview.py`)

| Methods | Path | Gate | Notes |
|---|---|---|---|
| GET | `/api/realism/overview` |  | Read-only readiness of every synthetic-realism prior (Synthetic › Status): `{computed_at, gate{step: "synthetic_generate", ready, blockers:[{id, message}], message (the step's own first refusal)\|null, to}, items:[{id, label, state: ok\|warn\|bad\|unknown, title, detail\|null, to (SPA path)\|null, action{label, method: "POST", url, params, confirm\|null, requires_fasrc (a `@requires_fasrc` endpoint: the UI disables it offline), self_connects (a local job that connects itself and reports failure: enabled offline), requires_login}\|null, facts{…}}], counts{ok, warn, bad, unknown}, authenticated, training{available, population_fields, population_fields_with_training, sync (action)}}`. Items, in order: `galaxy-model` (active / candidate / unfitted joint galaxy model; action = activate), `star-prior` (same for the stellar prior), `tng-radii` (the last remote TNG radius-manifest validation cached by `POST /api/tng/radii/refresh`; `facts.stale` past its TTL), `noise-model` (`sky.observation.noise.NOISE_MODEL` and the committed noise-level table), `records-noise` (the Home `records-noise` check: local TFRecords' generation-run noise model vs `sky.observation.noise.NOISE_MODEL`), `galaxy-plots` (the galaxy plot artifact's schema/input freshness; action = build), `comparison-cache` (field-statistics cache freshness; action = build), `archive-fields` (multipoint archive reference; action = sync), `training-catalog` (`sources_train.csv`; action = the one training sync). The gate lists EVERY blocker `SyntheticGenerateStep.prepare_params` would raise (a parity test holds them together). Nothing is written. |

### Noise (`routes/noise.py`)

| Methods | Path | Gate | Notes |
|---|---|---|---|
| GET | `/api/noise` |  | Q1 noise-level table payload (committed data). |
| GET | `/api/noise/positions/<tile>` |  | One measured position (the `noisepos` inspector): `{tile, field, ra, dec, bands, levels_e{band: e⁻}, sub_levels_e{band: [16 levels]}\|null, grid_side\|null, steps{band: {step, scatter, seam}\|null}, step_threshold, uniformity_threshold, noise_model}` — `step` is the largest straight-line depth step of the band's 4×4 sub-tile grid, `seam` when it passes both thresholds. 404 `{error}` for an unknown tile. |

### Galaxy distributions (`routes/galaxy_distributions.py`)

| Methods | Path | Gate | Notes |
|---|---|---|---|
| GET | `/api/galaxy-distributions` |  | Galaxy population payload: distributions, availability, auth state, Q1 count/radius state (`?include_training=`). Read-only: a stale plot artifact is reported (`stale`), rebuilt only by `POST …/build`. |
| POST | `/api/galaxy-distributions/activate` |  | Activate the fitted joint galaxy candidate (local job). |
| POST | `/api/galaxy-distributions/build` |  | Build the galaxy plot data (local job). |
| POST | `/api/galaxy-distributions/fit-q1-counts` |  | Fit the cached Q1 aperture counts (local job; 400 until queried). |
| POST | `/api/galaxy-distributions/fit` |  | Refit the galaxy prior from the cached Q1 brackets: the VIS 2FWHM line, the joint size + color/SFR candidate, then the plots (local job; no archive query or login; 400 in words until every aperture checkpoint and Rₑ bracket is cached). Form `color_noise_removal` (`one_gaussian` \| `measured_colors`) and `faint_colors` (`deepest_rows` \| `at_limit`) choose how the colors are treated; one that is left out stays as in the active calibration. The job log names both. |
| GET | `/api/galaxy-distributions/joint-pair` |  | One pair-explorer grid (`x`, `y`). |
| POST | `/api/galaxy-distributions/query-q1-counts` |  | Query Q1 MER + PHZ counts, then refit as `POST …/fit` does, with the same form (Euclid archive login required; local job). |
| POST | `/api/galaxy-distributions/refresh-population-cones` |  | Re-query the saved 24-cone population footprint (local job). |
| GET | `/view/galaxy-distribution-plate` |  | Download the four-panel galaxy population diagnostic. |
| GET | `/view/population-atlas` |  | Download the reviewed Euclid brightness–radius fit. |

### Star distribution (`routes/star_distribution.py`)

| Methods | Path | Gate | Notes |
|---|---|---|---|
| GET | `/api/star-distribution` |  | Stellar population payload: color sample, calibration, distribution, availability (`?include_training=`). `distribution` holds the counts of the Q1 color sample (`color_sample_rows`, `color_rows_used`, `pointlike_over_0_9`), `density_comparison` (the VIS panel with the Q1 PHZ and point-source counts, the law, the generated stars and, for comparison, the native Gaia G counts `gaia_x`, `gaia`, `gaia_fit`; and six color panels without Gaia) and `gaia_sampling`. Read-only: a missing or stale plot cache is computed in memory (memoized per calibration + source signature); only the fit job writes `star_distribution*.json`. |
| POST | `/api/star-distribution/activate` |  | Activate the fitted stellar candidate (local job). |
| POST | `/api/star-distribution/fit` |  | Fit the stellar prior from the cached color sample (local job); then persists both plot variants (with and without the training catalog). |
| POST | `/api/star-distribution/query` |  | Query stars (MER + PHZ + Gaia; Euclid archive login required; local job). |
| GET | `/view/star-population-calibration` |  | Stellar calibration plate (`?format=` png, pdf or svg; `?dpi=`; `?inline=`): the density panel (Q1 PHZ VIS counts and the Q1-normalised law; no Gaia series — only `paper_figures/build_figures.py` asks `render_star_population_calibration(include_gaia=True)` for the native Gaia G_AB counts) and the VIS − Y, Y − J, J − H color PDFs. |

### Population comparison (`routes/population_comparison.py`)

| Methods | Path | Gate | Notes |
|---|---|---|---|
| GET | `/api/population-comparison` |  | Pixel-statistics comparison payload (`?include_training=`). |
| POST | `/api/population-comparison/build` |  | Build the local-field comparison (local job). |
| POST | `/api/population-comparison/sync-training-catalog` |  | Pull `sources_train.csv` from FASRC in a local job that self-connects (`ensure_ssh_connected`) and reports failure in the job (never gated), then refresh the population census. `rebuild=1` (the Synthetic header's one sync action) also rebuilds the galaxy plots in the same job so their training variant exists; result `{path, size_bytes, galaxy_plots_version\|null}`. |

### Archive fields (`routes/archive_fields.py`)

| Methods | Path | Gate | Notes |
|---|---|---|---|
| GET | `/api/archive-fields` |  | Archive-field collection availability (local). `fields` / `comparison_fields` count samples by the **position-derived** Q1 field (`q1_field_for`; the stored EDF-F/EDF-S labels were swapped); `stored_fields` keeps the manifest labels. |
| POST | `/api/archive-fields/sync` |  | Sync the archive-field collection from FASRC in a local job that self-connects and reports failure (never gated); 409 while one runs. |

### Models (`routes/ensemble.py`)

The Models workspace (`/models/<tab>`; its data endpoints keep the `/ensemble/`
prefix). Errors under `/ensemble/` are JSON `{error}`
(`errors.json_errors_for`), or `{ok:false, error}` with 400 on a bad value.
Everything is local except `/ensemble/universal/pull` (FASRC). Local jobs
return `{job_id}` (C2); kinds `member-restore`, `universal-score`,
`universal-pull`.

- **Member row** (`web/helpers/model_table.py`; `members.json`,
  `member/<name>.json` `row`): `{name, label ("NN·psnr"), starless, regime,
  origin (origin.json, with the training step's `jit_compile` and
  `mixed_precision` — the `ensemble_train` task params `xla` and `bf16`), op,
  forked_from, loss, blocks, asinh_knee, asinh_knees, output_knee,
  learned_output_knee, knee_loss, noise_aug, bootstrap, icnr, seed, commit,
  created_at, noise_model, step, target_steps, fraction, status:
  complete|timeout|running|unknown, timeout (below target after its job
  ended), job{jobid, state, submitted_at, ended_at, elapsed_seconds,
  req_time_limit, gpu_util_mean, mode}|null (the newest ensemble_train
  submission that created/continued it, from the local job log),
  has_loss_best, size_mb}`.
- **Universal models** (`helpers/universal_models.py`; Models › Universal). A
  universal model is a single-image multi-knee model (`origin.json`:
  non-empty `asinh_knees` and a fixed `output_knee` or a `learned_output_knee`;
  `ensemble_registry.is_universal_origin`) registered under the registry's
  `universal` key (class `universal`; pulled by `/ensemble/universal/pull`).
  The panel lists only those numbered `panel.PANEL_FIRST_MODEL` (257) or
  later (`panel.in_panel`; `panel.universal_targets`): the payload's `models` and `fasrc`
  rows and the score job's default set; older models still resolve as specs.
  The job log's recipe of a member is its add/fork job's run-wide params
  overridden by its `member_spec` entry; a FORK inherits its source's
  `asinh_knees`, output knee and depth (from the source's local
  `origin.json`, else the source's own ledger recipe, through chains of
  forks), so a fork of a universal model is universal.
  **Training time** of a model = Σ
  `duration_s` over every non-baseline row of its `training_log.csv`
  (rolled-back windows included, never deduplicated), in hours; an archived
  member's comes from its tracking zip. **Scores** = the knee-integrated
  PSNR (`hr_test` blurred to the target PSF, `stretched_truth`, `knee_psnr`,
  field-mean curve integrated over log knee) on the test fields, stored in
  `<vis>/ensemble/starfull/universal/`: `<member_NNN>.npz` `{fields int[F],
  knees float[21], curves float[F,21,4]}` + `index.json` `{schema: 1,
  identity{records_fp, subset: "test", indices, target_psf_fwhm_arcsec,
  knees}, models{member_NNN: {fingerprint (member checkpoint), integrated[4],
  mean, n_fields, scored_at, seconds, learned_knees[4]|null (per band, read
  from the checkpoint at scoring), served_step, scored_hours|null,
  scored_steps|null (its training hours and furthest logged step when it
  was scored; absent from entries scored before 2026-10-13)}}}` — never a
  cube bucket. A
  score is `stale` when the model's checkpoint fingerprint or the identity
  changed (test records that are not local cannot invalidate it).
  `GET /ensemble/universal.json` = `{available (any universal model listed,
  local or on FASRC), knees[21], bands, integration{from_e, to_e},
  identity (the store's)|null, production{integrated[4], mean, stale,
  model}|null (the universal production model's own universal score; null
  when no universal model is production or it is not scored yet),
  production_model (the production model's name)|null,
  production_comparable (= `production` is not null: the rows'
  `vs_production_db` is meaningful), models[UniversalRow],
  fasrc[FasrcRow], notes[], test_fields{generated_at|null (when the local test
  records were generated), predates[] (of "galaxy model", "stellar prior",
  "noise model": what they are older than, by the realism overview's ticks;
  empty when current or unknown)}, unscored[{spec
  ("milestone:member_257@2000000"), model_id ("member_257"), step, final (the
  last step pulled for that model)}] (local milestones without a score, less
  those at the served step of a model with a current score: they are that
  model)}`.
  UniversalRow = `{name, label, spec
  ("universal:member_257"), class ("universal"), num_res_blocks,
  steps (last logged), served_step|null (the scored checkpoint's step),
  scored_hours|null, scored_steps|null (train hours / steps when the score
  was made; null for legacy entries), target_steps, status
  (complete|timeout|running|unknown), batch_size, crops_per_field, knee:
  "learned"|"fixed", output_knee|null, learned_knees|null, jit_compile,
  mixed_precision, bootstrap, seed, train_hours|null, train_rows,
  hardware{partition ("gpu", "gpu_test", "mixed", …)|null, label ("A100",
  "A100 MIG slice", "mixed")|null, jobs[]}, fingerprint|null,
  score{integrated[4], mean, n_fields, stale, scored_at}|null,
  vs_production_db|null (score mean − production mean, when both are
  scored), created_at, commit, noise_model|null (origin.json), forked_from
  {id ("member_257"), hours|null (that model's training time)}|null}`
  (`served_step`, `scored_hours`, `scored_steps` are kept for a stale score,
  so it can be placed where it was made; `learned_knees` only while the
  score is for the current checkpoint). FasrcRow (universal models the
  panel lists that the job log's add/fork jobs created and that are not
  here: neither active, archived, nor a registered universal model WITH a
  local checkpoint) = `{name, jobids[]
  (newest first), state, num_res_blocks, steps (the add budget, raised to a
  continue job's absolute target), knee, submitted_at, ended_at, partition,
  finished (the newest job reached a final state), pullable (the newest job
  ended COMPLETED or TIMEOUT: a checkpoint to pull), registered (a
  registered universal model with no local checkpoint — a failed pull or a
  dir the mirror removed — listed so it can be pulled again)}`. Training
  hours are wall hours on the hardware used (MIG slices are not
  A100-equivalent).
- **Spectra** (`helpers/universal_spectra.py`, math in `eval/model_spectra.py`;
  Models › Spectra). Made by the score job in the same pass as each score (same
  fields, outputs and blurred truths) and stored as
  `<vis>/ensemble/starfull/universal/<member_NNN>.spectra.json`
  `{schema: 1, name, bands, n_fields, available, reason (when not available:
  the fields are smaller than the windows), fingerprint, identity (as the
  scores'), served_step, computed_at, radial{window_px: 128, stretch_knee_e: 1,
  n_windows, period_px[63], power_sr[4][63], power_truth[4][63],
  coherence[4][63], transfer[4][63]}, direction{window_px: 64,
  long_window_px: 128, stretch_knee_e: 0.01, n_windows, angle_deg[36],
  angular{"2-3"|"3-6"|"6-12"|"12-21": [4][36]}, axis_diag{"2-3"|…|"21-42":
  [4][[axis, diagonal]]}}, map{k[64] (-32…31), period_lines_px [21, 3],
  n_windows, values[4][64][64]}}`. Per field a 32-px border is dropped.
  Radial: 128-px round-Hann windows of asinh(x / 1 e⁻), ring-averaged power
  (white noise of variance σ² → flat σ²), coherence `Re<S T*> /
  sqrt(<|S|²><|T|²>)`, transfer `sqrt(<|S|²> / <|T|²>)` (as
  `eval/power_spectrum.py`), window sums over every field (not medians), period
  = 128 / ring px on the 0.05″ grid. Direction: the error in asinh(x / 0.01 e⁻)
  (as the isotropy penalty, `training/isotropy.py`), each window's power over
  its own round expectation (ring means interpolated log-log to the bin's |k|,
  floored at a 1e-4 e⁻ pattern), averaged: 1 = no preferred direction; axis /
  diagonal = the mean over the bins within 1.5 bins of a pixel axis / of a
  diagonal; 2–21 px from 64-px windows, 21–42 px from 128-px windows. Every
  number may be `null` (non-finite ring, empty angle bin, map bin outside the
  measured disc: DC and the corners beyond Nyquist). A record is `current`
  while its checkpoint fingerprint and identity hold (records that are not
  local cannot invalidate it), `stale` otherwise, `missing` without one.

| Methods | Path | Gate | Notes |
|---|---|---|---|
| POST | `/ensemble/archive-member` |  | Retire one model (`member`: any member spelling): zip → tracking campaign, registry tombstone, folder deleted. A registered universal model's zip is `universal-member-NNN.zip` and its tombstone has `class: "universal"`, so a restore brings it back as a universal model. The name is validated and must be active or a registered universal model, and not production, before the job starts (400 `{ok:false, error}`); `{ok, job_id}`; job result `{zip, member, class: "member"\|"universal", remote}`. |
| POST | `/ensemble/production` |  | Make a registered universal model production (`model`: `universal:member_NNN` / `member_NNN` / `NNN`). Instant, no job: writes the registry's `production` pointer (`{name, set_at}`, `ensemble_registry.set_production`). `{ok, production: name, spec}`; 400 for a missing model, one that is not a registered universal model, or one without a checkpoint. `production`, the spec every page defaults to, runs it, and it cannot be archived while it is production. |
| GET | `/ensemble/member/<name>.json` |  | One model (`member_279`, `279`, `279·psnr`): `{name, label, active, archived (tombstone row, with its `class`)\|null, class ("member" \| "universal": a registered universal model, or an archived one — its tombstone's class), universal (true for a registered universal model only), regime, row (member row)\|null, curves{psnr, band_psnr, loss_series (the mean absolute error of the validation), full_loss, full_loss_parts{accuracy, nonneg, isotropy, equivariance} (both empty for a run that selects by PSNR), train_loss, gnorm, gnorm_max, step_time}\|null, knee{knees, bands, stale, models:[{id: "universal", kind: "member", label, psnr[knee][band], integrated[4]}]}\|null}`. A registered universal model's `row` has also `class: "universal"`, `knee_integrated{VIS,Y_E,J_E,H_E, mean}\|null` and `score_stale\|null` (true when its checkpoint or the score identity changed since the score); `knee` is its stored score curve, null for any other model or without a score. `row` is null without a local checkpoint. 400 bad name, 404 unknown. |
| GET | `/ensemble/members.json` |  | `{regime, members:[member row] (active), other_regime_members (active members trained without stars, which cannot run), universal:[registered universal model names] (their rows are in `/ensemble/universal.json`), archived:[{name, archived_at, zip, commit, class ("member" \| "universal": the class it left; absent on tombstones written before 2026-10-13 = member), zip_found, zip_path, campaign, size_bytes}] newest first}`. |
| POST | `/ensemble/restore-member` |  | Restore an archived member (`member`) from its tracking zip (searched in the active and every archived campaign; zip-slip refused): unzip into the ensemble dir, tombstone → the class it left (`active`, or `universal` for a tombstone of class `universal`). Job result `{member, zip, regime}`. |
| GET | `/ensemble/train/recipes.json` |  | `{recipes:{POLISH:{settings, fixed, values}, EuclidPOLISH:{settings, fixed, values}}}` — what the Train form starts from: `settings` the fields that each model of a job has (the others hold for the job), `fixed` what its `member_spec` entry holds besides, `values` the training recipe as the text of every field of `ensemble_train` (blank = unset). |
| POST | `/ensemble/train/preview` |  | What an `ensemble_train` submit with this form would run, without FASRC: `{ok, mode, member_names (allocated from the local registry, tombstones never reused), count, array{tasks, max_parallel}\|null, command[argv], command_text, base_seed (null = drawn at submit), star_prior, params, models, comparison, overridden, unread, test_limits}`; 400 `{ok:false, error}` for a form the submit would refuse. `models[{name, known, network ("POLISH"\|"EuclidPOLISH"\|null), values{setting: text}, recorded[], from_step (continue only: the step of its local checkpoint, else null)}]`: each model's resolved settings (a continued model is read from its local `origin.json` as the training script reads it, and from the job log only without that file; `known` false: a continued model nothing records, only what the run decides is given). `comparison{against ("recipe"\|"own"\|"job"), job\|null, rows[{setting, before (null = not known: neither recorded nor told by its absence), after, config (owned by System > Config), models[index]}], unknown[index]}`: what differs from the recipe, from the models' own runs (continue), or from the job named by the optional form field `compare_to` (which never reaches the command). `overridden`: flags of the run that a model's `member_spec` replaces; `unread`: flags a continued model does not read; `test_limits{max_seconds, cpus_per_gpu}\|null`: the limits of the test partition. A retired setting, such as `starless=1`, is refused with the last commit that can use it. |
| GET | `/ensemble/training-curves.json` |  | `{members:[{name, label, starless, psnr, band_psnr{VIS,Y_E,J_E,H_E}, loss_series (the mean absolute error of the validation), full_loss, full_loss_parts{accuracy, nonneg, isotropy, equivariance} (both empty for a run that selects by PSNR), train_loss, gnorm, gnorm_max, step_time (s / 1000 steps), loss_norm, blocks, asinh_knee, asinh_knees, output_knee, learned_output_knee, knee_loss, target_steps}]}` — `[[step, value]…]` series (rollback-deduped): the registered networks with a checkpoint on this machine, then the networks of `ensemble_train` jobs from the last 3 days that are neither registered nor archived, read live from their jobs' Reporter `metric` events on FASRC (extra keys `remote: true, jobid, last_step, finished, universal` — `universal: true` when the job log created it as a universal model, forks included; cached 20 s), and `remote_error`: why the networks on FASRC are missing (`not connected to FASRC`, a timeout, the error of ssh), or null. |
| GET | `/ensemble/training-jobs.json` |  | `{jobs:[{jobid, state, submitted_at, started_at, ended_at, elapsed_seconds, req_time_limit, req_memory, req_cpus, req_gpus, clone_gpus, partition, gpu_util_mean, mode, member_names, steps, continue_basis, target_steps, extra_steps, params, retired, summary}]}` (`req_gpus`: what the job asked for; `clone_gpus`: what a clone asks for, the step's fixed count; `mode` null for an imported run whose settings nothing records; `summary`: as in `/api/fasrc/history`) (`retired`: what the job trained with that no model can have any more, `name=value`) — every ensemble_train submission in the local job log, newest first (the Train tab's presets / clone). |
| GET | `/ensemble/universal.json` |  | Models › Universal: the universal models payload (see **Universal models** above) — `{available, knees, bands, integration, identity, production, production_model, production_comparable, models, fasrc, notes, test_fields, unscored}`; only the models numbered `PANEL_FIRST_MODEL` (257) or later. Local files only (registry, `origin.json`, training logs, the job log, the scores store): no SSH, no TensorFlow, no file of its own written (the shared registry reader behaves as on every Models GET); answers without any model. |
| GET | `/ensemble/universal/milestones.json` |  | Models › Universal › Milestones (`helpers/milestones.py`): `{members:[{member, steps:[{step, spec, mean, integrated, hours, learned_knees, scored_at}], resolution:{band:{jwst_filter, noise_sb, models:{spec:[{multiple, sb, arcsec}]}, reference:{model_id\|null, measured_on}\|null}}}]}` — each long run's scored milestones and, per band, the JWST ½-coherence resolution knee scans of its milestones beside the reference models of the same reports (`data/jwst_euclid_overlap/milestones/resolution_<band>.json`). `reference` says which model the report's `production` was: the report's own `made_by` (`scripts/jwst_resolution.py`), else the checkpoint restored in the log beside it for the run with the same two resolutions, else `model_id` null; never today's registry. `measured_on` is the entry's `measured_at`, else the file's day. Local files only. |
| POST | `/ensemble/universal/pull` | fasrc | Pull universal models from FASRC as standalone models (local job `universal-pull`, one at a time): `members` (comma list, required). 400 for a malformed, active or archived name, before spawning. Per name the job refuses the same names, then in ONE ssh call checks that the remote dir holds a checkpoint (`checkpoint` or `*.index`) and reads its `origin.json`: no checkpoint → refused "no checkpoint on FASRC" and nothing registered; no `origin.json`, or a recipe that is not universal → refused. It registers the name (`ensemble_registry.add_universal_entry`) BEFORE the rsync of `<remote ensemble>/<name>/` → `ckpt/ensemble/<name>/`, so the registry never takes it for another kind of member; an rsync that raises or leaves no loadable checkpoint (manifest + the index it names) deletes the partial dir this call created, then removes the registration this call added (`ensemble_registry.remove_universal_entry`; a registration that predates the call stays, so the model is still offered as a FasrcRow with `registered: true`); one name's failure never stops the others. Prunes orphaned checkpoint files; requests a stale-cube purge. `{ok, job_id, already_running}`; job result `{pulled:[names], refused:{name: reason}}`. |
| GET | `/ensemble/universal/spectra.json` |  | Models › Spectra (see **Spectra** above): `{schema: 1, records_local, bands, period_bands [[2,3],[3,6],[6,12],[12,21],[21,42]], angle_deg[36], period_px[63], pixel_scale_arcsec (0.05), radial{window_px, stretch_knee_e}, direction{window_px, long_window_px, stretch_knee_e}, truth_power[4][63]\|null (from a current record, else any), models[{name, label, number, status (current\|stale\|missing), computed_at, n_fields, mean_psnr (the score's ∫PSNR)\|null, steps (the step the spectra describe, else the training log's), served_step, depth, knees, isotropy_penalty, radial{power_sr, coherence, transfer}\|null, axis_diag\|null, angular\|null, reason\|null}] (every local universal model, by number; no maps), missing[names], notes[]}`. Local files only; answers without any model. |
| GET | `/ensemble/universal/spectra/<name>.json` |  | One model's 2-D error-direction map: its spectra row plus `bands` and `map{k, period_lines_px, n_windows, values[4][64][64]}`. 404 `{ok:false, error}` for a malformed name, a name that is not a local universal model, or one without an available record. |
| POST | `/ensemble/universal/score` |  | Score universal models on the test fields (local job `universal-score`, TensorFlow, one at a time): `members` (comma list; default every local universal model the panel lists — registered universal models with a checkpoint, numbered `PANEL_FIRST_MODEL` (257) or later), `force=1` rescores current entries, `spectra=1` also re-runs the models whose spectra record is missing or stale (every model scored gets its spectra record either way). Each model loads alone; an entry whose checkpoint fingerprint and identity are unchanged is reused; scores made under another identity (fields, records, target) are dropped. Without local test records the job succeeds when every score is current (scores left as they are) and fails when a model needs a score. Each score records `scored_hours`/`scored_steps`. 400 for a name that is not a local universal model with a checkpoint. `{ok, job_id, already_running}`; job result `{scored, reused, failed{name: error}, identity, spectra[names whose spectra record was written]}`. |

### Evaluation (`routes/evaluation.py`)

| Methods | Path | Gate | Notes |
|---|---|---|---|
| GET, POST | `/api/evaluation/angular-power-spectrum` |  | The per-band HR-vs-SR angular power-spectrum PNG: served from its cache (`<eval_results>/angular_power_spectrum.png`), rendered when missing. `POST` re-renders → `{ok, rendered}`; `GET ?fresh=1` re-renders only for a same-origin request (a cross-site one gets the cache, or 404 when nothing is rendered yet — it never renders). 404 `{ok:false, error}` until the validation records and their SR cube exist. Every render also writes the curves to `angular_power_spectrum.json` beside the PNG. |
| GET | `/api/evaluation/angular-power-spectrum.json` |  | The angular power spectrum as curves: `{subset, n_fields, field_n, pixel_scale, lr_scale, theta_max, band_names, bands{<band>: {psf_fwhm, linear\|asinh: {theta, T, T_lo, T_hi, r, r_lo, r_hi, count}}}}` (θ = 1/2k in arcsec; per-field median and 16–84%; `null` for empty bins). Cache only: 404 in words until a render (`POST /api/evaluation/angular-power-spectrum`) wrote it. |
| POST | `/api/evaluation/fetch-catalog` |  | Download + normalize the Euclid Q1 strong-lens catalog (Zenodo). |
| GET | `/api/evaluation/objects/<object_id>` |  | One object's provenance card (`object_id` = `out_subdir`; `?run=` as for runs): the enriched manifest row (below) + `row` (raw), `members` (its `members.json`: `member_labels`, `combiner_kind`, `combiner_fingerprint`), `current` (the model an evaluation would load now), `files[{name, bytes, mtime}]`, `provenance` (the SR's `*.srcutoutartifact.json` sidecars, newest first: `id, created_at, produced_by, git, dirty, descriptors, file`), `sr_header` (provenance/geometry cards of `SR.fits`), `downloads{tier: /eval-files/…}`, `viewer{collection:"evaluation", id}`. 400 bad id, 404 unknown object. |
| POST | `/api/evaluation/query-galaxies` |  | Query + cache the real-galaxy eval catalog as its own LOCAL step. |
| POST | `/api/evaluation/rerender` |  | Drop a run's cached eye/solar PNGs so they re-render from the FITS. |
| POST | `/api/evaluation/run-grouped` |  | Prepare the unified grouped dataset LOCALLY (A/B/C + synthetic) with the production model: `n` (objects per grade, default 5), `synthetic=0` leaves the synthetic stamps out. Objects are reused only while their `members.json` records the model that is production now. |
| GET | `/api/evaluation/runs` |  | Summary of one evaluation run (`?run=` a sub-directory; default the shared store): `{name, run, n, n_ok, mtime, columns (the manifest columns), rows, current{n_members, member_labels, combiner_kind, combiner_fingerprint}, counts{current, stale, unknown} (ok rows), groups{grade: n} (ok rows)}`. Each row is the manifest row + `kind` (`lens`\|`galaxy`\|`synthetic`), `field` (position-derived Q1 field or `null`), `viewer_id` (the `evaluation` collection object id = the row's `out_subdir`, which the manifest `id` may be sanitised into), `realtile` (`eval/<out_subdir>` for a real object, else `null`), `tiers` (object FITS present: `LR, SR, mean, HR, BHR, std`), and the SR's model `state` against `current` — `current` (made by the model that is production now), `stale` (`state_reason`), `unknown` (no `members.json`), `null` for a failed row — with the recorded `n_members`, `combiner_kind`. 400 bad run name, 404 missing run (JSON). |
| POST | `/api/evaluation/sync` | fasrc | Pull `<data_dir>/eval_results` from FASRC (`rsync --delete-after`, which also deletes local results the cluster lacks): requires `confirm=1`, else **400** `confirm_required`. |
| GET, POST | `/api/evaluation/transformation` |  | The run-level SR-transformation summary PNG: served from `<run>/transformation_summary.png`, rendered when missing. `POST` re-renders → `{ok, rendered}`; `GET ?fresh=1` re-renders only for a same-origin request (a cross-site GET never renders: cache or 404). 404 `{ok:false, error}` without synthetic objects. |
| GET | `/eval-files/<path:relpath>` |  | Download one per-object `.fits` under `eval_results/` (attachment, `application/fits`). Jailed: 403 `{ok:false,error}` outside the tree; 404 for anything that is not an existing FITS. |

### JWST × Euclid (`routes/jwst_euclid.py`)

| Methods | Path | Gate | Notes |
|---|---|---|---|
| POST | `/api/jwst-euclid/download` |  | Download + align one JWST × Euclid pair (local job; MAST/Euclid archive, not FASRC). The Euclid VIS side is the archive tile covering the JWST position. |
| POST | `/api/jwst-euclid/download-all` |  | Download every remaining pair (local job). |
| GET | `/api/jwst-euclid/field/<identifier>/download/<kind>` |  | Download one paired-field FITS asset. |
| POST | `/api/jwst-euclid/infer` |  | Run the production model on a saved pair (local job): builds / reuses the pair's four-band LR input (`starfull_inference/euclid_lr_vis_y_j_h.fits`, bands cut from the containing Q1 tile), writes `starfull_inference/starfull_combiner.fits` (SR WCS = LR ×2). |
| POST | `/api/jwst-euclid/nexus/download` |  | Download one NEXUS tile at (`ra`, `dec`) (local job, kind `nexus-mosaic`: one at a time — the same pair re-attaches with `already_running`, another NEXUS mosaic job running → 409 `code:"busy"`); Euclid VIS from the Q1 tile whose polygon contains the point. `{ok, job_id, field_id}`. The mosaic crop streams only its own rows. |
| POST | `/api/jwst-euclid/nexus/download-field` |  | Cache a NEXUS mosaic + four-band Euclid coverage (local job). Every band is cut from the Q1 MER tile whose polygon contains the tile center (committed `q1_mer_tiles.json`; never the nearest tile center); the manifest records each tile's `polygon` (VIS grid corners), `euclid_tile_index` and the mosaic grid `footprint`. Single-run (kind `nexus-mosaic`, key = filter): `{ok, job_id}`, `already_running` for the same filter, 409 `code:"busy"` while another NEXUS mosaic job runs. The tile scan reads one full-width row strip at a time (never the whole plane). |
| GET | `/api/jwst-euclid/nexus/fields` |  | Cached NEXUS fields (`matched_band_counts`: tiles holding each NIRCam filter matched to VIS / Y / J). |
| POST | `/api/jwst-euclid/nexus/matched-bands` |  | Cache the NIRCam filters matched to VIS, Y and J (F090W, F115W, F150W; H's F200W is the field's own tile: `Config.JWST_PARTNER_FILTER`) on every tile of a saved NEXUS field (`field_id`): each cached early-release mosaic (`nexus_mosaics/edr_wide_ep1_01/wide_ep1_01_<filter>_i2d_data.fits.gz`, never downloaded) streamed once in row order and resampled bilinearly onto the tile's F200W grid as `tiles/jwst_<filter>_NNNN.fits`; recorded per tile as `jwst_band_files`, uncovered tiles in the manifest's `jwst_band_uncovered`; existing files are reused. Single-run (kind `nexus-mosaic`, key `matched:<field>`): `{ok, job_id, field_id}`, `already_running`, 409 `code:"busy"` while another NEXUS mosaic job runs; 404 unknown field; a missing mosaic fails the job naming its path. |
| POST | `/api/jwst-euclid/nexus/infer` |  | Run ONE model spec on a saved NEXUS field (local job, `kind="nexus-inference"`): `field_id`, optional `tiles` (comma list of real-tile ids `f200w-NNNN` or source indices; blank = every tile) and `spec` (a C9 spec, default `production`). `production` replaces the stale per-tile SRs in `tiles/` (served by C9 as legacy outputs — `m:production` on `/api/real/nexus/*` and the `real` viewer); any other spec writes the C9 output store. SR WCS = LR WCS ×2 (`CRPIX → 2·CRPIX − 0.5`). `{ok, job_id, field_id, tiles (list or null), spec}`; **400** `{ok:false,error}` for an unknown tile, a malformed / unknown spec, more than one spec, or a spec that cannot run now (its `reason`); 404 unknown field. |

### Viewer (`routes/viewer.py`)

| Methods | Path | Gate | Notes |
|---|---|---|---|
| GET | `/viewer/cube/<collection>` |  | The same cube addressed by object id: `?id=<meta object id>&tier=…` (404 unknown id, 400 without `id`). |
| GET | `/viewer/cube/<collection>/<int:index>` |  | Raw little-endian float32 `(H, W, C)` cube of one object/tier (`?tier=` + collection params) with `X-Cube-*` headers, incl. `X-Cube-WCS` / `X-Cube-Unit` / `X-Cube-Index` (C6, see *Viewer collections*). JSON `{error}` on failure. |
| GET | `/viewer/meta/<collection>` |  | Collection metadata: `count, real_sky (bool), tiers[{key,label,short_label?,unit?,hidden?,disabled?,hint?}], default_tier, band_names, objects[{id, label, ra?, dec?, tiers?…}]`, color constants; `?id=` adds `index`; `no-cache`. JSON `{error}` on failure (C6). |
| GET, POST | `/viewer/results` |  | GET: `{schema_version, axis_defaults, limits{max_results, max_rows}, supported{logical_tiers, modes, transfer, dpi}, results:[summary]}` newest first. POST: save a crop/result (JSON or form; *Saved viewer results* below) → 201 `{id, result_id, result: summary}`. |
| GET | `/viewer/results/<result_id>` |  | `{result: summary}`. |
| GET | `/viewer/results/<result_id>/<logical>.fits` |  | Download one saved crop (`dirty`, `sr`, `sr2`…, `hr`, `jwst`; checksum-verified; attachment). 400 bad tier, 404 absent, 409 checksum mismatch. |
| POST | `/viewer/results/<result_id>/delete` |  | Delete one saved result (and drop it from every grid layout): `{ok, id}`; 404 unknown. |
| GET | `/viewer/results/<result_id>/panel.png` |  | PNG panel of one saved result: `tier` + `mode` (`VIS` \| `Y_E` \| `J_E` \| `H_E` — one band in gray —, `VIS_H` — VIS azure + H_E amber — or `native`, a JWST tile's one band; 400 for any other mode; both empty = the result's `thumbnail` recipe), `size` (8–2048 px thumbnail side; downsampled, never upsampled). Content-addressed `ETag` (`If-None-Match` → 304 without a render). |
| POST | `/viewer/results/<result_id>/rename` |  | Set the user `label` (JSON or form; ≤ 120 chars, no control characters; empty = back to the default label): `{ok, result: summary}`. The id does not change. |
| GET | `/viewer/results/grid.<output_format>` |  | Publication grid of saved results (`result`, `row`, `dpi`, `missing`): results are the columns, recipes the rows, square cells on A4 with the row titles sized to their text (horizontal beside the cells when the page has the width, else rotated), the table centered across the page and hung from the top, titles 7–10 pt. `missing=refuse` (default) answers 400 unless every result supports every row; `missing=blank` draws every available cell and a gray "Not available" cell in place of each missing one (400 when no cell is available). |
| GET, POST | `/viewer/grid-layouts` |  | Named figure-grid layouts (`<results root>/grid_layouts.json`). GET: `{layouts:[{id "gl-<12 hex>", name, results:[ids], rows:["tier:mode"], regime, created_utc, updated_utc}]}` newest first. POST (JSON or form; `results`/`rows` lists or comma strings): `{name, results, rows, regime?, id?}` — updates `id`, else the layout with the same name (any case), else creates one (201): `{ok, layout, created}`. 400 unknown result / bad recipe / > 12 results / > 16 rows; 409 at 200 layouts. |
| POST | `/viewer/grid-layouts/<layout_id>/delete` |  | Delete one layout: `{ok, id}`; 404 unknown. |

#### Saved viewer results (`saved_results/`)

- **Bundle** `<data>/viewer_results/<id>/` (`EUCLID_POLISH_RESULTS_DIR` overrides the root):
  `manifest.json` + one float32 FITS per logical tier (`dirty.fits`, `sr.fits`, `hr.fits`,
  `jwst.fits`, band on axis 3; a crop with several models adds `sr2.fits`, `sr3.fits`, …). The id `vr-<24 hex>` hashes the source, selection, crop bounds
  and FITS checksums, so re-saving the same crop is idempotent.
- **Saving** (`POST /viewer/results`): `{collection, index, tiers (≤ 8), params, selection:{u, v,
  angular_side_arcsec | relative_side + relative_fallback_safe, source_tier?}, display}`. Tier
  aliases: `lr`/`real`/`original…` → `dirty`, `sr`, `hr`, `jwst`, and the `real` collection's
  `m:<spec>` → `sr`; a second model tier is `sr2`, a third `sr3` (one SR keeps the old names and id).
  An entry of a `production` SR also records `model_spec`, the model that made it. `real` params `source`, `models` (comma list of specs),
  `jwst_band`. A JWST cube of several filters (a NEXUS tile) saves its native F200W plane, labeled "JWST F200W (native)" (a summary names older crops so too). **Sky-matched crops:** when tiers carry a C6 WCS the center is the selection's
  `(u, v)` on `source_tier` (else the first tier with a WCS), mapped to every other tier through
  both WCSs (continuous pixel x ↔ 0-based center x − 0.5, as the viewer's lens); tiers without a
  WCS use the normalized `(u, v)`. Each saved FITS keeps its crop's celestial WCS (`CRPIX` shifted
  by the crop offset, `WCSKEEP = T`).
- **Summary** (list/get/save): `{id, created_utc, label (user label, else default_label),
  default_label, regime: real|synthetic, source{collection, regime, index, params, object{label,
  id?, ref?, field?, ra?, dec?, tiers?…}, viewer_tiers}, selection, logical_tiers, bands,
  pixscale_arcsec, recipes:["tier:mode"], recipe_options:[{tier, mode, key, label}], thumbnail
  ("tier:mode"|null), files{logical:{filename, shape_hwc, bands, pixscale_arcsec, source_tier,
  source_label, display_scale, direct_rgb, transfer_group, wcs, model?: {spec, label}}}, bytes, inspect_paths{logical:
  project-relative FITS path for /files}, display, wcs_preserved (every tier has a WCS),
  wcs_tiers, center{ra, dec}|null}`. Bundles saved before these fields list with `wcs: false`,
  `center: null`.
- **Recipes** are `tier:mode`: `dirty`, `sr` (the first SR), `hr`, `jwst`, and `sr@<model spec>`
  (`sr@universal:member_279:VIS_H`) for the SR of one model whatever its place in the result;
  `panel.png?tier=` and the grid's `row=` take the same. The mode is what follows the last colon. A grid titles
  `jwst:native` "JWST F200W" and a plain `sr` row with the model its columns share ("mixed models" when they
  differ).

### Poster cutout (`routes/poster.py`)

| Methods | Path | Gate | Notes |
|---|---|---|---|
| GET | `/poster/result/cutout.fits` |  | The last pulled `poster_cutout` FITS (attachment; local FASRC-cache copy, works offline). 404 `{ok:false, error}` before the first pull. |
| GET | `/poster/result/cutout.png` |  | The last pulled `poster_cutout` preview PNG (local copy). 404 before the first pull. |
| POST | `/poster/result/pull` | fasrc | Pull the latest `poster_cutout` PNG + FITS from `$DATA/_poster/` (force, bypassing the fetch TTL) and archive a changed PNG into `data/vis/poster/poster_cutout_<ts>.png`: `{ok, png{size, mtime, pulled_at}\|null, fits…, archived (path)\|null, errors{kind: msg}}`; 404 when neither exists remotely. |
| GET | `/poster/result/export` |  | The pulled scene PNG for print: `?format=` png, pdf or svg, `?dpi=` 150, 300 or 600 (the dpi sets the printed size — PNG `pHYs`, a PDF page, an SVG in inches; the pixels stay the node's render). Attachment `poster_cutout_<dpi>dpi.<format>`; 404 before a pull, 400 otherwise. |
| GET | `/poster/result/status` |  | Local state of the last pull: `{ok, available, png{size, mtime, pulled_at}\|null, fits…, archive_dir}`. |

### Figures (`routes/figures.py`, `helpers/nexus_plates.py`)

NEXUS × Euclid comparison plates — Euclid LR | SR of one model spec | native NEXUS, one PNG
per tile plus a contact sheet — rendered through the C9 `real` collection (`source=nexus`,
tiers `lr`, `m:<spec>`, `jwst`), so a plate shows the viewer's arrays. `band` = `VIS` \| `Y_E`
\| `J_E` \| `H_E` (per-panel asinh stretch) or `temp` (the viewer's Temp color for LR/SR,
NEXUS gray); the NEXUS panel shows the filter matched to the band (VIS–F090W … H–F200W; VIS's
for `temp`; F200W where the matched filter is not cached) and the render's `filter` records it. Runs live in `output/nexus_comparisons/<tag>/`
(`EUCLID_POLISH_NEXUS_PLATES_DIR` overrides the root): `nexus_tile<NNN>_<band>__<model
slug>.png`, `nexus_tiles_<band>__<model slug>.png` and `plates.json` (`{version, renders:[{band,
model, model_label, model_short, model_fingerprint, model_available, field_id, filter, created,
sheet, tiles:[{index, id, ref, ra_deg, dec_deg, file, model_state, legacy, sr_label}], source,
collection}]}`, one render per (band, model)). Runs written by the old script (no model slug,
`provenance.json`) list as `legacy` renders. `scripts/render_nexus_comparisons.py` is a CLI over
the same helper.

| Methods | Path | Gate | Notes |
|---|---|---|---|
| GET, POST | `/api/figures/nexus-plates` |  | GET: `{root, runs:[{tag, updated, renders:[render record \| legacy {band, model:null, legacy:true, model_label, sheet, tiles…} (a legacy tile's `id`/`ref` are resolved from its NEXUS tile number, the run's field first; `null` when no cached tile has that number)], files:[{name, size, kind: tile\|sheet, band, tile_index, model_slug}]}], bands, defaults{tiles, band, max_tiles}}` newest first. POST (form or JSON): `tiles` (comma list of NEXUS tile numbers, `f200w-NNNN` ids or `nexus/…` refs; ≤ 24), `band` (default `VIS`), `model` (a C9 spec, default `production`), `tag` (default `<model slug>-<YYYYMMDD>`) → local job `figure-nexus-plates` `{ok, job_id, tag, band, model, tiles}`; validated before the job: 400 bad band / tag / spec, or `{ok:false, error, missing:[ids]}` when the spec has no output on some tiles (run it in Sky › Compare), 404 unknown tile. Job result `{tag, band, model, sheet, tiles}`. The contact sheet's dpi drops below 200 for long runs so its canvas stays ≤ 10 Mpx. |
| GET | `/api/figures/nexus-plates/<tag>/<name>` |  | One plate PNG of a run (`?download=1` attachment; `?thumb=<px>` a JPEG preview, longest side 64–1600 px, memoized). 404 outside the run's plate files. |
| GET | `/api/figures/nexus-plates/<tag>/export` |  | One rendered run re-drawn for download from the cached tile outputs (read-only): its contact sheet, or `?tile=<N>` that tile's plate, for the render `?band=` + `?model=`, at `?dpi=` 150, 300 or 600 as `?format=` png, pdf or svg. A long sheet's dpi drops to stay under 40 Mpx (`X-Plate-Dpi` and the file name carry the dpi used). 404 for an unknown run / render / tile or a legacy run without `plates.json`; 409 when the model's outputs changed since the render (render the run again); 400 for another format or dpi. |
| POST | `/api/figures/nexus-plates/<tag>/delete` |  | Delete one run directory: `{ok, tag}`; 404 unknown. |
| GET | `/api/figures/real-sr` |  | The newest cached production SRs of real tiles (the output store and the older SRs that lie beside their tiles, the ones the Sky layers count; Home's thumbnail strip): `{total, items:[{ref, source, id, source_label, label, created, state: current\|stale\|unavailable, made_by\|null (the number of the one model that made it), thumb}]}` newest first; `?limit=` 0–24 (default 6; 400 when not an integer). Read-only: never runs a model. |
| GET | `/api/figures/real-sr/<source>/<identifier>.jpg` |  | Color JPEG preview (the viewer's Temp rendering) of one cached production SR, longest side `?size=` 64–640 (default 240), memoized per file state; 404 when the tile has no cached production SR, 400 for a bad id or size. |

### Model studies (`routes/studies.py`, `euclid_polish_lab/studies/`)

A **battery study** (`kind: "battery"`, `studies/battery.py`) freezes a finished model-battery run
instead (`scripts/model_battery.py SPEC … --out DIR --study NAME`): any chosen single models,
`battery.json` (table + paired comparisons), `battery.md` and every figure as
`figure-<name>.png` numbers files, the manifest's `battery{models[{spec, name, kind, member, step,
fingerprint}], tests, created, records_fp, records_dir, seconds, source, figures}`. Its summary
carries `kind` and `models` (and `members` = the model count), its study answer
`numbers{battery}` and no charts; its files are read through `/numbers/<name>` (PNG as
`image/png`, the report as `text/markdown`). A smoke run, a run without figures or with missing
files is refused and leaves nothing.

A study without `kind` froze a whole set of networks with their mean and combination. No
route or script makes one any more; every saved one opens, read-only. Local store
`<Config.TRACKING_DIR>/studies/<id>/` (outside every tracking campaign): `study.json` (the
manifest: `id` = `YYYYMMDD-HHMMSS-<slug>`, `name`, `note`, `created`, `commit`, `regime`, the
ensemble snapshot `ensemble.members[{label, name, origin (origin.json), fingerprint, step,
target_steps, status, timeout, loss, asinh_knee(s), output_knee, knee_loss, blocks, bootstrap,
noise_aug, icnr, seed, …}]`, the production `gate` identity `{name (promoted_from), dir, kind,
member_labels, reads, mix_space, use_lr, width, fingerprint, fit, fitted_at}`, `records`
`{records_fp, subset, indices, target, target_psf_fwhm_arcsec, generation, noise_models}`,
`evaluation{evaluated_at, checks, headline}`, `blocks`, `warnings` (stale blocks at freeze),
`identity{labels, fingerprints, records_fp, gate_fingerprint}`, `numbers{file: {sha256,
bytes}}`, `fields[{fid, kind, ref, label, state: pending|uploaded, remote_dir,
products{name: {sha256, bytes, shape?, dtype?}}, bytes, gate}]`, `remote{field_root,
numbers_dir}`, `complete`, `completed`, `error` while incomplete), `numbers/` (read-only once
complete: `members.csv`, `knee_psnr.json` = `{knees (KNEE_GRID_E, 21), bands, fields
[record index], dropped_fields [evaluated fields left out: a missing cube or target record; also in the manifest `warnings`], models[{id, kind: member|mean|gate|combiner, label}], psnr[model][field][knee]
[band]}` — per field, the Leaderboard loop, `integrated.csv` = `model, kind, field, band,
integrated_psnr`, `training_curves.json`, `gate.json` = `{production, diagnostic (held-out
usage / source usage / by brightness), variants, compare (latest report or null),
compare_note}`, `real.json` = `{experiments[{id, label, created, tiles, specs{spec: {label,
member_label, fingerprint, summary, per_tile}}}], note}`, `thumbs/<fid>.jpg`) and the only
mutable sidecars `note.json`, `selections.json`. Attached fields (≤ 10) live on holylabs only:
`<parent of the remote tracking dir>/study_fields/<id>/<fid>/` — a sibling of the directory the
tracking mirror pushes (plain `rsync -az`, never `--delete`), so a push can never remove them —
one `<product>.npz` (key `data`, float32 lossless; `mask` uint8) per product: `member_<N>`,
`mean`, `gate`, `lr`, `hr` (synthetic), `mask` (blackout holes), plus `truth.json` and
`field.json` (identity, labels, pixel scales, WCS, target blur, product sha256s). Field ids:
`test-NNNNN`, `blackout-NNNNN` (record index), `real-<source>-<tile id>`. Their numbers
directory is mirrored at `<remote tracking dir>/studies/<id>/`. Fetching is per product: "Fetch field" brings the core products (`field.json`,
`truth.json`, `lr`, `hr`, `mean`, `gate`, `mask` — those the field has); member SRs are fetched
explicitly, one by one or "every member that fits". Fetched products are cached in
`<Config.VIS_DIR>/study_fields/<id>/<fid>/` (≤ 2 GiB over every study, accounted and evicted
per product file, least recently used first (by local use: a pulled product is stamped when it arrives, since rsync keeps the holylabs mtime), never a product of the field being fetched; a fetch
never leaves < 5 GiB free; one fetch at a time; every product's sha256 checked against the
manifest). Errors are JSON
`{ok:false, error}`; a margin violation is **507** `{code:"insufficient_storage", needed_bytes,
free_bytes}`; an offline request needing fields is 503 `fasrc_offline`. Opening or reading
never starts a job or fetches a field.

| Methods | Path | Gate | Notes |
|---|---|---|---|
| GET | `/api/studies` |  | `{ok, studies:[{id, name, created, completed, regime, members, gate, fields, field_ids, note, commit, state: complete\|incomplete, reason, numbers_bytes, fields_bytes}], root}` newest first. |
| GET | `/api/studies/<study_id>` |  | `{ok, study (summary), manifest, manifest_sha256, note, selections, fields[{fid, kind, ref, label, state, bytes (compressed, all products), estimated_bytes (upper bound at freeze), core_bytes, member_bytes{member_<N>: bytes}, gate, fetched (core products cached), cached_products, members_fetched, products, thumb_url, viewer{collection:"study", params{study}, id}}], charts, group_fields, citation, numbers{knee_psnr, training_curves, gate, real}}` (`numbers` only for a complete study; `?numbers=0` omits it). 404 unknown. |
| POST | `/api/studies/<study_id>/note` |  | `note` (≤ 4000 chars) → `{ok, id, note}` (the `note.json` sidecar; the manifest keeps the frozen note). |
| POST | `/api/studies/<study_id>/selections` |  | JSON `{selections:[{name, members?:[label], group?:<recipe field>, note?}]}` (or form `selections` = that JSON list; names unique, ≤ 100) replaces the named selections → `{ok, id, selections}`. 400 malformed, a member that is not in the study, or an unknown group field. |
| POST | `/api/studies/<study_id>/delete` |  | `confirm=1` required (400 `confirm_required`). Deletes the local study, its fetched-field cache and (guarded `rm -rf`: absolute, depth ≥ 4, `/study_fields/` or `/studies/` in the path, the study id last) its holylabs field store and numbers mirror → `{ok, id, remote:[status lines]}`. 409 while a fetch of one of its fields runs, or offline for a study with fields unless `local_only=1`. With `local_only=1` only the local study (and its fetch cache) is deleted and the holylabs copies are always kept (connected or not), reported as `NOT deleted — kept on FASRC (local_only)`. |
| POST | `/api/studies/<study_id>/fields/<fid>/fetch` | fasrc | Fetch products of one uploaded field from holylabs into the local cache (local job `study-fetch`; ONE fetch at a time: the same request re-attaches `already_running`, another answers 409 `busy`). `products` = `core` (default: the core products) \| `members` (every member SR that still fits, in member order; the rest are `skipped`) \| a comma list of product names (`member_170,…`) → `{ok, job_id, study_id, fid, products, bytes}`; job result `{study_id, fid, fetched, skipped, cached, bytes}`. Cached products are not transferred again. The job fails when a product would exceed the 2 GiB cache (with this field's products kept) or leave < 5 GiB free, or a sha256 does not match. 400 unknown product, 404 unknown field. |
| GET | `/api/studies/<study_id>/figure/<name>` |  | `<name>` = a chart (`knee`, `integrated`, `paired`, `gate`, `training`, `real`) → the figure in the plate style, `?format=` png (default) \| pdf \| svg, `?dpi=` 120–600 (default 300); `<chart>.csv` (or `?format=csv`) → exactly the plotted numbers. Selection: `?members=` (comma labels), `?group=` (recipe field: loss, training_knee, asinh_knee, output_knee, knee_loss, blocks, bootstrap, noise_aug, icnr, status, op), `?selection=<saved name>`; `paired`: `?reference=` mean (default) \| gate \| best \| `<label>` \| `group:<name>`, `?seed=`, `?resamples=` (default 2000; 95 % paired bootstrap over fields; 409 when a band has fewer than 2 fields with both values); `gate`: `?source=` all \| sources \| a brightness bin; `training`: `?metric=` psnr \| VIS \| Y_E \| J_E \| H_E \| loss; `real`: `?experiment=`. `?download=1` attachment `study-<id>-<chart>[-<dpi>dpi].<ext>`. 404 unknown chart / missing data (the error names what the study lacks), 409 incomplete study, 400 bad format / selection. |
| GET | `/api/studies/<study_id>/numbers/<path:name>` |  | One frozen numbers file (`members.csv`, `knee_psnr.json`, …, `thumbs/<fid>.jpg`); `?download=1` attachment. 404 unknown. |
