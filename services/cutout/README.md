# Euclid MER cutout server (Q1 + DR1) and POLISH viewer

Returns all four MER bands (VIS, Y_E, J_E, H_E) of a pixel window of a MER
tile in one response, for the in-browser super-resolution viewer, from Q1
(`nasa-irsa-euclid-q1`, 352 tiles of 19200²) or DR1 (`nasa-irsa-euclid-dr1`,
released 2026-11-12, 10,990 tiles: Wide Survey 19200², deep fields 10200²),
chosen with `?release=q1|dr1`. It reads IRSA's buckets with HTTP range
requests, one per image row, so it belongs next to them (us-east-1).

Tile indexes (`index/q1.json`, `index/dr1.json`, served at `/v1/tiles`) hold
every tile's centre, size and CRPIX, read from the VIS headers by
`scripts/build_mer_tile_index.py <release>` (DR1: ~5 min). Some DR1 tiles have
several runs of a mosaic: the newest Wide Survey run is served; 1,486 deep-field
tiles have only deep runs (`DATA_RELEASE_DEEP` plan) and are flagged `deep`,
since the model was trained on Wide-depth (Q1) noise. DR1 VIS MAGZERO is 24.5
(Q1: 24.6); each tile's own value is used. API and binary format are
documented at the top of [cutout_server.py](cutout_server.py).

The same service serves the viewer at `/` ([static/](static/)): the page
fetches 320² blocks (256² kept + 32 px margins), runs member 291 (1M steps,
from scratch) on them with ONNX Runtime Web 1.31.1 (WebGPU, else multi-threaded
WebAssembly; the page is cross-origin isolated for that), and compares Euclid with
POLISH three ways: Split (drag the line), Hold (press the round Euclid button, or Space,
to see Euclid) and Blink (starts once POLISH is ready; tap to pause). It runs that one
model, with no model choice and no TTA. On every device it opens straight in the POLISH
view of NGC 6621 (DR1); a link with a position (`#ra=…&dec=…&z=…&rel=…`, or `fov=` for
the map) opens there instead. Each block shows Euclid first and POLISH fades in over it
when it is ready. The controls are solid dark panels (no blur): on phones the settings are
a bottom sheet and the compare modes a bottom dock (pinch and double-tap zoom); on desktops
the modes sit top-centre (keys 1–3) and the settings in a side sheet. Search and the place
list live on the map only. `static/m291.onnx` comes from `scripts/export_onnx.py`,
and `static/selftest.bin` from `scripts/viewer_selftest.py` (rebuild it with every new
model): the page runs that 24² patch on WebGPU first and falls back to the CPU when the
GPU's output misses the CPU reference by more than 2% (some mobile GPUs compute the
model wrongly); `?ep=wasm` forces the CPU. Fetching, decoding, the model and pixel
rendering all run in a Web Worker ([static/blocks_worker.js](static/blocks_worker.js)), so
panning and zooming never wait on downloads (before, each block cost ~70 ms of page-thread
work on an M4, and every block coming into view was rendered inside one frame): the page
only tells the worker which blocks are in view and draws the bitmaps it sends back. The model
runs in a worker of its own ([static/model_worker.js](static/model_worker.js)), so a model run
(seconds per block on a CPU) never holds up fetching and drawing Euclid. Blocks in view come
first; once they all show Euclid, one ring of blocks beyond the view is fetched too, so a pan
finds its next blocks ready; the model takes the view first, two blocks at a time, and the
ring only once the view is super-resolved. A fetch for a block that left both is aborted.
While a finger (or the wheel) moves the view no new model run starts (until 0.4 s after the
last lift), so the phone's GPU or CPU is free to move the image. On the CPU the model takes
half the cores, at most 4 (`?threads=N` overrides): every core left none for the page.
Defaults: vivid colour, automatic brightness: the worker measures VIS in the view when it
opens, and the white point is its 99.9th percentile clamped to sky median + 100σ (σ =
1.4826·MAD), but never below 4× the 99th percentile, so a bright galaxy filling the view
is not burnt out; the slider overrides it and Auto restores it. On the Euclid side a pixel
blank in some bands (DR1 blanks are exact zeros per band) is drawn neutral at the brightness
of its other bands, not as a magenta or cyan speck; nothing is filled in. A band shown alone
(VIS, Y, J or H) draws its blank pixels as no data (dark grey), never from the other bands:
DR1 has no NISP over M82's bright core, for one. A right click pins the
coordinates of the pixel under the cursor (snapped to the centre of the Euclid or POLISH
pixel shown there; on the map, the sky under the cursor). A right drag selects a region
for FITS export (below). Bottom left: a badge with a scale bar and the
super-resolution progress, and above it the selected region's card.
View coordinates put LR pixel c on [c, c+1), so the WCS is evaluated at c − ½ (`viewToSky`);
checked against 90 Gaia DR3 stars on Q1 (centroid offset 5 mas, scatter 5 mas).
The page reads the tile indexes from `/v1/tiles`.
Far out, the page is a map: Aladin Lite 3.8.2 showing Euclid's own HiPS
(CDS Q1 colour when CDS answers, else ESA's VIS FITS HiPS, added only near Q1 tiles)
with the coverage of the chosen release: Q1 as tile outlines, DR1 as its Wide and Deep
MOCs (fill far out, outline closer in). The DR1 MOCs are IRSA's degraded to HEALPix order 10
([static/moc/](static/moc/), made by `scripts/viewer_mocs.py`): Aladin rebuilds a MOC's
geometry on every frame the map moves, which took ~29 ms of page-thread time per frame at a
1° view with IRSA's order-13 MOCs and ~7 ms at order 10; the outline is also left out while
the map moves (back 0.3 s after it stops), and the model starts no new blocks while the map
shows. A flick glides on in screen pixels, slowing with a 0.3 s time constant and never more
than one screen width (or height), at any zoom; Aladin's own inertia is off (`inertia:
false`): it ignored the field of view, and a quick flick at a 20° view went on 60–90°.
Search (names via Sesame, or coordinates) and the places are on the map; the built-in
names it suggests list those in the shown release first, then those only in the other,
then the rest; inside the coverage the map offers "Super-resolve here", and a found
object or a view outside it "Nearest field". Zooming in to 0.1″ per screen pixel inside the coverage
switches to the POLISH view (the model loads then); zooming out past 0.125″/px switches
back. The page is cross-origin isolated with COEP `credentialless`, since the HiPS
servers send CORS but not CORP.
Checked 2026-11-18: the browser's SR of real blocks equals TensorFlow's
(block sums to 6 decimals); ~210–300 ms per block on an M4 with WebGPU.

**FITS export** ([static/fits.js](static/fits.js); the worker's `export` job). A right
drag on the POLISH view (on a phone: touch and hold, then drag; a hold alone selects
10″ × 10″) selects a rectangle of whole Euclid pixels, at most 1024 per side (the
cutout limit). Its handles resize it, its size label moves it, and its card takes a size
in arcseconds (the centre stays). *Save FITS* writes, per chosen band (all four or one),
Euclid's cutout and/or POLISH's. Several images go either into one multi-extension FITS
(the default: an empty primary HDU with the cut's centre, tile and model, then one IMAGE
extension per image, EXTNAME `EUCLID_VIS` … `POLISH_H`) or into a stored zip of
single-image files (the File choice, kept in localStorage with the others). Each image is
in the format of the MER mosaics IRSA serves: one primary HDU, float32 in ADU/s, and the band file's own
header card for card (from `/v1/header`), with NAXIS and CRPIX changed for the cut and,
on POLISH's 2× grid, CD halved and CRPIX = 2·(CRPIX − x0) − ½. Euclid's pixels are the
archive's bytes (from `/v1/cutout`); POLISH's are the model's output for every block the
region covers (fetched and super-resolved even out of view) divided by the band's
ADU/s → e⁻ factor, per 0.05″ pixel: four of them sum to a Euclid pixel, so MAGZERO
holds. Added cards: CUTX0/CUTY0 (the mosaic pixel of the cutout's first pixel), and
for POLISH SRFACTOR, SRMODEL and HISTORY lines (with the share of blocks from the
server's bfloat16 SR cache). Checked 2026-12-15 on DR1 tile 102160611: Euclid cutouts
bit-identical to the archive, both WCSs equal to the mosaic's at 0 mas
(`tests/test_viewer_fits.py` reads them back with astropy).

**Spectrum panel** (removed from the page 2026-12-15 for the FITS export; the photometry,
[static/sed.js](static/sed.js), is kept with its tests). A right click
on a source (on a phone: touch and hold) pinned it and plotted its AB
magnitudes in VIS, Y, J, H from Euclid (points, filter widths, 1σ bars, or a 2σ upper
limit below S/N 2) and from POLISH (amber diamonds), with a VIS−H colour from each.
The method, for colours that are right rather than totals:
- *Centre and aperture*: the brightest VIS 3×3 within 0.3″, if it is a 5σ source,
  centroided; radius 2× VIS's half-light radius (from its light within 2″ of the centre,
  above the median at 2–3″, so a star on a galaxy is measured as a star), 0.4–2″ in
  steps of 0.05″, the same for every band. The aperture is drawn on the image.
- *PSF matching*: VIS, Y, J are convolved to H's PSF with kernels from the cleaned
  ePSFs (`static/sed_kernels.json`, from `scripts/viewer_sed_kernels.py`: 51² at 0.1″,
  plus H's 0.05″ PSF, 101², which POLISH's own output is blurred with, so both sides
  share one PSF and one aperture). Every band is then scaled to a point source's light
  within 3″ (`ee3 / EE_H(r)`): MER's own fluxes and colours follow that convention, and
  real stars' growth curves match the ePSFs to a few percent out to 3″ but not beyond.
- *Sky and errors*: the sky is the σ-clipped median of a ring 1–2″ outside the aperture;
  the error is the robust scatter of the same aperture, each with its own ring, laid on
  the sky around the source away from every detected source (where sources cover the
  window, e.g. on a galaxy, half-overlapping apertures anywhere off the target, so the
  confusion counts too), plus 0.02 mag in quadrature.
- *Blanks*: a band with a blank pixel (DR1: exact zero) inside the aperture shows
  "blank" and no magnitude; blanks outside are filled for the matching blur only.
  DR1 has frequent NISP blank blobs (tens of pixels), which POLISH paints over.
Validated 2026-12-03 on Q1 tile 102022484 (70 stars, 140 galaxies against the MER
catalogue): centres 0.017″ from the catalogue's; colours (VIS−H, Y−H, J−H) within
+0.06, ±0.02, +0.02 mag of its template-fit colours, scatter 0.02–0.04 (the
catalogue's two VIS−H definitions differ by 0.08 between themselves); star
magnitudes 0.07–0.10 brighter than its totals; error pulls ≈1 on synthetic white
and correlated noise (`tests/viewer_sed.test.mjs`). POLISH matches Euclid within
0.015 mag in NISP but carries 8–11% more VIS light in compact sources (whole-window
VIS flux ×1.055), so its VIS−H is 0.08–0.11 bluer: a model property, shown as is.
~190 ms per measurement.

```bash
docker build -t euclid-cutout services/cutout
docker run --rm -p 8080:8080 euclid-cutout
curl -o cut.bin "localhost:8080/v1/cutout?tile=102158892&x0=9000&y0=9000&size=320"
```

Railway: deployed 2026-11-18 as project `euclid-cutout`, service `cutout`,
at https://cutout-production-538f5738.up.railway.app (`railway up` from this
directory). `railway.toml` picks the Dockerfile, the `/health` check and the
US East (Virginia) region, next to the bucket. Variables: `S3_CONCURRENCY=256`
is set there (S3 answers each range request in ~20–30 ms, so a 320² 4-band
block, 1,280 row reads, takes ~0.57 s at 64 and ~0.22–0.33 s at 256 once the
tile's headers are cached; the first block of a tile ~0.85 s). Optional:
`ALLOWED_ORIGINS`, `MAX_CUTOUT`.

Checked 2026-11-18, locally and on Railway: a 321² VIS cutout is bit-identical to IRSA's cutout
service. Tests: `tests/test_cutout_service.py` (fake bucket, synthetic FITS).

**Capacity, workers and caching** (2026-12-01). One server process handles ~5.5 viewer
blocks a second whatever the load: it is CPU-bound on its event loop (1,280 range reads per
block), so with 16 blocks in flight each takes ~3 s. `python cutout_server.py` therefore
starts `WORKERS` processes on the same port (`SO_REUSEPORT`; default: the container's CPUs
read from its cgroup quota, at most 4) and restarts any that exits; `/health` names the
worker that answered. `S3_CONCURRENCY` is per worker. Measured locally against a fake bucket
with S3's ~25 ms latency (2.1 GHz Xeon): 5.9 blocks/s with one worker, 11.3 with two.

- *Cutout cache*: every cutout is kept on disk (`CUTOUT_CACHE_DIR`, default
  `/tmp/polish-cutouts`, `CUTOUT_CACHE_MAX_GB` 2, least recently used out; `CUTOUT_CACHE=off`
  disables it), shared by the workers. A repeat is served from disk (570–810 blocks/s
  locally, `Server-Timing: cache`), and simultaneous requests for one window in a worker
  share one bucket read.
- *CDN*: cutouts (and SR hits) are `immutable` for a year, so a CDN answers repeats without
  reaching the server. Everything else that sets no `Cache-Control` of its own, and every
  error, is sent `no-store`, so the CDN never keeps a 502 or `/health`; the page and its
  scripts are `no-cache`. Railway's CDN (March 2026) honours the origin's `Cache-Control` and
  keys on the full URL with its query string. To turn it on: the service's Networking settings
  → enable the CDN on the public domain, with purge on deploy on (`railway cdn update` changes
  the settings later). To check it: reload an area of the viewer and look at a `v1/cutout`
  response in the browser's network panel for the CDN's cache HIT.
- *Throttling*: S3 answers "SlowDown" (503) past ~5,500 reads/s on a prefix (one tile); the
  server retries five times with jittered backoff (~6 s), and the page fetches a failed
  block again after 2 s and 4 s before showing "fetch failed".

**Viewer performance** ([perf/](perf/)). `python perf/run.py` starts a synthetic bucket
([perf/sky_bucket.py](perf/sky_bucket.py): every real tile, with a generated sky) and the
server on free ports, then drives the page in Playwright's Chromium on a phone profile
(Galaxy S23 Ultra size, touch gestures through DevTools) and prints, per scenario, the page
thread's frame rate, dropped frames (over 1.5 refresh periods), long tasks and slowest input
event, and how long the view takes to show Euclid and POLISH:

- `open`: the first page load, until every block in view shows POLISH;
- `pan-loading`: eight drags while blocks are still loading;
- `pan-settled`: drags within loaded sky; `pinch`: two-finger zoom in and out;
- `explore`: four long swipes into new sky, then the wait for Euclid and POLISH there;
- `map`: from Euclid to the map, then drags at its first view, pinches, and drags at the
  whole globe (needs `--net`: the map's surveys and HiPS servers are on the internet).

`--profile desktop`, `--cpu 4` (a 4× slower CPU), `--only open,explore`, `--json out.json
--baseline before.json` (a column of changes), `--trace t.json` (a Chrome trace of the first
scenario), `--deps DIR` (serve onnxruntime-web and aladin-lite from a local node_modules when
cdn.jsdelivr.net is out of reach), `--net` (let the page reach hosts other than the local
server, through `HTTPS_PROXY` when set), `--jsprofile` (the page's JavaScript time by script
and by function, from the V8 profiler). Needs Node.js with Playwright and its Chromium. The model
runs on the CPU there (`--ep wasm`; headless Chromium has no real GPU), so its times are a
CPU's. `POLISH_PERF=1 pytest tests/test_viewer_perf.py` runs `open` and `explore` against
budgets. On a real device, `?perf=1` shows a readout: frame rate, dropped and slowest frame,
the model's device and time per block, and the blocks in view showing Euclid and POLISH.
`tests/viewer_worker.test.mjs` checks the workers' order of work in Node.

Measured 2026-12-03 (phone profile, 2.1 GHz Xeon with 4 CPUs shared with the bucket and the
server; model on 2 CPU threads), before → after the model got its own worker:

| | before | after |
|---|---|---|
| open: all of Euclid in view | 73.1 s | 4.3 s |
| open: all of POLISH in view | 73.1 s | 29.9–36.7 s |
| explore: Euclid in the new view | 40.7 s | 2.0–6.1 s |
| explore: POLISH in the new view | 40.7 s | 25.2–33.3 s |
| pan while loading: long tasks | 78 ms | 0 ms |

Frame rate on the page thread was ~60 fps throughout, before and after; the lag was new sky
staying dark while the one worker ran the model. With `--cpu 4`, panning while loading still
drops ~15% of frames, nearly all of it the compositor's commit waiting for CPUs the bucket,
server and model share on this machine; settled panning and pinch stay at ~59 fps.

**Server-side SR cache** ([sr_cache.py](sr_cache.py)): when the same viewer block
(320² cutout) has been fetched twice (`SR_CACHE_MIN_HITS`), the server runs the same
ONNX model on it in the background (ONNX Runtime, CPU) and stores the kept 512²
result as bfloat16 (2 MB, ≤0.4% from the browser's own result). A block already in the
cutout cache counts as a repeat in every worker, and so does a `/v1/sr` miss on one: behind
a CDN, the second fetch of a cutout never reaches the server. Each worker runs the model on
one thread at nice +10 (`SR_THREADS`), so it only takes CPU the cutout requests leave
(~0.9 s per block on an idle core), and a claim file next to the entry keeps two workers
from computing the same block. The page asks
`/v1/sr` alongside each cutout and skips its own inference on a hit; `/v1/sr/info`
shows the model id and cache statistics. Entries live in `SR_CACHE_DIR`
(default `/tmp/polish-sr`: kept until the next deploy or restart; a mounted Railway
volume would keep them across deploys), least recently used first out beyond
`SR_CACHE_MAX_GB` (5). `SR_CACHE=off` disables it.
