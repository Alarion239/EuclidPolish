# Console and cluster

The console is a web page for one user on their own machine. It shows data, models and results, and it submits
and follows jobs on Harvard's FASRC cluster through one SSH connection. Without the connection everything that
is local still works.

## Run it

```bash
KMP_DUPLICATE_LIB_OK=TRUE python scripts/serve.py              # http://127.0.0.1:8765
python scripts/serve.py --port 9777 --debug                    # another port
EUCLID_POLISH_DISABLE_AUTO_SSH=1 python scripts/serve.py       # do not connect to the cluster
```

`scripts/serve.py` runs from the repository root. With the lab installed, `python -m euclid_polish_lab.web`
starts the same console from any folder and takes the same options
([lab README](../euclid-polish-lab/README.md#run)).

- At startup it tries once to connect, for up to 30 seconds. Press Connect to try again.
- It does not reload changed Python code. A banner says when a restart is needed.
- Offline, every page loads except the map of **Sky › Atlas**: it loads Aladin Lite from `cdn.jsdelivr.net`
  and its images from the survey servers. Its panel (layers, selection, cards) still works. Jobs that download
  archive data or use the cluster still need the network.
- **Security:** there is no login, so it only listens on the local machine, refuses foreign host names and
  cross-site requests, and asks for confirmation of every cluster job.
- `euclid_polish_lab/web/API.md` lists the endpoints. A test keeps it complete.

## Pages

`euclid_polish_lab/web/spa_routes.json` defines all addresses, and the redirects of old ones.

| Workspace | Address | Tabs |
|---|---|---|
| Home | `/` | |
| Synthetic | `/synthetic/<tab>` | `status`, `records`, `galaxies`, `stars`, `noise`, `psf`, `fields` |
| Models | `/models/<tab>` | `universal`, `knees`, `spectra`, `train` |
| Sky | `/sky/<tab>` | `atlas`, `targets`, `compare` |
| Figures | `/figures/<tab>` | `plates`, `sheet`, `studies` |
| Files | `/files` | |
| Runs | `/runs/<tab>` | `live`, `history`, `resources`, `steps` |
| Notebook | `/notebook/<tab>` | `log`, `backups`, `sandboxes` |
| System | `/system/<tab>` | `connections`, `config`, `lineage`, `code`, `storage`, `appearance` |

**Models › Universal** compares networks by score and training time, fetches finished ones from the cluster and
sets the production model. It lists networks from `PANEL_FIRST_MODEL` on
(`euclid_polish_lab/web/helpers/panel.py`).

Two rules for changes: opening a page never starts a job, and nothing stays pinned over an image.

## Pipeline steps

Every cluster job is a `FASRCPipelineStep`. The modules of `euclid_polish_lab/web/steps/` define them, each step with
its form and its command; you submit them from Runs › Steps.

| Step | Script | Purpose |
|---|---|---|
| `euclid_query`, `euclid_verify_photometry` | `query_brightest_stars.py`, `verify_star_photometry.py` | Star catalog for the PSFs |
| `download_euclid_cutouts` | `download_all_bands.py` | Star cutouts in four bands. For thousands of Q1 stars `download_star_cutouts_cloud.py` is faster and needs no login |
| `extract_euclid_psf`, `psf_rotation_pool` | `extract_all_band_psfs.py`, `pregenerate_psf_rotations.py` | PSFs and rotation pools |
| `vis_noise_sample`, `archive_field_sample` | `fasrc_download_euclid_sky_cutouts.py` | Real fields |
| `download_tng_skirt`, `measure_tng_radii`, `tng_grid`, `tng_stack` | `fasrc_download_tng_skirt_atlas.py`, `measure_tng_radii.py`, `fasrc_tng_infographic.py` | TNG atlas and its checks |
| `synthetic_generate` | `run_pipeline.py --skip-train` | [Records](data_preparation.md#records) |
| `ensemble_train` | `train_ensemble.py` | [Networks](production_training.md), one array task each |
| `poster_cutout` | `fasrc_poster_cutout.py` | Cutout for the poster |

- The cluster runs the scripts from its own checkout, so push, and pull there (System › Code), before you
  submit.
- A job gets its data, checkpoint and event paths from environment variables. Logs are in `logs/pipeline/` and
  `logs/jobs/` of that checkout.

## Queue and resources

- One cluster job runs at a time. Others wait in a local queue. The next starts only after a success; a
  failure stops the queue until you resume it.
- A job writes its progress as events (`euclid_polish/observability/`), which the console shows live.
- Every job is recorded in the job database, the ledger and the lab notebook, with the resources it used.
- **Runs › Resources** recommends CPUs, memory and time from similar past jobs.
- Stored results that belong to other records or an older checkpoint are deleted by a local job when nothing
  else runs (`euclid_polish_lab/web/helpers/stale_purge.py`).

## Change the frontend

From `euclid_polish_lab/web/frontend`, with Node 22:

```bash
npm ci
npm run dev          # http://localhost:5173, with the API of FLASK_ORIGIN
npm run typecheck && npm run lint && npm test
npm run build        # writes ../static/dist: commit it
```

`FLASK_ORIGIN` is `http://localhost:9777` by default, so start the console with `--port 9777`. The rules of the
frontend are in `euclid_polish_lab/web/frontend/src/FOUNDATION.md`, those of the image viewer in
`euclid_polish_lab/web/frontend/src/viewer/README.md`.
