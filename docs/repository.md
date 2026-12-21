# Repository map

## Library: `euclid_polish/`

What `import euclid_polish` needs: the core dependencies and the extras `tensorflow`, `simulate` and `plot`.

| Path | Contents |
|---|---|
| `instrument.py` | `Band`, `Instrument`, `EUCLID` |
| `photometry.py` | Every unit conversion |
| `settings.py` | `Settings`, `get_settings`, `settings_context`: this machine's folders and switches ([configuration](configuration.md)) |
| `config.py` | `Config`: the shared constants (paths, defaults, instrument values, training settings) under the names that the lab and the scripts read |
| `image/` | `Image`, sky coordinates, Euclid cutouts, the TFRecord format, metrics |
| `psf/` | `PSF`, `PSFSet`, `PSFModel`, rotation pools |
| `forward/` | `ForwardModel`, `EuclidForwardModel`, noise and artifact parts; `record_sets/` makes, resumes and merges the record files of simulated fields |
| `sky/generation/` | `SersicScenes`; `SkySimulator` with the scenes of galaxies, stars and lenses |
| `sky/generation/priors/` | The fitted population models that the scenes draw from: magnitude laws, the Euclid galaxy prior and the color+SFR forest |
| `sky/observation/` | `ObservationSimulator`, the Euclid forward model, stage by stage, and its measured parameters |
| `tng/` | The TNG50-SKIRT atlas reader, `TNGRenderer`, redshifting, `TNGPropertyCatalog`, the radius manifest |
| `training/` | `train`, `TrainingRecipe`, `TrainingData`; the settings, losses, penalties and trainer; `models/` holds the WDSR network and the output knee |
| `inference/` | `load_model`, `SuperResolver`, `ModelSpec`, tiling, export |
| `model.py` | `Model`: a network in a checkpoint folder, behind `train` |
| `provenance/` | Identifiers, records and lineage of runs and files |
| `observability/` | `Reporter` (progress events of a job), `ResourceSampler`, the training log |
| `visualization/` | Color composites and reconstruction figures |
| `io/` | Checksums, readers of FITS images and header values, `.npz` files, readers of values that may be missing |
| `cli/` | `app.py` is the `euclid-polish` command |
| `_lazy.py`, `_moved.py`, `_training_defaults.py` | Lazy package exports; the old import paths of moved modules; the default of every training setting that `Config` also names, 30 in all (depth, observation, target PSF, scene augmentations, schedule, `steps_per_call` and `device_prefetch`) |

## This group's research code: `euclid_polish_lab/`

The lab has the same layout as the library and builds on it. The library never imports it. It is its own
distribution, `euclid-polish-lab`: `euclid-polish-lab/` holds its `pyproject.toml`, its
[README](../euclid-polish-lab/README.md) and a link to this folder. Where a unit is in both packages, the lab
holds the part that only the lab uses.

| Path | Contents |
|---|---|
| `web/` | The [console](console.md): `routes/` (addresses), `helpers/` (what the pages show), `steps/` (the jobs one can submit), `cluster/` (submitting and following them), `viewer/` (image collections), `saved_results/` (crops and figures saved from the viewer), `frontend/` (the React source), `static/dist/` (its committed build) |
| `cli/` | `main.py` is the interactive menu (`python main.py`, `euclid-polish-lab`), with one module per topic in `menu/` |
| `catalog/` | Euclid archive client, cutouts and the JWST search; `sky_fields/` chooses and downloads fields of real sky |
| `population/` | Fits of the galaxy and star populations: `survey/` (what the archive says), `census/` (sources around saved stars), `calibration/` (the fits), `cosmos2025/`, `joint_galaxy/`, `distributions/` and `fields/` (comparisons with synthetic fields), and the fit of the color forest |
| `psf/` | Extraction of measured PSFs from archive stars; `star_clusters.py` gives the regions of stars that share one PSF |
| `tng/` | Tools of the TNG50-SKIRT atlas: the compressed store, the dust-box table, galaxy properties and selection |
| `sky/` | The Q1 fields and MER tiles, the calibration release, the COSMOS F814W prior of the interactive menu |
| `image/` | Random access to single records of the record files, the hole that MER leaves in a saturated star, WCS as a small dictionary |
| `io/` | Atomic writes, free-space checks, the cluster's file cache and settings, the console's settings files, reads of large FITS planes, archive values |
| `training/` | Runs of several members (`members.py`, used by `scripts/train_ensemble.py`), staging on the cluster, setting texts, log plots, the pixel-grid detector |
| `ensemble.py`, `ensemble_registry.py` | Networks by name, and the registry |
| `eval/` | Metrics and evaluation runs: `battery/` (the test battery), `stored_models/` (networks on disk, their scores and outputs), `real_tiles/` (tiles of real sky), `jwst_fields/` (Euclid and JWST images of the same sky) |
| `studies/` | Frozen comparisons of networks |
| `noise_assessment/` | A report on archive noise; generation does not use it |
| `visualization/` | Figures of the lab; `population_plates/` draws the fitted populations |
| `observability/` | The ledger of cluster jobs, cancellation, stage timers, the resource advisor |
| `provenance/`, `tracking/` | The command behind `scripts/prov.py`; the lab notebook and time travel |

## Around the package

| Path | Contents |
|---|---|
| `examples/` | Short scripts without data files |
| `scripts/` | Command-line programs for data, training and evaluation. The packages never import them |
| `services/cutout/` | Server of Euclid cutouts and a viewer that runs a network in the browser ([README](../services/cutout/README.md)) |
| `paper/`, `paper_figures/`, `poster/` | Manuscript, figure builders, poster |
| `docs/` | These pages; `docs/superpowers/` has dated design notes |
| `tests/` | Tests; `tests/golden/` pins the pixels of seeded simulations |

The order in which modules may import each other is in [Contributing](../CONTRIBUTING.md#layers).

## Provenance

Every run and every saved file gets an identifier of 8 hexadecimal digits and a JSON record: `data/_prov/` for
runs (the run folder for `ep.train`), files next to the data for TFRecords and results, the cards `PROVID` and `PRODBY` in FITS headers,
`provenance.json` in a network folder. `00000000` means unknown. Recording never stops the work.

```bash
python scripts/prov.py show <id>         # also: ancestors, descendants, stale, rebuild
```

System › Lineage shows the same graph.

## Lab notebook

`euclid_polish_lab/tracking/`, `scripts/track.py` and the Notebook pages. A campaign holds a log in Markdown, the
cluster jobs submitted meanwhile, and copies of models, FITS files and images, each with its commit.
`python scripts/track.py sync` copies it to the cluster.

## Time travel

`scripts/timetravel.py` and Notebook › Sandboxes run the code of an old backup. They check out its commit in a
separate folder, link the input data read-only, give it new output folders and start it as a second console.
Changes that were never committed are not included.
