# Repository map

## Library: `euclid_polish/`

| Path | Contents |
|---|---|
| `instrument.py` | `Band`, `Instrument`, `EUCLID` |
| `photometry.py` | Every unit conversion |
| `image/` | `Image`, sky coordinates, Euclid cutouts, the TFRecord format |
| `psf/` | `PSF`, `PSFSet`, `PSFModel`, rotation pools |
| `forward/` | `ForwardModel`, `EuclidForwardModel`, noise and artifact parts |
| `sky/generation/` | `SersicScenes`; `SkySimulator` with the priors of galaxies, stars and lenses |
| `sky/generation/priors/` | The fitted population models that the scene draws from: magnitude laws, the Euclid galaxy prior and the color+SFR forest |
| `sky/observation/` | `ObservationSimulator`, the Euclid forward model, stage by stage |
| `forward/record_sets/` | Making, resuming and merging the record files of simulated fields |
| `training/` | `train`, `TrainingRecipe`, `TrainingData`; network, losses, penalties, trainer |
| `inference/` | `load_model`, `SuperResolver`, `ModelSpec`, tiling, export |
| `model.py` | `Model`: a network in a checkpoint folder, behind `train` |
| `config.py` | `Config`: paths and the constants of the production runs |
| `cli/` | `app.py` is the `euclid-polish` command |
| `io/` | Checksums, readers of FITS images and header values, `.npz` files, readers of values that may be missing |

## This group's research code: `euclid_polish_lab/`

The lab has the same layout as the library and builds on it. The library never imports it. It is its own
distribution, `euclid-polish-lab`: `euclid-polish-lab/` holds its `pyproject.toml` and a link to this folder.

| Path | Contents |
|---|---|
| `population/` | Fits of the galaxy and star populations: `survey/` (what the archive says), `census/` (sources around saved stars), `calibration/` (the fits), `cosmos2025/`, `joint_galaxy/`, `distributions/` and `fields/` (comparisons with synthetic fields), and the fit of the color forest |
| `tng/` | Tools of the TNG50-SKIRT atlas: the compressed store, the dust-box table, galaxy properties and selection |
| `catalog/` | Euclid archive client, cutouts and the JWST search; `sky_fields/` chooses and downloads fields of real sky |
| `psf/` | Extraction of measured PSFs from archive stars; `star_clusters.py` gives the regions of stars that share one PSF |
| `cli/` | `main.py` is the older interactive menu (`python main.py`), with one module per topic in `menu/` |
| `ensemble.py`, `ensemble_registry.py` | Networks by name, and the registry |
| `eval/` | Metrics and evaluation runs: `battery/` (the test battery), `stored_models/` (networks on disk, their scores and outputs), `real_tiles/` (tiles of real sky), `jwst_fields/` (Euclid and JWST images of the same sky) |
| `studies/` | Frozen comparisons of networks |
| `noise_assessment/` | A report on archive noise; generation does not use it |
| `visualization/` | Figures and color composites; `population_plates/` draws the fitted populations |
| `provenance/`, `tracking/`, `observability/` | Lineage, lab notebook, progress of jobs |
| `web/` | The [console](console.md): `routes/` (addresses), `helpers/` (what the pages show), `steps/` (the jobs one can submit), `cluster/` (submitting and following them), `viewer/` (image collections), `saved_results/` (crops and figures saved from the viewer), `frontend/` (the React source) |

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
