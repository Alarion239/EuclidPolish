# Configuration

EuclidPolish has two kinds of settings.

- **Science settings** change pixels or weights: the PSF, the noise, the scenes, the training recipe. They are
  arguments of the classes and functions that use them, and a run saves them. See [Training](training.md) and
  [Forward model](forward_model.md).
- **Machine settings** say where this machine keeps data, checkpoints and notebooks, and hold a few switches of
  this machine. They live in one frozen object, `Settings`, in `euclid_polish.settings`.

## Machine settings

`get_settings()` returns the settings now. A setting comes from the first of these that gives it:

1. an explicit value: `settings_context(...)`, or a write to the old `Config` class;
2. its `EUCLID_POLISH_*` environment variable, read at every call;
3. the default in `Settings`.

```python
import euclid_polish as ep

settings = ep.get_settings()
print(settings.data_dir, settings.path("records_dir_v2"))

with ep.settings_context(data_dir="/scratch/data", vis_dir="/tmp/figures"):
    inside = ep.get_settings()
    assert inside.path("euclid_psf_dir") == "/scratch/data/euclid_psf"   # follows the data folder
    assert inside.path("vis_dir") == "/tmp/figures"                     # given explicitly
```

`settings_context` holds for the current thread or asyncio task and nests. The worker threads that library
functions start (for example to read TNG galaxies, fetch cutouts or score fields) see it too: each task runs in a
copy of the context of the thread that hands it over (`euclid_polish.settings.ContextThreadPool`). If you hand
a library function an executor of your own, pass a `ContextThreadPool`; another executor runs the tasks in the
context of its own threads. A thread that you start yourself, a spawned process and the threads of `tf.data` do
not see it: they see the environment and the `Config` writes. For such work, set the variable or pass the values
on. A write to `Config` holds for the whole process. `Settings` can be pickled, so a worker process can receive
them.

A data path that is not given explicitly is computed from its folder when it is asked for, so a new `data_dir`
moves all such paths.

## Environment variables

A text is used as it is, also when it is empty. A flag reads `1`, `true`, `yes`, `on` or `0`, `false`, `no`,
`off`, in any case (`1.0` is on too, as older job scripts write it); empty is off. A release is `q1` or `dr1`;
empty is `q1`. Any other word is an error that names the variable. `get_settings()` reads the variable of every
setting, so it raises for a bad word in any of them; the folders of `Config` read only their own variables, and
`TNGSettings.from_environment()` and the import of `euclid_polish.config` read only the two TNG switches.

| Variable | Setting | Type | Default | Meaning |
|---|---|---|---|---|
| `EUCLID_POLISH_DATA_DIR` | `data_dir` | `str` | `'./data'` | Root of every data folder |
| `EUCLID_POLISH_CKPT_DIR` | `checkpoint_dir` | `str` | `'./ckpt/wdsr'` | Its parent holds `ensemble/` and `ensemble_registry.json` |
| `EUCLID_POLISH_TRACKING_DIR` | `tracking_dir` | `str` | `'./tracking'` | The lab notebook |
| `EUCLID_POLISH_TIMETRAVEL_DIR` | `timetravel_dir` | `str` | `'./.timetravel'` | Sandboxes of old commits |
| `EUCLID_POLISH_TNG_STORE_DIR` | `tng_store_dir` | `str` | `''` | Permanent compressed copy of the TNG atlas, from which missing files are restored |
| `EUCLID_POLISH_RESULTS_DIR` | `results_dir` | `str` or `None` | `None` | Results saved from the image viewers |
| `EUCLID_POLISH_NEXUS_PLATES_DIR` | `nexus_plates_dir` | `str` or `None` | `None` | NEXUS comparison plates |
| `EUCLID_POLISH_EVENTS_PATH` | `events_path` | `str` or `None` | `None` | File that a running job writes its progress to |
| `EUCLID_POLISH_CALIBRATION_RELEASE` | `calibration_release` | `'q1'` or `'dr1'` | `'q1'` | `dr1`: fit the population on DR1, with outputs in a folder of their own |
| `EUCLID_POLISH_ALLOW_PSF_FALLBACK` | `allow_psf_fallback` | `bool` | `False` | Train and simulate without rotation pools or measured PSFs |
| `EUCLID_POLISH_DISABLE_AUTO_SSH` | `disable_auto_ssh` | `bool` | `False` | The console does not connect to the cluster at startup; the tests set it |
| `EUCLID_POLISH_TNG_REQUIRE_DUST_FREE` | `TNGSettings.require_dust_free` | `bool` | `False` | A TNG galaxy counts only with its dust-free images |
| `EUCLID_POLISH_TNG_STAR_MASK` | `TNGSettings.star_mask` | `bool` | `False` | Keep dusty TNG light only where there are stars |
| `EUCLID_POLISH_REPO_PATH` | — | text | set in the script | Checkout on the cluster for `scripts/fasrc_extract_cosmos_population.sbatch` |
| `EUCLID_POLISH_PYTHON` | — | text | set in the script | Python on the cluster for `scripts/fasrc_extract_cosmos_population.sbatch` |

`None` (or an empty value) of `results_dir` means `viewer_results` in the data folder, of `nexus_plates_dir`
`output/nexus_comparisons` in the repository, and of `events_path` no progress file.

The two TNG switches change pixels, so they are no machine settings but `TNGSettings` of
`euclid_polish.tng`, which `SkySimulatorConfig.tng` records with each run. Its third setting,
`halflight_radius`, has no variable: `run_pipeline.py --tng-halflight-radius` sets it.
`TNGSettings.from_environment()` reads the two variables when it is called; a `SkySimulatorConfig`, a `TNGRenderer`, `TNGAtlas.open` and the
radius-manifest tools call it when they are made or called without settings. The renderer passes its settings to
the threads that read galaxies, and a worker process gets them with the configuration, so neither reads the
environment. `settings_context` does not know them. `Config.Tng.STAR_MASK` and `REQUIRE_DUST_FREE` still read the
variables once, when `euclid_polish.config` is imported, for scripts; the library does not read them.

## Data paths

`Settings.path(name)` gives a data path; `settings_context(name=...)` sets one.

| Data path | `Config` name | Default |
|---|---|---|
| `cosmos_population_prior_path` | `COSMOS_POPULATION_PRIOR_PATH` | `<data_dir>/population_comparison/cosmos2025/cosmos2025_population_prior.npz` |
| `joint_galaxy_population_fit_path` | `JOINT_GALAXY_POPULATION_FIT_PATH` | `<data_dir>/population_comparison/cosmos2025/joint_population_fit.json` |
| `euclid_population_catalog_path` | `EUCLID_POPULATION_CATALOG_PATH` | `<data_dir>/population_comparison/euclid_population.csv` |
| `euclid_population_meta_path` | `EUCLID_POPULATION_META_PATH` | `<data_dir>/population_comparison/euclid_population_meta.json` |
| `euclid_phz_pdf_path` | `EUCLID_PHZ_PDF_PATH` | `<data_dir>/population_comparison/euclid_population_phz_pdf.npz` |
| `cosmos2025_catalog_path` | `COSMOS2025_CATALOG_PATH` | `<data_dir>/COSMOS2025/cosmos2025.fits` |
| `default_output_dir` | `DEFAULT_OUTPUT_DIR` | `<data_dir>/euclid_stars` |
| `euclid_psf_dir` | `EUCLID_PSF_DIR` | `<data_dir>/euclid_psf` |
| `vis_dir` | `VIS_DIR` | `<data_dir>/vis` |
| `vis_cutouts_dir` | `VIS_CUTOUTS_DIR` | `<data_dir>/vis/cutouts` |
| `vis_psf_dir` | `VIS_PSF_DIR` | `<data_dir>/vis/psf` |
| `vis_clean_dir` | `VIS_CLEAN_DIR` | `<data_dir>/vis/clean` |
| `vis_dirty_dir` | `VIS_DIRTY_DIR` | `<data_dir>/vis/dirty` |
| `vis_star_positions` | `VIS_STAR_POSITIONS` | `<data_dir>/vis/star_positions.png` |
| `records_dir` | `RECORDS_DIR` | `<data_dir>/images/records` |
| `vis_reconstruction_dir` | `VIS_RECONSTRUCTION_DIR` | `<data_dir>/vis/reconstruction` |
| `euclid_inference_dir` | `EUCLID_INFERENCE_DIR` | `<data_dir>/euclid_inference` |
| `eval_catalog_dir` | `EVAL_CATALOG_DIR` | `<data_dir>/eval_catalogs` |
| `eval_results_dir` | `EVAL_RESULTS_DIR` | `<data_dir>/eval_results` |
| `records_dir_v2` | `RECORDS_DIR_V2` | `<data_dir>/images/records_v2` |
| `prov_dir` | `PROV_DIR` | `<data_dir>/_prov` |
| `star_cutouts_root` | `STAR_CUTOUTS_ROOT` | `<data_dir>/euclid_stars/cutouts` |
| `euclid_sky_dir` | `EUCLID_SKY_DIR` | `<data_dir>/euclid_sky` |
| `euclid_archive_fields_dir` | `EUCLID_ARCHIVE_FIELDS_DIR` | `<data_dir>/euclid_sky/archive_fields` |
| `tng_skirt_dir` | `TNG_SKIRT_DIR` | `<data_dir>/tng_skirt` |
| `fasrc_cache_dir` | `FASRC_CACHE_DIR` | `<data_dir>/_fasrc_cache` |

## The `Config` class

`euclid_polish.config.Config` keeps all its names and values for the lab's scripts. Its folders read the settings
at every call: `DATA_DIR` is `data_dir`, `DEFAULT_CHECKPOINT_DIR` `checkpoint_dir`, `TRACKING_DIR`
`tracking_dir`, `TIMETRAVEL_DIR` `timetravel_dir`, `TNG_SKIRT_STORE_DIR` `tng_store_dir`, and each data path has
the name in the table above. Writing one (also with `monkeypatch.setattr` or `mock.patch.object`) sets it for the
whole process, and deleting it forgets the written value. Its instrument names (pixel scales, bands, zeropoints,
exposure times, read noise, wells, the PSNR peak) are computed from `euclid_polish.instrument`, which holds each
Euclid fact once: `EUCLID` and the constants beside it. The photometry conversions and the defaults that name
`EUCLID` or that module do not follow a write to such a `Config` name, while other code still reads `Config`,
so writing an instrument name is not supported. Its PSF defaults are copies of their homes in `euclid_polish.psf`
(`psf.core`, `psf.star_clusters` and `PSFExtractionConfig`): `tests/test_config_homes.py` keeps each equal to its
home, and writing one changes nothing in the library. Its defaults of the simulated observation are copies
too, of `ArtifactConfig`, `NoiseTextureJitter` and the constants of `sky.observation.noise`,
`sky.observation.saturation`, `sky.observation.bright_star_recipe`, `sky.generation.profiles` and
`visualization.color`. Its scene, lens and TNG redshift defaults are copies of the fields of
`SkySimulatorConfig`, the constants of `sky.generation.lens_population` and `sky.generation.tng_lenses`, the
keywords of `tng.redshift` and `TNG_SB_TRUNCATE_MAG_ARCSEC2` of `tng.renderer`. Its defaults of the training
settings (the steps, the batch, the validation interval, the learning rate, the settings of the plateau guard, the
execution, the depth, the PSF warp, the saturation mask, the blank pixels, the NISP artefacts, the target PSF and
the scene augmentations, 30 in all) are computed from `euclid_polish._training_defaults`, the same values that the
settings, the recipe `RECIPES["training"]` of `euclid_polish.forward` and `training.target_blur` take. A write to
one changes `Config` and never the training. It also changes the flag defaults of `scripts/run_pipeline.py` for
the four names that it reads (`DEFAULT_TRAIN_STEPS`, `DEFAULT_BATCH_SIZE`, `DEFAULT_EVALUATE_EVERY`,
`DEFAULT_NUM_RES_BLOCKS`), and a write to `TARGET_PSF_FWHM_ARCSEC` reaches the lab's menu, console helpers and
evaluations, which read it there. Its other training defaults are copies: of the bright-star switches of
`RECIPES["training"]` and the constants of `forward.recipes` and `training.settings`, and of the constants beside
the code that uses them: `training.target_blur`, `training.smooth_light`, `training.data`, `training.steps`,
`SpikeLimits`, `Penalties`, `training.trainer`, `training.run_setup`, `training.models.common` and the in-field
switch of `OnTheFlyForward`. Writing a copy changes nothing in the library: no library module reads one, and a
test checks that. Its other science values are plain class attributes.
`euclid_polish.Config` works but warns: new code uses `get_settings()` and the settings that each class takes.
