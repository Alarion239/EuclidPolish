# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Versions will follow
[Semantic Versioning](https://semver.org/) from the first release; before 1.0 a minor version may change the
public API.

## [Unreleased]

EuclidPolish becomes a library: an installable package whose PSF, noise, artifacts, scenes and instrument can
be replaced. The production pixels are unchanged; golden tests now pin them.

### Upgrading

What behaves differently for code that already used the package:

- **Machine settings are read at every call.** `Config.DATA_DIR`, `DEFAULT_CHECKPOINT_DIR`, `TRACKING_DIR`,
  `TIMETRAVEL_DIR`, `TNG_SKIRT_STORE_DIR` and the data paths read their `EUCLID_POLISH_*` variable when they are
  used, not when `euclid_polish.config` is imported, so a variable set later counts. The viewer results already
  read `EUCLID_POLISH_DATA_DIR` at every call and `Config` read it at import; both now read it at every call.
- **Writing `Config.DATA_DIR` moves every data path that was not written**, such as `EUCLID_PSF_DIR` or
  `RECORDS_DIR_V2`; it used to move none. A data path written explicitly stays, and writing a data path moves no
  other one (writing `EUCLID_SKY_DIR` leaves `EUCLID_ARCHIVE_FIELDS_DIR`, as before).
- **A value written to `Config` wins over the variable everywhere.** The viewer results used to follow
  `EUCLID_POLISH_DATA_DIR` over a written `Config.DATA_DIR`. With `EUCLID_POLISH_DATA_DIR` set but empty, they
  are now in `viewer_results` of the working folder, like every other data path, instead of in `Config.DATA_DIR`.
  A folder written as a `Path` reads back as text, and any other value that is not text (`None`, a number, a
  bare `mock.patch.object(Config, "DATA_DIR")`) raises `TypeError`; any value used to be taken. `vars(Config)`
  keeps the text of a folder at import or at its last write, so it can differ from `Config.<name>`.
- **A switch with another word than a flag is an error that names the variable.** `EUCLID_POLISH_DISABLE_AUTO_SSH`,
  `_ALLOW_PSF_FALLBACK`, `_TNG_REQUIRE_DUST_FREE` and `_TNG_STAR_MASK` take `1`, `true`, `yes`, `on`, `0`,
  `false`, `no`, `off`, `1.0` or nothing; any other word used to mean off. An unknown
  `EUCLID_POLISH_CALIBRATION_RELEASE` used to raise only in the population calibration. Now `get_settings()`
  raises for a bad word in the variable of any setting, so a bad switch also stops what reads another setting
  through it: the PSF fallback check, the release, the console's auto-connect, the progress file, the viewer
  results and the NEXUS plates. The folders and data paths of `Config` read only their own variables, and importing
  `euclid_polish.config` and `TNGSettings.from_environment()` fail only for a bad TNG switch.
- `euclid_polish.Config` (and `ep.Config`) warns that it is deprecated, once for
  `from euclid_polish import Config`. `euclid_polish.config.Config` does not.
- **The instrument names of `Config` are computed from `euclid_polish.instrument`**, which holds each Euclid fact
  once: `EUCLID` and, beside it, `AB_ZP_UJY`, `JWST_PARTNER_FILTER`, `COSMOS2025_BAND_TO_CATALOG_COLUMN`,
  `NISP_RESAMPLE_KERNEL`, the saturation wells and the PSNR peak. Values and types are unchanged. A write to such a
  `Config` name no longer reaches the photometry conversions, which read `instrument.AB_ZP_UJY`, nor the defaults
  that name `EUCLID` (band names, pixel scales, rebin factor, PSNR peak, JWST filters).
- **The PSF loaders and the record writers read their folder when they are called.** Without `psf_dir`, the
  PSF loaders, `psf_inventory`, `psf_kinds` and the rotation pools use the setting `euclid_psf_dir` now; without
  `records_dir`, `write_images`, `open_writer` and `ImageSet.write` use `records_dir_v2` now. So a
  `settings_context` or a write to `Config.EUCLID_PSF_DIR` or `Config.RECORDS_DIR_V2` reaches them; they used to
  keep the folder of the import.
- **The PSF defaults are written once in the `psf` package**: the cleaning taper and floor, the kernel support
  and the file name of `PSF.save` in `psf.core`, the extraction settings in `PSFExtractionConfig`, and the stars
  per region in `psf.star_clusters`. `Config.PSF_*` and `Config.DEFAULT_PSF_*` keep their values as copies, and a
  write to one no longer changes the library.
- **The defaults of the simulated observation are written once beside their code**: the detector-artifact rates
  in `ArtifactConfig` (which `forward.CosmicRays` and `HotPixels` follow), the noise-model name `NOISE_MODEL` and
  the noise-texture range `NoiseTextureJitter` in `sky.observation.noise`, the blackout ramp and rectangle sizes
  in `sky.observation.saturation`, the in-field bright-star cap in `sky.observation.bright_star_recipe`, the Sersic
  sub-pixel and stamp tables in `sky.generation.profiles`, and the color constants in `visualization.color`.
  `ObservationSimulatorConfig` takes its defaults from them and from `EUCLID`, with the same values, so stored
  record settings do not change. The `Config` names (`CR_*`, `HOT_PIXEL_*`, `DEAD_PIXEL_*`, `STREAK_*`,
  `NOISE_MODEL`, `NOISE_TEXTURE_JITTER_*`, `SATURATION_*`, `STAR_SATURATION_RECT_*`, `STAR_SATURATION_MAX_RECTS`,
  `TRAIN_INFIELD_BRIGHT_MAG_MIN`, `SERSIC_*` and `Config.Color`) keep their values as copies, and a write to one
  no longer changes these modules, the console or training. `ArtifactConfig` is now frozen: pass its fields when
  you make it. An unknown band in the saturation model and the color functions still raises `ValueError`, now
  with the text of `EUCLID[name]`.
- **The TNG switches are `TNGSettings`, not machine settings.** `euclid_polish.tng.TNGSettings(star_mask,
  require_dust_free)` holds them, and `TNGSettings.from_environment()` reads `EUCLID_POLISH_TNG_STAR_MASK` and
  `EUCLID_POLISH_TNG_REQUIRE_DUST_FREE` when it is called. `SkySimulatorConfig.tng` records them with each run, so
  generation provenance has a `tng` entry, and `tng_radius_rendering` and the fingerprint follow it. `TNGRenderer`,
  `TNGAtlas.open`, `TNGGalaxy.discover`, `scan_complete_galaxies`, `TNGView.load_surface_brightness`,
  `TNGRadiusManifest.read` and the radius-manifest tools take `tng=`; without it they read the environment when
  they are called, so a variable set after import counts. `radius_manifest.algorithm_version` needs `star_mask`,
  and `_image.start_view_read` and `load_view_frames` need `star_mask=`. The settings `tng_star_mask` and
  `tng_require_dust_free` are gone: `settings_context` raises `TypeError` for an unknown setting.
  `Config.Tng.STAR_MASK` and `REQUIRE_DUST_FREE` still read the variables at import, through the new
  `settings.read_flag`, and writing them no longer changes the library.
- **The scene, lens and TNG redshift defaults are written once beside their code**: the scene size, densities and
  lens settings in `SkySimulatorConfig`, the lens geometry priors in `sky.generation.lens_population`, the
  showable-lens limits in `sky.generation.tng_lenses`, the cosmology, compactness, drift and Faber-Jackson
  defaults as keywords of `tng.redshift`, and the surface-brightness cut `TNG_SB_TRUNCATE_MAG_ARCSEC2` in
  `tng.renderer`. `TNG_MODEL_BANDS` is `EUCLID.band_names`. The values are unchanged. The `Config` names
  (`DEFAULT_IMAGE_SIZE`, `GALAXY_DENSITY_ARCMIN2`, `DEFAULT_STAR_DENSITY_ARCMIN2`, `LENS_*`, `TNG_COMPACT_*`,
  `TNG_DRIFT_*`, `TNG_SB_TRUNCATE_MAG_ARCSEC2`) keep their values as copies, and a write to one no longer changes
  scene generation or the stars of live training.
- **The scene's data paths are read when an object is made.** `SkySimulatorConfig.tng_galaxy_dir` and
  `tng_radius_manifest_path`, `Cosmos2025Catalog`, `open_cosmos2025`, `ensure_prefiltered_catalog` and the
  photometric fit of `CosmosTngPrior` follow `settings_context` and `Config` writes; they used to keep the paths
  of the import. Their errors name the data path `cosmos2025_catalog_path` instead of
  `Config.COSMOS2025_CATALOG_PATH`. `sky_config.default_radius_manifest_path()` gives the manifest of the data
  folder.
- **The training defaults are written once.** The defaults of the 30 training settings that `Config` names (the
  steps, batch, validation interval, learning rate, plateau-guard settings, execution, depth, PSF warp, saturation
  mask, blank pixels, NISP artefacts, target PSF and scene augmentations) are constants in
  `euclid_polish._training_defaults`. The fields of the groups in `training.settings`, the observation recipe
  `forward.RECIPES["training"]` and `training.target_blur.TARGET_PSF_FWHM_ARCSEC` read them there, and `Config`
  computes its names from them. `OnTheFlyForward` and the observation flags of `scripts/run_pipeline.py` take the
  observation from the recipe; `Model`, `Trainer`, `TrainingRecipe.polish()` and `euclid_polish()`, the inference
  loaders and the ensemble tools take their defaults from the groups. The other training constants live beside
  their code: the bright-star switches of the recipe and `TRAIN_SATURATION_MASK_PROB_MAX` in `forward.recipes`,
  `TRAIN_GALAXY_FLUX_SCALE_RANGE` in `training.settings`, the target-blur limit `TARGET_PSF_FWHM_MAX_ARCSEC` in
  `training.target_blur`, the smooth-light draw in `training.smooth_light`, the record crop and prefetch sizes in
  `training.data`, `GRAD_CLIP_NORM` in `training.steps`, the spike limits in `SpikeLimits`, the non-negativity
  weight in `Penalties`, `SINH_STRETCH_CLIP` in `training.models.common`, `DEFAULT_VALIDATE_IMAGES` in
  `training.trainer` and `PLATEAU_ROLLBACK_MIN_EVALS` in `training.run_setup`; their `Config` names are copies.
  Values, `origin.json`, flags and help are unchanged. The `Config` names (`TRAIN_*`, `TARGET_PSF_FWHM_*`,
  `GRAD_*`, `LR_*`, `PLATEAU_*`, `NONNEG_SR_WEIGHT`, `SINH_STRETCH_CLIP`, `DEFAULT_TRAIN_STEPS`,
  `DEFAULT_BATCH_SIZE`, `DEFAULT_EVALUATE_EVERY`, `DEFAULT_VALIDATE_IMAGES`, `DEFAULT_NUM_RES_BLOCKS` and
  `DEFAULT_HR_CROP_SIZE`) keep their values, and a write to one no longer changes the library. It still changes
  the flag defaults of `scripts/run_pipeline.py` for the four names that it reads, and a write to
  `TARGET_PSF_FWHM_ARCSEC` reaches the lab's menu, console helpers and evaluations, which read it from `Config`.
- **The PSF folder of live training is read when it is called.** `member_psf_sets` without `psf_dir` uses the
  setting `euclid_psf_dir` now, so a `settings_context` or a write to `Config.EUCLID_PSF_DIR` reaches it; it used
  to keep the folder of the import.
- **The worker threads of the library see the caller's `settings_context`.** The thread pools that read TNG
  galaxies, keep the atlas store, the box-light table and the galaxy properties, download cutouts and sky fields,
  join record shards and score fields, and the thread of `ResourceSampler`, run each task in a copy of the context
  of the thread that submits it (`settings.ContextThreadPool`); they used to see only the environment and the
  `Config` writes. A function that takes an executor from you runs the tasks in the context of that executor's
  threads, so pass a `ContextThreadPool`. Threads that you start yourself, spawned processes and the threads of
  `tf.data` still do not see a `settings_context`.
- **The population models that scenes draw from are in `euclid_polish.sky.generation.priors`.** The modules
  `population._codec`, `conditional_color_sfr`, `euclid_galaxy_prior` and `magnitude_law` moved there, and
  `population` holds only the lab's calibration. An old path imports the same module and warns once with a
  `DeprecationWarning` that names the new path. The table of `euclid_polish._moved` lists every old path and
  name that still works this way.
- **Some names moved to the lab module of their package, and their old names warn once:**
  `observability.JobLog` and `JobRecord` are in `observability.job_log`, the prompt helpers of `cli`
  (`print_header`, `validate_ra` and the others) in `cli.utils`, the `draw_*` helpers of `visualization` in
  `visualization.methods`, `COLOR_SFR_SPLIT_CENSOR_LOGSFR` of `conditional_color_sfr` in
  `population.conditional_color_sfr_fit`, and `radius_manifest.write_parameter_summary` in `tng.radius_summary`.
  Importing `cli`, `observability` or `visualization` no longer imports these lab modules, so
  `euclid_polish.cli.utils`, for example, is there only after an import of it, and a star import of these
  packages no longer gives the moved names.
- `tng.renderer.TNG_RADIUS_RENDERING` and `TNG_RADIUS_RENDERER_FINGERPRINT` read `EUCLID_POLISH_TNG_STAR_MASK`
  each time they are read; they kept the value of the import. With the same environment the values are the
  same.

- **Only single networks run.** The combiners, spatial gates, averages and spread of several networks, the
  ensemble evaluation and the freezing of ensemble studies are gone, with their scripts and console pages.
  Saved results, studies and checkpoints still open. `EnsembleModel` loads networks by name.
  Commit `e9d992d4` is the last one with the old code.
- **There are two models, POLISH and EuclidPOLISH.** POLISH has one knee, EuclidPOLISH several knees, a learned
  output knee per band and a balanced L2 loss. Everything else is gone: networks with one output per knee or with a
  fixed output knee, targets without stars, the losses `l3`, `mse` and `berhu`, and the settings `knee_loss`,
  `loss_knees`, `knee_tilt`, `loss_knee_weights`, `lupton_loss`, `isotropy_per_batch`, `brightness_consistency`,
  `noise_aug` and `bootstrap`. Command lines, `--member-spec` and `origin.json` with the value that the two models
  use (`knee_loss` balanced, the others off) still work. Anything else, and a checkpoint of another kind, raises
  an error that names commit `e9d992d4`, the last one that can use it.
- Several `asinh_knees` now need `learn_output_knee` and the `l2` loss. A `knee_loss` that is left out means
  balanced; it used to mean a plain mean. A learned output knee without a start begins at 0.1 e⁻ everywhere;
  `TrainingRecipe` used to raise an error.
- `training.losses` has the functions `l1_loss` and `l2_loss` instead of `lp_loss`, `mse_loss`, `berhu_loss` and
  `build_loss`. `OnTheFlyForward` no longer takes `starless`, and `EnsembleModel` takes only `starless=False`.
  `EnsembleModel.train_members` is now the function `ensemble.train_members`, `n_members` is `len(members)`, and
  `Model.network_settings` says what a network reads and returns.
- Evaluations run the production network of the registry and raise an error without one. Their manifests no
  longer have `run_labels`, and SR files no longer have the cards of a combiner.
- `.npz` files and exported weights written with numpy 2.0 or 2.1 no longer hold an extra array
  `allow_pickle`.
- `scripts/eval_grouped.py --lens-source` reuses the results of the source run, as its help says.
- No module outside the console, `euclid_polish_lab.web`, imports it. `web.helpers.fs_stamp` is now
  `euclid_polish_lab.io.fs_stamp`, and the archive counts, the census and the population fits moved from
  `web.helpers` to `euclid_polish_lab.population`.
- **FITS files must say what they hold.** `Image.from_fits` raises for a file of other software without an
  electron unit or a pixel scale. Pass `unit=` and `pixel_scale_arcsec=`. Unnamed bands are `b0`, `b1`, ...,
  no longer `VIS`, and the image no longer counts as clean. Read archive cutouts with `read_euclid_cutouts`.
- **`Image` converts its pixels.** A `Quantity` or `CCDData` is converted to electrons, and a unit such as ADU
  raises; units used to be ignored. Masked pixels become NaN, integers become float32. A band name with a
  comma raises.
- **PSF files need a pixel scale.** `PSF.from_fits` and `PSFSet.from_fits` raise without one, instead of
  setting it to 0.
- **A missing PSF is an error.** `ObservationSimulator` raises if a band has no PSF or a PSF names an unknown
  band. `gaussian_fallback=True` brings the nominal Gaussians back, as `--allow-gaussian-psf` does for
  `scripts/run_pipeline.py`. A high-resolution scale that does not divide 0.10 arcsec raises too.
- **PSFs on another pixel scale change slightly.** Resampling now keeps the center and gives odd sides. Files
  already on the target grid are used as they are.
- `Model.upsample` matches bands by name and checks the pixel scale. Arguments of `Model.train` after `batch_size`
  are keyword-only. A `Model` without trained weights warns; `Model.load` raises.
- **A mistyped `role` of an `Image` is an error.** It used to become `unknown`. Files keep opening.
- **A PSF that cannot be normalized is an error.** `PSF.from_fits`, `PSFSet.from_fits`, `PSF.with_unit_sum` and
  PSFs given to a forward model refuse pixels that are not finite and a sum that is not positive.
- `Image`, `PSF` and `PSFSet` compare by identity.
- `Model.train` refuses a keyword that it does not have and names a similar one.
- **A damaged file is an error.** A file that exists and cannot be read raises `io.damaged.DamagedFileError`, a
  `ValueError` that names the file: `origin.json`, `ensemble_registry.json`, checkpoints, exported weights, star and
  galaxy catalogs, settings and the job log. A network used to open with default knees, and the next write used to
  replace the file.
- `scripts/rebuild_stars_catalog.py` keeps a star catalog that it cannot read as `stars.csv.corrupt` and builds a new
  one from the cutouts.
- `EuclidCatalog.fetch` raises `ArchiveError` when the archive fails, and `ValueError` when the bands do not
  share one grid.
- `scripts/train_ensemble.py` checks all settings before it makes folders. A diverged network is reported, the
  others still train, and the script exits with 1, so the cluster marks the job as failed.
  `ensemble.train_members` raises `TrainingDiverged` at the end.
- `psnr_lr_hr` in old synthetic evaluations was wrong. New ones have `metrics_version` 2; the summary leaves
  old rows out and asks you to run the evaluation again.
- Helpers for JWST and real-sky tests moved from `scripts/` and `web/` into the lab
  (`euclid_polish_lab.catalog.jwst_overlap`, `euclid_polish_lab.eval`). The packages no longer import
  `scripts`.
- `run_grouped_analysis` and `run_synthetic_eval` no longer take `num_res_blocks`, `asinh_scale`,
  `stamp_m` (and `grades`).
- `FitsValidator.get_header` is gone; use `get_center`.
- `ObservationSimulator.target_lr_pixel_scale_arcsec` is gone; use `instrument.lr_scale_arcsec`.
- `eval.power_spectrum` functions take the folder of the records as the argument `records_dir`.
- **Bad training values are refused, not dropped.** `Model.train`, recipes, member specs, command lines and the
  console share one check. It refuses a negative learning rate or warmup, a probability above 1, milestones that
  are not multiples of `evaluate_every`, and 0 or 1 for a true/false setting of `Model.train`.
- `Trainer` takes `penalties=` and `plateau=`, and `Trainer.train` needs `steps=` and `evaluate_every=`.
  `Trainer.checkpoints` holds the three checkpoint managers as `best`, `loss_best` and `final`.
- `asinh_stretch` and `inverse_asinh_stretch` replace `asinh_stretch_lr`, `asinh_stretch_hr` and their inverses.
- A galaxy prior of your own must inherit `GalaxyPrior`.
- Scene generation stops when a frame of a TNG lens cannot be read. It used to leave the lens out. A lens that
  cannot be used for another reason is logged.
- `scripts/run_pipeline.py` refuses bad observation options before it generates anything.
- Console: the spread of several networks (`std`) of old evaluations is no longer shown. The files stay.
- **The extras `calibrate`, `eval`, `web` and `all` are gone**, and `simulate` no longer installs `requests`:
  the code that needed them is in the lab. Install the lab instead, `pip install . ./euclid-polish-lab` from a
  checkout. Name the library's folder too, so that pip takes it from the checkout and not from an index. The
  new extra `plot` installs Matplotlib. `euclid-polish info` lists the rows `tensorflow`, `simulate` and
  `plot`, and a missing Astroquery, Photutils, scikit-learn, scikit-image or Flask no longer names an extra.
- **The extra `tensorflow` installs psutil too**, which the resource sampler of a training run reads.
- **The lab is the package `euclid_polish_lab`.** The console, the menu, evaluation, studies, tracking, the
  catalog clients, population calibration, PSF extraction, the noise report, the TNG atlas tools and the other
  modules of the lab moved from `euclid_polish.<module>` to `euclid_polish_lab.<module>`, with the same names
  inside. It is its own distribution, `euclid-polish-lab`, of the same version as the library; install both
  from a checkout with `pip install . ./euclid-polish-lab`. The command `euclid-polish-lab` opens the menu of
  `python main.py`, and `python main.py`, `scripts/serve.py` and every script keep working.
- **An old path of a lab module is the same module and warns once.** `import euclid_polish.web`, for
  example, gives `euclid_polish_lab.web` with a `DeprecationWarning` that names the new path, and
  `python -m euclid_polish.web` still starts the console. Without the lab installed, an old path raises
  `ModuleNotFoundError` that says `pip install euclid-polish-lab` and, for a checkout,
  `pip install . ./euclid-polish-lab`. The old paths of the prior models, such as
  `euclid_polish.population.magnitude_law`, need the lab too, because the import system loads their old parent
  `euclid_polish.population` first, and that is the lab's; import them from `euclid_polish.sky.generation.priors`.
- **A moved module is not an attribute of its old package.** `euclid_polish.io.fasrc_config` after only
  `import euclid_polish.io` raises `AttributeError`, even when the lab has loaded the module. Import the module
  itself, by its new path or its old one.
- **A missing extra names the checkout form too**, for example
  `pip install 'euclid-polish[tensorflow]' (from a checkout: pip install '.[tensorflow]')`.
- **The lab's loggers are named `euclid_polish_lab.*`.** A logging setup that filters `euclid_polish` no
  longer catches the console, the menu or the other lab modules: add `euclid_polish_lab`.
- **New commands:** `python -m euclid_polish_lab.web`, `python -m euclid_polish_lab.tng.atlas_store` and
  `python -m euclid_polish_lab.tng.box_light`. The old `python -m euclid_polish...` forms still work.
- **The console loads Aladin Lite from `cdn.jsdelivr.net` and no longer ships it.** It imports the pinned build
  of Aladin Lite 3.8.2, and its import map holds the file's hash. Without the CDN, the Sky atlas shows "The sky
  engine failed to load" with the reason and a Retry button, and says to reload the page if Retry does not help
  once the network is back. Its layers, selection and cards still work from the panel, and every other page
  loads as before. Jobs that download archive data or use the cluster still need the network.
- **The console asks for a restart when a loaded file of the library or of the lab changes**, wherever each
  is installed. `web.version.PACKAGE_ROOT` is now `PACKAGE_ROOTS`, the folders of the library and the lab.
- **The noise report records the hash of its own code**, so reports written after this change record new
  values of `code_sha256`. Nothing compares them.
- **After pulling into an old checkout, remove the leftovers of the old folders.** Git removes the moved files
  but not ignored ones, such as `__pycache__` folders and `euclid_polish/web/frontend/node_modules`. Run
  `git clean -ndX euclid_polish/ build/ euclid_polish.egg-info/` to see them, then remove them (or move
  `node_modules` to `euclid_polish_lab/web/frontend/`). An old `build/` folder matters most: setuptools reuses
  it, so a wheel built next to it ships the old lab inside `euclid_polish`.
- **On the cluster, pull this change only when no job runs.** A running job imports some modules late, and
  after the pull its old `euclid_polish` package no longer finds them.

Names that are gone or have moved. Modules are named without `euclid_polish.` or `euclid_polish_lab.`; the
lab's are those that `euclid_polish/_moved.py` maps to `euclid_polish_lab`:

- **Photometry and PSFs:** `photometry.mjy_per_sr_to_electrons` is gone: multiply by
  `mjy_per_sr_to_electrons_factor`. `PSFSet.sample_for_generation(rng)` is
  `psf_set.apply_sample(psf_set.draw_sample(rng))`.
- **Saturation and blank pixels:** the arguments `trigger_stack` and `star_trigger_stack` of
  `ObservationSimulator.apply_saturation` and `apply_blank_pixels`, and `trigger_4ch` and `star_trigger_4ch` of
  `apply_saturation_masking`, are now `trigger` and `star_trigger`.
- **Recipes:** `TrainingRecipe.to_member_spec` and `from_member_spec` are gone. Use `recipe.settings()`, a dict of
  all settings, and `recipe.replace(**settings)`. `NetworkSettings.single_image` is gone: every network returns
  one image. The constants of `training.recipe` are in `training.settings`, such as `DEFAULT_ISOTROPY_SCALES`, and
  the types `Scales` and `Check` in `training.setting_checks`; `TRAIN_KEYWORDS` and `SWITCHES` are gone.
- **Member plans:** `training.members.build_specs(args, base)` is `members.plan_members(options, base)`, which
  takes `RunOptions` instead of parsed arguments. `MemberTrainSpec` and `run_setup.TrainSettings` name their
  settings as the recipe does: `loss_norm` is `loss`, `jit_compile` is `xla`, `mixed_precision` is `bf16` and
  `target_fwhm_arcsec` is `target_psf_fwhm_arcsec`. The keywords of `Model.train` stay.
- **`training.run_setup`:** `check_settings`, `isotropy_scales`, `equivariance_ramp_fractions`,
  `equivariance_mask`, `build_isotropy`, `build_brightness`, `RealSkyPenalty`, `trainer_keywords` and
  `SETTING_NAMES` are gone. The recipe checks the settings and `build_penalties` makes the penalties.
  `resolve_settings` needs `network=`, and `provenance_fields` and `write_run_files` take a recipe. `check_crop`
  is in `training.recipe`.
- **`training.trainer`:** the constant `GRAD_CLIP_NORM` is in `training.steps` and the limits `GRAD_SPIKE_*`
  are the fields of `training.spike_guard.SpikeLimits`; `Config` keeps copies under the old names. `spike_threshold` and
  `resume_peak_seeds` are in `training.spike_guard`, `prune_orphaned_checkpoints` and `restore_keeping_loss_bar`
  in `training.checkpoints`, and the column names of the log in `training.validation`. `TRAINING_LOG_FILENAME` is
  gone. `Trainer` no longer takes `nonneg_sr_weight`, `plateau_*`, `isotropy*`, `equivariance*`, `brightness`,
  `output_knee` and `output_electrons`; `plateau_lr_min_lr` is `min_learning_rate`. Arguments after
  `checkpoint_dir` are keyword-only.
- **`PlateauLRReducer`** has no defaults: pass `mode`, `patience`, `min_delta`, `min_delta_rel` and `cooldown`.
  They were `"min"`, 5000, 1e-4, 0.0 and 2000.
- **Losses and stretches:** `channel_balanced_loss(a, b)` is the L2 loss itself and no longer builds one.
  `reconstruction_loss` takes `name` (it was `norm`), `n_bands`, `knees` and `floor_e`. `expand_to_knees`,
  `add_lr_noise`, `inverse_asinh_stretch_multi_knee`, `lupton_loss` and the functions `knee_*` for other losses
  than `knee_floored_loss` and `knee_stretched_loss` are gone.
- **Networks:** `wdsr` and `res_block` no longer take `res_block_scaling`, `scaling` and the kernel sizes, and
  `evaluate` no longer takes `output_knee` and `output_electrons`. `models.resolve_single` is gone. `reconstruct`
  and `load_model_from_checkpoint` read the output knee and the channels from the checkpoint and no longer take
  them; `reconstruct_heads`, `default_head_knee`, `infer_checkpoint_output_knee` and `Model.upsample_heads` are
  gone.
- **Data pipelines:** `record_pipeline` and `live_pipeline` no longer take `noise_aug_rn`, `bootstrap_keep` and
  `bootstrap_seed`. The `validate_*` functions and the two default sizes of `training.forward_onthefly` are gone:
  the recipe holds them. `smooth_light.MAX_CENTRE_RE` and `MAX_CENTRE_TRIES` are spelled `MAX_CENTER_*`.
- **Several networks:** `ensemble.load_ensemble` is `EnsembleModel(base_dir, labels=...)`, whose `member_arrays`
  gives the images. `member_dir` and `MEMBER_DIR_FMT` are `ensemble_registry.member_name(number)`. `pca_field`,
  `ensemble_available`, `evaluate_member_stacks`, `evaluate_on_records` and the methods `predict`,
  `predict_images`, `upsample`, `upsample_batch`, `disagreement`, `evaluate` and `member_ids` are gone.
  `evaluate_member_on_records` takes `folder` (it was `mdir`). `ensemble_registry.active_labels` and
  `universal_labels` are gone.
- **Evaluation with the production network:** `load_production_model` of `eval.production_model` replaces
  `load_production_combiner`, `EvalEnsemble` and `production_plan`. `eval.ensemble_infer` keeps
  `load_eval_ensemble`, without `combiner_dir`, and `sr_from_model(model, lr)`. The identity of the model of a
  saved result is in `eval.model_identity`: `network_identity`, `current_eval_identity`, `read_model_identity`,
  `write_model_identity` and `object_model_state`. `can_reuse_eval_object` no longer takes `require_disagreement`
  and `member_labels`, and `eval_catalog_object` no longer takes `checkpoint`.
  `synthetic_runner.field_reconstruction` and `select_central_source` are gone.
- **Console helpers:** scoring moved from `web.helpers.universal_models` to `eval.stored_models.scoring`
  (`score_model`), and `universal_targets`, whose values are now the folders alone, to `web.helpers.panel`.
  `web.job_config.Config` is gone; import `Config` from `euclid_polish.config`.
- **Power spectra:** `cross_power_2d`, `k_magnitude_2d`, `bin_powers` and `ratios_from_powers` are in
  `eval.angular_power`. The classes and figures for several networks are gone.
- **Battery:** the parts of `eval.battery.outskirts` are in `outskirt_inputs`, `outskirt_network`, `outskirt_gain`
  and `outskirt_sources`, and `synthetic_hosts` needs `records_dir=`. `step_text` and `score_identity` of
  `battery.common` are in `eval.stored_models`. `battery.flux.fluxes_npz` and `battery.grid.REFERENCES` are gone.
- **Modules that are gone:** `eval.combiner`, `eval.disagreement`, `eval.ensemble_cube_cache`,
  `eval.ensemble_diagnostics`, `eval.gate_members`, `eval.spatial_gate`, `eval.spatial_gate_compare`,
  `eval.spatial_gate_fit`, `studies.candidates`, `studies.freeze`, `studies.numbers`, `training.brightness`,
  `training.forward_op`, `training.loss_names`, `training.stage_timer` and `provenance.resolve`. What
  `studies.fields`, `studies.cache` and `studies.store` had for freezing a study is gone too.
- **Noise report and job advice:** the figures, tables and formatting of `noise_assessment.report` are in
  `noise_assessment.figures`, `page` and `text`; `target_wcs`, `load_transformed` and `measure_exposures` are in
  `noise_assessment.differences` and `robust_sigma` in `noise_assessment.numerics`.
  `observability.resource_advisor` is a package; its constants are in its modules `basis`, `recommendation`,
  `run_usage`, `slurm_text` and `step_summary`.
- **Observation:** `depth_variation` is in `sky.observation.observation_config` and `default_psf_for_band` in
  `sky.observation.psf_input`. `core_is_saturated` of `catalog.downloader` is in `image.saturation_hole`.
- **Lab code out of library modules** (no old name): `CosmosTngPrior`, `F814WToVisTransfer`,
  `load_brightness_transfer` and `brightness_transfer_payload` of `sky.generation.cosmos_tng_prior` are in
  `sky.generation.cosmos_f814w_prior`; import `QUENCHED_BELOW_LOGSSFR` from
  `sky.generation.priors.conditional_color_sfr`. The fits of `euclid_galaxy_prior`
  (`fit_continuous_generation_magnitude_law`, `fit_linear_conditional_radius_law_from_binned_counts`,
  `fit_conditional_aperture_fwhm_distribution`, `RADIUS_FIT_*` and `RADIUS_PIVOT_MAG`) are in
  `population.calibration.galaxy_prior_fit`, and
  `fit_straight_region` and `StraightRegionFit` of `magnitude_law` in `population.survey.straight_region`. The fit
  settings of `conditional_color_sfr` (`COLOR_SFR_MODEL_VERSION`, `_FOREST_TREES`, `_MIN_LEAF_WEIGHT`,
  `_MAX_FEATURES`, `_FIT_SEED`, `_ASINH_SOFTENING` and `weighted_mid_quantiles`) are in
  `population.conditional_color_sfr_fit`, and `COLOR_SFR_VIS_SNR_FLOOR` and `_PATHOLOGICAL_LOGSSFR` in
  `population.color_sfr_rows`. `build_star_color_model` and `STAR_COLOR_*` of `sky.generation.stellar_sed` are in
  `population.calibration.star_color_model`, and `magnitude_errors` in `population.calibration.star_sample`.
  `sky.generation.cosmos2025.circularized_effective_radius_arcsec` is in `population.cosmos2025.light_profiles`,
  `PARAMETER_SUMMARY_*` and `parameter_summary_meta_path` of `radius_manifest` in `tng.radius_summary`,
  `visualization.reconstruction.plot_imageset` in `visualization.imageset_plot`, and `recipe.MEMBER_SPEC_KEYS` in
  `training.setting_text`. `population.calibration.star_sample.AB_ZEROPOINT_UJY_MAG` and
  `population.cosmos2025.columns.COSMOS_FILTER_COLUMNS` are gone: use `instrument.AB_ZP_UJY` and
  `instrument.COSMOS2025_BAND_TO_CATALOG_COLUMN`, which hold the same values.
- **Gone without a replacement:** `EuclidCatalog.query_galaxies`, `TNGAtlas.eligible_galaxies`,
  `TNGRenderer.clear_caches`, `radius_manifest.load_parameter_summary`, `magnitude_law.fit_shared_slope`,
  `ProvId.as_filename_token`, `Reporter.silence_tqdm`, `BlankPixelModel.extended_level_e`, `AxisExcess.amplitude`,
  `GalaxyParams.total_flux_e`, `CosmosCatalog.typical_band_electron_ratios`, `log_plot.ensemble_training_series`,
  the two functions `*_transport_weights` of `cosmos_tng_prior`, the thresholds `*_LOGSSFR`,
  `COLOR_SFR_RATIO_BANDS`, `RATIO_DIMS`, `TNG_ROTATION_CROP_PADDING`, `output_knee.DEFAULT_INIT_KNEE_E` and
  `SINH_CLIP`, `noise_assessment.archive.digest`, the class `InteractiveCLI`, and of `Config` `RA_MIN`, `RA_MAX`,
  `DEC_MIN`, `DEC_MAX`, `HR_TARGET_BAND_NAME`, `TNG_ATLAS_PARAMETERS_PATH`, `STAR_BAND_OFFSETS_MAG`,
  `STAR_SATURATION_FWHM_ARCSEC`, `STAR_SATURATION_CALIB_MAG`, `TNG_LEGACY_DATASET_DENSITY_ARCMIN2`,
  `EUCLID_SKY_CUTOUTS_DIR` and `EUCLID_ARCHIVE_FIELDS_MANIFEST`.

### Added

- `scripts/download_star_cutouts_cloud.py` and `euclid_polish_lab.catalog.q1_cloud` read star cutouts from the
  public cloud copy of the Q1 mosaics, without a login. The pixels are those of the archive's cutouts.
- **Corrections of the simulation**, all off by default, so the pixels of the defaults do not change. One table with
  the measured numbers and the combination to use is in
  [docs/forward_model.md](docs/forward_model.md#corrections-that-are-off-by-default). `scripts/run_pipeline.py` and
  `scripts/train_ensemble.py` have flags of the same names, and `origin.json` and the records say what was on.
  - `lr_pixels="center"` reads the convolved scene at the centers of the LR pixels, because the measured PSFs
    already contain the 0.1" pixel. `PSF.contains_pixel` says whether a kernel does.
  - `source_noise="smooth_light"` or `"mer_rms"` gives the light of sources the noise of the mosaics.
  - `defect_rates="measured"` has cosmic rays, hot and dead pixels as often as DR1 mosaics.
  - `psf_warp_center="core"` keeps the sources in place when the PSF is warped.
  - `psf_negative_pixels="keep"` does not clip the wing noise of a kernel, which makes a halo.
  - `psf_wings="halo_matched"` removes the flat pedestal under the wings of the measured kernels.
  - `star_positions="exact"` keeps stars between the pixel centers, in the observation and in the target.
    `SersicScenes` has it too. With the far field and the trails of `bright_stars` the simulator takes the list of
    the stars, `process(..., star_points=...)`, and stars get a wider patch, so that the target of a very bright one
    has no false light around it.
  - `--vis-aperture star_growth` and `--tng-halflight-radius from_center` of `run_pipeline.py` correct the flux and
    the size of the galaxies.
  - `test_sources="held_out"` keeps a tenth of the TNG galaxies and PSF clusters for the test.
- **Colors of the galaxy population**, two settings to use together, both off by default
  ([docs/population_model.md](docs/population_model.md)):
  - `noise_removal="measured_colors"` takes the true colors from the measured colors of real Q1 galaxies,
    reweighted by maximum likelihood. It keeps the faint red galaxies that `one_gaussian` loses: at VIS 24 to 25.6,
    4.0% of the galaxies have VIS-H > 2.5, the default makes 0.7% and this 4.1%.
  - `faint_colors="at_limit"` gives galaxies fainter than the magnitude where half of the catalog reaches the S/N
    floor (VIS 25.5 in Q1) the colors at that magnitude. They are 62% of the generated galaxies. Their median VIS-H
    becomes 0.3 mag bluer, 0.23 mag with both settings on.
  - `scripts/run_dr1_population_calibration.py` has `--color-noise-removal` and `--faint-colors`, and Synthetic >
    Galaxies offers both beside the fit and shows which ones a model uses.
- **The full loss selects the best checkpoint.** `checkpoint_metric="full_loss"` (`--checkpoint-metric`) takes the
  lowest loss of the validation with every penalty of the run at its final weight. The log and the training figure
  show it with its parts. `"psnr"` is the rule of before, and an `origin.json` without the setting keeps it.
- **`last/` in a run folder** holds the complete state of the last two healthy validations: the weights, the
  optimizer, the moving averages, the scores to beat and the guards.
- `origin.json` records `one_shot`: whether the network was trained from random weights in one run with one plan.
  It also records `real_sky_term` where a EuclidPOLISH run has no real cutouts, and for a run with them how many are
  held out of training, how many are left and whether overlaps were checked.
- Record files, rotation pools and `origin.json` name the measured PSF kernels (`psf_kernels`, header card
  `KERNELS`). Generation and live training compare them where both sides have them.
- **Records describe how they were made:** every setting of their scenes and of their observation. Live training
  compares them with its own and stops at a difference, which it names; `--allow-observation-mismatch` trains
  anyway. Generation does not continue or skip records that were made with other settings.
- `scripts/extract_all_band_psfs.py --recipe corrected` smooths the NISP kernels, gives every star a local sky and
  masks neighbors, and sets the level of the finished kernel in the ring where the sky was measured. The default
  stays `legacy`. `scripts/check_psf_kernels.py` compares the width, the ripple and the wings of a kernel set with
  real stars.
- `scripts/pregenerate_psf_rotations.py` has `--wings`, `--keep-negative-pixels`, `--out-dir` and `--overwrite`, and
  the pools say what was done and where their clusters lie. Pools made before need to be built again for
  `test_sources="held_out"`. `scripts/train_ensemble.py --psf-dir` names the folder of the pools.
- `scored_knees="one_below_floor"` (`--scored-knees`) limits the EuclidPOLISH loss to one knee below the noise floor
  and all above it. Unset, the loss scores all knees as before.
- Two settings that make training cheaper, both off: `real_equivariance_every` computes the real-sky penalty only at
  every so many steps with a weight as many times larger, and `optimizer="muon"` trains the kernels with Muon. No
  network has been trained with them yet.
- `real_grid` (`--real-grid`), off by default, is the weight of a new penalty on real sky: averaged over many
  windows, the output must not have more power along the pixel rows and columns than in other directions. Empty sky,
  faint light and bright light count alike. No network has been trained with it yet.
- `real_equivariance_target="teacher"` (`--real-equivariance-target`), off by default, compares the results for real
  crops with those of a teacher: the network with averaged weights, which sees the crop without the noise and the
  blank patches that are added for the network. In a test over 500,000 steps the
  network with it was worse on synthetic images and not better on real sky, so it is not recommended: the averaged
  weights keep the network from lowering the small value that it returns on empty sky.
- Bright light in a single NISP band can be trained on without a mask. `nisp_artefacts="pasted"` pastes real artifacts
  into the simulated observation and nothing else, so the network needs no mask at inference.
  `real_equivariance_artefacts="pasted"` (`--real-equivariance-artefacts`) pastes them into the turned copy of every
  real crop, whose result must be that of the crop without them. Both are off by default.
- Model battery: the test `common_width` compares networks trained on targets of different sharpness at one
  resolution, with errors over the fields and with faint stars added to the test fields. It runs only when it is
  named; `--fields N` takes the first N test fields.
- Model battery: tools that recompute the grid rows of stored runs and that check the batched grid detector on a
  machine, the hole percentage above the floor that JWST itself shows, and classical baselines (empty image,
  interpolation, Wiener, Richardson-Lucy) tuned on validation fields.
- **Machine settings:** `Settings`, `get_settings()` and `settings_context()` (`euclid_polish.settings`) hold
  the folders of data, checkpoints and notebooks and the switches of this machine, in one documented order:
  explicit value, `EUCLID_POLISH_*` variable, default. `settings_context` holds for one thread or task and nests,
  and reaches the worker threads of the library through `ContextThreadPool`. Every variable is declared there and
  listed in `docs/configuration.md`.
- **Package:** `pip install` with a light core and the extras `tensorflow`, `simulate` and `plot`.
  `import euclid_polish as ep` gives the public names without importing TensorFlow or Matplotlib. A missing
  optional dependency names the extra to install. Type information is shipped (`py.typed`).
- **The lab's distribution:** `euclid-polish-lab`, built from `euclid-polish-lab/`, ships `euclid_polish_lab`
  with the console's built frontend and the `euclid-polish-lab` command, which opens the menu of
  `python main.py`. It requires `euclid-polish` of the same version with all three extras. Install both from a
  checkout with `pip install . ./euclid-polish-lab`.
- **Instruments:** `Band`, `Instrument` and `EUCLID`. `Band.simple` makes a band from its zeropoint, exposure
  and sky brightness. The two pixel grids may be equal. The Euclid facts that are not fields of a band are
  constants of `euclid_polish.instrument`.
- **PSFs:** `PSF.gaussian`, `PSF.from_array`, `PSF.from_function`, `PSF.odd_sided`. `PSFModel` draws the PSF
  of a scene, with `EnsemblePSF`, `CallablePSF` and `ElasticWarp`; `as_psf_model` accepts a PSF, a path, a
  function or a dict of these. The forward models bring every kernel to the high-resolution grid, with odd
  sides and unit sum.
- **Forward models:** `ForwardModel`, made of parts, for any instrument. `EuclidForwardModel`, the production
  simulator behind the same call, with the recipes `training`, `legacy` and `clean`. Noise parts `NoNoise`,
  `GaussianNoise`, `PoissonGaussianNoise`, `MosaicNoise`; artifacts `CosmicRays`, `HotPixels`, `BlankRegions`,
  `SaturationMask`; base classes `NoiseModel` and `Artifact` for your own.
- `ObservationSimulator` takes `psf=`, `noise_model=` and `extra_artifacts=`; `OnTheFlyForward` takes
  `simulator=`.
- **Scenes without data files:** `SersicScenes`.
- **Training:** `train(data, folder, recipe=...)` with `SimulatedPairs`, `ArrayPairs`, `RecordPairs` or a
  `TrainingData` of your own. `TrainingRecipe` holds every setting and checks it, with the named recipes
  `small()`, `polish()` and `euclid_polish()`. `Model.train` takes `recipe=` and `data=`. The data is
  checked against the instrument: bands, pixel scale and unit. The log has one PSNR column per band.
- **Inference:** `load_model`, `SuperResolver` and `ModelSpec`: bands by name, checked pixel scale, sky
  coordinates, tiling without seams, averaging over orientations, missing pixels, pickling. `save_pretrained`
  and `scripts/export_model.py` write a small folder without training state. `inference.find_model`,
  `read_model_spec` and `training_record` say where a model is, what it expects and how it was trained.
- Every training run writes `polish.json`, and `origin.json` if the folder is new, so that it can be loaded
  without further settings. After `train`, `origin.json` also holds the schedule; runs of
  `scripts/train_ensemble.py` leave it out, and `euclid-polish info` names what is not recorded.
- **Images:** `read_euclid_cutouts`; sky coordinates that follow crops, rebinning and super-resolution;
  `Image.from_ccddata`, `to_ccddata`, `from_planes`, `reordered`.
- **Command line:** `euclid-polish` with `upsample`, `simulate`, `train`, `info` and `export`.
- `scripts/infer_euclid_cutout.py` reads local files (`--files`) and runs one model folder (`--model`).
- `EuclidCatalog.anonymous()` for public data without a login.
- **Console, Train page:** the form offers the two models, POLISH and EuclidPOLISH, and starts from their recipes.
  A past job names the settings that no model has any more. `GET /ensemble/train/recipes.json` gives the recipes.
- The Euclid census warns when a cone holds more sources than one query returns (50 000), also in the log of the
  job. Its rows are the same.
- **Documentation:** a short README, [docs/](docs/index.md) with concepts, inference, training, extending and
  the lab pages, [examples/](examples), `docs/decisions/`, `CONTRIBUTING.md`, `CITATION.cff`.
- **A five-minute [tutorial](docs/tutorial.md)** that simulates a camera, trains a small network and
  super-resolves an image on a laptop CPU, with no data files; a test runs it.
- **A [README for the lab](euclid-polish-lab/README.md)**, the long description of its distribution: what it
  holds, how to install and start it, and what needs the network.
- **`CONTRIBUTING.md` is a map** of where things live and where a new part, setting, console page or script
  goes, with the layers, how to move a module, what CI checks, the guards and the rule for bugs.
  `tests/test_doc_links.py` checks the paths that the guides name and the table of layers.
- **Tests:** golden tests of scenes, observations and training runs; a test of the import layers; tests that
  run the examples and the code in the documentation; pytest markers `slow`, `tensorflow`, `web`, `data`; a CI
  job that installs the wheel without TensorFlow.

### Changed

- `TrainingRecipe.euclid_polish()` is the complete recipe of the paper's network: 4,000,000 steps from random
  weights in one run, with every setting fixed at the start. No network has been trained with it yet.
  `TrainingRecipe.production()`, which described a continuation of another run, is gone.
- `ep.train` returns the network with the lowest full loss, not the one with the highest validation PSNR. A run that
  selects by it holds the last real crops of `real_equivariance_tiles` (a twentieth, at most 32), and those that
  overlap them, out of training.
- A resumed or continued run goes on from its last validation, not from its best checkpoint. It keeps the halvings
  of its learning rate and draws other examples than at its start. A folder without `last/` resumes as before.
- A run killed between the saves of one validation resumes with its learning-rate halvings, gradient peaks and
  example seed, and repeats the steps since the validation before. A damaged newest checkpoint in `last/` does not
  stop it: it goes on from the older one and says so.
- After a change of the validation images or of the metric, a resumed run scores its best checkpoints again, so the
  best one on disk is the one to beat.
- After a spike in the gradient the network returns to its last healthy validation, not to its best checkpoint.
- The console and the training figure call `combined_loss` the mean absolute error.
- Console: Models > Train starts a new model with the recipe of the library (ICNR is off for EuclidPOLISH), asks for
  the file with the real cutouts, and says which modes are one-shot.
- Console: the step that generates records has a field `blank_pixels`. The recipe of EuclidPOLISH needs `dr1`.
- Console: a refit of the galaxies keeps the color settings of the active calibration unless others are chosen.
- A resumed generation refuses records with other held-out clusters. Live training also checks the test records, all
  settings of the scenes and its star prior.
- The PSF warp goes up to 5 pixels by default (was 20), and the blackout probability of saturated cores is 0.5
  (was 0.2), as in the latest runs. `TrainingRecipe.polish()` keeps 20 and 0.2, and an `origin.json` without
  these settings reads as 20 and 0.2, unless the run used a data object.
- Training stops if the rotation pool was built with other PSF wings than the run asks for, or clipped although the
  run keeps negative pixels. A pool or kernel set of another kind is only replaced with `--overwrite`.
- The menu refuses to observe scenes that keep galaxies for the test.
- One default for the steps and the batch size of a training run, those of the lab's latest runs
  (members 290-293): 1,000,000 steps and 4 crops per step. `Model.train` used 300,000 and 16, the menu
  and `run_pipeline.py` 100,000 and 16, the recipes 100,000 (POLISH) or 900,000 (EuclidPOLISH) and 4.
  `scripts/train_ensemble.py` used 100,000 steps, and `ensemble.train_members` and
  `scripts/benchmark_forward_onthefly.py` a batch of 16. `ep.train` and `euclid-polish train` still default to
  `TrainingRecipe.small()`, a first run on a laptop. Runs that name their steps and batch size are unchanged; a run that
  names neither (an old job script without `--steps`, or `Model.train` and `run_pipeline.py` resuming a checkpoint
  folder) now trains to 1,000,000 steps of 4 crops. `--mode continue` is not affected.
- `euclid_polish.training` and the other packages resolve their names on first use.
- `config.BandConfig` is now another name of `instrument.Band`.
- `Image.save_fits` writes the sky coordinates of the image.
- Continuing a network prints every recorded setting that the flags change, and checks an entry of
  `--member-spec` together with the recorded settings.
- `origin.json` of a run of `scripts/train_ensemble.py` records the settings of the whole run
  (`TrainingRecipe.UNRECORDED`: the validations, the milestones, the learning rate, the plateau guard and the
  execution) after its other keys; older checkouts read the new files. A continued member takes each of them
  from its own file unless the command line names it, and a file written before this version gives the
  `absent` value of the setting, so a later change of a default reaches only new runs
  ([training](docs/training.md#settings-of-the-whole-run)). It used to take the defaults of the script.
- Console: the command line of a training job names every setting, with its default where the form is
  blank; it used to name only the settings that the form gave and the switches that differed from their
  default. A continued model takes a blank setting of the whole run from its own `origin.json`: the Train page
  starts a continue with these fields blank, and System > Config no longer fills in the learning rate and the
  plateau guard of a continued model.
- `Model.train` with keywords on a folder that has a checkpoint takes each setting of the whole run that the
  keywords leave out from the folder's `origin.json`; it used to take the defaults. With a recipe, the recipe
  decides, as before.
- `scripts/train_ensemble.py --mode continue` checks `--milestones` against the validations of each continued
  member before any member trains.
- `Model` warns when it loads a network trained on masked NISP artifacts: only `load_model` applies the mask.
- A run of `Model.train` with fewer steps than `evaluate_every` says that it has no best checkpoint, only
  `final/`.
- `Model.train` returns the step at which a run gave up, None if it finished. A run on `data=` keeps its
  provenance record in its own folder; runs on records still write to `data/_prov`.
- `blank_pixels="off"` works in `ObservationSimulatorConfig` as in the training recipe; it is stored as None.
- The production model and `scripts/infer_euclid_cutout.py` read non-finite pixels as missing data, and their
  FITS files carry the sky coordinates.
- `scripts/run_pipeline.py` warns that the `--lens-sigma-v-*` flags have no effect.
- `OnTheFlyForward` refuses a scale that does not match its pixel grids (2 for Euclid). It used to misalign.
- Figures are drawn without changing the Matplotlib backend of the process.
- Results and caches are written to a temporary file and renamed, so an interrupted run leaves no broken file.
- Console: System › Config answers 400 with the reason for a bad training value. The time limit of a training job
  comes from a past job only if that one was at least as long.
- Console: System › Config shows at once when a training setting is out of range. The ranges come from
  `training.settings.setting_limits()`, and `GET /api/config` sends them as `limits`.
- Console: a job that you clone as a fork takes its network from the job log when its source is not on this
  machine. If neither knows it, Submit waits until you choose a source.
- Console: Runs › History names the models whose training log is missing on this machine and gives the reason why the
  one on the cluster could not be read.
- Console: a damaged `origin.json` of one model no longer takes down the Models pages. They name the model and the
  reason.
- A score says how many of the test fields it used, and warns when some are missing.
- Console: lineage, training curves and status list every registered network. A damaged manifest or source of real
  tiles is reported instead of looking empty.
- Console: flags in an address accept `1`, `true`, `yes` and `on` everywhere.
- The switches in the environment for the TNG atlas and for the PSF fallback accept the same words.
- The console starts with a damaged log of the cluster jobs and gives the reason when the log is read.
- A JSON file that should hold an object and holds something else counts as missing, like a damaged one.
- The interactive menu takes its folders from `Config`, and so from `EUCLID_POLISH_DATA_DIR`.
- Comments in the public modules state present reasons; their history moved to `docs/decisions/`.

### Fixed

- **`bright_stars` no longer makes wide galaxies too faint.** With the far field on, the light of galaxies lost the
  share that lies beyond the kernel (1.7 / 2.8 / 3.2 / 3.7% in VIS / Y / J / H), and only stars got it back. Galaxies
  now have the same halo and spikes as stars. This changes the images of every recipe with the far field, also for
  a network that is continued; those without it are the same to the bit.
- A training run that the scheduler stops removes its copy of the records from the disk of the node, and no copy
  is made that would leave less than 10 GB free there. A full disk used to end the next run with an error about
  the weight norm. The copy looks at the free space as it goes, so runs that start together on a node cannot fill
  its disk together.
- `train_ensemble.py` refuses `--star-positions exact` with a target blur other than 0.066 arcsec before it makes
  a member folder, not when training starts.
- The description of a training split that stays clean (`--onthefly-train`) no longer names PSF kernels, held-out
  clusters or an observation, so training with other PSFs does not refuse it.
- `extract_all_band_psfs.py` checks the cutouts in `--max-procs` processes instead of one, with the same
  accepted stars and messages.
- Reading the Q1 mosaics from the cloud copy retries a connection that drops inside a body, and one failed
  mosaic no longer ends `download_star_cutouts_cloud.py`; the script also says how many stars fit into no mosaic.
- **A star query that the Euclid archive does not answer is an error.** `query_brightest_stars.py` wrote an empty
  `stars.csv` and reported success when the archive had a server error.
- A resumed parallel generation dropped the galaxy and lens rows of `sources_<split>.csv`.
- The grid rows of the model battery come from the scores of single windows and are left out, with the reason, when
  the rows of the Euclid input or the truth are away from their known values. Rows made on the cluster since 29
  November 2026 were wrong.
- The fast ePSF builder was slow for stars with masked pixels.
- The default provenance store kept the folders of its first use, so ids went to an old data folder after
  the folders changed.
- `run_pipeline.py --batch-size` was printed and recorded but not used: training always took 16 examples
  per step. The default is now 4 (see Changed).
- The PSNR of the low-resolution baseline was measured on an image four times too bright.
- A cutout already on disk was used again without checking its position and size.
- Two positions on both sides of RA 0 counted as far apart.
- A failed archive query marked every star as failed for good. The error is now shown, and the
  next download tries these stars again.
- A FITS stamp with eight or more parents could not be read back.
- `Image.from_fits` labeled any one-band file as clean VIS.
- Sky coordinates with a rotation lost it, and crops kept the old ones.
- The sky coordinates of a super-resolved image were off by arcseconds if the header had PV terms (TPV) and no
  CD matrix.
- Summing the pixels of an integer image overflowed.
- A PSF in big-endian byte order, as FITS files hold it, crashed the warp.
- `Model.upsample` ignored the order of the bands and the pixel scale.
- Resampling a PSF shifted it by about half a pixel.
- A missing PSF became a Gaussian without notice.
- `scripts/run_pipeline.py` without a galaxy prior crashed.
- A network trained with `Model.train` alone lost its knees when loaded again; so did the milestones of a run.
- A diverged run was reported as finished.
- A run of `scripts/train_ensemble.py` whose records do not fit left its empty member folder behind and used up the
  number. Rotation pools or real cutouts that are missing or do not fit are now named before the records are
  copied, with status 2.
- `--mode continue` writes the `final/` of a run that was killed between its last validation and its end.
- Records copied without their description files are refused with the names of the files to copy. With them, live
  training no longer needs the provenance store to know the noise model.
- A generation run names a prior that is not active or not valid before its workers start.
- A first run that ended without a checkpoint left an `origin.json` that the next run in the folder kept.
- A damaged checkpoint gave an obscure TensorFlow error; it now names the folder.
- Cutouts were checked against the reference pixel of the header, not their center.
- Running a catalog evaluation a second time cropped the images of the first run.
- Evaluations reused a result made at another cutout size, and the card `CKPT` of an SR named the folder of all
  networks.
- The interactive menu accepted only positions near one field, RA 265 to 275 and Dec 62 to 70. It also crashed on
  Escape at a folder question and on a cutout size that is not a whole number.
- The console and the evaluations refused a EuclidPOLISH folder with `polish.json` but without `origin.json`, which
  `load_model` accepts.
- The console dropped a training value that it could not read and started the job with the default.
- The Train form drew a seed at random when the seed that you typed could not be read. It is now refused before
  the job is submitted.
- Two submissions at the same time could start two cluster jobs or give two networks one name.
- A settings file, queue, job log or star catalog that could not be read was taken for an empty one, and the next
  save replaced it. It is now reported and kept.
- A galaxy query whose every request failed replaced the stored catalog by an empty one.
- Failed downloads were stored as finished: the properties of a TNG galaxy, the overlap of a JWST image with Euclid,
  and star cutouts that the console copies from the cluster. They are now reported and repeated.
- The extraction of PSFs counted some rejected stars under the wrong reason.
- The training curve of a cluster job had no PSNR per band.
- A cluster job whose argument contained a line break got a script that Slurm refuses.
- The field comparison of the console could not be built again.
- The viewer failed on a JWST image without a recorded pixel scale and on a VIS image without a zeropoint.
- The display copies of the knee attribution and two saved populations held an extra array `allow_pickle`.
- The lint step of CI, which stopped every run before the tests.
- Provenance no longer records the commit of another project whose repository contains the installed package.
