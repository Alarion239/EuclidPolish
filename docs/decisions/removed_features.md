# Removed and old features

Older notes and commit messages mention things that are gone.

| Feature | Removed | Replaced by |
|---|---|---|
| Denoiser + A_θ transition CNN ("two-stage chain") | 2026-05-27 | — |
| HST, star-anchor and round-trip supervision lanes (`train_step_sky`, `/hst-*` pages) | 2026-09-20 | synthetic supervision only; step API is `/api/fasrc/steps/*` |
| `euclid_polish/euclid/` package, `StarCatalog`, `auth.py` | 2026-06-26 | `euclid_polish/catalog/` (`EuclidCatalog`, `CatalogObject`) |
| `sky/multiband_generator.py`, `sky/multiband_forward.py`, `MultiBandForwardConfig` | 2026-06-26 | `SkySimulator`, `ObservationSimulator`, `ObservationSimulatorConfig` |
| `training/data_multiband.py` | 2026-06-28 | `Model` input pipelines + `training/augmentation.py` |
| Single-model architecture (`ckpt/wdsr` as the product) | 2026-07-01 | ensemble-only model and registry |
| Poisson + read-noise detector model in production | 2026-09-12 | MER noise emulation |
| Redshift-driven galaxy colors | 2026-09-13 | color and star-formation quantile forest (v15) |
| Zoobot morphology and the CNN lens-finder | 2026-08-14 | — (grouped lens evaluation remains) |
| RBF / cross-regime combiners as production | 2026-09-21 | spatial gate |
| Classic Jinja console (templates + classic JS) | 2026-09-26 | React console (at `/` since 2026-07-19, when the `/app` prefix was dropped) |
| Starless regime in the Models workspace | 2026-10-02 | stars kept in the target |
| Spatial gate as production | 2026-10-21 | one network named by the registry; the gates are archived |
| TNG star mask (dusty light kept only on stars) | 2026-10-20 | whole dusty frames; dust-box and periodic-box donors excluded (env opt-in remains) |
| ICNR on by default for new members | 2026-10-25 | on again since 2026-11-18 ([models.md](models.md#icnr)) |
| Spatial-gate pages of the console (leaderboard, members, combiner, diagnostics, images) | 2026-11-02 | Models › Universal |
| Rectangular saturation blackout as default | 2026-11-22 | measured blank pixels (`blank_pixels`); `off` keeps the blackout |
| Combiners, spatial gates, means and spread of several networks, ensemble evaluation, freezing of studies of ensembles | 2026-12-20 | one network; saved results and studies still open. The last commit with this code is `e9d992d4` |
| All networks, losses and training settings beside POLISH and EuclidPOLISH ([list](#networks-and-training-settings)) | 2026-12-20 | the [two models](../training.md#the-two-models). `e9d992d4` is the last commit that can run or train the others |
| Silent Gaussian PSF for a missing band | 2026-11-19 in production, 2026-12-19 in the library | an error; `--allow-gaussian-psf` or `gaussian_fallback=True` |

Still in the repository, but not used for production:

- Training of a single network in `./ckpt/wdsr`: the training step of `scripts/run_pipeline.py`,
  `scripts/fasrc_train.sh` and `scripts/fasrc_train_only.sh`. Use `scripts/train_ensemble.py` or
  `euclid_polish.train`.
- `training/forward_op.py` (`EuclidVISForwardOp`), used only by tests.
- `apply_band_noise`, the old detector noise, and the COSMOS flags of `run_pipeline.py`.
- The plateau guard and the non-negativity penalty (`Config.NONNEG_SR_WEIGHT = 0`), both off.

## Networks and training settings

Checkpoints of these kinds stop with an error: one output image per knee, a fixed output knee, targets without
stars. For the settings, only the value in the table is still read, from a command line, from `--member-spec` and
from `origin.json`:

| Setting | Value that is left | What other values did |
|---|---|---|
| `loss` | `l1`, `l2` | `l3`, `mse` and `berhu` (reverse Huber) |
| `knee_loss` | `balanced` | `plain`: one mean over all knees |
| `loss_knees`, `loss_knee_weights`, `knee_tilt` | none | scored some knees more than others, or not at all |
| `lupton_loss` | off | scored one asinh magnitude per band |
| `isotropy_per_batch` | off | judged the isotropy of every batch alone |
| `brightness_consistency` | off | a penalty on light that Euclid would see to be wrong |
| `noise_aug`, `bootstrap` | off | extra noise; a part of the scenes per network |
| `starless` | off | removed the stars from the target |
