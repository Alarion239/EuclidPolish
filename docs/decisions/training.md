# Decisions behind training runs

The history of `euclid_polish/training/recipe.py`, `origin.py` and `members.py`, of `euclid_polish/ensemble.py`
and of `scripts/train_ensemble.py`. The code says what holds now. The network, the loss and the trainer have
their own page, [network_and_trainer.md](network_and_trainer.md), constants are in [config.md](config.md).
Member numbers refer to the model registry.

## What a missing key in `origin.json` means

`recipe.recorded_settings`

`origin.json` only records what a member uses, and every setting was added at some time. For most settings a
missing key says no more than "default". For these it says what the member was trained with, so that a
continued member goes on as before whatever the default is today:

| Missing key | The member was trained | Recorded since |
|---|---|---|
| `blank_pixels` | without blank pixels | 2026-11-22 |
| `bright_stars` | without the bright-star recipe | 2026-11-27 |
| `lr_pixels`, `source_noise`, `defect_rates`, `psf_warp_center`, `psf_negative_pixels`, `psf_wings` | without this [correction](../forward_model.md#corrections-that-are-off-by-default) | 2026-12-22 |
| `star_positions` | with stars on the nearest pixel | 2026-12-22 |
| `test_sources` | with all PSF clusters and galaxies | 2026-12-22 |
| `nisp_artefacts` | without pasted artifacts and without the mask | 2026-12-12 |
| `isotropy_scales`, with a penalty | at one scale, periods of 3 to 21 px in a 64 px window | 2026-10-20 |
| `real_equivariance_mask`, with a penalty | with every pixel charged, mask (0, 0) | 2026-11-25 |

The settings of the whole run read their own `absent` values: see
[Settings of the whole run](../training.md#settings-of-the-whole-run).

## What a continued member keeps

`members.continue_identity`

The console form that continues a member sends only the number of steps. The flags then hold their defaults,
which once would have retrained an L2 member with L1, or turned a network that keeps the stars into one that
erased them. `origin.json` therefore wins over the flags for everything that defines what the member learns.
A `--member-spec` entry changes a setting on purpose and wins over `origin.json`, except for the target.

The seed, the batch size, the PSF warp, the saturation mask, the PSF subset, the crops and the choice of the live forward model are *not* kept. They follow the flags of the run, which
now prints each recorded value it changes.

A single entry such as `{"isotropy_knee": 0.1}` used to be judged alone and failed with "needs an
isotropy_penalty", although the member had one. Entries are judged together with the recorded settings.

## A member that diverges

`ensemble.TrainingDiverged`

After too many gradient spikes the trainer halves the learning rate, and after too many halvings it stops.
It saved its state and returned as if it had finished, so the script reported the member as done, exited
with 0 and SLURM listed the job as completed. Now the other members of the run still train, the script names
the diverged ones and exits with 1.

## Records on the node's own disk

`training/staging.py`, called by `scripts/train_ensemble.py`

Read from the shared file system, 1000 steps took between 48 and 100 s depending on what other jobs did. The
records are copied to the node first.

## The production recipe

`TrainingRecipe.production`

The settings are those that `origin.json` of member 279 records, the production model since 2026-11-25. It is a
fork of member 257, which had trained for 15 million steps without blank pixels and without the
equivariance penalty, so a run from scratch with this recipe is not a copy of it. `evaluate_every` is not
recorded; 5000 is the spacing of the validations in its training log.

## The small recipe

`TrainingRecipe.small`

Measured on 2026-12-19 with `SersicScenes` of 256 px, a Gaussian PSF, Poisson and Gaussian noise and crops of
96 px. PSNR on 16 scenes that were not used in training, in dB, of the asinh image with the given knee;
VIS / mean of the three NISP bands. "Input" is the interpolated low-resolution image.

| Recipe | Steps | Knee 10 e- | Knee 100 e- | Knee 1000 e- |
|---|---|---|---|---|
| Input | | 24.7 / 28.2 | 36.0 / 39.3 | 40.4 / 47.6 |
| One knee, L1 | 600 | 36.0 / 39.9 | 42.1 / 45.2 | 43.7 / 48.6 |
| One knee, L2 | 600 | 33.6 / 34.4 | 46.2 / 49.3 | 52.5 / 56.3 |
| Five knees, learned output knee, L2 | 600 | 30.5 / 33.1 | 42.2 / 48.3 | 49.0 / 58.6 |
| One knee, L2 (chosen) | 2000 | 39.5 / 42.7 | 51.4 / 56.5 | 56.5 / 63.2 |
| The same, crops of 256 px | 2000 | 39.7 / 42.9 | 52.0 / 57.2 | 57.5 / 63.7 |
| Four knees, learned output knee, L2 | 2000 | 37.2 / 44.1 | 48.7 / 57.5 | 56.6 / 66.9 |

With L1 the bright cores are still missing after 600 steps. The learned knee works at this size too, better in
NISP and worse in VIS. One knee was kept, because it is simpler and VIS is the band the scenes are judged by.
The chosen recipe took 13 minutes with crops of 96 px and 9 minutes with crops of 256 px on a 17 GB laptop;
other work on the machine decided the difference.

Flux, for the one-band camera of the README (one network, 2000 steps, crops of 256 px, 6 minutes; 5 unseen
scenes, summed in blocks of 1.6 arcsec): the sum of the result over that of the truth was 0.98 to 1.01 for
blocks of 10³ to 10⁴ e⁻ and 0.90 to 1.02 for 10⁴ to 10⁵ e⁻. Above 10⁵ e⁻ two scenes were right within 9%, and
two with a star of more than 5·10⁵ e⁻ in one pixel came out 2.1 and 2.3 times too bright.
