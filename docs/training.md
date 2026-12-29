# Training

```python
import euclid_polish as ep

forward = ep.ForwardModel(ep.PSFModel.gaussian(), noise=ep.noise.PoissonGaussianNoise())
data = ep.SimulatedPairs(ep.SersicScenes(size=256), forward, validation=8)
model = ep.train(data, "runs/mine", recipe=ep.TrainingRecipe.small(steps=2000))
```

`train` needs three things: data, a folder and a recipe. It returns the network with the lowest [full
loss](#the-full-loss) on the validation images as a `SuperResolver` ([inference](inference.md)).
`examples/train_small.py` is the same as a script.

From a shell, `euclid-polish train --psf gaussian --steps 2000 --out runs/mine` trains on the same kind of
scenes. They are observed with the full Euclid model (warped PSF, mosaic noise, blank pixels) and cut into
crops of `hr_crop_size`, 96 pixels in the small recipe.

## The two models

| | POLISH | EuclidPOLISH |
|---|---|---|
| Recipe | `TrainingRecipe.polish()` | `TrainingRecipe.euclid_polish()` |
| Reads the image | in one stretch, `asinh(x / 100 e⁻)` | in eight stretches, from 0.001 to 10,000 e⁻ |
| Returns | the image in the same stretch | electrons, through a stretch per band that it learns |
| Loss | `l1` or `l2` of the stretched image | `l2` at every stretch and band, all with equal weight |
| Penalties | none | below the noise nothing counts; no preferred direction; optionally, turned real sky gives the turned result |
| Used for | first tries, small networks | the Euclid images of this group |

[POLISH](https://arxiv.org/abs/2111.03249) is the published method, EuclidPOLISH this group's extension of it.
There are no other kinds, and a recipe that mixes the two raises an error.

```python
recipe = ep.TrainingRecipe.euclid_polish()                   # the paper's network, 4 000 000 steps
shorter = ep.TrainingRecipe.euclid_polish(steps=200_000)     # the schedule and the ramp follow the steps
```

Both recipes are **one-shot**: the network trains from random weights in one run, and no setting is changed on
the way. `origin.json` of a run records `one_shot`: true for such a network, false for a fork, and false once a
resumed run changes what the network learns or for how long, or reads other PSF kernels. A run of EuclidPOLISH
without real cutouts (`real_equivariance_tiles`) says at its start that this term is off and records `real_sky_term`.

## Data

| Class | Examples |
|---|---|
| `SimulatedPairs(scenes, forward)` | Clean scenes, observed anew on every visit. `scenes` is an object with `draw(rng=)`, a function of a generator, or an array |
| `ArrayPairs(lr, hr)` | Finished pairs in memory. Real pairs work too, if `hr` is the same sky on the finer grid |
| `RecordPairs(lr_path, hr_path)` | The TFRecord files that `scripts/run_pipeline.py` writes |

The data decides the instrument, the bands, the scale and the crop size. With other bands or pixels, pass the
instrument once, to the forward model or to `ArrayPairs`, and the network follows. Images whose bands or pixel
scale do not fit the instrument raise an error, and so do record files that state other ones. Pixels must be
finite; set those without data to 0. [Concepts](concepts.md#images-and-units) says how units are handled.

The network trains on square crops. `hr_crop` of `SimulatedPairs` and `ArrayPairs` is their side in HR pixels,
256 by default; every field must be at least that large. `validation` is how many fields are held back to
measure the PSNR. `SimulatedPairs` cuts `crops_per_scene` crops from each observation: more of them train
faster on less varied examples.

`SimulatedPairs` smooths the truth to `target_fwhm_arcsec`, 0.066 by default. That suits Euclid's 0.05 arcsec
pixels. For another instrument use about 1.3 pixels of its high-resolution grid.

`SersicScenes` are illustrative. Their numbers, sizes and colors are not calibrated, so a network trained on
them should not be used for measurements on real images. [Data preparation](data_preparation.md) describes the
calibrated scenes.

## Recipes

A `TrainingRecipe` holds every setting, checked and frozen. The keywords of `Model.train`, the flags of
`scripts/train_ensemble.py` and its `--member-spec` entries pass the same checks.

```python
recipe = ep.TrainingRecipe.small(steps=2000)           # learns something in minutes on a laptop
recipe = recipe.replace(num_res_blocks=8, loss="l1")   # any setting, by its own name
recipe.network.num_res_blocks                          # 8
```

- `small()` is POLISH with 4 blocks, the L2 loss and crops of 96 pixels. It also sets its own schedule:
  `lr_peak` 1e-3, `lr_warmup_steps` a twentieth and `evaluate_every` a tenth of its steps. In a
  [test](decisions/training.md#the-small-recipe) it kept the flux of faint and middling sources to a few
  percent, but bright stars came out up to twice too bright.
- `polish()` and `euclid_polish()` are the [two models](#the-two-models) at full size. They need a GPU, and
  `euclid_polish()` needs crops of at least 128 HR pixels.
- `euclid_polish()` is also the recipe of this group's Euclid network, complete: the live forward model, the
  changes of the scenes and 4,000,000 steps ([production training](production_training.md)). With data of
  your own the data decides the observation, and the settings of the observation and of the scenes do
  nothing.
- No recipe turns on a [correction of the simulation](forward_model.md#corrections-that-are-off-by-default),
  `scored_knees` or `test_sources`: no network has been trained with them yet. Turn them on by name, such as
  `recipe.replace(lr_pixels="center", scored_knees="one_below_floor")`, with records made the same way.
- `TrainingRecipe()` has the defaults of the table below: POLISH for 1,000,000 steps of 4 crops, as long as
  the lab's latest runs.
- `recipe.to_dict()` and `TrainingRecipe.from_dict()` store a recipe as JSON.

### All settings

"None" means that the code picks the value in parentheses. Settings of `observation` and `scene` describe the
live Euclid simulation of `scripts/train_ensemble.py`. **`train(data, ...)` ignores them**, because the data
object decides these things, and says so when you change one.

<!-- settings: checked by tests/test_examples.py -->

| Setting | Group | Default | Meaning |
|---|---|---|---|
| `num_res_blocks` | network | `32` | Residual blocks; a block reaches one LR pixel further |
| `asinh_knee` | network | `None` (100 e⁻) | POLISH: the knee of input and target, electrons |
| `asinh_knees` | network | `None` | EuclidPOLISH: the knees the input is read at |
| `learn_output_knee` | network | `False` | EuclidPOLISH: train an output knee per band and return electrons. Needs `asinh_knees`, and the other way round |
| `output_knee` | network | `None` (0.1 e⁻) | EuclidPOLISH: where the learned knees start |
| `icnr` | network | `False` | Start the upsampling layer without a checkerboard |
| `loss` | loss | `None` (`l1`; EuclidPOLISH `l2`) | `"l1"` or `"l2"`, on stretched images. EuclidPOLISH has only `"l2"`, the geometric mean over bands and knees |
| `loss_floor` | loss | `None` | Ignore detail below this fraction of the pixel noise |
| `scored_knees` | loss | `None` | `"one_below_floor"`: in each band the loss scores one of the knees below the noise floor, and all above it. Unset: all knees |
| `isotropy_penalty` | penalties | `0.0` | Weight of the penalty on errors that prefer a direction, such as a pixel grid |
| `isotropy_knee` | penalties | `None` (0.01 e⁻) | Knee at which that error is measured |
| `isotropy_scales` | penalties | `None` (2 to 42 px) | Entries of window, shortest period, longest period, weight; HR pixels |
| `isotropy_tolerance` | penalties | `None` (0.05) | Directional excess that costs nothing |
| `real_equivariance` | penalties | `0.0` | Weight of the penalty on real sky: a turned input must give the turned output |
| `real_equivariance_tiles` | penalties | `None` | The `.npy` file with the real crops; the last ones only validate if the full loss selects |
| `real_equivariance_batch` | penalties | `None` (`batch_size`) | Real crops per step |
| `real_equivariance_ramp` | penalties | `None` (0.2, 0.4) | Fractions of the run where the weight starts and is full |
| `real_equivariance_mask` | penalties | `None` (4, 4) | LR pixels left out at the crop edge and around blank pixels |
| `real_equivariance_every` | penalties | `None` (1) | Compute it only every so many steps, at as many times the weight. It takes 40% of a step |
| `real_equivariance_target` | penalties | `None` (turned) | What the results for a real crop and the turned crop are compared with: `"turned"`, each other, or `"teacher"`, the result of the [averaged network](#a-teacher-for-real-sky) |
| `real_equivariance_artefacts` | penalties | `None` (off) | `"pasted"`: the turned copy of every real crop gets real NISP artifacts, and its result must be that of the crop without them |
| `real_grid` | penalties | `0.0` | Weight of the penalty on real sky: on average, the output must not have more power along the pixel rows and columns than in other directions. Needs `real_equivariance` and shares its crops, ramp and steps. In a trial of 5,000 steps 0.003 removed the excess in faint light |
| `forward_onthefly` | observation | `False` | Observe every scene anew at each visit |
| `psf_subset` | observation | `None` (64) | PSF clusters a run draws from |
| `psf_warp_prob` | observation | `1.0` | Share of exposures with a warped PSF |
| `psf_warp_alpha_max` | observation | `5.0` | Strongest warp, HR pixels |
| `psf_warp_sigma` | observation | `3.0` | Smoothness of the warp, HR pixels |
| `saturation_mask_prob` | observation | `0.5` | Share of saturated sources with a blank core, if `blank_pixels` is off |
| `noise_texture_jitter` | observation | `False` | Vary the number of dithered exposures |
| `nisp_artefacts` | observation | `"off"` | `"pasted"`: paste real NISP artifacts, which the target does not have; `"real"`: paste and mask them; `"mask"`: the mask alone |
| `blank_pixels` | observation | `"dr1_light2"` | Blank the pixels no exposure measured, as in this release; `"off"`: none |
| `lr_pixels` | observation | `"sum"` | `"center"`: do not apply the LR pixel twice |
| `source_noise` | observation | `"photon"` | `"mer_rms"`, `"smooth_light"`: the noise of the mosaics on bright pixels |
| `defect_rates` | observation | `"nominal"` | `"measured"`: cosmic rays, hot and dead pixels as in DR1 |
| `psf_warp_center` | observation | `"free"` | `"core"`: the warp leaves the sources in place |
| `psf_negative_pixels` | observation | `"clip"` | `"keep"`: no halo from clipped wing noise. Needs a rotation pool that kept them |
| `psf_wings` | observation | `"as_measured"` | `"halo_matched"`: PSFs without their flat pedestal. Pool and records must have the same; sets `psf_negative_pixels` to `"keep"` |
| `bright_stars` | observation | `"off"` | Halos, spikes and trails of bright stars, and the same halo for galaxies |
| `star_positions` | observation | `"nearest_pixel"` | `"exact"`: stars between the pixel centers, in input and target |
| `test_sources` | observation | `"shared"` | `"held_out"`: never draw the PSF clusters kept for the test. Needs records made with the same value |
| `crops_per_field` | scene | `8` | Crops from one observed scene |
| `hr_crop_size` | scene | `256` | Side of a crop, HR pixels |
| `target_psf_fwhm_arcsec` | scene | `0.066` | Gaussian that smooths the target |
| `galaxy_blur_prob` | scene | `0.0` | Share of visits with smoothed galaxies |
| `galaxy_blur_fwhm_max` | scene | `0.4` | Widest of these smoothings, arcsec |
| `galaxy_flux_scale_prob` | scene | `0.0` | Share of visits with brightened galaxies |
| `smooth_light_prob` | scene | `0.0` | Share of visits with a piece of a large smooth galaxy |
| `steps` | schedule | `1000000` | Optimizer steps from the start of the network |
| `batch_size` | schedule | `4` | Crops per step |
| `evaluate_every` | schedule | `1000` | Steps between validations; checkpoints are saved only there |
| `milestones` | schedule | `()` | Steps whose state is kept for good |
| `lr_peak` | schedule | `0.0005` | Learning rate after the warmup |
| `lr_final` | schedule | `2e-05` | Learning rate at the last step, reached along a cosine |
| `lr_warmup_steps` | schedule | `2000` | Steps of the linear warmup |
| `plateau_lr_enabled` | schedule | `False` | Cut the learning rate when validation stalls (`l1` only) |
| `plateau_lr_factor` | schedule | `0.5` | Factor of one cut |
| `plateau_lr_patience` | schedule | `5000` | Steps without progress before a cut |
| `plateau_lr_min_delta` | schedule | `0.0` | Smallest absolute progress |
| `plateau_lr_min_delta_rel` | schedule | `0.01` | Smallest relative progress |
| `plateau_lr_cooldown` | schedule | `2000` | Steps after a cut before the next |
| `plateau_lr_min_lr` | schedule | `1e-06` | Lowest learning rate of every step, with or without cuts. A lower `lr_final` is not reached |
| `plateau_lr_metric` | schedule | `"combined_loss"` | The metric that is watched; the other is `"psnr_stretched"` |
| `plateau_rollback_min_gap` | schedule | `0.2` | dB below the highest PSNR at which a stall restores the best network |
| `plateau_lr_recovery` | schedule | `True` | Undo one cut at each new best checkpoint |
| `checkpoint_metric` | schedule | `"full_loss"` | What decides the best checkpoint: the lowest [full loss](#the-full-loss), or `"psnr"`, the highest PSNR |
| `optimizer` | schedule | `None` (Adam) | `"muon"`: the kernels take the steps of Muon |
| `seed` | execution | `None` (random) | Initial weights, data order, simulated observations |
| `deterministic` | execution | `False` | Slower operations that repeat exactly on a GPU |
| `xla` | execution | `False` | Compile the training step |
| `bf16` | execution | `False` | Residual blocks in bfloat16 while training |
| `steps_per_call` | execution | `25` | Steps per TensorFlow call |
| `device_prefetch` | execution | `True` | Copy the next batch to the GPU ahead of time |

Some settings need others: `loss_floor` and the penalties need EuclidPOLISH. A recipe that does not fit
together raises an error that says what is missing. `scored_knees` needs a `loss_floor`. It also makes the
gradient of the loss about 3 times smaller (0.25 times in VIS and 0.30 times in NISP at 0.3 sigma of the noise,
0.6 times at 30 sigma), so the same weights of `isotropy_penalty` and `real_equivariance` count for more. A run
with it and one without it differ in both. The windows of `isotropy_scales`, up to 128 pixels by
default, must also fit the training crops.

Other kinds of networks, losses and settings are listed in
[decisions/removed_features.md](decisions/removed_features.md#networks-and-training-settings). Their names are
read if they hold the one value that the two models use, such as `knee_loss="balanced"`. Any other value
raises an error with the last commit that can use it.

## Resume

```python
longer = ep.TrainingRecipe.small(steps=4000)
model = ep.train(data, "runs/mine", recipe=longer, resume=True)
```

Resuming needs the same network settings as before. It continues up to `steps`, which counts from the start of
the network, and starts a new run if the folder has no checkpoint. A resume with the same settings finishes a
run that was cut off, and it stays one-shot. A resume with more `steps` trains a finished network further, which
is no longer one-shot.
The recipe that a resume is given decides every setting; to go on with the settings of the run, read them from
its file: `ep.TrainingRecipe.from_origin(read_origin(folder)).replace(steps=8000)` (`read_origin` is in
`euclid_polish.training.origin`). `Model.train` with keywords instead of a recipe takes each setting of the
whole run that the keywords leave out from the folder's `origin.json`. The milestones of the folder must then
be multiples of a new `evaluate_every` keyword; pass `milestones=()` to drop them.
The learning rate is then that of the longer schedule at the current step, so it jumps up.

A resumed run goes on from its last validation, in `last/`, not from its best one: with the optimizer, the
moving averages, the scores to beat, and the learning-rate halvings and gradient peaks of the guards. The
examples are drawn from the seed and the step together, so they are not those of the start again. The weights
are therefore not those of an uninterrupted run, unless the data gives the same batches. A folder without
`last/`, from a version before 21 December 2026, goes on from its newest best checkpoint. If the validation images
or the metric changed, the best checkpoints are scored again, and the restored network takes their place where it
is better, so the best checkpoint on disk is always the one to beat. A run that was killed while it saved a
validation repeats the steps since the one before.

If the zeropoints or the target FWHM of the data changed, a warning gives the old and new values.
`polish.json` has the new ones at once, although the weights stay the old ones until a better checkpoint is
saved.

Without `resume`, a folder that is not empty raises an error and stays as it is.

## A teacher for real sky

Real sky has no truth. `real_equivariance` therefore asks that the results for a crop and for the turned crop
agree. With `real_equivariance_target="teacher"` both are compared with the result of a teacher instead:

- the teacher is the network with its weights averaged over the last 10,000 steps. It sees the crop as it is,
  averages its results over the eight orientations and gets no gradient;
- the network sees the crop with up to half of Euclid's median noise added, correlated as in a mosaic, and in
  a quarter of the views with a blank patch of 4 to 16 pixels in one band.

The weight, ramp, mask and steps are those of `real_equivariance`, and `real_grid` judges the same results. At
the same weight the teacher pulled one to three times as hard at two trained networks as the comparison of
turned crops did. The full loss does not use the teacher, so runs with and without it compare. The checkpoints
hold its weights under `teacher`; loading a network takes those under `model`. The teacher can make the results
steadier, not more correct: what it gets wrong, the network learns too.

It is not recommended. In a pair of runs over 500,000 steps with the same seed, the network with a teacher had a
stretched PSNR of 49.6 dB in the validation instead of 52.4 dB, made sources of VIS 25 to 26 13% too bright on
synthetic images instead of 4% too faint, and was not better in sharpness, holes or grid pattern on real sky.

The average of the weights is the cause. A network returns nearly the same small positive value on all empty sky,
and training lowers it slowly. The teacher remembers the older, higher value and pulls the network back to it; the
comparison of turned crops cannot see a constant. In eight branches of 40,000 steps the teacher cost about 2 dB
with and without the added noise and patches, and nothing when it had the current weights or when the local mean of
the difference was not charged. Neither of those two was better than the comparison of turned crops.

## Artifacts in a single NISP band

DR1 mosaics have bright light in one NISP band that no source made: arcs of persistence and remnants of cosmic rays
and hot pixels. A network can learn to leave it out, from stamps cut out of real mosaics. Where no mask follows, each
stamp is pasted without the light that was around it, and scaled to the noise of the sky, not to that of a galaxy
that fills the crop:

- `nisp_artefacts="pasted"` pastes them into the simulated observation. The target does not have them. The network
  then needs no mask at inference. With `"real"` or `"mask"` the observation is masked as well, and every input of
  that network must be too: `polish.json` says so, and the model from `euclid_polish.load_model` applies the mask;
- `real_equivariance_artefacts="pasted"` pastes them into the turned copy of every real crop. Its result must be
  that of the crop without them. Near a pasted pixel, up to 10 LR pixels, only the result with the artifact gets a
  gradient. The crops are those of a run without the setting. It costs no pass through the network, and it does not
  go with a teacher. The held-out crops of the full loss get artifacts too, the same ones in every run.

## The full loss

Every validation computes the loss that the run ends with, and the lowest one marks the best checkpoint:

- **accuracy**: the loss of the run, with its knees, its floor and its norm, on the validation images;
- **isotropy**: `isotropy_penalty` times the penalty of the error spectrum averaged over all validation images.
  The moving average of the training is not used and not changed;
- **equivariance**: `real_equivariance` times the penalty on real crops that training never draws, under all
  eight turns and flips;
- **real_grid**: `real_grid` times the grid penalty of the same crops, averaged over all of their windows. Only
  some tens of independent windows have faint light, so a network without any pattern scores about 0.01 and up
  to 0.2 before the weight. That part is nearly the same at every validation.

A run without a penalty lacks its part. The weights are the final ones at every step, also while the training
objective still ramps a term in, so the early and the late checkpoints of a run are on one scale. The training
objective is not changed. The values of two runs compare only if their settings and images are the same.

The real crops held out are the last 32 of `real_equivariance_tiles` (128 with `real_grid`), or a twentieth of
a small file. If the file has the `.json` with its positions beside it, as
`scripts/build_real_equivariance_tiles.py` writes, the crops that overlap a held-out one are not used for
training either. Without the `.json` the run prints that overlaps were not checked. `origin.json` records how
many crops are held out (`real_equivariance_n_held_out`), how many are left for training
(`real_equivariance_n_training`) and whether overlaps were checked (`real_equivariance_overlap_checked`).

`checkpoint_metric="psnr"` selects by the PSNR of the validation images instead, as every run before
21 December 2026 did, and holds no crop out. The PSNR does not see the penalties: with a term that ramps in, it can
prefer a checkpoint from before the term acts.

## What a run folder holds

| File | Content |
|---|---|
| `checkpoint`, `ckpt-*` | The best weights: the lowest full loss, or the highest PSNR with `checkpoint_metric="psnr"`. `load_model` reads these |
| `loss_best/` | The weights with the lowest mean absolute error of the stretched validation images |
| `last/` | The complete state of the last two healthy validations. A resume and a rollback go there |
| `final/` | The weights of the last step |
| `milestones/step_<N>/` | The states of the steps in `milestones` |
| `training_log.csv` | One row per validation: step, loss, PSNR in total and per band (`psnr_band_<name>` for bands that are not Euclid's), gradient norms, times, the full loss and its parts. `combined_loss` is the mean absolute error |
| `polish.json` | Bands, grids, knees and output of the network, for `load_model` |
| `origin.json` | The recipe, the seed, the data and the commit at the start of the run. Resuming changes nothing but `one_shot` |
| `provenance.json` | Identifier of the model and of the run that made it |
| `<id>.trainingrun.json` | Record of that run, written if the recipe has a `seed` |

`origin.json` holds every setting of the recipe that the run uses, the data and the commit, and for live
training the fingerprints of the measured PSFs (`psf_kernels`), if they are known. The keys are in a fixed
order; a key that a later version adds comes after those that older files have, so an older checkout
reads a new file.

Every one of these folders can be given to `load_model`. A PSNR in the log is that of stretched images, so it
cannot be compared between networks with different knees.

While it trains, `train` prints one line per validation, such as

```text
[2026-12-21 14:32:03] Step 1000/1000: loss = 0.1207, PSNR(str/raw) = 40.997/88.819 dB, |g| avg/max = 0.717/2.09 (3.47s), host RSS 1.9 GB
```

It gives the time, the training loss since the last validation, the validation PSNR of the stretched images
and of the images in electrons, the mean and the largest gradient norm since the last validation, the seconds
since the last validation and the memory of the process; a run with penalties adds their state. A run that
selects by its full loss adds it with its parts, such as `full loss 0.0197 = accuracy 0.0110 + isotropy 0.0082 +
equivariance 0.0006`. The progress bar shows the two PSNRs as `PSNRs` and `PSNRr`. The PSNR in electrons is on
another scale than the stretched one and is only for comparing a run with itself. The mean absolute error, which
this line does not print, decides what `loss_best/` keeps. A resumed run first prints the score that a new
checkpoint must beat.

Two guards watch a run. Gradients are clipped. After a spike in the gradient the trainer goes back to the last
healthy validation, and after repeated spikes it halves the learning rate. A run that still diverges stops early and
says so in its output; `train` then returns the best network it had.

## Settings of the whole run

`scripts/train_ensemble.py` trains every member of a run with the same schedule (`evaluate_every`,
`milestones`, the learning rate, the plateau guard and `checkpoint_metric`) and the same execution (`deterministic`,
`steps_per_call`, `device_prefetch`). `TrainingRecipe.UNRECORDED` lists these settings. Each `origin.json`
records them after its other keys.

The files that runs of the script wrote before 21 December 2026 lack them. Such a file reads with the `absent`
value of each setting, a literal of its own next to its field in `euclid_polish/training/settings.py`,
separate from its default, so a later change of a default does not reach an old member. `euclid-polish info`
names the settings that a file lacks.

A continued member takes each of these settings from its own `origin.json`, unless the command line names it.
A new or forked member takes the defaults, or what the command line names. `--milestones` of a continued
member must fit the validations it continues with, its own unless `--evaluate-every` is named; the script
checks this before any member trains. `Model.train` with keywords does the same on a folder that has a
checkpoint (see [Resume](#resume)).

The console's Train page writes every setting of a job into its command line, with the default where the form
is blank, so the job script shows the whole run. It leaves out a setting whose default is no value (`None`, or
no milestones), which the program derives from the others, and a switch without a value that is off. A
continued model starts with the settings of its whole run blank on the form, and the job leaves a blank one to
the model's own file; System > Config does not fill in the learning rate and the plateau guard of a continued
model either. The script has no flag for `deterministic`, `steps_per_call` and `device_prefetch`, so a job
script does not name them: a new run takes the defaults and records them, a continued one takes its own.

The `absent` values are what continuing an old member used until its file recorded them. They are not always
what it trained with, since its command line could name another value:

| Setting | `absent` | What older members trained with |
|---|---|---|
| `evaluate_every` | 1000 | 1000, unless the command line named another: member_257 and member_279 used 5000 (the steps of their `training_log.csv`) |
| `milestones` | none | none, unless named: member_257, member_258 and member_279 had their own (their `milestones/` folders) |
| `lr_peak`, `lr_final`, `lr_warmup_steps` | 5e-4, 2e-5, 2000 | these since July 2026, unless named |
| `plateau_lr_enabled` | off | on in the code until 25 September 2026 (938d300b), and System > Config still sent on for member_257; the guard acts only with the L1 loss, so no EuclidPOLISH member used it, but L1 POLISH members of July to September, such as member_10, trained with it on |
| the other plateau settings | 0.5, 5000, 0, 0.01, 2000, 1e-6, `combined_loss`, 0.2, on | these since July 2026 |
| `checkpoint_metric` | `psnr` | `psnr`; there was no other metric before 21 December 2026 |
| `deterministic` | off | off; the script has no flag for it |
| `steps_per_call`, `device_prefetch` | 25, on | 1 and off before 15 October 2026 (703e5ff2), 25 and on since |

A setting of the whole run whose old value differed from its `absent` value, such as the learning rate of an
early POLISH member, can be given on the command line of the continued run. A faithful continue of
member_257 or member_279 names `--evaluate-every 5000` and its milestones; one of an L1 POLISH member of July
to September names `--plateau-lr-enabled 1`.

The settings that a continued member keeps from its file, such as the penalties and the galaxy blur, read as
their defaults where an old file lacks them. A file lacks a switch or a penalty because it was off, and their
defaults are off. `isotropy_tolerance` reads as unset, which stands for 0.05, the tolerance of members 257 and
258. `target_psf_fwhm_arcsec` reads as 0.066; member_10 trained before this target blur and continues with it.
A test (`tests/test_continue_old_members.py`) fails when a changed default would reach such a member, and
names the setting, which then needs an `absent` value.
