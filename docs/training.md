# Training

```python
import euclid_polish as ep

forward = ep.ForwardModel(ep.PSFModel.gaussian(), noise=ep.noise.PoissonGaussianNoise())
data = ep.SimulatedPairs(ep.SersicScenes(size=256), forward, validation=8)
model = ep.train(data, "runs/mine", recipe=ep.TrainingRecipe.small(steps=2000))
```

`train` needs three things: data, a folder and a recipe. It returns the network with the best validation PSNR
as a `SuperResolver` ([inference](inference.md)). `examples/train_small.py` is the same as a script.

From a shell, `euclid-polish train --psf gaussian --steps 2000 --out runs/mine` trains on the same kind of
scenes. They are observed with the full Euclid model (warped PSF, mosaic noise, blank pixels) and cut into
crops of `hr_crop_size`, 96 pixels in the small recipe.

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

The network trains on square crops. `hr_crop` is their side in HR pixels, 256 by default; every field must be
at least that large. `validation` is how many fields are held back to measure the PSNR. `SimulatedPairs` cuts
`crops_per_scene` crops from each observation: more of them train faster on less varied examples.

`SimulatedPairs` smooths the truth to `target_fwhm_arcsec`, 0.066 by default. That suits Euclid's 0.05 arcsec
pixels. For another instrument use about 1.3 pixels of its high-resolution grid.

`SersicScenes` are illustrative. Their numbers, sizes and colors are not calibrated, so a network trained on
them should not be used for measurements on real images. [Data preparation](data_preparation.md) describes the
calibrated scenes.

## Recipes

A `TrainingRecipe` holds every setting, checked and frozen.

```python
recipe = ep.TrainingRecipe.small(steps=2000)           # learns something in minutes on a laptop
recipe = recipe.replace(num_res_blocks=8, loss="l1")   # any setting, by its own name
recipe.network.num_res_blocks                          # 8
```

- `small()` is a network of 4 blocks with one knee. In a [test](decisions/training.md#the-small-recipe) it kept
  the flux of faint and middling sources to a few percent, but bright stars came out up to twice too bright.
- `TrainingRecipe()` has the defaults of the table below.
- `production()` is the recipe of this group's Euclid network ([production training](production_training.md)).
  It trains for hours on a GPU and needs the calibrated scenes.
- `recipe.to_dict()` and `TrainingRecipe.from_dict()` store a recipe as JSON.

### All settings

"None" means that the code picks the value in parentheses. Settings of `observation` and `scene` describe the
live Euclid simulation of `scripts/train_ensemble.py`. **`train(data, ...)` ignores them**, because the data
object decides these things, and says so when you change one.

<!-- settings: checked by tests/test_examples.py -->

| Setting | Group | Default | Meaning |
|---|---|---|---|
| `num_res_blocks` | network | `32` | Residual blocks; a block reaches one LR pixel further |
| `asinh_knee` | network | `None` (100 e⁻) | The one knee of input and target, electrons |
| `asinh_knees` | network | `None` | Read the input at several knees instead of one |
| `output_knee` | network | `None` | With several knees: return one image at this knee; the start of a learned knee |
| `learn_output_knee` | network | `False` | Train the output knee, one per band; the network returns electrons |
| `icnr` | network | `False` | Start the upsampling layer without a checkerboard |
| `loss` | loss | `"l1"` | `"l1"`, `"l2"`, `"l3"` or `"mse"`, on stretched images |
| `knee_loss` | loss | `"plain"` | `"balanced"`: geometric mean of one loss per band and knee |
| `loss_knees` | loss | `None` (all) | Knees that the output is scored at |
| `loss_floor` | loss | `None` | Ignore detail below this fraction of the pixel noise |
| `knee_tilt` | loss | `0.0` | Below 0 the balanced loss favors low knees, above 0 high ones |
| `loss_knee_weights` | loss | `None` | One weight per scored knee |
| `lupton_loss` | loss | `False` | Score one asinh magnitude per band instead of the knees |
| `isotropy_penalty` | penalties | `0.0` | Weight of the penalty on errors that prefer a direction, such as a pixel grid |
| `isotropy_knee` | penalties | `None` (0.01 e⁻) | Knee at which that error is measured |
| `isotropy_scales` | penalties | `None` (2 to 42 px) | Entries of window, shortest period, longest period, weight; HR pixels |
| `isotropy_per_batch` | penalties | `False` | Judge every batch alone, not a moving average |
| `isotropy_tolerance` | penalties | `None` (0.05) | Directional excess that costs nothing |
| `real_equivariance` | penalties | `0.0` | Weight of the penalty on real sky: a turned input must give the turned output |
| `real_equivariance_tiles` | penalties | `None` | The `.npy` file with the real crops |
| `real_equivariance_batch` | penalties | `None` (`batch_size`) | Real crops per step |
| `real_equivariance_ramp` | penalties | `None` (0.2, 0.4) | Fractions of the run where the weight starts and is full |
| `real_equivariance_mask` | penalties | `None` (4, 4) | LR pixels left out at the crop edge and around blank pixels |
| `brightness_consistency` | penalties | `False` | The result, observed again, must match the truth within the noise |
| `forward_onthefly` | observation | `False` | Observe every scene anew at each visit |
| `psf_subset` | observation | `None` (64) | PSF clusters a run draws from |
| `psf_warp_prob` | observation | `1.0` | Share of exposures with a warped PSF |
| `psf_warp_alpha_max` | observation | `20.0` | Strongest warp, HR pixels |
| `psf_warp_sigma` | observation | `3.0` | Smoothness of the warp, HR pixels |
| `saturation_mask_prob` | observation | `0.2` | Share of saturated sources with a blank core, if `blank_pixels` is off |
| `noise_texture_jitter` | observation | `False` | Vary the number of dithered exposures |
| `noise_aug` | observation | `0.0` | Extra noise on the input, in units of the read noise |
| `nisp_artefacts` | observation | `"off"` | `"real"`: paste and mask real NISP artifacts; `"mask"`: the mask alone |
| `blank_pixels` | observation | `"dr1_light2"` | Blank the pixels no exposure measured, as in this release; `"off"`: none |
| `bright_stars` | observation | `"off"` | Halos, spikes and trails of bright stars |
| `crops_per_field` | scene | `8` | Crops from one observed scene |
| `hr_crop_size` | scene | `256` | Side of a crop, HR pixels |
| `bootstrap` | scene | `None` (all) | Share of the scenes a run trains on |
| `starless` | scene | `False` | Remove the stars from the target |
| `target_psf_fwhm_arcsec` | scene | `0.066` | Gaussian that smooths the target |
| `galaxy_blur_prob` | scene | `0.0` | Share of visits with smoothed galaxies |
| `galaxy_blur_fwhm_max` | scene | `0.4` | Widest of these smoothings, arcsec |
| `galaxy_flux_scale_prob` | scene | `0.0` | Share of visits with brightened galaxies |
| `smooth_light_prob` | scene | `0.0` | Share of visits with a piece of a large smooth galaxy |
| `steps` | schedule | `100000` | Optimizer steps from the start of the network |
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
| `plateau_lr_min_lr` | schedule | `1e-06` | Lowest learning rate of a cut |
| `plateau_lr_metric` | schedule | `"combined_loss"` | The metric that is watched; the other is `"psnr_stretched"` |
| `plateau_rollback_min_gap` | schedule | `0.2` | dB below the best PSNR at which a stall restores the best network |
| `plateau_lr_recovery` | schedule | `True` | Undo one cut at each new best PSNR |
| `seed` | execution | `None` (random) | Initial weights, data order, simulated observations |
| `deterministic` | execution | `False` | Slower operations that repeat exactly on a GPU |
| `xla` | execution | `False` | Compile the training step |
| `bf16` | execution | `False` | Residual blocks in bfloat16 while training |
| `steps_per_call` | execution | `25` | Steps per TensorFlow call |
| `device_prefetch` | execution | `True` | Copy the next batch to the GPU ahead of time |

Some settings need others: the knee settings need `asinh_knees`, the penalties need `learn_output_knee`. A
recipe that does not fit together raises an error that says what is missing. The windows of `isotropy_scales`,
up to 128 pixels by default, must also fit the training crops.

## Resume

```python
longer = ep.TrainingRecipe.small(steps=4000)
model = ep.train(data, "runs/mine", recipe=longer, resume=True)
```

Resuming needs the same network settings as before. It continues up to `steps`, which counts from the start of
the network, and starts a new run if the folder has no checkpoint. To train longer, resume with more `steps`.
The learning rate is then that of the longer schedule at the current step, so it jumps up. The stream of
examples starts again from its beginning.

If the zeropoints or the target FWHM of the data changed, a warning gives the old and new values.
`polish.json` has the new ones at once, although the weights stay the old ones until a better checkpoint is
saved.

Without `resume`, a folder that is not empty raises an error and stays as it is.

## What a run folder holds

| File | Content |
|---|---|
| `checkpoint`, `ckpt-*` | The weights with the best validation PSNR. `load_model` reads these |
| `loss_best/` | The weights with the lowest validation loss |
| `final/` | The weights of the last step |
| `milestones/step_<N>/` | The states of the steps in `milestones` |
| `training_log.csv` | One row per validation: step, loss, PSNR in total and per band (`psnr_band_<name>` for bands that are not Euclid's), gradient norms, times |
| `polish.json` | Bands, grids, knees and output of the network, for `load_model` |
| `origin.json` | The recipe, the seed, the data and the commit at the start of the run; resuming does not change it |
| `provenance.json` | Identifier of the model and of the run that made it |
| `<id>.trainingrun.json` | Record of that run, written if the recipe has a `seed` |

Runs of `scripts/train_ensemble.py` leave the schedule, such as the learning rate, and some execution settings
out of `origin.json`. `TrainingRecipe.UNRECORDED` lists them, and `euclid-polish info runs/mine` names those
that a run did not record.

Every one of these folders can be given to `load_model`. A PSNR in the log is that of stretched images, so it
cannot be compared between networks with different knees.

Two guards watch a run. Gradients are clipped. After a spike in the gradient the trainer goes back to the best
checkpoint, and after repeated spikes it halves the learning rate. A run that still diverges stops early and
says so in its output; `train` then returns the best network it had.
