# Training the production model

The networks this group uses on Euclid images are trained with `scripts/train_ensemble.py` on calibrated
[records](data_preparation.md#records), normally as the cluster step `ensemble_train` from **Models › Train** in
the console. For your own data or instrument, use [`ep.train`](training.md) instead.

**Which model is production** is recorded in `ckpt/ensemble_registry.json` and changes with time.
`ep.load_model("production")` loads it. [decisions/models.md](decisions/models.md) lists every network
that has been production.

## Network

`euclid_polish/training/models/wdsr.py`: WDSR ([Yu+ 2018](https://arxiv.org/abs/1808.08718)) with WDSR-B
residual blocks.

- A 3×3 convolution, the residual blocks (1×1 to six times the width, ReLU, 1×1 to 0.8 of the width, 3×3; 32
  filters), a 3×3 convolution and a 2× pixel shuffle. Weight normalization, no batch normalization.
- Each output band also has a direct path, a 5×5 convolution and a pixel shuffle, that reads only its own
  band. Information crosses between bands in the residual blocks.
- The production network is EuclidPOLISH, one of the [two models](training.md#the-two-models). It reads each
  band at eight knees, 10⁻³ to 10⁴ e⁻, and returns one image in electrons through a knee per band that is
  trained with the weights.

## Objective

- **Target:** the scene with its stars, smoothed to 0.066″ FWHM. The truth is always synthetic.
- **Loss:** root mean square error of the stretched images at each of the eight knees, combined as a geometric
  mean, so that faint light and bright cores count alike (`--loss l2`). Detail below the
  pixel noise earns nothing (`--loss-floor 1`).
- **Isotropy penalty** (`euclid_polish/training/isotropy.py`): averaged over recent batches, the error must
  not prefer a direction. Without it, networks with very low knees paint a grid along the pixel axes.
- **Real-sky penalty** (`euclid_polish/training/equivariance.py`), optional: a turned real cutout must give
  the turned result. It needs a file of real cutouts, made by `scripts/build_real_equivariance_tiles.py`.
- **Schedule:** Adam, linear warmup over 2000 steps to 5·10⁻⁴, then a cosine to 2·10⁻⁵.

A learned knee keeps falling as training goes on and does not converge. Its values are printed at every
validation.

### Guards

- Gradients are clipped at global norm 5 ([Pascanu+ 2013](https://arxiv.org/abs/1211.5063)).
- After the warmup, a window between two validations whose largest gradient exceeds 50 and ten times the median
  of the last five windows sends the network back to its last healthy validation. Two returns halve the
  learning rate.
  More than eight halvings stop the network; the script then names it and exits with status 1, after training
  the other networks of the run.
- The plateau guard cuts the learning rate when validation stalls. It is off, and works with `l1` only.

## Data

- **Live forward model** (`--forward-onthefly 1`), used for production: reads only `clean_train`. Every visit
  of a scene gets new stars, a new PSF, new noise and new artifacts, and gives eight crops of 256 HR pixels.
  It needs the star prior, the rotation pools of the PSFs, and validation records with today's noise model.
  The [corrections of the observation](forward_model.md#corrections-that-are-off-by-default) are flags here
  too; use the ones that the validation records were made with.
- **Stored observations**, the default of the script: reads `dirty_train` and `hr_train`, in crops of 96 HR
  pixels.

Crops are turned and flipped at random. Validation uses the whole fields of `dirty_validate`. Its PSNR is
measured on stretched images, against a star of magnitude 17 as the peak, and for several knees it is the mean
over bands and knees. It is therefore **not comparable between networks with different knees**; compare them with
the [knee-integrated PSNR](evaluation.md#on-synthetic-sky).

## The recipe

The paper's network is trained from random weights in **one run**, with every setting fixed at its start:
`TrainingRecipe.euclid_polish()`, 4 000 000 steps. This is it as flags, and a test keeps the two equal.

```bash
python -u scripts/train_ensemble.py --mode add --count 1 --steps 4000000 --evaluate-every 5000 \
    --batch-size 4 --num-res-blocks 16 \
    --asinh-knees 0.001,0.01,0.1,1,10,100,1000,10000 --output-knee 10 --learn-output-knee \
    --loss l2 --loss-floor 1 \
    --isotropy-penalty 0.5 --isotropy-knee 0.01 --isotropy-tolerance 0.05 \
    --isotropy-scales 128:2:3:1,128:3:6:1,128:6:12:1,128:12:24:1,128:24:48:1,128:48:64:1 \
    --real-equivariance 0.3 --real-equivariance-tiles data/real_equivariance/edf_fs_3000.npy \
    --real-equivariance-batch 2 --real-equivariance-ramp 0.223333,0.446667 --real-equivariance-mask 4,4 \
    --forward-onthefly 1 --psf-subset 64 --psf-warp-prob 1 --psf-warp-alpha-max 5 --psf-warp-sigma 3 \
    --saturation-mask-prob 0.5 --blank-pixels dr1 --noise-texture-jitter --galaxy-blur-prob 0.5 \
    --galaxy-flux-scale-prob 0.05 --smooth-light-prob 0.2 --xla --bf16 \
    --star-prior-file data/population_comparison/calibrations/star_population_active.json
```

**Models › Train** fills the form of a new EuclidPOLISH model with this recipe, the real-sky term included, and
asks for the path of the file with the real cutouts, which it cannot know. To train without the term, clear its
five fields. The PSF warp and the dark cores belong to **System › Config**, whose values stand in the command.
Its defaults, a warp of up to 5 and a blackout of 0.5, are those of the recipe. If a value was changed and saved
there, the run is not this recipe, and the page names the setting.

- **It needs records made for it**: `--blank-pixels dr1` and the star density of the prior, neither of which is
  the default of `run_pipeline.py`. [The records command](data_preparation.md#records) has both. The run stops
  if the validation records say otherwise, or if their PSF kernels are not those of the rotation pools. With
  `--onthefly-train` the records hold only the clean scenes of the training split, which is all it reads there.
- The best checkpoint is the one with the lowest [full loss](training.md#the-full-loss).
- Leave out the five `--real-equivariance` flags to train without real cutouts: the run then says at its
  start that the term is off and records `real_sky_term` in `origin.json`. Set the path to your own file
  otherwise; the lab's cutouts are not distributed. Keep the `.json` that
  `scripts/build_real_equivariance_tiles.py` writes beside it: without the positions the run cannot check that
  the held-out cutouts are new to it, and says so.
- It takes a GPU for about two days, 16 CPUs and 32 GB of memory. `--xla` compiles the step and `--bf16` runs
  the residual blocks in bfloat16, both for training only. `scripts/benchmark_train_step.py` and
  `scripts/benchmark_forward_onthefly.py` time the network and the simulation.
- `origin.json` records `one_shot`: true for a network from random weights, false for a fork, and false once
  a resumed run changes what the network learns or for how long, or reads other PSF kernels.
- **The corrections are not in it.** Those of the [observation](forward_model.md#corrections-that-are-off-by-default)
  and `--scored-knees one_below_floor` are off until two networks, trained with and without them, have been
  compared. To train with them, add their flags to the command, and use validation records and rotation pools
  that were made with the same values.
- **The defaults of the script are not this recipe.** They train POLISH (`l1`, depth 32, one knee) on stored
  observations for 1,000,000 steps with batches of 4.
- **No stored network was trained by this command.** The networks that the recipe's settings come from were
  trained in several runs ([details](decisions/training.md#the-euclidpolish-recipe)).

**A run cut off by a time limit** goes on with the same plan, so it stays one-shot. Submit this until it says
`nothing to train`:

```bash
python -u scripts/train_ensemble.py --mode continue --members member_NNN --target-steps 4000000 \
    --base-seed 1234 --batch-size 4 \
    --forward-onthefly 1 --psf-subset 64 --psf-warp-prob 1 --psf-warp-alpha-max 5 --psf-warp-sigma 3 \
    --saturation-mask-prob 0.5 \
    --star-prior-file data/population_comparison/calibrations/star_population_active.json
```

- Replace 1234 by the `seed` in the network's `origin.json`. It chooses the 64 PSF clusters. Without the flag the
  seed is a new random one, and the network trains on other clusters from there on, which `one_shot` does not
  show. The examples are new after a restart in either case.
- The other flags are those that a continued run does not take from `origin.json`. It prints each value that
  differs from the recorded one, so this command prints none.
- If the job was killed between the last validation and the end, it writes the missing `final/`.

Other settings are in the [table of settings](training.md#all-settings); every setting is a flag or a key of
`--member-spec`. `--member-spec` takes a JSON list with one object per network, for runs that compare settings:

```bash
python -u scripts/train_ensemble.py --mode add --count 2 --steps 200000 --loss l2 \
    --forward-onthefly 1 --blank-pixels dr1 --num-res-blocks 16 --xla --bf16 \
    --star-prior-file data/population_comparison/calibrations/star_population_active.json \
    --member-spec '[{"asinh_knees":[1,10,100,1000],"learn_output_knee":true},{"asinh_knee":30}]'
```

## Continue and fork

These change a finished or interrupted network. They are not how the paper's network is made: a fork, and a
continued run with another target, are not one-shot.

```bash
python -u scripts/train_ensemble.py --mode continue --members member_NNN --target-steps 1200000 \
    --forward-onthefly 1 --star-prior-file data/population_comparison/calibrations/star_population_active.json
python -u scripts/train_ensemble.py --mode fork --fork-from member_NNN --count 1 --steps 70000 --loss l2 \
    --forward-onthefly 1 --blank-pixels dr1 \
    --star-prior-file data/population_comparison/calibrations/star_population_active.json
```

- **Continue** goes on from the last validation, in `last/`, with the state of the guards. The folder of an
  older run has no `last/` and goes on from the best checkpoint. What defines the network and what it learns
  stays as recorded in `origin.json`, the corrections included, and the script compares the validation records
  and the PSF kernels with it; batch size, PSF warp, crops and the data path follow the flags, and the
  script prints each one that changes. The learning rate is that of the new, longer schedule at the current
  step, so it jumps up. The peak, floor and warmup of that schedule, the validations, the milestones and the
  plateau guard are those that the member's `origin.json` records, unless a flag names them
  ([training](training.md#settings-of-the-whole-run)).
- **Fork** copies the best weights, depth and knees into a new folder and starts at step 0 with a new schedule. The loss
  and the data follow the flags, so name the blank pixels of your records.
- **A refused run leaves no folder.** The settings are checked before one is made. The records, the rotation
  pools and the real cutouts are checked before the records are copied, and if they do not fit, the script
  removes the new folder, says what is wrong and ends with status 2.

## Folders and registry

Networks live in `ckpt/ensemble/member_NNN/`, with the [files of a run folder](training.md#what-a-run-folder-holds).
Numbers are never used twice. `ckpt/ensemble_registry.json` has four entries:

| Key | Meaning |
|---|---|
| `universal` | Networks that are used alone: several input knees, one output image |
| `active` | Networks of the older kind, with one input knee; usually empty |
| `archived` | Networks stored as a zip in the lab notebook; they can be restored |
| `production` | The name of the network that evaluations and products use |

Set production in **Models › Universal**. The production network cannot be archived.

`--milestones 200000,400000` keeps the states at these steps. `scripts/process_milestones.py` scores them while
a long run goes on. Do not compare the milestones of one run as if each were a shorter run: their learning rate
had not come down yet.
