# Decisions behind the network and the trainer

The history of `euclid_polish/model.py` and of `trainer.py`, `losses.py`, `lr_schedule.py`, `isotropy.py`,
`equivariance.py` and `kinds.py` in `euclid_polish/training/`. The code says what holds now. Member
numbers refer to the model registry, job numbers to SLURM on FASRC.

## Two models

`kinds.network_kind`

Since 2026-12-20 there are two networks, POLISH and EuclidPOLISH. Before, the number of input knees, the kind of
output, the loss and its weights could be combined freely. The user kept the two that are in use:

- Several input knees with one output image per knee: one image that is scored at every knee did better.
- Several input knees with a fixed output knee: the knee that is learned per band has replaced it.
- A plain mean over bands and knees: the channels with the largest stretched errors decide it, which are the
  smallest knees by orders of magnitude. The geometric mean weighs all alike.
- Weights on the knees, a tilt, and knees that are read but not scored: tried so that very low knees inform the
  network without rewarding structure below the noise. The loss floor does that in units of the noise.
- Reverse Huber loss, until 2026-07-08: the networks did not resolve stars, had lower PSNR and worse power
  spectra than with L2, and fell into degenerate plateaus.
- L3, the mean square error, one asinh magnitude per band, a penalty on light that Euclid would see to be wrong,
  isotropy judged per batch: no network that is kept uses them.
- Extra noise and a random part of the scenes: they made the networks of an ensemble differ, and only single
  networks are used now.
- Targets without stars: networks that erase stars have not been in use since 2026-10-02.

## Learning-rate schedule

`WarmupCosineDecay`, `run_setup.build_schedule`

The first schedule was piecewise: a flat 5e-4, then 1e-4 at 50% and 2e-5 at 80% of the steps. The flat head
was too hot to settle. The PSNR climbed, drifted back to the skip-only floor near 43.5 dB (the trunk outputs
nothing, only the bilinear skip is left) and stayed there until the step-down at 50%. A linear warmup
followed by a cosine decay has no hot flat region. The warmup also calms the early gradient spikes on data
with blank saturated cores.

## Plateau guard

`plateau.PlateauGuard`, `run_setup.build_plateau_guard`

The guard was made for the skip-only floor, a real local optimum of the L1 loss, because a median does not
move for rare point sources. L2 gives erased stars a high loss, so there the guard never helps,
and its stall detector cut the learning rate during slow genuine climbs. It therefore acts on L1 only, and
it is off by default since 2026-09-25.

A plateau cut is taken back at a new best checkpoint. The stall counter restarts with it: at the end of job
27315806 the loss watcher cut the rate again in the same evaluation, and the rate went up and down.

## Gradient-spike guard

`spike_guard.spike_threshold`, `spike_guard.resume_peak_seeds`

A spike restores the last healthy validation instead of skipping the step: skipping freezes a network that has
already diverged. The bar was a flat 50 at first. Networks with low knees or a tilted loss have larger
ordinary gradients, and each of these runs was rolled back for them until its learning rate was halved away:

- Member 242 (knee tilt -0.25, |g| 70 to 130 from the start) was rolled back until it aborted. Windows
  inside the warmup now seed the baseline.
- Members 263 to 267 (2026-11-19; ICNR start, |g| 70 to 110, with the real-sky penalty 250 to 480) had a
  first window that straddled the end of the warmup, and went back to step 0. The peak of the warmup steps
  in that window now stands in for the baseline.
- Member 292 (2026-12-07, resumed at step 675k, ordinary peaks 300 to 1000) lost two halvings in its first
  window after the resume. A resumed run now reads its recent peaks from its own training log.

## Orphaned checkpoints

`prune_orphaned_checkpoints`

`CheckpointManager` deletes only what its own manifest lists. A run killed by a time limit and resumed left the
older files behind, and member folders doubled from 44.6 to 89.2 MB.

## Compiled step, several steps per call

`steps.py`, `window.WindowStatistics`, `Trainer.train_steps`

Reading the step counter back after every step made the GPU and the Python loop take turns. The counter and
the window statistics now stay on the device and are read once per validation. Stretching at every knee
happens on the device too: on the CPU it made the batches six times wider before the copy.

## Exact matches

`l2_loss`

The gradient of the root at 0 is infinite. Two outputs of one network on a crop with D4 symmetry, in the
first form of the equivariance penalty, matched exactly and made the gradient NaN.

## Residual isotropy

`training/isotropy.py`

Members trained at knees below the noise painted a grid along the pixel axes into faint light (2026-10-18).
NISP noise is resampled from 0.3 arcsec detector pixels onto the 0.1 arcsec grid and is correlated along the
axes; the low knees reward reproducing structure below the noise, so the network reported noise streaks as
light.

- Reference spectrum (2026-10-20): with one mean per ring, a steep but isotropic spectrum looked up to 50%
  anisotropic with a 4-fold pattern, because the bins of one ring have different radii. The expectation is
  therefore interpolated to the exact radius of every bin.
- Windows (2026-10-20): a 64 px window read round 128 px spectra as about 10% axis-heavy at periods of 32 to
  43 px. Long periods have 128 px windows.
- Scales: the first members (233 to 235) had the one scale of 64 px and 3 to 21 px (`LEGACY_SCALES`). The
  largest anisotropy left, 2.6 to 3.5 times on the axes in every member, was at 2 to 3 px. That band has
  about 400 times the gradient per unit of anisotropy (measured on member 235), so its weight in
  `DEFAULT_ISOTROPY_SCALES` is 0.003.
- Weight of 2 to 3 px in the recipes (measured 2026-12-21): `euclid_polish()`, `production()` and members 257,
  279, 285 and 291 use weight 1.0, not 0.003. In the finished networks the 2 to 3 px term then has 1.6 times
  (291) and 3.6 times (279) the gradient of the loss (median over 10 batches of 4 test crops). Every scale from
  3 to 48 px pushes at most 0.0002, against 0.06 for the loss, because its excess is below the tolerance. The
  effect of the weight on image quality is not measured.
- Tolerance 0.05 was not derived. It covers the scatter of the moving average and a bias of the reference of
  up to 3%. Members 263 (0.05) and 264 (0) were to compare it with 0 (2026-11-18), but their runs lost
  learning rate to the spike guard, so the comparison is not conclusive.

## Equivariance on real sky

`training/equivariance.py`

Averaging the eight orientations at inference gains 0.13 to 0.17 dB on synthetic scenes. On real tiles the
spread between orientations is 1.05 to 1.2 times the synthetic one, and 1.3 to 3 times in NISP above 100 e-.
The penalty asks for equivariance during training, on the sky that has no truth.

- Form (2026-11-22). The first form compared `f(x)` and `g^-1 f(g x)` in electrons with the loss of the
  member, from step 0. Both runs broke: members 266 and 267 reached 37 dB, their control 49.5 dB. The
  balanced loss is a geometric mean over bands and knees, so its gradient does not shrink with the gap: |g|
  stayed at 20 to 130, every step was clipped, and the supervised loss starved. Pixels at the sinh clip of
  the head were also identical in both branches, so saturating was a free way to satisfy the penalty. The
  mean square of the output before the head has neither problem (`FORM = "pre_head_mse"`).
- Mask (2026-11-25), from members 271 (weight 1) and 278 (weight 0.3) against their control 277. Under a
  large blank NISP patch on a very bright core the penalty left the patch empty in every band: a synthetic
  core with a blank disk of 7.5 px kept 0.83 of its light at a peak of 36k e- and none at 720k e-, the
  control 1.00 to 1.07. At the crop border the spread between orientations is about 8 times the interior,
  and the penalty left a rim of +0.03 e- on the outer 3 SR px. Both places are no longer charged. Member 279
  with the mask has no empty patch and is otherwise equal to 278. Members without a recorded mask ran
  unmasked.

## What selects the best checkpoint

`full_loss.FullLoss`, `settings.ScheduleSettings.checkpoint_metric`

Until 2026-12-21 the highest PSNR of the validation images marked the best checkpoint. The PSNR does not see
the penalties, and the real-sky term ramps in: the best checkpoint of member 279 by PSNR is from step 185k, before
its term started at 201k. The full loss counts every term at its final weight on fixed images, so it can compare a
checkpoint from before the ramp with one from after it.

Checked on 30 synthetic test fields and 48 real Q1 crops of EDF-F and EDF-S, with the weights of 279 (isotropy
0.5, equivariance 0.3). Parts include their weights, in units of 0.001; errors are delete-one jackknife over fields
and crops.

| Member 279 at step | Full loss | Accuracy | Isotropy | Equivariance | PSNR, dB |
|---|---|---|---|---|---|
| 100k | 29.6 ± 2.3 | 10.9 | 7.9 | 10.7 | 54.33 |
| 185k (best by PSNR) | 32.0 ± 2.4 | 11.0 | 8.6 | 12.4 | 54.34 |
| 250k | 21.0 ± 1.6 | 10.9 | 8.1 | 2.0 | 54.08 |
| 500k | 19.8 ± 1.4 | 11.1 | 8.2 | 0.6 | 53.91 |
| 900k | 19.7 ± 1.5 | 11.0 | 8.2 | 0.6 | 54.05 |

Step 900k is lower than step 185k by 12.3 ± 1.6, almost all of it equivariance; the PSNR prefers 185k by
0.30 ± 0.06 dB. Members 278 and 285 show the same drop where their terms start. Two limits:

- After the ramp the differences are small: 500k and 900k differ by 0.09 ± 0.15.
- Most of the isotropy part is noise of a finite set. It falls from 23 with 5 fields to 8 with 30, so it compares
  checkpoints on the same images only, and tells these apart no better than ± 0.8.

## The last validation

`checkpoints.RunCheckpoints.last`

A resume took the newest of the best checkpoints. A run whose score had not improved for a while lost all
steps since then at every time limit, its learning-rate halvings and gradient peaks were lost too, and the stream
of examples started from its beginning. `last/` holds the complete state of the last two validations that no guard
objected to. A spike goes back there as well: the best checkpoint can be far older than the spike.

The best checkpoints are saved first, `last/` last. A job killed in between resumes from the older `last/`,
because only that has the halvings and peaks of the guards, and repeats one window. The scores to beat there are
older than the best checkpoints, so these are scored again; `last/` records their steps to notice it.

## Checkpoints kept at the end

`Trainer.checkpoints.final`

Both save-best tracks stop when validation stops improving. A fine-tune stalled at step 55k of 300k and the
rest of it was lost, so the last state is saved in `final/` whatever its score.
