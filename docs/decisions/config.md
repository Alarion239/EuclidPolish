# Decisions behind `config.py`

The history of the constants in `euclid_polish/config.py`. The file itself says what each constant means
now; this page keeps how it got its value. Member numbers refer to the model registry, job numbers to SLURM
on FASRC. "Poster galaxy" is the bright galaxy in MER tile 102160611.

## Star density, crop size and batch size

`DEFAULT_STAR_DENSITY_ARCMIN2`, `DEFAULT_HR_CROP_SIZE`, `DEFAULT_BATCH_SIZE`, `LENS_DENSITY_ARCMIN2`

All four were set back to the values of commit `5dece6f`, whose run climbed from 55 to 65 dB, for a direct
comparison with it.

- Star density had been raised to 10/arcmin², together with a 192 px crop, to put point sources into every
  crop. It is again the real density of the Wide Survey, 5000 per square degree.
- The HR crop had been enlarged from 96 to 192 px so that the 96 px LR side covers the ~69 px receptive field
  of WDSR-B. To be restored once the matched baseline is confirmed to climb again.
- The batch had been cut from 16 to 4 only to offset the 4x activation area of the 192 px crop. FASRC runs
  pass the batch explicitly, so the default affects local runs.
- Lens density 16.5/arcmin² gives about 3 lenses per 512 x 512 HR field, far above the observed ~1 per 100
  arcmin² (Collett 2015). It is there to give a training signal; 1e-2 is realistic.

## ePSF cleaning

`PSF_FLOOR_PERCENTILE`, `PSF_TAPER_*`

Kernels were once cut at their 90th percentile. The cut removed real stellar wings along with the noise floor,
so it was turned off, and the radial taper alone removes the square edge of the stamp.

## ePSF extraction recipe

`EXTRACTION_RECIPES`

The recipe `legacy` made the kernels of all networks up to December 2026. It stays the default, so that those
kernels can be made again.

## Stars per PSF cluster

`PSF_STARS_PER_CLUSTER`, `PSF_MIN_STARS_PER_CLUSTER`

Four times the earlier defaults (100 and 50 stars). Elastic warps give continuous PSF diversity during
training, so there is no need for many regional kernels: one quarter as many regions halve the stacking noise
of each kernel.

## PSF warp

`TRAIN_PSF_WARP_*`

The original POLISH forward model drew alpha ~ Uniform(0, 20) with sigma = 3 pixels for every generated pair.
The defaults took that until December 2026. They now draw up to 5, as in every production run since autumn 2026
and in the validation and test records in use. `TrainingRecipe.polish()` keeps the 20 of the original (and the
blackout of 0.2), and an `origin.json` that records neither reads as 20 and 0.2. That of a run on a data object
describes its observation under `data`, so there the missing settings say nothing and read as the defaults.

Measured on four VIS kernels, 100 warps each: up to 5, the core moves by 8 mas rms per axis against the
unwarped target and gets a median axis ratio of 0.95; up to 20 it moves by 28 mas and the ratio is 0.83.

## Blackout of saturated cores

`TRAIN_SATURATION_MASK_PROB`, `SATURATION_MASK_PROB_BRIGHT`, `SATURATION_MASK_RAMP_WELL_RATIOS`

- In the first inspected real field, none of the 8 brightest compact star candidates was blacked out. A
  minority (0.2) is therefore masked, instead of every core above the well.
- 2026-09-14, 172 real archive offset fields: sources up to ~6x our well were masked ~23% of the time, brighter
  ones 6 times out of 7. The probability therefore rises with log(peak/well) from 0.2 to 0.9.
- December 2026: the low end is 0.5, as in the production runs, so that training sees intact and dark cores
  equally often. The 23% of the archive fields above speak for 0.2. The value has no effect in those runs:
  blank pixels, on by default, replace the blackout.

## Saturation of extended light

`SATURATION_EXTENDED_WELL_FACTOR`

2026-09-25, Euclid's own mosaic of the nucleus of the poster galaxy: NISP pixels are kept at 3.4, 6.7 and 4.2
times the Y, J and H wells. Pixels estimated above about 4-8 times the well are blank, in irregular patches and
not in a box. The wells are the highest values that cores of real stars reach before MER blanks them, so they
do not apply to smooth galaxy light; galaxy-dominated sources saturate at 5 times the well.

## Detector wells

`STAR_SATURATION_WELL_E`

- VIS: McCracken+ (2025) give the onset of bleeding per readout, 51 kADU (40-61), and the 16-bit converter
  saturates at 65 535 ADU. With the gain of 3.48 e⁻/ADU that is 177 480 e⁻ per readout and 709 920 e⁻ for the
  stack of four. Comparing the per-readout value with stacked electrons would saturate stars ~1.5 mag too
  faint; the stacked value reproduces the known VIS limit of m_AB ≈ 17.8.
- NISP: effective levels of the 4 x 87.2 s stack, from `scripts/measure_star_saturation.py`.

## Blank pixels

`TRAIN_BLANK_PIXELS`

- 2026-11-22: the measured blanks (`dr1`, `q1`) replace the rectangular blackout in live training and record
  generation. Members trained before that date continue with `off`.
- 2026-12-03: `dr1_light` adds the unmasked persistence light beside the blanks and the per-band shift of the
  J, H and Y detector grids.
- 2026-12-06: `dr1_light2` refits that light, with a tenth of the faint halo and a quarter more bright neighbors,
  and becomes the default.

## Bright stars

`TRAIN_BRIGHT_STAR_FAR_FIELD`, `TRAIN_NISP_PSF_TAPER`, `TRAIN_OFF_FIELD_STARS`, `TRAIN_INFIELD_BRIGHT_STARS`,
`TRAIN_INFIELD_BRIGHT_MAG_MIN`, `TRAIN_BRIGHT_STAR_TRAILS`

All are off by default; the recipe `--bright-stars on` turns on the adopted set. The user adopted the NISP taper
with the far field on 2026-11-28, never without it, and on the same day chose the limit of VIS 9 for stars in
the field: they enter the starfull target as huge point sources, and VIS 9 is about one such star in 700 fields.

## Smooth extended light

`TRAIN_SMOOTH_LIGHT_*`

Dark holes appeared in the disks of big real galaxies. Generated scenes hold no smooth light on scales beyond a
few arcsec: no region above 3 sigma covers 1e4 LR pixels, against 0.3-0.7% of real DR1 sky, so the network
learned that smooth light is not real. Injection tests with member 285 (2026-12-07): a uniform pedestal of 3 sigma
loses ~35% on real sky and ~97% on white noise, and an exponential disk with r_e = 8" at 3 sigma loses 62%.

## Galaxy flux scaling

`TRAIN_GALAXY_FLUX_SCALE_PROB`, `TRAIN_GALAXY_FLUX_SCALE_RANGE`

Without it only saturated stars show bright cores beside blank pixels, and the network cut out the bright cores of
galaxies, the holes of the poster galaxy. Stars, noise and the other visits keep their calibrated distributions.

## Single-band NISP artifacts

`TRAIN_NISP_ARTEFACTS`

Since 2026-12-10 the viewer blanks every pixel above 5 sigma in one NISP band with nothing in the others, before
the model sees it. `real` trains on such artifacts, cut from 255 DR1 windows, with the same mask.

## VIS detector and zeropoint

`EXPOSURE_TIME_S`, `READ_NOISE_E`, `VIS_AB_ZP_E_PER_S`

- A nominal frame is commanded at 566 s; shutter motion leaves 560.52 s, the `EXPTIME` of calibrated frames. The
  observing sequence also takes two 89.52 s frames in dithers 1 and 2, 2422 s per pixel in total. They are not
  modeled: 0.04 mag in the background-limited regime.
- 4.5 e⁻ is the required ceiling of the read noise, not a typical value; the flight chains measure 2.17-4.06 e⁻.
- The zeropoint was 25.50 before. That is ~0.42 mag fainter and implies a gain of ~2.36 e⁻/ADU, which disagrees
  with the 3.48 e⁻/ADU used for saturation. 25.92 puts the synthetic flux, the conversion of real cutouts and the
  saturation well on the one Q1 calibration.
- `AB_ZP_UJY`: the physical flux scale was checked against the electrons in cutouts with
  `scripts/verify_star_photometry.py`.

## Asinh stretch

`STRETCH_SCALE_E`

Lowered from 1000 to 100 e⁻. At 1000 the stretched MAE hid the flux of sources by a factor of ~23 000: predicting zero
everywhere cost only ~6e-4, and the loss sat in the rare bright cores. At 100 the knee is a few times the noise floor,
the collapse costs ~6 times more, and the faint extended structure carries more of the loss.

## Gradient-spike guard

`GRAD_SPIKE_*`

- The ordinary norm before clipping is ~0.5. A single bad batch, such as a very bright star once the model has
  climbed, raised it to ~4e4 and threw the model into the background collapse: loss 0.004 to 6.5, PSNR 54 to 46 dB,
  with no recovery, although clipping limits the applied step.
- The guard first skipped the step. Skipping freezes a model that has already diverged, so it now restores the last
  checkpoint. After two restores it halves the learning rate; it used to abort.
- The first 2000 steps are free, because a fixed limit from step 0 skips the whole warmup. The damaging spikes come
  late, from about step 6000.
- The relative limit came with low-knee members (asinh knee 0.1-0.3 e⁻, a loss dominated by noise). Their ordinary
  windows peak at 15-40 and single batches at 50-190 while the loss still falls. With the flat limit of 50 this gave 9
  halvings and aborted members 200-202 (job 48927816). A real blow-up is still 100 times over any baseline.

## Learning-rate schedule

`LR_PEAK`, `LR_FINAL`, `LR_WARMUP_STEPS`

Warmup and cosine replaced a piecewise-constant schedule, 5e-4 with steps down at 50% and 80% of the run. The flat head
was too hot to settle: members stayed on the degenerate ~43.5 dB "skip-only" floor until the first step down.

## Plateau guard

`PLATEAU_*`

- Off by default since 2026-09-25. On the current data it fired only on ordinary validation noise at 63-66 dB: the L1
  members of 2026-09-20/21 repeated 71% extra steps in rollbacks, and four of them hit the time limit unfinished.
  `--plateau-lr-enabled 1` turns it on again.
- The relative threshold replaced an absolute 1e-4, calibrated on losses of ~0.006. At a converged loss of ~0.001 that
  is 10%, so real progress counted as a stall, and the rate was cut and raised in cycles (job 27315806).
- For the combined loss the plateau floor is ~6e-3 and drifts by ~1e-5 per evaluation, which must not count as progress.
- The collapse detector needs two evaluations in a row because of single noisy ones, such as a 51.9 dB dip between two
  evaluations at 53 dB.

## Non-negativity penalty

`NONNEG_SR_WEIGHT`

Surface brightness is never negative, but the network is free to output small negative values. With a weight of 1 the
training log showed a loss equal to the synthetic loss to 8 decimals, so the penalty was already near 0 and only
narrowed the solution space toward a smooth, blurry one. It is 0 since then. The `--nonneg-sr-weight` flag and the
console field were removed in `6b4778c`. A penalty makes negative pixels rare, not impossible: clamp the delivered
image for a guarantee.

## Prefetching

`TRAIN_PREFETCH_BATCHES`

`prefetch(AUTOTUNE)` uses TensorFlow's old autotuner. It doubles the buffer each time the consumer finds it empty, never
lowers it, and is capped by half the free memory of the node, not of the job. A run limited by the CPU forward model
drains it all the time, and after every validation or checkpoint pause it refills to a larger size. Host memory grew from
~22 to more than 32 GB in 1.8M steps, and member 218 was killed for it. Two batches keep the GPU as busy.

## Steps per call and device prefetch

`TRAIN_STEPS_PER_CALL`, `TRAIN_DEVICE_PREFETCH`

A Python loop per step, the handover from the dataset and the copy to the device left an A100 ~25% idle: 13.95 ms per step
live against 10.44 ms for the GPU alone. Depth 16, 8 knees, XLA, bf16, 16 CPUs:

| Hardware (job) | K = 8 | K = 16 | compiled step alone |
|---|---|---|---|
| 3g MIG slice, gpu_test (53200646) | 25.86 → 23.92 ms | 25.32 → 23.18 ms | 19.3 ms |
| A100 (53207097) | 17.84 → 14.84 ms | 16.99 → 14.23 ms | 10.5 ms |

50 steps per call are no better than 25. Of the rest, ~1.4 ms is the input pipeline and ~2.3 ms the loop inside the graph.
The whole step as one XLA function called from Python was slower with live input (25.1 against 23.2 ms, job 53302342),
because the Python loop holds the lock that the forward model needs.

## Checkpoint folder

`DEFAULT_CHECKPOINT_DIR`

Once the folder of the single model. Networks now live in numbered folders, so only its parent is used, for
`ensemble/` and `ensemble_registry.json`.

## TNG surface-brightness cut

`TNG_SB_TRUNCATE_MAG_ARCSEC2`

SKIRT frames carry light over their whole 160 kpc box. Without a cut every stamp fills the field in the noiseless target,
far below what Euclid can detect; the per-pixel 1 sigma of the VIS stack is ≈ 25.5 mag/arcsec². Since 2026-10-18 the cut is
one VIS-driven weight for all bands that rolls off over ±0.2 dex (`renderer.SB_CUT_ROLLOFF_DEX`), and the stamp ends in a
soft circular window around r(99.5%) + 4 px. Before, hard isophotes and square edges taught low-knee members to draw faint
straight lines.

## Noise texture

`NOISE_TEXTURE_JITTER_EXPOSURES`, `NOISE_TEXTURE_JITTER_WHITE_MAX`

2026-10-18, empty real sky (NEXUS, EDF-N): NISP has a lag-1 correlation of 0.77-0.79 and a plaid of 7-8.5% of the variance,
against 0.84-0.85 and 14-18% for the fixed model of four averaged exposures. At equal strength an unfamiliar (white)
texture doubled the faint-light dropouts of member 227 and cost 3.8 dB.

The gap came from the combination: MER takes the median of the exposures per pixel, and the model averaged them until noise
model v6. With the median, 2-6 exposures and no white part give NISP 0.74-0.86 (median 0.79; real Q1 0.80) and VIS
0.17-0.29 (median 0.22; real 0.205), with the old texture at the top end. The earlier range, 4-8 exposures and a white
part up to 0.15, would now center NISP at 0.72, whiter than the sky.

## Dead and hot pixels, streaks

`DEAD_PIXEL_FRACTION`, `HOT_PIXEL_FRACTION`, `STREAK_*`

3e-4 gives a few dozen dead pixels per 510 px band frame. Most hot pixels are found before stacking; the remaining fraction
comes from a comparison with real 256 x 256 tiles. The streaks have almost no residual brightness but less noise than their
surroundings, which fits interpolation over a masked cosmic ray, satellite, asteroid or persistence trail. They are modeled as
weak additive lines, with both signs because interpolation can overshoot or undershoot.

## TNG atlas: dust mask and donors

`TNGSettings.star_mask` (`EUCLID_POLISH_TNG_STAR_MASK`), `MAX_OUTSIDE_STAR_FRACTION`, `MIN_BOX_FACE_DISTANCE_KPC`, `SCATTER_GLOW_*`

- 2026-10-19: the star mask keeps dusty light only where a dust-free twin has light, plus a glow chosen by eye. 2026-10-20:
  the user turned it off; the dusty frames are used whole, and galaxies with a strong dust box are excluded as donors.
- The share of light outside the stars was bimodal on 2026-10-19: 338 of 342 galaxies below 0.5%, 4 at 3-36%. On 2026-10-20 the
  limit of 1% excluded 53 of 1054 galaxies. They are as massive, star-forming and large as the rest, but mostly stripped
  satellites with a subhalo mass below 10 times their stellar mass.
- 2026-10-20: two galaxies showed a straight edge, 229934 (16 kpc from x = 0, through its halo) and 580250 (0.7 kpc, through
  its disk), because the atlas did not unwrap particles across the periodic box. The limit excludes 21 of 1154 galaxies.

## FASRC cache

`Config.WebFetch`

ePSF files became multi-extension files (the mean and every cluster kernel), well over the general limit per file, so the PSF
path has its own. Four of them alone use ~1.5 GB of the cache budget.

## Grouped constants

`Config.Matching` and the other nested classes hold constants that once sat in the modules that use them. Catalog matching and
reuse of archive cutouts each had a position tolerance, with different values on purpose: 0.05" and 0.5".
