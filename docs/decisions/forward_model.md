# Decisions behind the forward model

The measurements and choices behind `euclid_polish/sky/observation/`, `euclid_polish/forward/` and
`euclid_polish/training/forward_onthefly.py`. How the model works is in
[../forward_model.md](../forward_model.md); constants that live in `config.py` are in
[config.md](config.md). "Poster galaxy" is the bright galaxy in MER tile 102160611.

## Noise texture: median of dithered exposures

`noise.dithered_unit_noise`, `noise.coverage_exposures`

MER combines the exposures with a per-pixel median. On the empty sky of 44 Q1 MER cutouts (measured
2026-10-28) the correlation of neighboring pixels is 0.205 in VIS and 0.80 in NISP.

| Four simulated exposures | VIS | NISP |
|---|---|---|
| Median (chosen) | 0.21 | 0.82 |
| Mean (the model before) | 0.24 | 0.86 |

With the number of exposures taken from the level of the scene, the simulated NISP correlation at lag 1, on
the diagonal and at lag 2 is 0.80 / 0.66 / 0.48, against 0.80 / 0.67 / 0.50 measured. VIS has 0.22 at lag 1,
against 0.205 measured. The measured Q1 levels give mostly 3 to 6 exposures, the counts in the inventory of
native frames.

## Depth of a field and pointing seams

`ObservationSimulatorConfig.noise_global_scale_*`, `noise_region_*`; `field_variations.DepthVariation`

- The common scale is kept to ±1%. The measured Q1 levels already carry the spread between fields: the
  standard deviation of the log level is 19% in VIS and 14 to 15% in NISP. The scale is the same in all
  bands, so a wide one adds spread and also raises the correlation between the VIS and NISP levels, from 0.30
  to 0.53 at ±20%. It only keeps scenes from sitting on the 294 values of the table, each of which is a median
  over thousands of pixels and good to well under 1%.
- Seams, measured on the 294 scene-sized Q1 noise cutouts (2026-09-19): a clean straight step is in 7 to 12%
  of the fields. Of 35 fields with a clean VIS seam one also had a clean J seam, and none shared its geometry.
  So each band draws its own, in 10% of the scenes.
- The steps have a median of 1.20, a 90th percentile of 1.36 and a maximum of 2.03, close to square roots of
  ratios of exposure counts: √(4/3) = 1.15, √(3/2) = 1.22, √2 = 1.41. Chosen: 1.10 to 1.45, deeper or
  shallower alike. The range before was a guess, 0.5 to 1.5.

## Bright stars

`bright_star_join_arcsec`, `nisp_psf_taper`, `off_field_min_peak_sigma`; `bright_stars.RECIPE_ON`

- Beyond about 7 arcsec the measured kernels are brighter than real stars: the VIS halo 3.5 times at 9 arcsec,
  NISP 2 times at 9 and 5 times at 14 arcsec. Both agree at 3 to 6 arcsec, so kernel and far field join at 4.5
  to 6.5 arcsec.
- The NISP kernels hold a flat pedestal of 7 to 9% of the flux between 10 and 26 arcsec; real H stars have
  about 0.9%.
- Off-field stars give a visible crossing in 12.4% of the fields (2000 simulated fields, 2026-11-27).
- Adopted as the recipe `on` on 2026-11-28: far field, NISP taper, off-field stars, trails, in-field stars down
  to VIS 9. It is not the training default: with it the share of blank pixels that a model leaves in the core
  of the poster galaxy rose from 1.8 to 8.8% at 200k steps.

## Blank pixels and NISP artifacts

`blank_pixels.py`, `nisp_artefacts.py`

- The rates of the releases `dr1` and `q1` were fitted to single-exposure regions of real mosaics on
  2026-11-22 (`output/holes_model`).
- That a model darkens the light around a bright single-band artifact was seen in the viewer on 2026-12-10. The
  masks and the artifact library of live training answer it.

## Brightness of a galaxy

`SkySimulatorConfig.vis_aperture`

The prior gives the flux of a galaxy in the MER aperture, whose radius is one FWHM. The total follows from the
blurred model in the same aperture. Until December 2026 that model had two errors, which partly cancel:

- The PSF was a Gaussian, so a point source had 1.067 times its aperture flux. The catalog fluxes of 863 Q1
  stars in apertures of 1, 2, 3 and 4 FWHM are 0.522 : 1 : 1.200 : 1.284, and 49 isolated stars on Q1 mosaics
  have 1.323 ± 0.005 within 3 arcsec. Two Gaussians of 0.363 and 0.806 FWHM, 49% of the light in the wide one,
  give 1.314.
- The aperture ended at the galaxy's stamp. A stamp smaller than the aperture, 41% of all, lost the light that
  the PSF carries over its edge, so its galaxy came out too bright: 2.05 times for a source of 0.05 arcsec in a
  stamp of 11 pixels.

`"star_growth"` corrects both. A galaxy of the active prior then changes by +22% (median). By half-light radius:
−31% below 0.04 arcsec, 0% at 0.04 to 0.06, +22% at 0.06 to 0.3, +18% above 0.7 arcsec (2747 drawn galaxies,
rendered from three donors; with the donors of the v8 test records the smallest change by −47%). Isolated
galaxies on Q1 mosaics have 1.55 ± 0.07, 1.48 ± 0.05 and 1.40 ± 0.04 times their aperture flux within 3 arcsec
at VIS 21 to 22, 22 to 23 and 23 to 24; the model has 1.74, 1.61 and 1.45 with the switch and 1.45, 1.34 and
1.20 without, all light counted. At 24 to 25 the mosaics give 1.04 ± 0.05, less than a point source has, so
there they do not decide.

## Size of a galaxy

`TNGSettings.halflight_radius`

The atlas counts the half-light radius of a donor from its first ring of pixels, one pixel too small. Discs with
a radius of 10, 30 and 80 pixels measure 9.0, 29.0 and 79.0. Every galaxy is therefore rendered too large, by 2%
for the median donor (48.9 pixels) and by 26% for the smallest (3.8). `"from_center"` adds the pixel.

## Positions of stars

`ObservationSimulatorConfig.star_positions`

A star on the nearest HR pixel is 0.019 arcsec from its position on average. Its target, a Gaussian of
0.066 arcsec, is then wrong by 40% of the peak (median over positions), its VIS observation by 15%. Splitting
the star between its four neighbors, the usual remedy, keeps the center but widens the star: the target is still
wrong by 19%. `"exact"` uses the weights that the Gaussian of the target turns into the Gaussian at the true
position. The error is 0.01% of the peak in the target, 0.8% in the VIS observation and 0.4% in NISP. A star
costs about 40 ms more, because each of its 100 pixels is convolved.

## Sources of the test

`ModelSetup.test_sources`, `io.holdout`

Training, validation and test scenes are drawn from the same 1140 TNG galaxies and the same 44 PSF clusters,
each time with new positions, sizes and rolls. `"held_out"` keeps 107 galaxies and 3 clusters (15, 22 and 40)
for the test. The held-out galaxies have the masses, rates and sizes of the others: Kolmogorov-Smirnov
p-values of 0.94, 0.20 and 0.23. They reach 180 instead of 299 native pixels, so the largest test galaxies come
from few donors: 20 can show a radius of 5 arcsec.

The held-out clusters lie among the others, 1.20, 1.00 and 0.74 degrees from the nearest one that training uses
(the median distance of neighbors is 0.96 degrees). Their VIS kernels differ from that neighbor by 0.16, 0.16 and
0.35 (sum of absolute differences, at unit sum) and from the median cluster by 0.24, 0.20 and 0.22. The test
therefore shows whether a network needs the exact kernels it was trained with, not how it does where the PSF is of
another kind. Choosing the clusters by a hash of their position instead of their number in the file would give
closer neighbors (0.68, 0.61 and 0.68 degrees), so the number stays, and the records hold the positions to compare.

## Two sets of defaults

`forward.RECIPES`, `ObservationSimulatorConfig`

The defaults of the class are not the training recipe. The oldest record sets were made with them, and old
seeds must give the same records again, so they stay and have the name `legacy`. The recipe of generation and
live training has the name `training` and holds its own values; `Config.TRAIN_*` are copies of them that no
library module reads.

## Whole fields, not crops

`OnTheFlyForward`

Convolving only a padded crop cuts the PSF wings of the stars outside the padding. In a benchmark on FASRC the
error reached 50 to 84% of the read noise, so the model always runs on the whole field and takes several crops
from the result.

## No silent Gaussian

`ObservationSimulator(gaussian_fallback=...)`

A band without a PSF used to get a Gaussian of its nominal width without a word. Missing PSF files then looked
like a working simulation. A missing band is now an error. The stand-in is still there for tests and for work
without the measured PSFs, but it has to be asked for: `gaussian_fallback=True` or `PSFModel.gaussian()`.
