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

## Noise of source light

`source_noise`, `instrument.SOURCE_NOISE_SLOPES`

Photon noise of a plain sum of the exposures gives a variance of 1 per electron. MER's RMS maps claim more: a
slope of 1.94 / 3.14 / 2.89 / 2.94 in VIS / Y / J / H over all light in 67 random DR1 Wide windows. The scatter
of the pixels was compared with that claim on 2026-12-21, in 78 DR1 windows and 47 Q1 pointings:

- A high-pass filter takes the noise of single pixels out of the image. Its variance on source light is divided
  by its variance on sky pixels of the same window and coverage, so the correlation of the pixels cancels.
- Structure of the galaxies also passes the filter. Only pixels are kept where the light bends little within the
  filter, judged in the other bands, and a term for the rest is fitted along with the slope. Ranges are 16 to
  84% over tiles.

| Smooth light, light 0.2 to 20 times the sky variance | VIS | Y | J | H |
|---|---|---|---|---|
| Windows, tiles | 6, 6 | 15, 12 | 12, 10 | 13, 10 |
| Slope of the scatter | 1.35 (1.1 to 1.5) | 1.8 (1.4 to 2.0) | 1.7 (1.3 to 2.0) | 1.7 (1.4 to 1.8) |
| Slope of the RMS maps, same pixels | 1.4 | 1.8 | 1.7 | 1.7 |
| Scatter over the prediction of `"mer_rms"` | 0.70 | 0.62 | 0.61 | 0.58 |

So the excess is real, and the maps are right about it to 15% where they can be tested. Their steeper slope over
all light comes from compact sources, where structure hides the noise. `"mer_rms"` applies that steeper slope to
all light and overstates the variance of smooth light by 1.4 to 1.7 times. `"smooth_light"` is the measured
scatter. The limit on the smoothness moves the VIS ratio from 0.59 to 0.91 and the NISP ones from 0.4 to 0.7.
Two galaxies hold half of the pixels.

## The pixel in the PSF

`lr_pixels`, `optics.contains_lr_pixel`

A Moffat star of 0.156" with the pixel in it comes out of the 2x2 sum 9.0% too wide and with 89% of its peak;
read at the pixel centers it is 0.3% too wide with 99.3% of its peak (H: 1.4% and 98%, against 0.01%
and 99.98%).

| Moffat width, 44 measured kernels at 4 positions | VIS | Y | J | H |
|---|---|---|---|---|
| Real stars (326, 236, 224, 229) | 0.170" | 0.470" | 0.474" | 0.488" |
| `"sum"` over real | 1.067 | 0.924 | 0.947 | 0.939 |
| `"center"` over real | 0.976 | 0.910 | 0.933 | 0.928 |

The kernels themselves have a ripple from pixel to pixel that the sum hides, and their cores are narrower than
real stars in NISP. Those errors belong to the kernels, and `"center"` does not repair them.

## Roll and warp of the kernels

`psf_warp_center`, `psf_negative_pixels`; `steady_psf.SteadyEnsemblePSF`, `PSF.signed`

Measured on 2026-12-21 with 8 kernels per band. The shift is that of the core under a Gaussian weight of 0.15",
over 40 draws; the light is the mean over 24 rolled kernels at a warp strength of up to 5.

| | Off | On |
|---|---|---|
| Shift of the VIS core per axis, strength up to 5 / 20 | 3.6 / 14.1 mas | 0.03 / 0.02 mas |
| Shift of the H core against the VIS core | 2.2 / 8.6 mas | 0.6 / 2.2 mas |
| VIS light within 3" / beyond 10" | 89.1 / 8.3% | 91.4 / 6.1% |
| Y light within 3" / beyond 10" | 84.6 / 12.1% | 86.9 / 9.8% |
| H light within 3" / beyond 10" | 84.4 / 11.9% | 85.6 / 10.7% |

A centroid without a weight moves by 6.0 and 24.1 mas in VIS. The bands have one displacement field, so the
constant that keeps the VIS core moves them all alike.

## Rates of detector defects

`defect_rates`, `defect_rates.MEASURED_DEFECTS`

Spikes per million sky pixels in DR1 mosaics by number of exposures, against simulated sky with the default
rates. Measured on 2026-12-21. NISP counts only spikes away from blank pixels, VIS counts all.

| Exposures | VIS real / simulated | Y | J | H |
|---|---|---|---|---|
| 1 or 2 | 5.53 / 32.7 | 13.3 / 15.0 | 6.75 / 14.3 | 4.36 / 15.2 |
| 3 or 4 | 1.64 / 41.1 | 4.82 / 16.4 | 4.16 / 15.2 | 2.97 / 13.8 |
| 5 or more | 0 / 47.9 | 0 / 16.4 | 0 / 17.5 | 0.08 / 16.0 |

Next to blank pixels real mosaics have more spikes. In NISP the model of blank pixels adds light there. In VIS it
only blanks the cores of bright stars, so the rate has to hold these spikes too; away from blank pixels VIS has
1.95 and 0.62 per million. The simulated ones lie anywhere, not beside blank pixels. None of 81543 bright VIS pixels at 3 or 4 exposures is dead, against 3 in ten
thousand simulated. Q1 has 1.8 VIS spikes and 4 dead of 97061 bright pixels.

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
- Galaxies get the same far field since 2026-12-26. Before, their light was scaled down by its share (1.7 / 2.8 /
  3.2 / 3.7% in VIS / Y / J / H) and not given back, because the halo of a small galaxy is below the noise. The
  halos of all pixels of a wide galaxy add up, so light wider than about 6 arcsec was too faint in the observation
  and right in the target. Fields are only 25 arcsec wide and 40% of the far field falls outside, so the scene is
  taken to go on at its median brightness. Over 64 drawn wide galaxies the crops are then 0.5 / 0.8 / 0.9 / 1.1%
  too faint, as without `bright_stars`. The rest is light that the kernel loses at the edge of the field.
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

The patch leaves out weights below 1e-5. For very bright stars that is not small: the target of a star of VIS 12
has false light of 1500 electrons per pixel up to 12 pixels around it, one of VIS 17 still 15, where the noise is 5.
With the far field or the trails of `bright_stars` a star therefore gets a wider patch, which leaves less than 2
electrons. Exact positions alone keep the narrow one, because networks were trained with it.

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
