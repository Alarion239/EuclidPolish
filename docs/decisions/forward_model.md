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
