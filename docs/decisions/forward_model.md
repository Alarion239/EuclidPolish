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
