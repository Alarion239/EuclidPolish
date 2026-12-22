# Data preparation

How the training data of the Euclid networks is made: priors fitted to Euclid catalogs, scenes drawn from them,
observations of those scenes, and the files they are stored in. The steps need the full checkout and large
downloads. Most run on the cluster from the [console](console.md#pipeline-steps).

```mermaid
flowchart LR
  P1[Galaxy prior from Euclid catalogs] --> S
  P2[Star prior from Euclid catalogs] --> S
  T[TNG50-SKIRT galaxy images] --> S[SkySimulator: clean scene]
  P3[Measured PSFs] --> O
  P4[Noise levels of the mosaics] --> O
  S --> O[ObservationSimulator: what Euclid delivers] --> R[TFRecords] --> N[Training]
```

The order is: star catalog, cutouts, PSFs and rotation pools; TNG atlas, properties and radii; galaxy and star
priors (query, fit, review, activate); then the records.

## Photometry

Images are in electrons over the stack ([concepts](concepts.md#images-and-units)). Every conversion goes
through `euclid_polish/photometry.py`, which also handles MER catalog fluxes in µJy (`AB_ZP_UJY = 23.90`) and
SKIRT surface brightness in MJy/sr. The constants are in `euclid_polish/instrument.py`.

| Band | AB zeropoint (1 e⁻/s) | Stack exposure | Stack zeropoint | Full well of the stack |
|---|---|---|---|---|
| VIS | 25.92 | 560.52 s × 4 | 34.297 | 709,920 e⁻ |
| Y_E | 25.04 | 87.2 s × 4 | 31.396 | 7,798 e⁻ |
| J_E | 25.26 | 87.2 s × 4 | 31.616 | 4,571 e⁻ |
| H_E | 25.21 | 87.2 s × 4 | 31.566 | 9,550 e⁻ |

- The VIS zeropoint is the Q1 zeropoint in ADU plus the gain: 24.57 + 2.5·log10(3.48 e⁻/ADU)
  ([McCracken+ 2025](https://arxiv.org/abs/2503.15303)). Synthetic flux, the conversion of real cutouts and
  the full well share this calibration.
- 560.52 s is the effective VIS integration per frame, of 566 s commanded. The two short exposures of 89.52 s
  in the reference sequence are ignored.
- 87.2 s is the time NISP collects photons; 112 s is the planning time with the reset frame
  ([Jahnke+ 2024](https://arxiv.org/abs/2405.13493), Table 4).
- Archive mosaics are in ADU/s. The factor to electrons is `10^((stack zeropoint − MAGZERO) / 2.5)`, about
  7.6×10³ for VIS at `MAGZERO` 24.6. An image without `MAGZERO` is refused.

## Scenes

`SkySimulator.simulate_field` (`euclid_polish/sky/generation/sky_simulator.py`) renders a clean `(N, N, 4)`
scene on the 0.05″ grid. The production size is 510 HR pixels, 25.5″ on a side; the side is a multiple of 6. A
scene has three Poisson populations with uniform positions and a random stream each. Clustering is not
modeled.

| Population | Drawn from | Rendered as |
|---|---|---|
| Field galaxies | The activated Euclid galaxy prior | TNG50-SKIRT images, only ever made smaller, with empirical colors |
| Stars | The activated Euclid star prior | One HR pixel each, added by the forward model |
| Strong lenses | `Config.LENS_*` and the TNG atlas | lenstronomy: SIE with external shear, TNG deflector and source |

With a positive star density, generation stops without a star prior. The console also refuses to submit without
the galaxy prior; a direct call of `run_pipeline.py` without one uses the [fallback](#fallback-priors).

### Field galaxies

`JointGalaxyPopulationPrior` (`euclid_polish/sky/generation/cosmos_tng_prior.py`) reads
`data/population_comparison/calibrations/joint_galaxy_population_active.json`. For each galaxy:

1. **Size.** The circularized VIS Sérsic R_e, 0.03 to 10″, from the fitted radius law.
2. **Brightness.** The VIS magnitude in the MER aperture of 2 FWHM, 14 to 29, given the radius. The integral
   of the law sets the number of galaxies per area.
3. **Colors and star formation.** A quantile forest
   (`euclid_polish/sky/generation/priors/conditional_color_sfr.py`) picks a real Q1 galaxy of that magnitude
   and radius, with the measurement noise removed ([two ways](population_model.md)). It gives three NISP/VIS
   flux ratios and a star-formation rate. No redshift is drawn.
4. **Shape.** A TNG galaxy of the same rank in star formation, among those natively large enough.
5. **Rendering.** The image is rotated and reduced to R_e. Its VIS flux in the aperture, measured after
   smoothing with the drawn MER FWHM, is scaled to the drawn magnitude, the other bands to the drawn colors.

Galaxies centered up to 68 HR pixels outside the field are kept if their light reaches it. Every draw is
written to `sources_<split>.csv`. [Population model](population_model.md) has the fits.

### Stars

`EmpiricalStellarPrior` (`euclid_polish/sky/generation/stellar_sed.py`) reads `star_population_active.json`,
which is fitted to Euclid data alone. VIS magnitudes from 12 to 25 follow the straight part of the Q1 counts;
Gaia counts are only a comparison. Colors are resampled from Q1 point sources of similar magnitude and
deconvolved.

Scenes are stored without stars. Each field's stars are in the source table, and the forward model adds them.
Live training draws new stars on every visit, so its training split has none.

### Strong lenses

`euclid_polish/sky/generation/lens_population.py` draws a TNG deflector and source. The velocity dispersion
follows from the deflector's stellar mass through the Faber-Jackson relation, so `--lens-sigma-v-min-kms` and
`--lens-sigma-v-max-kms` have **no effect**; they exist so that recorded commands still parse. Redshifts and
geometry follow Collett (2015). The Einstein radius is between 0.10 and 3.5″. The light is rendered at its
redshift, with a surface-brightness limit of 28 mag/arcsec² in VIS, and then given empirical colors. The
density is a setting (System › Config, `--lens-density-arcmin2`).

### TNG galaxy images

`euclid_polish/tng/`

- `TNGAtlas` reads `data/tng_skirt/<id>/TNG<id>_O{1..5}_Euclid_{VIS,Y,J,H}.fits`: TNG50-SKIRT
  ([Baes+ 2024](https://arxiv.org/abs/2401.04224)), Euclid bands from
  [Kovačić+ 2025](https://arxiv.org/abs/2501.14408). A galaxy counts only when its `.done` marker and all 20
  images exist.
- **Excluded galaxies** (`Config.Tng`): more than 1% of the VIS light outside the stars in any orientation,
  which is the box of the dust simulation (`euclid_polish_lab/tng/box_light.py`), or a position within 113 kpc
  of a face of the simulation volume, which cuts the light along a straight edge
  (`euclid_polish/tng/box_face.py`).
- `TNGPropertyCatalog` reads star-formation rates, masses and sizes from
  `data/_tng_infographics/tng_properties.csv`, downloaded from the TNG API.
- `TNGRadiusManifest` holds the native half-light radius of every image. It is tied to the files of one
  machine; `run_pipeline.py` checks and repairs it before it starts.
- `TNGRenderer` converts MJy/sr on a 100 pc grid to electrons on the sky. Every image fades out in a soft
  circular window, because networks learn to draw straight lines from hard edges.

### Calibrate and activate the priors

The priors are fitted in the console, frozen as JSON and activated:

1. **Galaxies** (Synthetic › Galaxies): query the counts, sizes and FWHMs of Q1, fit, review, activate.
2. **Stars** (Synthetic › Stars): query Q1, and Gaia for comparison, fit, activate.
3. **TNG**: download the atlas, refresh the properties, measure the radii.

A generation job takes the galaxy and star densities from the active priors, whatever System › Config says.

**To try a fit before you activate it**, make a small set of records with it in a folder of their own. The script
refuses a galaxy fit that is not marked as active, so mark a copy. The active prior stays as it is:

```bash
python -c "import json, sys; json.dump({**json.load(open(sys.argv[1])), 'active': True}, open(sys.argv[2], 'w'))" \
    data/population_comparison/calibrations/euclid_galaxy_population_candidate.json trial_galaxies.json
```

Give `trial_galaxies.json` to `--joint-galaxy-population-file` of the [records command](#records), with
`--records-dir trial_records`. A star fit (`star_population_candidate.json`) needs no mark; take the density from
it too.

With `EUCLID_POLISH_CALIBRATION_RELEASE=dr1` the same fits run on DR1 and write to their own folder
(`scripts/run_dr1_population_calibration.py`).

### Fallback priors

- `PhzGalaxyPopulationPrior`: an empirical grid of redshift, magnitude and size, which `run_pipeline.py` uses
  when no galaxy prior is given ([details](phz_empirical_galaxy_prior.md)).
- `CosmosTngPrior` (`euclid_polish_lab/sky/generation/cosmos_f814w_prior.py`): COSMOS2025 galaxies with a
  conversion from F814W to VIS, used by the interactive menu and the `--cosmos-*` flags.

## PSFs

The Euclid PSF varies over the field of view, so each band has a `PSFSet` of regional kernels.

- **Files.** `data/euclid_psf/euclid_psf_{VIS,Y,J,H}.fits`, on the 0.05″ grid. HDU 0 is the mean kernel, HDUs 1
  to K are regions, with `RA`, `DEC`, `NSTARS` and `FWHM` in their headers.
- **Extraction.** `scripts/extract_all_band_psfs.py`. Stars that are good in all four bands are grouped by
  position, about 400 per group, so region *i* is the same place in every band. Kernels are built with
  `FastEPSFBuilder`, a faster version of the photutils `EPSFBuilder` with the same result
  ([Anderson & King 2000](https://ui.adsabs.harvard.edu/abs/2000PASP..112.1360A)). Saturated cores are
  rejected. A job that hits its time limit resumes.
- **Extraction recipe.** `--recipe legacy`, the default, does not smooth the kernel between iterations and
  divides every cutout by its sum. The NISP kernels then have a checkerboard of 22% of their peak and are 6 to 9%
  narrower than real stars, and in every band 6 to 10% of the light lies beyond 5.5″, where a bright star has 1.3
  to 2.8%. `--recipe corrected` smooths NISP with the `quadratic` kernel of photutils, subtracts a sky measured
  between 16 and 24″ (minus the star's own halo there) and masks neighbors. The header of the file says so
  (`SMOOTHK`, `LOCALSKY`). The script does not replace kernels of another recipe unless `--overwrite` is
  given: write them to a folder of their own with `--psf-dir`.
- **The wings of the `corrected` recipe.** Use them `as_measured`. One region of Q1 was built from 1200 stars with
  18 < VIS < 19. The table has its light beyond a radius over that of the halo of bright stars; the check allows 0.75
  to 1.25:

  | | VIS | Y | J | H |
  |---|---|---|---|---|
  | Beyond 5.5″ | 1.03 | 0.88 | 0.84 | 0.84 |
  | Beyond 10″ | 0.84 | 0.85 | 0.82 | 0.84 |
  | Beyond 10″, before the level was set | 0.47 | 0.71 | 0.68 | 0.68 |
  | Beyond 10″, with `halo_matched` | 0.76 | 0.54 | 0.52 | 0.58 |

  The builder clips outliers, which takes a few 1e-9 of the flux from every far pixel. The recipe therefore sets the
  level of the finished kernel in the 16 to 24″ ring in which the sky of the stars is measured (`SKYLEVEL` in the
  header). The stack of the same stars, made without the builder, is 20 to 33% fainter than the NISP halo law at 3 to
  5.5″, so `halo_matched`, which fits the law, takes real light from these kernels.
- **Which stars.** About 1200 per region with 18 < VIS < 19. With 400 stars the wings of Y miss the check. Fainter
  stars (18 to 19.6) without any catalog flag leave only 0.35 to 0.57 of the light beyond 5.5″: their sky is harder
  to measure. Most stars of VIS 18 to 19 have the flag bits 2, 128 or 256 of `det_quality_flag`.
- **Loading.** A taper takes each kernel to zero between 0.82 and 0.98 of its half side, then the sum is set
  to 1.
- **Wings of existing kernels.** `--psf-wings halo_matched` of `run_pipeline.py` subtracts the flat pedestal of
  each kernel when it is loaded, and records it in the provenance (`psf_wings`). Live training reads the pools, so
  they must be built with `pregenerate_psf_rotations.py --wings halo_matched --out-dir <folder>`. The width and
  the checkerboard stay as they are. The default is `as_measured`.
- **Check.** `scripts/check_psf_kernels.py --psf-dir <folder> --stars <held-out stars>` compares the width, the
  ripple and the wings of a set with real stars, and fails with the reasons.
- **A missing band is an error.** `run_pipeline.py --allow-gaussian-psf` uses a Gaussian of the nominal width
  instead and records it in the provenance (`psf_kinds`).
- **Rotation pools.** `scripts/pregenerate_psf_rotations.py` writes `euclid_psf_rotpool_<BAND>.fits`: each
  regional kernel and 12 random rolls of it. Live training draws from a subset of the regions
  (`--psf-subset`), chosen by the seed of the network, so a run that is continued needs [the same
  `--base-seed`](production_training.md#the-recipe). Without pools it stops, unless
  `EUCLID_POLISH_ALLOW_PSF_FALLBACK=1`; `--psf-dir` names their folder. Extracting the PSFs again deletes the
  pools, so rebuild them. A roll sets negative pixels to zero; `--keep-negative-pixels` keeps them, and
  kernels with corrected wings always do. The header of a pool says both (`WINGS`, `SIGNED`) and names the
  kernels it was built from (`KERNELS`). Live training refuses a pool that does not fit its settings, and the
  script does not replace a pool of another kind unless `--overwrite` is given.

## Observation

`ObservationSimulator` turns a scene into the four mosaics. [Forward model](forward_model.md) describes the
stages, the [noise](forward_model.md#noise) and the [artifacts](forward_model.md#detector-artifacts).

The noise levels are measured on Euclid's own noise maps. To measure them again, run
`scripts/download_mer_noise_levels.py` with `plan`, `acquire` (it resumes) and `finalize`, commit the JSON and
change `NOISE_MODEL` in `euclid_polish/sky/observation/noise.py` and its copy `Config.NOISE_MODEL`, which
`tests/test_config_homes.py` keeps equal to it.

## Records

```bash
STARS=data/population_comparison/calibrations/star_population_active.json
DENSITY=$(python -c "import json, sys; print(json.load(open(sys.argv[1]))['population']['density_arcmin2'])" "$STARS")
python scripts/run_pipeline.py --skip-train --gen-workers 8 --image-size 510 \
    --ntrain 64 --nvalid 16 --ntest 16 --blank-pixels dr1 \
    --joint-galaxy-population-file data/population_comparison/calibrations/joint_galaxy_population_active.json \
    --star-prior-file "$STARS" --star-density-arcmin2 "$DENSITY"
```

These records fit [the recipe](production_training.md#the-recipe) of EuclidPOLISH, which stops on others:

- `--blank-pixels dr1`. The default is `dr1_light2`, which is also that of the training script.
- `--star-density-arcmin2` with the density of the star prior. Live training takes it from the prior, but this
  script does not: its default is 1.39 per arcmin².

The cluster step `synthetic_generate` runs the same script with 6400, 100 and 100 fields. It takes both densities
from the active priors; choose `dr1` in its field `blank_pixels`. The run needs the active priors, the TNG atlas,
its properties and radii, and the PSFs.

| File in `data/images/records_v2/` | Contents |
|---|---|
| `clean_<split>.tfrecord` | The scene without stars, `(510, 510, 4)` at 0.05″ |
| `hr_<split>.tfrecord` | The target: the scene with its stars |
| `dirty_<split>.tfrecord` | The observation, `(255, 255, 4)` at 0.10″ |
| `sources_<split>.csv` | One row per galaxy, lens and star, with every draw |

The splits are `train`, `validate` and `test`. Values are float32 electrons and can be negative. The fields of
an example are defined in `euclid_polish/image/tfio.py`.

- **Repeatable.** The seed is recorded. The same seed, sizes and `--gen-workers` give the same images.
- **Resumable.** A run that was stopped keeps its complete records and makes only the missing ones.
  A run with other settings, other PSF kernels or other held-out clusters than those of the records it finds,
  finished or not, stops before it changes a file and names the difference; make these splits again, or use
  their settings. Records that do not name their kernels are kept, and a line says so.
- `--onthefly-train` writes only the clean scenes of the training split, for live training.
- `--regenerate-splits validate,test` makes these splits again, `--force` all of them. Otherwise complete
  splits are kept.
- `--blank-pixels`, `--bright-stars` and the
  [corrections](forward_model.md#corrections-that-are-off-by-default) choose the recipe of the observation, as in
  training.
- `--test-sources held_out` keeps a tenth of the TNG galaxies and of the PSF clusters for the test split; the
  other splits never show them. The side of a galaxy follows from its subhalo id, that of a cluster from its
  position in the PSF file (`euclid_polish/io/holdout.py`). Make all splits and train with the same value.
  The records say where on the sky the held-out clusters lie. Live training stops if the rotation pools it
  reads hold out other places than the validation or the test records, or say no places: build older pools
  again with `scripts/pregenerate_psf_rotations.py`.
- `--vis-aperture star_growth` and `--tng-halflight-radius from_center` correct the brightness and the size of
  the galaxies. Both are off by default, see [the decisions](decisions/forward_model.md#brightness-of-a-galaxy).

The file next to each record file (`<id>.skytfrecordartifact.json`) holds every setting of its scenes
and of its observation. Copy it with the records: live training stops if records with an id have no
description. It compares the observation, the PSF kernels and the stars of `dirty_validate` with its own, and
the scenes of `clean_train` with those of `dirty_validate`. It names each setting that differs and stops,
unless `--allow-observation-mismatch` is given. Settings that only make training images more varied are left
out; [the forward model](forward_model.md#how-to-turn-them-on) lists what else may differ. Records made before
22 December 2026 do not have the settings in their description: their differences are printed and training
goes on, except for the corrections of the galaxies and of the observation, which such records do not have.
Another noise model stops training in either case.
