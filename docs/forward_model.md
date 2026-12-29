# Forward model

The forward model turns a clean scene into what Euclid's merged mosaics show. The
input is `(H, W, 4)` float32 electrons on a 0.05" grid, bands VIS, Y, J, H, with the
stars on an optional separate plane. The output is the observation, `(H/2, W/2, 4)`
electrons at 0.10", and the clean target (scene plus stars) at 0.05".

This page first shows how to use it, then describes its stages one by one.

## Using it

There are two models with one call, `observe(scene, stars=None, rng=None)`. It returns an
`Observation` with the images `lr` and `truth`. Both models work without TensorFlow.

`EuclidForwardModel` is the simulator of this page with a named recipe:

```python
import euclid_polish as ep

scene, stars = ep.SersicScenes(size=256).draw_with_stars(rng=0)  # or an ep.Image of your own

psf = ep.PSFModel.gaussian()                                  # without it: the measured PSFs, as in training
forward = ep.EuclidForwardModel(psf)
forward = ep.EuclidForwardModel(psf, recipe="clean")          # PSF and pixels only
forward = ep.EuclidForwardModel(psf, blank_pixels="q1")       # the recipe with one setting changed
observation = forward.observe(scene, stars=stars, rng=1)      # observation.lr, observation.truth
```

With PSFs of your own, pass `{"VIS": "vis_psf.fits", "Y_E": ...}`, one per band. A scene made of
arrays is `ep.Image(pixels, 0.05, ep.EUCLID.band_names, is_clean=True)`.

| Recipe | Contents |
|---|---|
| `training` | What generation and live training use: one warped PSF per scene, the blank pixels of DR1 |
| `legacy` | The defaults of `ObservationSimulatorConfig`: no warp, rectangles over saturated sources |
| `clean` | No noise, no artifacts, no saturation |

A `PSFModel`, such as `PSFModel.gaussian()`, keeps its own warp, here none. Pass a dict of PSFs to get the
warp of the recipe. The `repr` of the model shows which one it has.

With `EuclidForwardModel(star_positions="exact")` the star plane must hold every star at its exact position too:
draw it with `SersicScenes(star_positions="exact")`. A plane of your own says how it was drawn in
`scene.metadata["star_positions"]`. If plane and model differ, `observe` raises an error.

The values are in `euclid_polish.forward.RECIPES`; `observation_config(recipe, **changes)`
of the same package gives the settings without a model.

`ForwardModel` is made of parts and works for any `Instrument`, with any number of bands:

```python
forward = ep.ForwardModel(
    psf={"VIS": ep.PSF.gaussian(0.16, pixel_scale=0.05), "Y_E": ep.PSF.gaussian(0.40, pixel_scale=0.05),
         "J_E": ep.PSF.gaussian(0.45, pixel_scale=0.05), "H_E": ep.PSF.gaussian(0.48, pixel_scale=0.05)},
    noise=ep.noise.PoissonGaussianNoise(),
    artifacts=[ep.artifacts.CosmicRays(rate=1e-4), ep.artifacts.SaturationMask(level_e=2e5)],
    instrument=ep.EUCLID,                                     # the default; or an Instrument of your own
)
```

It draws the PSF, convolves, sums pixels, adds the noise, then applies the artifacts in
list order. PSF, noise and artifacts each have their own child of the generator.

### Your own noise or artifact

Subclass `ep.noise.NoiseModel` or `ep.artifacts.Artifact`. Both have two steps: `draw` makes
the random choices of a scene, `apply` uses them.

```python
from dataclasses import dataclass

@dataclass(frozen=True)
class Banding(ep.artifacts.Artifact):
    """Rows with an offset."""

    sigma_e: float
    prob: float = 1.0

    def draw(self, context, rng):
        return rng.normal(0.0, self.sigma_e, context.lr.shape[0])

    def apply(self, lr, drawn):
        return lr + drawn[:, None, None]
```

- `context` is what an artifact may look at: `lr`, the noiseless `signal`, the
  `instrument` and `noise_sigma_e`, the measured pixel scatter per band.
- `prob` is the share of the scenes that have the artifact. The model draws it, not the
  artifact.
- A pixel without data is 0, as in the mosaics. There is no separate mask. Parts that
  add charge belong before parts that remove data.

The Euclid model takes the same parts: `EuclidForwardModel(noise=..., extra_artifacts=[...])`,
or `noise_model=` and `extra_artifacts=` of `ObservationSimulator`. A noise model replaces
stage 5 and draws from its own stream; without the draws of stage 5 the later ones move up.
Extra artifacts come after stage 9 and change no other draw.

## Stages

`ObservationSimulator.process` runs stages 1 to 9. Live training (`OnTheFlyForward.crops`)
changes the scene first (L1 to L4), calls `process`, then runs L5 and L6.

"When" names the setting that turns a stage on; a stage without one always runs.

| | Stage | What it does | When | Module |
|---|---|---|---|---|
| L1 | Galaxy blur | Gaussian smoothing of the galaxies, same width in every band | `galaxy_blur_prob` | `euclid_polish/training/forward_onthefly.py` |
| L2 | Flux scale | Multiplies the galaxies by one factor | `galaxy_flux_scale_prob` | `euclid_polish/training/forward_onthefly.py` |
| L3 | Smooth light | Adds a piece of one large Sersic galaxy | `smooth_light_prob` | `euclid_polish/training/smooth_light.py` |
| L4 | Stars | Deposits a new set of stars on the star plane, then those brighter than the stellar law | `inject_stars`, `infield_bright_stars`; `star_positions` says whether they keep their position between the pixels | `euclid_polish/sky/generation/scene_stars.py` |
| 1 | PSF | Takes one kernel per band for the whole scene, rolls it, warps it | `randomize_psf` (else the mean kernel) | `euclid_polish/psf/model.py`, `euclid_polish/psf/core.py`, `euclid_polish/sky/observation/steady_psf.py` |
| 2 | Convolution | FFT for the scene, direct stamping for stars in and around the field | | `euclid_polish/sky/observation/optics.py`, `euclid_polish/psf/fast_ops.py` |
| 3 | LR pixels | Sums 2x2 pixels, or reads the center of each LR pixel | `lr_pixels` (`"sum"` or `"center"`) | `euclid_polish/sky/observation/optics.py` |
| 4 | Far field | Halo and spikes of stars and galaxies beyond the kernel stamp. The result so far is the noise-free *trigger* | `bright_star_far_field`, `off_field_stars` | `euclid_polish/sky/observation/bright_star_light.py`, with `far_field.py` and `off_field_stars.py` beside it |
| 5 | Noise | Median of dithered exposures, scaled by the sky level and the photon noise | `add_noise` | `euclid_polish/sky/observation/noise.py` |
| 6 | Detector artifacts | Cosmic rays, hot pixels, streaks, dead pixels | `add_artifacts`, with noise | `euclid_polish/sky/observation/artifacts.py` |
| 7 | Distant-star wings | A straight wing of a star far outside the field | `add_distant_star_wings`, stage 6 on, `off_field_stars` off | `euclid_polish/sky/observation/field_variations.py` |
| 8a | Saturation blackout | Zeroes rectangles where the trigger passes the well | `add_saturation`, no `blank_pixels` | `euclid_polish/sky/observation/saturation.py` |
| 8b | Blank pixels | Zeroes what every exposure lost (star cores, persistence, cosmic rays); adds persistence light | `blank_pixels` | `euclid_polish/sky/observation/blank_pixels.py` |
| 9 | Trails | Zeroes the bleed and persistence trails of bright stars | `bright_star_trails` and 8b | `euclid_polish/sky/observation/bright_star_trails.py` |
| L5 | NISP artifacts | Pastes real single-band artifacts, masks them as the viewer does, or both | `nisp_artefacts_mode` | `euclid_polish/sky/observation/nisp_artefacts.py` |
| L6 | Target and crops | Blurs the target, cuts aligned crops | | `euclid_polish/training/target_blur.py`, `euclid_polish/training/forward_onthefly.py` |

Stages 1 to 7 run band by band, in the order VIS, Y, J, H. Stages 8 and 9 run on the
four bands together. A source saturates on the trigger, so a cosmic ray cannot black
out a star-sized patch.

## Details of the Euclid stages

### PSF

One draw per scene holds for all bands, because they see the same pointing: a region of the field of view, with
probability proportional to its number of stars, and a smooth random warp, as in POLISH. The strength of the
warp is uniform between 0 and `psf_warp_alpha_max`. Only the observation is warped, never the target.

The warp also moves the sources against the target. `psf_warp_center="core"` adds one constant to the
displacement field, the same in all bands, so that the VIS core stays in place. Negative pixels of a kernel are
clipped after the roll and after the warp; `psf_negative_pixels="keep"` leaves them. Kernels with corrected
wings always keep them, and the recorded setting then says `"keep"`. The core can be kept in place up to
`psf_warp_alpha_max=20`; a stronger warp can fold it.

### LR pixels

The measured PSFs come from stars in the mosaics, so they already contain the 0.1" pixel. Summing 2x2 pixels of
0.05" (`lr_pixels="sum"`, the default) applies it a second time. `"center"` reads the convolved scene at the
center of every LR pixel instead, with a cubic spline, and multiplies by 4. For a star on an HR pixel the peak
is then right to 0.7%. With `star_positions="exact"` it depends on where in the LR pixel the star lies: for an
ePSF of 0.153" (FWHM), the sharpest one tested, it is 0.965 to 1.008 of the true one, 0.994 in the mean, and
lowest at the center of an LR pixel; the width is at most 1.3% too large. For the same stars `"sum"` gives 0.84
to 0.92. A kernel without the pixel
(`contains_pixel=False`, as `PSF.gaussian` makes) is summed either way, and the simulator logs which bands are. A
kernel that does not say (`contains_pixel=None`) is refused. The setting belongs together with
[rebuilt kernels](#which-ones-belong-together).

### Noise

`euclid_polish/sky/observation/noise.py` imitates the merged mosaics, not the readout of a detector:

```
observed = signal + sqrt(sky_rms² + slope · max(signal, 0)) · depth · U
```

- `sky_rms` is one row per scene of `euclid_polish/sky/observation/mer_noise_levels.json`: the levels of the
  four bands in Euclid's own noise maps, at 294 positions of Q1.
- `slope` is the variance per electron of source light: 1 with `source_noise="photon"`, the default. The
  measured slopes `"mer_rms"` and `"smooth_light"` are `SOURCE_NOISE_SLOPES` of `euclid_polish/instrument.py`
  times `(sky_rms / mer_rms_e)²`.
- `U` is noise of unit size with the texture of the mosaics. White noise is made for every exposure on the
  detector grid (0.10" in VIS, 0.30" in NISP), shifted by a dither, resampled bilinearly and combined with the
  median, as the Euclid pipeline does. Neighboring NISP pixels are therefore strongly correlated. A scene of
  typical depth has four exposures, a deeper one more.
- `depth` is 1% of scatter between fields and, in one field of ten, a seam where one pointing ends.

`NOISE_MODEL` in `euclid_polish/sky/observation/noise.py` names this model. Records carry the name, and
training refuses records of another model. `Config.NOISE_MODEL` is a copy that no library module reads;
`tests/test_config_homes.py` keeps it equal to the name here.

### Detector artifacts

`euclid_polish/sky/observation/artifacts.py`: what is left in the mosaics after Euclid's own rejection.

| Artifact | How many | Light |
|---|---|---|
| Cosmic rays | 5 per s and cm², times the share that survives in the mosaic (0.002 in VIS, 0.015 in NISP) | Tracks of 3 px mean length, exponential charge |
| Hot pixels | 5 per million pixels, new in every frame | Exponential charge of 10⁴ e⁻ mean |
| Faint streaks | 4 per million pixels | 0.3 to 0.8 times the noise, either sign |
| Dead pixels | 3 per ten thousand pixels | Replaced by faint noise, after all others |
| Wing of a distant star | One scene in five | A straight spike across the field |

A NISP charge is divided by the ratio of detector to mosaic pixel area.

`defect_rates="measured"` replaces the rates of cosmic rays, hot and dead pixels by those of DR1 mosaics with as
many exposures (`euclid_polish/sky/observation/defect_rates.py`).

### Saturation and blank pixels

Euclid's mosaics show no clipped cores. Pixels that no exposure measured are 0.

- **Blank pixels** (`blank_pixels`, the default) blanks what every exposure lost: the cores of saturated stars,
  persistence, cosmic rays and bad pixels, at the rates measured in the given release.
- **Blackout** (`blank_pixels="off"`) is the older model. A source above full well loses its core with the
  probability `saturation_mask_prob`, which rises to 0.9 at 20 times the well. Stars lose rectangles; a galaxy
  loses only the pixels above five times the well. Without a star plane every source counts as a star.

## Corrections that are off by default

The defaults repeat the training data of existing models. Each setting below corrects one measured error of the
simulation. All are off by default, and no network has been trained with them yet, so their effect on the
results is not known. That is why `TrainingRecipe.euclid_polish()` leaves them off too. The measurements are in
[decisions/forward_model.md](decisions/forward_model.md) and
[data_preparation.md](data_preparation.md#psfs).

| Setting | Off | On | What it corrects, as measured |
|---|---|---|---|
| `lr_pixels` | `"sum"` | `"center"` | The LR pixel is applied twice: VIS stars are 7 to 9% too wide and their peak is 11% too low |
| `psf_wings` | `"as_measured"` | `"halo_matched"` | A flat pedestal under the kernels: 5.6 / 8.8 / 8.7 / 9.3% of the light (VIS / Y / J / H) lies beyond 5.5", with the setting 1.1 / 2.1 / 2.2 / 2.3%, in real stars 1.3 / 2.2 / 2.5 / 2.8% |
| `psf_negative_pixels` | `"clip"` | `"keep"` | Clipping the wing noise in the roll and the warp makes a halo: 6.9 / 10.1 / 9.1 / 9.9% of the light then lies beyond 5.5", without it 5.5 / 8.7 / 8.5 / 9.2%. `halo_matched` turns it on |
| `psf_warp_center` | `"free"` | `"core"` | The warp moves the VIS core by 3.6 mas per axis at a strength of up to 5 and by 14 mas at 20; with the setting by 0.03 mas or less |
| `source_noise` | `"photon"` | `"smooth_light"`, `"mer_rms"` | Too little noise on bright pixels: the variance per electron is 1, in smooth light of real mosaics 1.35 / 1.8 / 1.7 / 1.7 |
| `defect_rates` | `"nominal"` | `"measured"` | Too many VIS spikes: 41 per million pixels at 3 or 4 exposures, now 2.0, in DR1 1.6. In Y / J / H 16 / 15 / 14, now 5.3 / 4.4 / 4.0, in DR1 4.8 / 4.2 / 3.0 |
| `star_positions` | `"nearest_pixel"` | `"exact"` | A star on the nearest pixel: its target is wrong by 40% of the peak, now below 0.01%, and its VIS observation by 15%, now 0.8% |
| `vis_aperture` | `"gaussian_in_stamp"` | `"star_growth"` | The total flux of a galaxy is 22% too low in the median, and too high for the smallest ones |
| `TNGSettings.halflight_radius` | `"from_first_ring"` | `"from_center"` | Galaxies are rendered 2% too large in the median, the smallest by 26% |
| `test_sources` | `"shared"` | `"held_out"` | The test shows the galaxies and PSF clusters of the training; now 107 of 1140 galaxies and 3 of 44 clusters are kept for it |

`bright_stars` ([its recipe](decisions/forward_model.md#bright-stars)) is off by default too. With
`star_positions="exact"` its far field and its trails need the list of the stars next to the star plane.
Training and `run_pipeline.py` give it; `EuclidForwardModel` raises an error. Its NISP taper removes the same
light as `psf_wings`, so use only one of the two.

### Which ones belong together

- **The PSF.** Use `lr_pixels="center"`, `psf_negative_pixels="keep"` and `psf_warp_center="core"` together, with
  kernels that were built again with the recipe `corrected` from about 1200 stars per region, and their wings
  `as_measured`. `psf_wings="halo_matched"` is for the kernels of today, which hold the pedestal; from the new ones it
  [takes real light](data_preparation.md#psfs). The kernels of today have cores that are
  too narrow, and the sum hides it: with `"center"` VIS stars come out 2.4% too narrow, and NISP stars, already
  5 to 8% too narrow, lose another 1%.
- **The noise.** `source_noise="smooth_light"` is what real pixels support. `"mer_rms"`, with 1.94 / 3.14 /
  2.89 / 2.94 per electron, overstates the variance of smooth light by 1.4 to 1.7 times.
- **The rest.** `defect_rates`, `star_positions`, `vis_aperture` and `halflight_radius` each stand alone. The
  evidence for `vis_aperture` is good for stars and moderate for galaxies. Exact positions make a field with
  five stars about 0.2 s slower.
- **The test.** `test_sources="held_out"` changes no pixel model. Use it for record sets that are to measure how
  well a network does on sources it has not seen.

### How to turn them on

The flags of `scripts/run_pipeline.py` and `scripts/train_ensemble.py` have the names of the settings
(`--lr-pixels center`). `--vis-aperture` and `--tng-halflight-radius` belong to the scenes, so only generation
has them. Live training also needs rotation pools that fit, in a folder of their own:

```
python scripts/pregenerate_psf_rotations.py --wings halo_matched --out-dir <folder>
python scripts/train_ensemble.py --psf-dir <folder> --psf-wings halo_matched ...
```

- Record files describe every setting, and so does `origin.json`. A setting that is missing there was off. A
  member that `--mode continue` goes on with keeps the settings of its `origin.json` without naming them.
- `--scored-knees one_below_floor` belongs to the loss, not to the observation
  ([training](training.md#all-settings)). It is off by default as well.
- Live training compares its observation with that of the validation records, setting by setting, and stops if one
  differs. It also stops if its rotation pool has other wings or was clipped although negative pixels stay.
- It compares the measured kernels too, by a fingerprint (part of the SHA-256) of the ePSF file of each band.
  Records, rotation pools and `origin.json` keep it as `psf_kernels`. If the records or the pools are older and
  have none, a line says that the kernels were not compared.
- All settings of the scenes in `clean_train` have to be those of `dirty_validate`, except `image_size`, as
  training cuts crops, and the stars. Live training draws its own stars, so the star prior of the run and its
  bright stars are compared with `dirty_validate` instead. If one of the two files is older than 22 December
  2026, only the corrections of the galaxies are compared.
- With `test_sources="held_out"` the kernels of the training have to hold out the clusters of the validation
  records and, if they are there, of the test records.
- `--allow-observation-mismatch` prints these differences and trains anyway, except for the sources and clusters
  that are held out.
- A generation that is resumed compares its scenes, its observation, its kernels and its held-out clusters with
  the files it finds, and stops before it changes one. `--regenerate-splits` makes the split again.
- `defect_rates="measured"` draws from the same stream, but fewer defects take fewer numbers, so later draws of
  the field change. The other corrections of the observation add no draw.
- `psf_warp_center="core"` allows `psf_warp_alpha_max` up to 20. It is made for cores as sharp as those of VIS
  (0.16"). In a test with Gaussians it stopped with an error in 0.3% of the draws at a width of 0.45" and a
  strength of 20, and in none at 0.3" or less.

## Order of the random draws

This order is a contract. An old seed must give the old pixels: generation resumes
shard by shard, and runs are compared on the same fields. One generator serves a
whole call. Indented lines are drawn only if the line above them asks for it.

Live training, before `process`:

1. Galaxy blur: whether, width.
2. Flux scale: whether, factor.
3. Smooth light: whether, then size, Sersic index, axis ratio, angle, center, level, colors.
4. Stars: number; per star x, y, magnitude, colors. Brighter stars: numbers and
   magnitudes per count bin; per star x, y, colors.

`process`, once per scene:

5. Distant-star wing: whether, angle, offset, side, amplitude, width, fading length.
6. Depth of the field; then, for each band, its pointing seam: whether, area, then
   angle, offset and width until the area fits, step, sign.
7. Sky level: one row of the measured table, for all bands.
8. PSF: kernel index, whether rolled, roll angle, whether warped, warp strength, warp
   seed. The warp field itself comes from a second generator made from that seed.
9. Far field: halo factors, then spike factors, of the stars in the field.
10. Off-field stars: per magnitude bin the number, positions, magnitudes; then colors,
    halo factors, spike factors.

`process`, for each band in turn:

11. Noise: with texture jitter the exposure count and the white share first. Then the
    dither offsets in y, in x, and one detector image per exposure; last the white part.
12. Cosmic rays: number, x, y, charges, angles, lengths.
13. Hot pixels: one number per pixel, charges.
14. Streaks: number; per streak y, x, angle, length, width, amplitude, sign.
15. Dead pixels: one number per pixel, values.

`process`, on the four bands together:

16. Blackout: whether, per source; then the rectangles, band by band and region by
    region. **Or** blank pixels: depth, angle, coverage seams, field activity, sky
    bands, band offsets, star cores; per exposure its activity, clusters, light,
    offset; last the noise the persistence light is combined with.
17. Trails: bow direction; per star, brightest first, its VIS trail, then its NISP trail.

Live training, after `process`:

18. NISP artifacts (`"real"` and `"pasted"`): density, number, stamps; per stamp the turn, the
    flip, y, x.
19. Crops: per crop the row offset, then the column offset.

Rules for a change:

- A stage that is off draws nothing, not even the number that decides whether it runs.
- The number of exposures, of table rows, of kernels and their weights, and the size of
  the field all set how much is drawn. Changing one changes every later number.
- A new stage draws from `rng.spawn(1)[0]`, which leaves the parent stream as it was. A
  custom noise model and the extra artifacts do, and only when they are there. With a
  custom noise model the draws 6, 7 and 11 are left out.
- In live training each call takes the next child of the run's seed. Calls run in
  several threads, so a fixed seed fixes the sequence of visits but not which field
  gets which child.

## The guard

`tests/test_forward_golden.py` and `tests/test_scene_golden.py` compare pixels and the
final generator state with stored references. On the platform and library versions that
wrote them, the bytes must match; elsewhere the pixels must agree within rounding. The
generator state must match everywhere. numba-compiled and interpreted runs differ in
the last bits, so both have their own hashes.

After an intended change of the numbers, rewrite the references and say so in the
commit message:

```
python -m tests.golden.make_forward_golden
python -m tests.golden.make_scene_golden
```

The same commands are needed after an upgrade of numpy, scipy or numba, to compare
bytes again. Run the tests before the upgrade, so that the new reference starts from
numbers known to be right.

The measurements and choices behind the numbers of the model are in
[decisions/forward_model.md](decisions/forward_model.md).
