# Forward model

The forward model turns a clean scene into what Euclid's merged mosaics show. The
input is `(H, W, 4)` float32 electrons on a 0.05" grid, bands VIS, Y, J, H, with the
stars on an optional separate plane. The output is the observation, `(H/2, W/2, 4)`
electrons at 0.10", and the clean target (scene plus stars) at 0.05".

`ObservationSimulator.process` runs it. Live training (`OnTheFlyForward.crops`)
changes the scene first, calls `process`, and cuts crops.

## Stages

Modules are under `euclid_polish/`; `obs/` stands for `sky/observation/`. "When" names
the setting that turns a stage on; a stage without one always runs.

| | Stage | What it does | When | Module |
|---|---|---|---|---|
| L1 | Galaxy blur | Gaussian smoothing of the galaxies, same width in every band | `galaxy_blur_prob` | `training/forward_onthefly.py` |
| L2 | Flux scale | Multiplies the galaxies by one factor | `galaxy_flux_scale_prob` | `training/forward_onthefly.py` |
| L3 | Smooth light | Adds a piece of one large Sersic galaxy | `smooth_light_prob` | `training/smooth_light.py` |
| L4 | Stars | Deposits a new set of stars on the star plane, then those brighter than the stellar law | `inject_stars`, `infield_bright_stars` | `sky/generation/sky_simulator.py` |
| 1 | PSF | Takes one kernel per band for the whole scene, rolls it, warps it | `randomize_psf` (else the mean kernel) | `psf/psf_set.py`, `psf/core.py` |
| 2 | Convolution | FFT for the scene, direct stamping for stars in and around the field | | `psf/fast_ops.py` |
| 3 | Rebin | Sums 2x2 pixels | | `image/core.py` |
| 4 | Far field | Halo and spikes of stars beyond the kernel stamp. The result so far is the noise-free *trigger* | `bright_star_far_field`, `off_field_stars` | `obs/bright_stars.py` |
| 5 | Noise | Median of dithered exposures, scaled by the sky level and the photon noise | `add_noise` | `obs/noise.py` |
| 6 | Detector artifacts | Cosmic rays, hot pixels, streaks, dead pixels | `add_artifacts` and `add_noise` | `obs/artifacts.py` |
| 7 | Distant-star wings | A straight wing of a star far outside the field | `add_distant_star_wings`, stage 6 on, `off_field_stars` off | `obs/field_variations.py` |
| 8a | Saturation blackout | Zeroes rectangles where the trigger passes the well | `add_saturation`, no `blank_pixels` | `obs/saturation.py` |
| 8b | Blank pixels | Zeroes what every exposure lost (star cores, persistence, cosmic rays); adds persistence light | `blank_pixels` | `obs/blank_pixels.py` |
| 9 | Trails | Zeroes the bleed and persistence trails of bright stars | `bright_star_trails` and 8b | `obs/bright_stars.py` |
| L5 | NISP artifacts | Pastes real single-band artifacts, then masks them as the viewer does | `nisp_artefacts_mode` | `obs/nisp_artefacts.py` |
| L6 | Target and crops | Blurs the target, cuts aligned crops | | `training/target_blur.py`, `training/forward_onthefly.py` |

Stages 1 to 7 run band by band, in the order VIS, Y, J, H. Stages 8 and 9 run on the
four bands together. A source saturates on the trigger, so a cosmic ray cannot black
out a star-sized patch.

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

18. NISP artifacts (`"real"` only): density, number, stamps; per stamp the turn, the
    flip, y, x.
19. Crops: per crop the row offset, then the column offset.

Rules for a change:

- A stage that is off draws nothing, not even the number that decides whether it runs.
- The number of exposures, of table rows, of kernels and their weights, and the size of
  the field all set how much is drawn. Changing one changes every later number.
- A new stage draws from `rng.spawn(1)[0]`, which leaves the parent stream as it was.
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
