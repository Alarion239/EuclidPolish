# Concepts

## Images and units

An image is a `(H, W, C)` float32 array: rows, columns, bands. The class `Image` adds the pixel scale, the
band names and, if known, the sky coordinates.

Values are **electrons, summed over the whole exposure stack**, not a rate. One electron is one detected
photon, so the photon noise of `n` electrons is `sqrt(n)`. The flux of a source of AB magnitude `m` is

```
flux_e         = 10 ** (-0.4 * (m - sim_zeropoint_e))
sim_zeropoint_e = zeropoint_ab_e_per_s + 2.5 * log10(exposure_time_s * n_exposures)
```

Archive cutouts are in ADU/s. `read_euclid_cutouts` converts them with the `MAGZERO` of each header.

In the mosaics and in simulated observations, a pixel without data is **0**. Noise makes pixels negative,
which is normal.

What you give to an `Image`, a forward model, a training data class or a loaded network is converted there,
once:

| Pixels | What happens |
|---|---|
| Array or list | Taken as electrons. Integers become float32 |
| `astropy` `Quantity` or `CCDData` | Converted to electrons. Any other unit, such as ADU or electrons per second, raises an error |
| Masked pixels | Become NaN |
| NaN or infinite | "No data" in the input of a loaded network, which sets them to 0. Scenes and training pairs must be finite: set such pixels to 0 yourself |

## Grids

| Grid | Euclid | Name in the code |
|---|---|---|
| Observed, low resolution (LR) | 0.10 arcsec per pixel | `lr_scale_arcsec` |
| Restored, high resolution (HR) | 0.05 arcsec per pixel | `hr_scale_arcsec` |

Their ratio is a whole number, `instrument.rebin`; 1 is allowed. For Euclid it is 2: HR pixel `(2i, 2j)`
starts where LR pixel `(i, j)` starts. One LR pixel is the **sum** of the HR pixels it covers, so both images
hold the same number of electrons.

## Bands and instruments

A `Band` has a name, a zeropoint, an exposure time and noise properties. An `Instrument` is an ordered set of
bands and the two grids. The order is the channel order of every array. `EUCLID` has `VIS`, `Y_E`, `J_E` and
`H_E`, all delivered on the 0.10 arcsec grid.

| Band | AB zeropoint (1 e⁻/s) | Exposures | Read noise | Typical sky noise per 0.10″ pixel | PSF FWHM |
|---|---|---|---|---|---|
| `VIS` | 25.92 | 4 × 560.52 s | 3.6 e⁻ | 29.81 e⁻ | 0.16″ |
| `Y_E` | 25.04 | 4 × 87.2 s | 6.1 e⁻ | 9.40 e⁻ | 0.40″ |
| `J_E` | 25.26 | 4 × 87.2 s | 6.1 e⁻ | 9.90 e⁻ | 0.45″ |
| `H_E` | 25.21 | 4 × 87.2 s | 6.1 e⁻ | 9.69 e⁻ | 0.48″ |

An `Image` knows its bands and its pixel scale, so both are checked:

- A loaded network picks its bands by name. `ArrayPairs` and `SimulatedPairs` put the bands, and the star
  plane of a scene, in the order of the instrument.
- `observe` refuses a scene whose bands are in another order. `image.reordered(names)` changes it.
- A plain array has no names. Its channels must already be in the order of the instrument or the network.

A band name must not contain a comma, because files join the names with commas.

## Scene, observation, truth, target

- A **scene** is a clean sky on the HR grid: no PSF, no noise. Stars can sit on a plane of their own, one
  pixel each, so that the simulator can treat them as points.
- An **observation** is what the telescope delivers on the LR grid: `Observation.lr`.
- The **truth** is the scene with its stars: `Observation.truth`.
- The **target** of training is the truth smoothed with a narrow Gaussian, 0.066 arcsec FWHM for Euclid. It
  bounds the resolution the network is asked for. Without it a star is a single pixel.

## Knees

Sky images span many decades, from below the noise to saturated stars. A network therefore does not see
electrons but `asinh(x / knee)`. Well below the knee this is linear in `x`, well above it logarithmic. A low
knee shows faint light, a high knee shows bright cores. The default is one knee of 100 e⁻. A network can read
the same image at several knees, stacked as channels.

## What a network returns

You normally do not need this: `load_model(...)(image)` always gives electrons. `ModelSpec.output` says what
the raw network returns:

| `output` | The raw network returns | Trained with |
|---|---|---|
| `"stretched"` | one image, `asinh(x / output_knee_e)` | one knee, or several knees and a fixed `output_knee` |
| `"heads"` | one stretched image per knee; the one nearest 100 e⁻ is used | several knees, no `output_knee` |
| `"electrons"` | electrons, through a trained knee per band | `learn_output_knee=True` |

## Randomness

Random calls take `rng`: a seed, a `numpy.random.Generator`, or `None` for fresh entropy. The same seed gives
the same image. Stages that are off draw nothing.
