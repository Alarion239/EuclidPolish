# Extending

Every part of the simulation and the training can be replaced by your own. You do not need to change the
package: write a class or a function in your script and pass it in.

| To replace | Pass | To |
|---|---|---|
| the PSF | a `PSF`, a FITS path, a function, a dict of these per band, or a `PSFModel` | `ForwardModel`, `EuclidForwardModel` |
| the noise | a `NoiseModel` | `noise=` of both |
| artifacts | `Artifact` objects | `artifacts=[...]`, or `extra_artifacts=[...]` for the Euclid model |
| the scenes | an object with `draw(rng=)`, a function, or an array | `SimulatedPairs` |
| the training examples | a `TrainingData` | `train` |
| the instrument | an `Instrument` | `instrument=` of the forward model, the scenes or `ArrayPairs` |

The examples below run one after the other. They use a small one-band camera, so start with the first.

Two rules hold for all random parts. Draw from the `rng` you are given and from nothing else; then a seed
repeats the image. Do not keep state between calls: training calls the parts from several threads.

## Instrument

```python
import numpy as np
import euclid_polish as ep

camera = ep.Instrument(
    "MyCam",
    bands=(ep.Band.simple("r", 0.2, psf_fwhm_arcsec=0.7, zeropoint_ab=28.1, exposure_time_s=300,
                          n_exposures=6, sky_mag_ab_arcsec2=21.0, read_noise_e=5.0),),
    lr_scale_arcsec=0.2,    # the pixels of the images you have
    hr_scale_arcsec=0.1,    # the pixels you want: a whole fraction of them
)
scene = ep.SersicScenes(size=128, instrument=camera).draw(rng=0)
```

`zeropoint_ab` is the AB magnitude that gives one electron per second. `sky_mag_ab_arcsec2` is the brightness
of the sky, which sets the photon noise of the background.

## PSF

A fixed PSF needs no class.

```python
psf = ep.PSF.gaussian(0.7, pixel_scale=0.1)                            # or PSF.from_fits("psf.fits")
image = ep.ForwardModel(psf, instrument=camera).observe(scene).lr      # one PSF for every band
```

A PSF that changes from scene to scene is a function of a generator that returns a `PSF` per band, as in
[`simulate_custom_instrument.py`](../examples/simulate_custom_instrument.py). Subclass `PSFModel` when the
bands share a random draw and you want the two steps apart. Kernels should be on the HR grid, have odd sides
with the PSF in the middle, and sum to 1. The forward model corrects a `PSF` that is not, going by its
`pixel_scale`, and raises an error for NaN, a zero sum or anything that is not a `PSF`.

```python
class Seeing(ep.PSFModel):
    """A Gaussian seeing that all bands share."""

    def __init__(self, instrument, median_arcsec=0.7, scatter=0.1):
        self.instrument = instrument
        self.median_arcsec, self.scatter = median_arcsec, scatter

    def sample(self, rng):                  # once per scene: what the bands share
        return self.median_arcsec * np.exp(rng.normal(0.0, self.scatter))

    def kernel(self, band, sample):         # once per band
        return ep.PSF.gaussian(sample, self.instrument.hr_scale_arcsec)

seeing = Seeing(camera)
```

## Noise

`draw` makes what belongs to the whole scene; `apply` adds the noise of one band and returns the sum.
`signal_e` is the noiseless LR image of that band in electrons. It is read-only.

```python
class StripedNoise(ep.noise.NoiseModel):
    """Photon noise, and an offset per row that all bands share."""

    def __init__(self, offset_e=3.0):
        self.offset_e = offset_e

    def draw(self, shape, instrument, rng):
        return rng.normal(0.0, self.offset_e, (shape[0], 1))

    def apply(self, signal_e, band, state, rng):
        photons = rng.normal(0.0, np.sqrt(np.maximum(signal_e, 0.0) + band.read_noise_e**2))
        return signal_e + photons + state
```

## Artifact

`draw` makes the random choices and may look at `context`: the image so far (`lr`), the noiseless `signal`,
the `instrument` and the measured noise per band `noise_sigma_e`. `apply` changes the LR image, all bands at
once. The arrays of `context` are read-only; the `lr` given to `apply` is yours to change. `prob` is the share
of scenes that get the artifact, and the forward model handles it.

```python
class DeadColumns(ep.artifacts.Artifact):
    """Whole columns without data."""

    prob = 0.5

    def __init__(self, count=2):
        self.count = count

    def draw(self, context, rng):
        return rng.integers(0, context.lr.shape[1], self.count)

    def apply(self, lr, drawn):
        lr[:, drawn] = 0.0                  # 0 means "no data"
        return lr

forward = ep.ForwardModel(seeing, noise=StripedNoise(), artifacts=[DeadColumns()], instrument=camera)
observation = forward.observe(scene, rng=1)
```

Artifacts run in list order. Put those that add charge before those that remove data. A longer example is
[`custom_artifact.py`](../examples/custom_artifact.py), which also adds its artifact to the Euclid model.

## Scenes

A scene source is a function of a generator, or an object with `draw(rng=)`. It returns electrons on the HR
grid, as an array `(H, W, C)` or an `Image`. Return `(scene, stars)` to keep point sources on a plane of their
own. For scenes you already have, pass the array `(N, H, W, C)` itself.

```python
def disks(rng, size=64):
    """Random exponential disks."""
    y, x = np.indices((size, size))
    scene = np.zeros((size, size, 1), np.float32)
    for _ in range(5):
        cy, cx = rng.uniform(0, size, 2)
        radius = np.hypot(y - cy, x - cx)
        scene[..., 0] += rng.uniform(5, 50) * np.exp(-radius / rng.uniform(2, 6))
    return scene

data = ep.SimulatedPairs(disks, forward, validation=2, hr_crop=32, target_fwhm_arcsec=0.13)
```

## Training data

Subclass `TrainingData` when the examples are neither simulated here nor fit in memory. Both methods return a
`tf.data.Dataset` of batches `(lr, hr)` in electrons: the training stream endless and shuffled, the validation
set finite and always the same. Training crops all have one size, and TensorFlow must know it, hence the
`ensure_shape` below.

```python
import tensorflow as tf
from euclid_polish.training.data import TrainingData

class FolderPairs(TrainingData):
    """Pairs from .npz files with the arrays ``lr`` (h, w, C) and ``hr`` (2h, 2w, C), with h = w = ``side``."""

    def __init__(self, train_files, validation_files, instrument, side):
        self.train_files, self.validation_files = list(train_files), list(validation_files)
        self._instrument, self.side = instrument, side

    @property
    def instrument(self):
        return self._instrument

    def _pairs(self, files):
        def read(path):
            with np.load(path.decode()) as pair:
                return pair["lr"].astype(np.float32), pair["hr"].astype(np.float32)

        def shaped(lr, hr):
            side, hr_side, channels = self.side, self.side * self.scale, len(self.instrument.bands)
            return tf.ensure_shape(lr, (side, side, channels)), tf.ensure_shape(hr, (hr_side, hr_side, channels))

        return files.map(lambda path: tf.numpy_function(read, [path], (tf.float32, tf.float32))).map(shaped)

    def train_dataset(self, *, batch_size, seed=None):
        files = tf.data.Dataset.from_tensor_slices(self.train_files)
        return self._pairs(files.shuffle(len(self.train_files), seed=seed).repeat()).batch(batch_size)

    def validation_dataset(self, *, batch_size):
        return self._pairs(tf.data.Dataset.from_tensor_slices(self.validation_files)).batch(batch_size)
```

```python
rng = np.random.default_rng(0)
files = [f"pair{number}.npz" for number in range(6)]
for file in files:
    observation = forward.observe(ep.Image(disks(rng), 0.1, band_names=("r",), is_clean=True), rng=rng)
    np.savez(file, lr=observation.lr.data, hr=observation.truth.data)

recipe = ep.TrainingRecipe.small(steps=4).replace(evaluate_every=2, num_res_blocks=1)
model = ep.train(FolderPairs(files[:4], files[4:], camera, side=32), "runs/camera", recipe=recipe)
```

The instrument decides the rest: this network reads and returns the band `r` and goes from 0.2 to 0.1 arcsec
per pixel.

## A part for everybody

To add a part to the package itself, see [Contributing](../CONTRIBUTING.md#extending).
