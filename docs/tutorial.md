# EuclidPOLISH in five minutes

You describe a camera, simulate what it sees, train a small network, super-resolve an image and look at the
result. The code runs on a laptop CPU: 40 seconds on a 10-core laptop, and its whole CPU time is 3 minutes,
so a smaller laptop also finishes in a few minutes. No data file, no trained weights and no network connection
are needed.

## Install

From a clone of the repository:

```bash
pip install '.[tensorflow]'
```

The `tensorflow` extra installs TensorFlow, which trains and runs networks, and Matplotlib, which draws the
plot at the end. Sections 1, 2 and 8 also run with a plain `pip install .`.

Run the blocks below in order in one Python session, in an empty folder: each block uses the names of the
blocks before it, and the files it writes land in the current folder.

## 1. Describe the camera and its PSF

A network learns one camera, so you start by saying what that camera is: its bands, pixel scales, depth and
blur. This camera has two bands, `r` and `i`, delivers 0.2 arcsec pixels, and the network restores
0.1 arcsec pixels.

```python
import numpy as np
import euclid_polish as ep

camera = ep.Instrument(
    "MyCam",
    bands=(
        ep.Band.simple("r", 0.2, psf_fwhm_arcsec=0.7, zeropoint_ab=28.1, exposure_time_s=300,
                       sky_mag_ab_arcsec2=21.0, read_noise_e=5.0),
        ep.Band.simple("i", 0.2, psf_fwhm_arcsec=0.6, zeropoint_ab=27.9, exposure_time_s=300,
                       sky_mag_ab_arcsec2=20.0, read_noise_e=5.0),
    ),
    lr_scale_arcsec=0.2, hr_scale_arcsec=0.1)
psf = {"r": ep.PSF.gaussian(0.7, pixel_scale=0.1), "i": ep.PSF.gaussian(0.6, pixel_scale=0.1)}
print(camera)
print(psf["r"])
```

You see:

```text
Instrument('MyCam', bands=('r', 'i'), lr=0.2 arcsec, hr=0.1 arcsec)
PSF(141x141 pixels, 0.1 arcsec/pixel, FWHM 0.7 arcsec)
```

The PSFs are round Gaussians on the fine 0.1 arcsec grid. `ep.PSF.from_fits("r_psf.fits", pixel_scale=0.1)`
reads a measured one instead.

## 2. Simulate an observation

The network learns from pairs of a true sky and what the camera makes of it, so you need a forward model:
PSF, then noise, then artifacts. `SersicScenes` draws random galaxies and stars, so no catalog is needed.

```python
forward = ep.ForwardModel(
    psf=psf,
    noise=ep.noise.PoissonGaussianNoise(),
    artifacts=[ep.artifacts.CosmicRays(rate=1e-4)],
    instrument=camera)
scenes = ep.SersicScenes(size=128, instrument=camera)
observation = forward.observe(scenes.draw(rng=1), rng=1)
print(observation.lr)
print(observation.truth)
observation.lr.save_fits("lr.fits")
observation.truth.save_fits("truth.fits")
```

You see the observation on the camera's grid and the true sky on the fine grid, in electrons:

```text
Image(64x64, bands=r,i, 0.2 arcsec/px, role=lr)
Image(128x128, bands=r,i, 0.1 arcsec/px, role=hr)
```

`lr.fits` and `truth.fits` hold one plane per band, with the band names in the header.

## 3. Train a tiny network

`SimulatedPairs` simulates training pairs while the network trains: each visit draws a fresh scene and a fresh
exposure of it, and cuts crops of 96 fine pixels from it. `TrainingRecipe.small` is a network of four blocks
that trains on a CPU; here 1,000 steps took 37 seconds on a 10-core laptop.

```python
data = ep.SimulatedPairs(scenes, forward, validation=4, hr_crop=96, target_fwhm_arcsec=0.2)
recipe = ep.TrainingRecipe.small(steps=1000).replace(seed=0)
model = ep.train(data, "runs/mycam", recipe=recipe)
print(model)
```

Training prints a progress bar and a line every 100 steps. On an Apple Silicon Mac, TensorFlow first warns
that its Adam optimizer runs slowly there; the run works anyway. At the end you see:

```text
SuperResolver(r,i, x2, 0.2 -> 0.1 arcsec/pixel, 4 blocks)
```

`target_fwhm_arcsec=0.2` sets what the network aims for: the true sky seen through a 0.2 arcsec PSF, not
the infinitely sharp sky. `runs/mycam` holds the weights, the settings in `origin.json` and the training log.

## 4. Super-resolve an image

A trained network takes an `Image` on the camera's grid and returns one on the fine grid. Here it reads the
observation of section 2 back from its FITS file, a scene drawn apart from the training data.

```python
lr = ep.Image.from_fits("lr.fits")
truth = ep.Image.from_fits("truth.fits")
sr = model(lr)
sr.save_fits("sr.fits")
print(sr)
```

You see:

```text
Image(128x128, bands=r,i, 0.1 arcsec/px, role=sr)
```

## 5. Compare with the truth

You know the true sky, so you can measure how far each image is from it. Plain upsampling, which splits each
pixel into four, is the baseline to beat.

```python
nearest = lr.data.repeat(2, axis=0).repeat(2, axis=1) / 4
for b, band in enumerate(camera.band_names):
    error_sr = np.abs(sr.data[..., b] - truth.data[..., b]).mean()
    error_nearest = np.abs(nearest[..., b] - truth.data[..., b]).mean()
    print(f"{band}: total flux {lr.data[..., b].sum():.0f} e- in, {sr.data[..., b].sum():.0f} e- out, "
          f"{truth.data[..., b].sum():.0f} e- true; mean error {error_sr:.1f} e- per pixel, "
          f"{error_nearest:.1f} e- for plain upsampling")
```

You see something like this; your numbers differ a little, because TensorFlow on another machine rounds
differently:

```text
r: total flux 559314 e- in, 580308 e- out, 563206 e- true; mean error 28.1 e- per pixel, 50.8 e- for plain upsampling
i: total flux 485085 e- in, 530776 e- out, 479082 e- true; mean error 25.5 e- per pixel, 53.4 e- for plain upsampling
```

The network halves the error of plain upsampling, but it adds 3% of flux in `r` and 11% in `i`. A network
trained for 1,000 steps is not calibrated: do not measure anything with it.

## 6. Look at it

`sr.fits` opens in any FITS viewer, for example SAOImage DS9, as a cube of one plane per band. With
Matplotlib you draw the three images of the `r` band side by side. Dividing by the pixel area gives electrons
per square arcsec, so the coarse and the fine grid share one brightness scale. An asinh stretch shows the faint
outskirts and the bright cores at once.

```python
import matplotlib.pyplot as plt

figure, axes = plt.subplots(1, 3, figsize=(12, 4))
for axis, (title, image) in zip(axes, [("observed", lr), ("super-resolved", sr), ("true sky", truth)]):
    per_arcsec2 = image.data[..., 0] / image.pixel_scale_arcsec**2
    axis.imshow(np.arcsinh(per_arcsec2 / 5000), origin="lower", cmap="gray", vmin=0, vmax=5)
    axis.set_title(f"{title}, {image.pixel_scale_arcsec} arcsec/px")
    axis.set_axis_off()

figure.savefig("mycam.png", dpi=100, bbox_inches="tight")
print(ep.Image.from_fits("sr.fits").shape)
```

You see the shape of the saved cube:

```text
(128, 128, 2)
```

`mycam.png` holds the three panels: the noisy observation with blocky 0.2 arcsec pixels, the network's
sharper and smoother image, and the true sky. The true sky shows the galaxies at full sharpness; the network
aims at the sky seen through a 0.2 arcsec PSF, so small knots stay soft, and galaxies that the noise hides in
the observation stay hidden.

## 7. Load the network again

A run folder is all a later session needs. `load_model` reads the network, its bands and its pixel scales.

```python
again = ep.load_model("runs/mycam")
print(again.spec.bands_in, again.spec.bands_out)
print(np.allclose(again(lr).data, sr.data))
```

You see:

```text
('r', 'i') ('r', 'i')
True
```

## 8. The same with Euclid

`EuclidForwardModel` is the calibrated Euclid pipeline behind the same interface: four bands, 0.1 arcsec
pixels, the measured noise of the Euclid mosaics. `PSFModel.gaussian()` stands in for the measured Euclid
PSFs, which are data files that this tutorial does not use.

```python
euclid = ep.EuclidForwardModel(ep.PSFModel.gaussian())
print(euclid.observe(ep.SersicScenes(size=128).draw(rng=2), rng=2).lr)
```

You see:

```text
Image(64x64, bands=VIS,Y_E,J_E,H_E, 0.1 arcsec/px, role=lr)
```

## Train a real network

The tiny network of this page is not calibrated. It trains for 1,000 steps of 4 crops, a thousandth of a
default run, on a sky that `SersicScenes` makes up without calibration. Use it to check that your camera,
forward model and files fit together, not to measure anything.

A real network trains on a GPU, in one run from random weights. `TrainingRecipe.euclid_polish()` is
EuclidPOLISH, the main model: 16 blocks that read the image through eight asinh knees and return electrons,
4,000,000 steps at batch 4, and the checkpoint with the lowest full loss is the result.
`TrainingRecipe()` is the original POLISH network, with 32 blocks. [Training](training.md) gives every
setting, the two models, resuming a run and what a run folder holds.

Trained EuclidPOLISH weights are not published yet; they will come later.

## Next

- [Concepts](concepts.md): units, pixel grids, bands, knees, what a network returns.
- [Inference](inference.md): super-resolve Euclid archive cutouts, large images, tiles and test-time
  augmentation.
- [Forward model](forward_model.md): the Euclid stages one by one.
- [Extending](extending.md): your own PSF, noise, artifact, scenes or training pairs.
- [Configuration](configuration.md): where this machine keeps its data.
- The shell commands `euclid-polish simulate`, `euclid-polish train` and `euclid-polish upsample` do the same
  steps without Python: `euclid-polish --help` lists them.
