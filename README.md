# EuclidPolish

Super-resolution of images from the [Euclid](https://www.esa.int/Science_Exploration/Space_Science/Euclid)
space telescope, and the simulator that its networks learn from.

- **Input:** the four Euclid bands (VIS and NISP Y, J, H) at 0.10 arcsec per pixel.
- **Output:** the same four bands at 0.05 arcsec per pixel with the PSF removed, in electrons, with sky
  coordinates.
- **Method:** a convolutional network trained on simulated observations, whose true sky is known. It follows
  POLISH ([Connor et al. 2022](https://arxiv.org/abs/2111.03249)).

The aim is to see structure below the Euclid PSF, above all strong lenses with small Einstein radii, which are
hard to recognize at the original resolution.

The PSF, the noise, the artifacts, the scenes and the instrument can each be replaced, so the same code
simulates and trains for another camera.

<img src="paper_figures/fig10_synthetic_reconstruction_grid.png" width="480"
     alt="Simulated galaxies: the Euclid-like input in VIS and H, the super-resolved image and the truth">

*Simulated galaxies. From left to right: the input in VIS and in H, the super-resolved color image, the true
sky. Made with one of this project's networks.*

## Install

Python 3.12 or newer. There is no release on PyPI, so install from a clone:

```bash
git clone https://github.com/Alarion239/EuclidPolish.git && cd EuclidPolish
pip install ".[tensorflow]"        # use and train networks
pip install .                      # only PSFs, noise and the forward model; no TensorFlow
```

Other extras: `simulate` (galaxies from IllustrisTNG, strong lenses) and `plot` (figures).

**Start with the [tutorial](docs/tutorial.md):** describe a camera, simulate it, train a small network and
super-resolve an image, in about five minutes on a laptop CPU, with no data files.

**The lab.** This group's research code is a second package in the same repository, `euclid-polish-lab`: the
web console, archive downloads, PSF extraction, population calibration, evaluation and the cluster tools.
Install both from the clone with `pip install . ./euclid-polish-lab`, naming the library's folder too, so
that pip takes the library from the clone. Its [README](euclid-polish-lab/README.md) says how to start the
console. To work on the code itself, use the conda environment in [docs/lab_setup.md](docs/lab_setup.md).

## Super-resolve

```python
import euclid_polish as ep

model = ep.load_model("path/to/model")
image = ep.read_euclid_cutouts({"VIS": "vis.fits", "Y_E": "y.fits", "J_E": "j.fits", "H_E": "h.fits"})
model(image).save_fits("sr.fits")
```

Give it cutouts of the Euclid mosaics as the archive delivers them. Images of any size work; large ones are
cut into tiles. **No trained network is distributed yet**: train one as below, or ask the authors.

## Simulate

```python
import euclid_polish as ep

camera = ep.Instrument(
    "MyCam", (ep.Band.simple("r", 0.2, psf_fwhm_arcsec=0.7, zeropoint_ab=28.1, exposure_time_s=300),),
    lr_scale_arcsec=0.2, hr_scale_arcsec=0.1)
forward = ep.ForwardModel(
    psf=ep.PSF.gaussian(0.7, pixel_scale=0.1),         # or a FITS file, a function, a model of your own
    noise=ep.noise.GaussianNoise(sigma_e=5.0),
    artifacts=[ep.artifacts.CosmicRays(rate=1e-4)],
    instrument=camera)

scene = ep.SersicScenes(size=256, instrument=camera).draw(rng=1)
observation = forward.observe(scene, rng=1)            # observation.lr and observation.truth
observation.lr.save_fits("lr.fits")                    # observation.lr.data is the array, (128, 128, 1)
```

`ep.EuclidForwardModel` has the same interface and imitates Euclid's merged mosaics: PSF, dithered and
resampled noise, cosmic rays, saturation, blank pixels. It needs the measured PSFs, which are not distributed;
`ep.EuclidForwardModel(ep.PSFModel.gaussian())` runs without them.

## Train

There are two models, and a recipe for each:

- **POLISH** (`ep.TrainingRecipe.polish()`) is the published method: it reads the image in one brightness stretch
  and returns it in the same one.
- **EuclidPOLISH** (`ep.TrainingRecipe.euclid_polish()`) reads the image in several stretches at once, so that
  faint light and bright cores count alike, and returns electrons. This group's Euclid network is one of these.

Each of the two recipes is one-shot: the network trains from random weights in one run, with every setting fixed
at its start. The [corrections of the simulation](docs/forward_model.md#corrections-that-are-off-by-default) are
off in both until networks trained with and without them have been compared.

Continuing from the Simulate example:

```python
data = ep.SimulatedPairs(ep.SersicScenes(size=256, instrument=camera), forward, hr_crop=96,
                         target_fwhm_arcsec=0.13)
model = ep.train(data, "runs/mycam", recipe=ep.TrainingRecipe.small(steps=2000))
sr = model(observation.lr)
```

`small` is a small POLISH network for trying things out. Here it trains on crops of 96 pixels (`hr_crop`)
and takes about a minute and a half on a 10-core laptop CPU. Its scenes are simple Sérsic galaxies and are
not calibrated, so do not use it for science.

From a shell, for Euclid:

```bash
euclid-polish simulate --psf gaussian --seed 1 --out-dir demo
euclid-polish train --psf gaussian --steps 2000 --out runs/mine
euclid-polish upsample --model runs/mine --files demo/lr.fits --out demo/sr.fits
```

[examples/](examples) has four short scripts that need no data files. `train_small.py` and
`super_resolve.py` need the `tensorflow` extra, and `super_resolve.py` uses the network that
`train_small.py` trains.

## What you can replace

| Part | Built in | Your own | Pass it to |
|---|---|---|---|
| PSF | measured Euclid PSFs, Gaussians, FITS files | a function or a `PSFModel` | `ForwardModel(psf=...)`, `EuclidForwardModel(psf=...)` |
| Noise | `GaussianNoise`, `PoissonGaussianNoise`, `MosaicNoise` (Euclid), `NoNoise` | a `NoiseModel` | `noise=` of both |
| Artifacts | `CosmicRays`, `HotPixels`, `BlankRegions`, `SaturationMask` | an `Artifact` | `artifacts=[...]`, `extra_artifacts=[...]` |
| Instrument | `EUCLID` | an `Instrument` made of `Band`s | `instrument=` |
| Scenes | `SersicScenes` | a function, an object with `draw`, or an array | `SimulatedPairs(scenes, ...)` |
| Training data | `SimulatedPairs`, `ArrayPairs`, `RecordPairs` | a `TrainingData` | `train(data, ...)` |
| Network, loss, schedule | `TrainingRecipe.small`, `.polish`, `.euclid_polish` | `recipe.replace(...)` | `train(..., recipe=...)` |

[docs/extending.md](docs/extending.md) has a complete example of each.

## Documentation

- [Tutorial](docs/tutorial.md): the whole path in five minutes. Read this first.
- [Concepts](docs/concepts.md): units, grids, bands, knees.
- [Inference](docs/inference.md), [forward model](docs/forward_model.md), [training](docs/training.md),
  [extending](docs/extending.md)
- [All pages](docs/index.md), with those on reproducing the Euclid networks: data preparation, production
  training, evaluation, the web console and the cluster
- [The lab](euclid-polish-lab/README.md): the console and the research tools
- [Changelog](CHANGELOG.md), [contributing](CONTRIBUTING.md), [references](docs/references.md)

## Limits

- The result is an estimate that depends on the training scenes. Structure near the noise can be invented or
  lost, and no uncertainty is given. Compare with the input before you interpret a faint feature.
- The centers of bright galaxies and saturated stars are the least reliable places.
- A network works for the instrument, the pixel grids and the noise it was trained on.

The public interface may still change before version 1.0.

## Citation and license

If you use this software, cite it as described in [CITATION.cff](CITATION.cff), together with POLISH
([Connor et al. 2022](https://arxiv.org/abs/2111.03249)).

**The repository has no license yet.** The owners have not chosen one. Until they do, all rights are reserved:
you may read the code, but not redistribute or reuse it without permission.
