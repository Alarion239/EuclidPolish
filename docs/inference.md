# Inference

```python
import euclid_polish as ep

model = ep.load_model("path/to/model")
image = ep.read_euclid_cutouts({"VIS": "vis.fits", "Y_E": "y.fits", "J_E": "j.fits", "H_E": "h.fits"})
sr = model(image)                  # an Image: 0.05 arcsec per pixel, electrons, with sky coordinates
sr.save_fits("sr.fits")
```

The same from a shell:

```bash
euclid-polish upsample --model path/to/model \
    --files VIS=vis.fits Y_E=y.fits J_E=j.fits H_E=h.fits --out sr.fits
```

No trained network is distributed with the package. Train one ([training](training.md)) or ask the authors.

## Which model

`load_model(source)` returns a `SuperResolver`. `source` is

- a folder: a training run, its `final/`, `last/`, `loss_best/` or `milestones/step_<N>/`, or a portable copy;
- the name of a model under `ckpt/ensemble/`, such as `"member_279"`; each folder there holds one network;
- `"production"`, the default: the model that `ckpt/ensemble_registry.json` names. Its number changes over
  time, so record the folder with your results.

A source that is no folder, in place or under `ckpt/ensemble/`, raises `FileNotFoundError`, which names both.
It only reads. A folder without a checkpoint raises an error; it never gives a network with random weights.
`model.spec.kind` says which of the [two models](training.md#the-two-models) it is, POLISH or EuclidPOLISH; both
are used in the same way. An old checkpoint of another kind raises an error that names the last commit that can
run it.

```python
print(model.bands, model.scale, model.spec.knees_e, model.spec.target_fwhm_arcsec)
```

## Input

| You have | Pass |
|---|---|
| Euclid archive cutouts (ADU/s, with `MAGZERO`) | `read_euclid_cutouts({...})`, one file per band, same cutout |
| A FITS file written by this package | `Image.from_fits(path)` |
| Another FITS file in electrons, with one plane per band | `Image.from_fits(path, unit="electron", pixel_scale_arcsec=..., band_names=...)` |
| Arrays per band | `Image.from_planes({"VIS": ..., ...}, pixel_scale_arcsec=0.1)`; a second dict may give an `astropy` WCS per band |
| `astropy` images | `Image.from_ccddata({"VIS": ccd, ...})` |
| An array `(H, W, C)` in electrons, also as a `Quantity` or `CCDData` | the array itself, bands in the order of `model.bands` |

All bands of `model.bands` are needed. With an `Image` they are picked by name, the pixel scale must match
within 1%, and the result has the sky coordinates of its finer grid. Distortions written as SIP or TPV are
kept, those of TNX and ZPX are not. A unit that is not convertible to electrons raises an error. NaN, infinite
and masked pixels count as "no data" and become 0. An array gives an array back.

Do not subtract a background or rescale the input: the network was trained on mosaics as delivered. Some
networks also expect NISP artifacts that appear in one band only to be blanked. `polish.json` records that,
and `model` does it.

`euclid_polish.model.Model`, the class behind `train`, handles neither. It leaves the artifacts in, with a
warning when it loads such a network, and a NaN spreads over the output around it.

## Output

```python
import numpy as np

sr.data                            # float32 array (H, W, C), electrons per 0.05 arcsec pixel
sr.wcs                             # astropy WCS
vis = sr.to_ccddata("VIS")         # one band with its unit and coordinates, for astropy or photutils

flux_e = vis.data[90:110, 90:110].sum()
magnitude_ab = ep.EUCLID["VIS"].sim_zeropoint_e - 2.5 * np.log10(flux_e)
```

`save_fits` writes one cube with a plane per band; the card `BANDS` names them. `Image.from_fits` reads it back.
Nothing forces the flux of a source to be the same before and after, so compare the two before you measure.

## Large images, orientations

```python
sr = model(image, tile=512)        # pieces of at most 512 input pixels
sr = model(image, tta="d4")        # mean over the 8 rotations and flips: 8 times the work
```

By default images with a side above 1024 pixels are cut into tiles of 512. Tiles overlap by as much as the
network can see (`model.spec.margin`), so the result is the same as without tiles, up to rounding. Use a
smaller `tile` if memory runs out; `tile=None` turns tiling off.

## Share a model

```python
model.save_pretrained("my_model")  # polish.json and weights.npz, nothing else
```

`load_model("my_model")` gives the same network. `python scripts/export_model.py CHECKPOINT_DIR OUT_DIR` does
the same from a checkout, and `scripts/export_onnx.py` writes the network for the browser viewer in
`services/cutout/`. Within Python, a model can also be pickled and deep-copied.

## What to expect, and what not

- The output is an estimate. Structure near or below the noise comes from the training scenes as much as from
  the data. Check faint features against the input.
- The spread between networks trained alike is much smaller than their common error, so it is not an
  uncertainty.
- A network knows one instrument, one pair of grids, one noise level and one set of PSFs. Retrain for another.
  A wrong PSF costs photometry: on eight simulated scenes blurred with a Gaussian of the nominal width, the
  production network, which was trained on measured Euclid PSFs, returned 20 to 50% too much flux. With the
  measured PSFs the same scenes came out within 5%.
- Blank pixels, saturated cores and their surroundings are the least reliable places.
