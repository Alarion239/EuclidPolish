# Evaluation

Synthetic fields have a known truth but only contain what the simulation contains. Real fields have no truth.
Both kinds of test are needed: defects such as empty galaxy centers or painted texture can be absent in one and
clear in the other.

## Which model runs

Evaluations run the network that the registry names as production, and stop with an error when there is none
(`euclid_polish_lab/eval/production_model.py`). For a network in your own code use `ep.load_model`
([inference](inference.md)). Other tools take a model by name:

| Name | Model |
|---|---|
| `production` | What the registry names |
| `universal:member_NNN` | A registered network |
| `milestone:member_NNN@STEP` | The state of a network at a kept step |

Saved results of the models `mean`, `rbf` and `gate:<name>` open, but no model runs under these names.

## The model test battery

```bash
python scripts/model_battery.py production universal:member_NNN --out output/battery/NNN-vs-production
```

This runs every test below that compares models and writes one table (`battery.md`, `battery.json`) and figures.
The first model is the baseline. It needs the test records, the real fields under `data/` and 15 to 40 minutes
per network on a laptop. `--smoke` is a quick trial whose numbers mean nothing. `--records-dir` reads other test
records. `--study NAME` freezes the result for Figures › Studies.

### Networks with different training targets

```bash
python scripts/model_battery.py universal:member_NNN universal:member_MMM --tests common_width \
    --records-dir data/records_test --out output/battery/target-width
```

A network trained with another `--target-psf-fwhm-arcsec` aims for another image, so neither its own
validation score nor the synthetic score of the battery compares it with the others. The test `common_width`
does. It runs only when it is named, takes any number of networks (about 1.5 seconds per field and network on
a laptop) and adds a section to `battery.md` and a key to `battery.json`.

- **Resolution.** Every output is smoothed from the width of its own target to a common width, 0.10 arcsec
  unless `--common-width` says otherwise, and the truth is smoothed once to that width. This happens in
  electrons, before any stretch, and the edges are mirrored as for the target. The missing width is the
  quadrature difference: 0.10, 0.075 and 0 arcsec for targets of 0, 0.066 and 0.10. The kernel is not simply a
  sampled Gaussian of that width: on pixels of 0.05 arcsec, 0.066 followed by 0.075 arcsec makes a star 11%
  too high at its peak. The kernel used turns the one sampled target into the other, so a network that
  reproduces its own target exactly is perfect at every target width
  (`euclid_polish_lab/eval/battery/matched_blur.py`).
- **Width of a target.** It is `target_psf_fwhm_arcsec` of the network's `origin.json`. A file without the
  setting is read as training reads it when it continues the network (0.066), and the report says so. No file,
  or a file that calls the width unknown, is an error. So is a target wider than the common width.
- **Truth.** `hr_test` holds the scene with its stars before the PSF and before any target blur: a star is one
  lit pixel with all its light. Every reader smooths it itself, so every common width is possible. The
  exception is a set made with `star_positions` `exact`: its stars are made for a blur of 0.066 arcsec. At
  0.10 arcsec they are up to 6% of the peak off, the same for every network, and a common width below 0.066 is
  refused.
- **What is reported**, for VIS and the mean of the NISP bands (every band is in the JSON): the PSNR at each
  knee; the light of stars and galaxies over that of the truth, in circles around the true positions, by VIS
  magnitude; the width of the mean star, which includes the scatter of the positions; and the light in sky
  where the truth has none. With a common width of 0.066 the PSNR of a network with that target is the
  synthetic score.
- **Faint stars.** The stars of the records end at VIS 25, and a star at five sigma has about VIS 27.3. The
  test therefore adds stars of VIS 25 to 29 to the test fields, with the colors of recorded stars, and
  measures what they change in the output. They pass through the mean training PSF
  (`data/euclid_psf_training`) and get photon noise. Without those PSF files the rows are missing and the
  report says why. The stars sit on pixel centers.
- **Errors** are jackknife errors over the fields. Differences to the first network are taken field by field,
  on the same stars, so they are much more certain than the values. `--fields N` takes the first N fields
  only.

The test does not measure sharpness against JWST or the pixel grid: `--tests resolution,grid` does, on the
outputs as they are.

## On synthetic sky

On the `test` split, which training never sees:

- **PSNR against knee** (`euclid_polish_lab/eval/knee_psnr.py`): the PSNR of `asinh(x / knee)` at 21 knees
  from 0.1 to 10⁴ e⁻, and its mean over log(knee), the **knee-integrated PSNR**. This is the number to compare
  networks with, because it does not depend on the knees they were trained with.
- **Stretched PSNR**: the same at the single knee of 100 e⁻, usually quoted for VIS.
- **Power spectra** (`euclid_polish_lab/eval/power_spectrum.py`, `euclid_polish_lab/eval/model_spectra.py`):
  amplitude and coherence with the truth at each scale. Power above 5 cycles per arcsec is beyond the sampling
  of the input.
- **Direction of the error** and the pixel-grid detector `AxisExcess`
  (`euclid_polish_lab/training/grid_penalty.py`).
- **Knee attribution** (`euclid_polish_lab/eval/knee_attribution.py`, `scripts/knee_pixel_types.py`): which
  input knees and bands a pixel of the result depends on.

## On real sky

- **Resolution against JWST** (`scripts/jwst_resolution.py`): Fourier ring correlation with NIRCam images of
  the NEXUS field in the nearest filter (VIS–F090W, Y–F115W, J–F150W, H–F200W), given as the period at which it
  falls to one half. The JWST image is registered to the Euclid input, never to a result. `lr` is the input
  itself, as a baseline.
- **Flux against the MER catalog** (`scripts/flux_conservation.py`): the Kron and aperture fluxes of the
  catalog, measured again on the input and on the result.
- **Injected sources** (`scripts/flux_injection.py`): how much light of a known source added to a real field
  comes back.
- The battery adds holes in bright galaxy centers, curves of growth, the light of galaxy outskirts and faint
  texture.

Say "x% sharper" or "x% blurrier" for a change in resolution; a signed percentage is ambiguous.

## Many targets

```bash
python scripts/eval_grouped.py --n 100                  # lens candidates, galaxies and synthetic stamps
python scripts/eval_catalog.py --grade A --max-n 20     # any catalog with id, ra, dec[, grade]
```

`eval_grouped.py` is also Sky › Targets in the console. Its groups are `A`, `B`, `C` (Euclid Q1 lens
candidates), `gal` (real field galaxies, from a catalog queried beforehand) and `syn-lens`, `syn-gal`, which
have a truth. Every object stores `SR.fits`, `original_stack.fits` and the identity of its model, so a new model
replaces only the results it changes. `scripts/render_nexus_comparisons.py` draws Euclid, result and JWST side by
side; JWST is a reference for shapes, not the truth.

## Studies and figures

- A **study** (`euclid_polish_lab/studies/`) freezes a comparison with its numbers, curves and figures under
  `tracking/studies/`, so it outlives the networks. Browse them in Figures › Studies.
- `paper_figures/build_figures.py` and `build_sr_result_prototype.py` build the manuscript figures, and
  `build_psf_noise_drafts.py` the PSF and noise figures. Some panels read files exported from the browser, from
  the folder in `EUCLIDPOLISH_FIGURE_EXPORTS`; set it, because its default is one person's folder.
  [`paper_figures/README.md`](../paper_figures/README.md) has the details.
- [Presentation figures](presentation_figures.md) explains the export from the console.
