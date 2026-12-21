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
