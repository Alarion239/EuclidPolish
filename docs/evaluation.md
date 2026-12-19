# Evaluation

Synthetic fields have a known truth but only contain what the simulation contains. Real fields have no truth.
Both kinds of test are needed: defects such as empty galaxy centers or painted texture can be absent in one and
clear in the other.

## Which model runs

`eval.ensemble_infer.load_eval_ensemble()` gives the model of the evaluations of real targets:

1. the network that the registry names as production;
2. else the active members combined by the spatial gate;
3. else their plain mean, with a warning.

For a single network in your own code use `ep.load_model` ([inference](inference.md)). Other tools take a
model by name:

| Name | Model |
|---|---|
| `production` | What the registry names |
| `universal:member_NNN` | One network |
| `milestone:member_NNN@STEP` | The state of a network at a kept step |
| `member:NNN`, `mean`, `gate:<name>` | One ensemble member, the mean, a spatial gate |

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

- **PSNR against knee** (`eval/knee_psnr.py`): the PSNR of `asinh(x / knee)` at 21 knees from 0.1 to 10⁴ e⁻, and
  its mean over log(knee), the **knee-integrated PSNR**. This is the number to compare networks with, because
  it does not depend on the knees they were trained with.
- **Stretched PSNR**: the same at the single knee of 100 e⁻, usually quoted for VIS.
- **Power spectra** (`eval/power_spectrum.py`, `eval/model_spectra.py`): amplitude and coherence with the truth
  at each scale. Power above 5 cycles per arcsec is beyond the sampling of the input.
- **Direction of the error** and the pixel-grid detector `AxisExcess` (`training/grid_penalty.py`).
- **Knee attribution** (`eval/knee_attribution.py`, `scripts/knee_pixel_types.py`): which input knees and bands
  a pixel of the result depends on.
- **Spread between members** (`eval/ensemble_diagnostics.py`). Networks trained alike make similar errors, so
  their spread is not an uncertainty.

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

## Combining several networks

An older way to get one result from several networks, kept for old results. The spatial gate
(`eval/spatial_gate.py`) is a small convolutional network that gives each member a weight per pixel and band; the
result is the weighted mean. Networks with several knees, used alone, have replaced it.

```bash
python scripts/fit_spatial_gate.py fit --out-name spatial_gate_trial
python scripts/fit_spatial_gate.py compare --gates spatial_gate_combiner spatial_gate_trial
```

It fits on stored results of the active members on the `validate` split and never writes the production gate.
`--members used` keeps the members with a weight of at least 0.5% somewhere. Do not edit
`eval/spatial_gate_fit.py` during a fit: TensorFlow reads the source again. `eval/combiner.py` holds still older
combiners, only to read old files.

## Studies and figures

- A **study** (`euclid_polish/studies/`) freezes a comparison with its numbers, curves and figures under
  `tracking/studies/`, so it outlives the networks. Browse them in Figures › Studies.
- `paper_figures/build_figures.py` and `build_sr_result_prototype.py` build the manuscript figures, and
  `build_psf_noise_drafts.py` the PSF and noise figures. Some panels read files exported from the browser, from
  the folder in `EUCLIDPOLISH_FIGURE_EXPORTS`; set it, because its default is one person's folder.
  [`paper_figures/README.md`](../paper_figures/README.md) has the details.
- `scripts/render_poster_combiner_triptych.py` draws the poster target with a spatial gate, so it needs one.
- [Presentation figures](presentation_figures.md) explains the export from the console.
