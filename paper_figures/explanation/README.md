# Explanation figures

Layouts of the figures that explain the method. Every picture is a named slot. A slot shows a labeled placeholder until
`images/explain/<slot>.png` exists, so the final pictures can be added without touching a layout.

| File | Figure |
|---|---|
| `fig_overview.tex` | Training on simulated skies, use on the real sky |
| `fig_clean.tex` | Making a clean image: one galaxy, then one sky |
| `fig_psf.tex` | Measuring the PSF |
| `fig_noise.tex` | Building the noise, beside real empty sky |
| `fig_artifacts.tex` | Artifacts: alone, simulated, real |
| `fig_dirty_feedin.tex` | From the clean image to the simulated Euclid image: one field below, what each step applies above |
| `fig_dirty_snake.tex` | Alternative with six large panels. The paper needs one of the two |
| `fig_training.tex` | What the training rewards |

`./build.sh` writes `preview.pdf` and `preview.slots`, which lists every slot with its size in cm and what belongs in it.

In the paper: `\input{explain_preamble}` after `\input{architecture_preamble}`, then `\input{fig_...}` where the figure
belongs. Every figure is 18 cm wide, the text width of AASTeX, and must not be scaled.

## Filling the slots

- Save the pixels themselves, enlarged by a whole number without smoothing, at 300 dpi or more: 4.5 cm is 530 pixels.
  The picture must have the shape of its slot, or it is stretched.
- Make every picture with a Python script, so that it can be made again.
- `dirty_*`: VIS only, inverted gray scale (bright is dark, empty sky is white). One crowded crop of about 64 Euclid pixels
  (6.4 arcsec), so that single pixels can be seen. It needs a few galaxies, a star, an artifact that crosses empty sky, and a
  blank patch at least 8 pixels wide. Draw the stars of the clean image as small dots.
  All `dirty_` images of the sky share one brightness scale. `dirty_blank` is white where pixels are valid and black where they are blank.
- `noise_*`: draw as many sheets as the example has exposures.
- `training_*_k*`: show `arcsinh((x + f) / k)`, the form that the loss uses.
- `training_spectrum_*`: average over many fields, from the error after the stretch.

## Statements that depend on the final network

The captions describe the recipe of network 291. Check them again when the final network is fixed:

- `fig_artifacts.tex`, column persistence: only true if the network is trained with `nisp_artefacts = real`; 291 was not.
- `fig_clean.tex`: shares of views with a slight blur (half), smooth light (one in five) and brighter galaxies (one in twenty),
  and how the measurement noise is removed from the colors.
- `fig_noise.tex`: two to six exposures. `fig_psf.tex`: 44 regions and 13 rotations.
- `fig_training.tex`: eight brightness scales, and the two penalties.
- `fig_overview.tex`, `fig_clean.tex`: the 0.066 arcsec blur of the target.
