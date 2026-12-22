# Production models

Which network was production, and the scores it was chosen by. The registry (`ckpt/ensemble_registry.json`) has
the current one. Score means the knee-integrated PSNR, averaged over the four bands, on the 100 synthetic test
fields of the time; scores on different test fields cannot be compared.

## Member 279, since 2026-11-25

A fork of member 257 with the real-sky penalty, its mask and blank pixels. It is not one-shot; the recipe of a
new network is [another](training.md#the-euclidpolish-recipe).

## Member 257

15 million steps without blank pixels and without the real-sky penalty. The comparison with 238 on 2026-10-29 and
30 became the model test battery; its scripts and reports are in `docs/model_battery/drivers_20261030/`.

## Member 238, since 2026-10-21

The first single network as production: depth 16, the eight knees from 10⁻³ to 10⁴ e⁻, a learned output knee,
balanced L2 loss, isotropy penalty 0.5 with the default scales, ICNR, no bootstrap, PSF warp up to 5 px,
saturation mask 0.5, 1.9 million steps (8.3 GPU hours). It was trained with the noise model v5, which averaged
the exposures, and the star prior v6.

- Score 62.13 dB (VIS 56.52, Y 66.32, J 63.24, H 62.43). On the test fields before 2026-10-20 it had 62.07 dB
  and the spatial gate that was production before it 61.13 dB.
- Member 227 (15.5 million steps, 66 GPU hours) had the highest score, 62.81 dB, but painted a pixel-axis grid
  into faint real sky: the grid detector (z of 3 or more) flagged 26.1% of its real tiles, against 3.2% for 238.
  The synthetic score does not see this, so real sky is judged separately.
- Known defects at the time: empty centers in some bright real galaxies, because training had no bright
  extended cores, and faint synthetic texture painted onto smooth light.

## Spatial gates, until 2026-10-21

A gate over 18 networks (170 to 204). All gate files are in the lab notebook as `gates-20261021-161735.zip`.

## Depth

One network each. At 200,000 steps, depth 32 (member 217) scored 0.25 dB above depth 16 (214) for 1.5 times the GPU time, and
depth 8 (216) 0.50 dB below. 214 drew 8 crops per field, the other two 16.

## ICNR

Off by default for new networks in the console from 2026-10-25, when the isotropy penalty was expected to
remove the checkerboard of the pixel shuffle. It did not, so ICNR is on again there since 2026-11-18: at 200,000
steps member 255, without ICNR, kept a corner spike in VIS of 867 times the expectation, against 48 for its twin
249 with ICNR. This is one seed each.
