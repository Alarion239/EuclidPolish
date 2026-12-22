# Decisions behind the galaxy population

The measurements behind `euclid_polish_lab/population/` and `euclid_polish/sky/generation/priors/`. How the
model works is in [../population_model.md](../population_model.md).

## Noise removal of the galaxy colors

`noise_removal` of `fit_conditional_color_sfr_payload`, `COLOR_WEIGHT_ITERATIONS`, `faint_limit_mag`

**The cause of the missing red galaxies** (2026-12-21). The forest picks real Q1 rows with the right share of
red galaxies. `one_gaussian` then pulls each toward the median of its neighborhood, by a Gaussian whose width
is the 16 to 84% half-width of the ordinary galaxies. Galaxies with VIS−H > 2.5 are 3.5 to 5 of these widths
away and are taken for noise, though H measures them at 15 sigma and more. `measured_colors` assumes no shape:
the true colors are measured colors of real rows, reweighted by maximum likelihood.

**Held-out test.** The model is fitted to a random half of the color rows and draws for 15,000 galaxies of the
other half, with their own noise added. Means of three halves, with the error of the mean. Rows with an absurd
reported NISP error (14%) are left out. VIS 24 to 25.6:

| Percent of galaxies | VIS−H > 2 | > 2.5 | > 3 |
|---|---|---|---|
| Q1, measured | 8.72 ± 0.06 | 4.00 ± 0.08 | 1.64 ± 0.04 |
| `one_gaussian` | 4.23 ± 0.17 | 0.73 ± 0.04 | 0.04 ± 0.01 |
| `measured_colors` | 9.10 ± 0.28 | 4.22 ± 0.08 | 1.56 ± 0.03 |
| DR1, measured | 7.58 ± 0.13 | 3.63 ± 0.03 | 1.26 ± 0.01 |
| `one_gaussian`, fitted to DR1 | 2.90 ± 0.11 | 0.38 ± 0.02 | 0.01 ± 0.01 |
| `measured_colors`, fitted to DR1 | 7.32 ± 0.19 | 3.54 ± 0.10 | 1.21 ± 0.06 |

**Star formation.** Median log SFR and share of quenched galaxies in seven bins of observed VIS−H, VIS 22 to
25.6: the difference from the held-out galaxies (rms, weighted by their number) falls from 0.19 to 0.09 dex and
from 1.8 to 1.5 points on Q1, and from 0.15 to 0.10 dex and from 4.2 to 0.4 points on DR1, where PHZ gives
nearly every galaxy an SFR. Taking the SFR of the drawn color's row, or lending a missing SFR from a random
neighbor, left blue galaxies (VIS−H < 0.5) at VIS > 24 about 0.3 to 0.8 dex too high. The row's own SFR, with
a loan from rows whose color its measurement allows, was the best of the rules tried.

**Iterations.** Mean log likelihood of held-out rows (three halves) relative to 20 iterations: −0.1007 at 0,
−0.0044 at 10, 0.0012 at 30, 0.0019 at 50, 0.0021 at 100, 0.0020 at 200, each ± 0.0003. The peak, 100, was
taken. The share of red galaxies was not used.

**The faint limit.** At VIS 25.4 to 25.6, 62% of the Q1 galaxies reach VIS S/N 5, at 26.0 to 26.2 1%. Those
few are red (VIS−H > 2.5) in 17 ± 5% of the cases, all galaxies there in 3.1 ± 0.2%. The deepest leaves
consist of them, so without a limit 7.6% of the generated galaxies beyond VIS 25.8 are red, and 3.0% with it.

**Red galaxies (VIS−H > 2.5) per arcmin²** with the magnitude and size laws of the prior. The catalog is
incomplete at H > 23, because these galaxies are too faint in VIS. COSMOS2025 is only a comparison; its color is
F814W−H, which is smaller than VIS−H for a red galaxy.

| H | Q1 catalog | `one_gaussian` | `measured_colors` | COSMOS2025, F814W−H > 2.5 |
|---|---|---|---|---|
| 20 to 21 | 0.28 ± 0.01 | 0.27 ± 0.05 | 0.34 ± 0.03 | 0.21 ± 0.01 |
| 21 to 22 | 0.88 ± 0.02 | 0.22 ± 0.05 | 0.88 ± 0.04 | 0.85 ± 0.02 |
| 22 to 23 | 0.97 ± 0.02 | 0.01 ± 0.01 | 0.96 ± 0.04 | 1.59 ± 0.03 |
| 23 to 24 | 0.46 ± 0.02 | 0.02 ± 0.01 | 0.82 ± 0.04 | 1.57 ± 0.03 |

**What it does not do.** Where the noise is much larger than the width of the color sequence, some of it stays
across the sequence: on a synthetic Gaussian population with five times more noise than width, a third. On Q1
at VIS 23 to 24 the rank correlation of Y−J with J−H is 0.19 ± 0.04, against 0.29 ± 0.01 measured and
0.23 ± 0.03 with `one_gaussian`.

**Cost.** The fit takes about 80 s more. The payload grows from 17.4 to 17.8 MB. A draw takes 1.0 to 1.5 ms
instead of 9, because the neighborhood needs no quantiles.
