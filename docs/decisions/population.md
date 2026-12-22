# Decisions behind the galaxy population

The measurements behind `euclid_polish_lab/population/` and `euclid_polish/sky/generation/priors/`. How the
model works is in [../population_model.md](../population_model.md).

## Noise removal of the galaxy colors

`noise_removal` of `fit_conditional_color_sfr_payload`, `COLOR_WEIGHT_ITERATIONS`

**The cause of the missing red galaxies** (2026-12-21). The forest picks real Q1 rows with the right share of
red galaxies. `one_gaussian` then pulls each toward the median of its neighborhood, by a Gaussian whose width
is the 16 to 84% half-width of the ordinary galaxies. Galaxies with VIS−H > 2.5 are 3.5 to 5 of these widths
away and are taken for noise, though H measures most of them at more than 15 sigma (median 28 at VIS 24 to
25.6). `measured_colors` assumes no shape: the true colors are measured colors of real rows, reweighted by
maximum likelihood.

**Held-out test.** The model is fitted to a random half of the color rows and draws for 15,000 galaxies of the
other half, with their own noise added. Means of three halves, with the error of the mean. Q1 rows with an
absurd reported NISP error (14%) are left out. Percent of galaxies:

| Q1, VIS | VIS−H | Measured | `one_gaussian` | `measured_colors` |
|---|---|---|---|---|
| 18 to 22 | > 2 | 7.16 ± 0.70 | 8.77 ± 0.92 | 10.02 ± 1.47 |
| 18 to 22 | > 2.5 | 0.00 | 0.66 ± 0.41 | 0.64 ± 0.22 |
| 22 to 23 | > 2 | 17.93 ± 0.14 | 14.40 ± 0.51 | 15.26 ± 0.96 |
| 22 to 23 | > 2.5 | 2.53 ± 0.14 | 1.67 ± 0.12 | 2.20 ± 0.16 |
| 23 to 24 | > 2 | 15.02 ± 0.39 | 13.47 ± 0.60 | 13.90 ± 0.49 |
| 23 to 24 | > 2.5 | 5.31 ± 0.41 | 3.97 ± 0.32 | 5.17 ± 0.31 |
| 23 to 24 | > 3 | 0.89 ± 0.19 | 0.40 ± 0.12 | 0.69 ± 0.13 |
| 24 to 25.6 | > 2 | 8.72 ± 0.06 | 4.23 ± 0.17 | 8.84 ± 0.10 |
| 24 to 25.6 | > 2.5 | 4.00 ± 0.08 | 0.73 ± 0.04 | 4.13 ± 0.01 |
| 24 to 25.6 | > 3 | 1.64 ± 0.04 | 0.04 ± 0.01 | 1.57 ± 0.04 |

The clear gain is at VIS > 23. At VIS 18 to 22 (360 galaxies per half) both make too many red galaxies, and at
VIS 22 to 23 both make too few with VIS−H > 2. On DR1, fitted to DR1, at VIS 24 to 25.6, VIS−H > 2.5 has
3.63 ± 0.03% measured, 0.38 ± 0.02% with `one_gaussian` and 3.57 ± 0.11% with `measured_colors`.
`faint_colors="at_limit"` hardly changes the test, because its galaxies are brighter than the limit or just
beyond it: 4.22 ± 0.08% in place of 4.13% on Q1.

**Star formation.** Median log SFR and share of quenched galaxies in seven bins of observed VIS−H, VIS 22 to
25.6: the difference from the held-out galaxies (rms, weighted by their number) falls from 0.19 to 0.08 dex and
from 1.8 to 1.2 points on Q1, and from 0.15 to 0.10 dex and from 4.2 to 0.6 points on DR1, where PHZ gives
nearly every galaxy an SFR. At VIS 22 to 23 on Q1 it is worse than `one_gaussian`: 0.32 against 0.24 dex and
3.2 against 2.9 points (0.41 dex and 3.7 points with `at_limit`). The reddest bin causes the difference in dex.
It has 44 measured and 34 drawn galaxies (26 with `at_limit`), and half of the drawn ones are quenched, so their
median falls to the quenched group. Without that bin it is 0.08 against 0.24 dex. Taking the SFR of the drawn
color's row, or lending a missing SFR from a random neighbor, left blue galaxies (VIS−H < 0.5) at VIS > 24 about
0.3 to 0.8 dex too high. The row's own SFR, with a loan from rows whose color its measurement allows, was the
best of the rules tried.

**Iterations.** Mean log likelihood of held-out rows (three halves) relative to 20 iterations: −0.1007 at 0,
−0.0044 at 10, 0.0012 at 30, 0.0019 at 50, 0.0021 at 100, 0.0020 at 200, each ± 0.0003. The peak, 100, was
taken. The share of red galaxies was not used. The model keeps one factor per row in place of one weight per
tree. That loses nothing on held-out rows: the log likelihood per row is 0.0058 ± 0.0006 higher (three halves,
50 trees).

**What it does not do: the noise across the color sequence.** Where the noise is much larger than the width of
the sequence, some of it stays: on a synthetic Gaussian population with five times more noise than width, a
third. On Q1 at VIS 23 to 24 the rank correlation of Y−J with J−H is 0.13 ± 0.01, against 0.29 ± 0.01 measured
and 0.23 ± 0.03 with `one_gaussian`.

**What it does not do: single bands that stick out.** More true colors have one NISP band far from the others.
Percent of the draws at VIS 24 to 25.6, before noise is added:

| Color | `one_gaussian` | `measured_colors` |
|---|---|---|
| Q1, Y−J beyond ± 1 | 0.82 ± 0.02 | 2.99 ± 0.04 |
| Q1, J−H beyond ± 1 | 0.99 ± 0.03 | 1.89 ± 0.08 |
| DR1, Y−J beyond ± 1 | 0.06 ± 0.01 | 1.53 ± 0.11 |
| DR1, J−H beyond ± 1 | 0.19 ± 0.02 | 0.84 ± 0.09 |

Of the Q1 rows with S/N > 8 in all three NISP bands, 0.3% have Y−J beyond ± 1 at VIS 24 to 25, and 2.1% at 25 to
25.6. On Q1, 87% of the weight behind these colors is on rows with a NISP band below 3 sigma, so at least part of
it is noise kept as true color. The excess is larger than the reported errors explain: colors of bright galaxies,
blurred by exactly these errors, come back with 0.1 to 0.7%. With the noise added back, the 95th percentile of Y−J
is 1.36, against 1.22 measured and 1.24 with `one_gaussian`. Leaving out the rows with absurd errors as candidates
is no cure: on one half the share went from 3.13 to 3.04%, and the held-out log likelihood fell by 0.032 ± 0.013
per row. If this tail matters for the NISP bands, an error scale per band, tested on held-out rows, is the next
thing to try, as a change of its own.

**What it does not do: the lens path.** It still makes too few faint red components, an older limit.
`sample_class_conditioned` asks the forest for a galaxy without a resolved radius, and only 3% of the rows at VIS
24 to 25 are such. Of the quenched Q1 rows there, 26.6% have VIS−H > 2.5, of its quenched draws with noise 5.7%
(1.9% with `one_gaussian`). Of the star-forming rows it is 6.1%, of the draws 1.5% (0.8%). At VIS 24.5 it finds 65
quenched rows. By weight 3.9% of them are red, and so are 4.2% of its true colors: the noise removal is right there,
the choice of rows is not.

**Cost.** The fit takes about 80 s more. The payload grows from 17.4 to 17.8 MB. A draw takes 1.0 to 1.5 ms
instead of 9, because the neighborhood needs no quantiles.

## Colors beyond the faint limit

`faint_colors` of `fit_conditional_color_sfr_payload`, `faint_limit_mag`

A color row needs a VIS S/N of 5. At VIS 25.4 to 25.6, 62% of the Q1 galaxies reach it, at 25.6 to 25.8 16%, and
at 26.0 to 26.2 1%. Those few are red (VIS−H > 2.5) in 17 ± 5% of the cases, all galaxies there in 3.1 ± 0.2%.
Yet 62% of the generated galaxies with VIS < 28 are fainter than VIS 25.5. `deepest_rows` gives them the colors of
these few rows, `at_limit` those of the rows at VIS 25.5. Generated true colors at VIS 25.8 to 26.2, and the
measured colors of all Q1 galaxies there, noise included:

| | Median VIS−H | VIS−H > 2.5 |
|---|---|---|
| All Q1 galaxies | 1.16 ± 0.01 | 2.9 ± 0.1% |
| `one_gaussian`, `deepest_rows` | 1.32 ± 0.02 | 0.3 ± 0.1% |
| `one_gaussian`, `at_limit` | 1.00 ± 0.01 | 0.0% |
| `measured_colors`, `deepest_rows` | 1.41 ± 0.01 | 7.6 ± 0.4% |
| `measured_colors`, `at_limit` | 1.06 ± 0.01 | 2.6 ± 0.2% |

So the limit changes the ordinary galaxies too. For the 62% beyond VIS 25.5 it makes the median VIS−H 0.3 mag bluer
with either noise removal. From `one_gaussian` with `deepest_rows` to `measured_colors` with `at_limit` the median
becomes 0.23 mag bluer.

**Red galaxies (VIS−H > 2.5) per arcmin²** with the magnitude and size laws of the prior. The catalog is
incomplete at H > 23, because these galaxies are too faint in VIS. COSMOS2025 is only a comparison; its color is
F814W−H, which is smaller than VIS−H for a red galaxy.

| H | Q1 catalog | `one_gaussian`, `deepest_rows` | `measured_colors`, `deepest_rows` | `measured_colors`, `at_limit` | COSMOS2025, F814W−H > 2.5 |
|---|---|---|---|---|---|
| 20 to 21 | 0.28 ± 0.01 | 0.35 ± 0.05 | 0.30 ± 0.03 | 0.30 ± 0.03 | 0.21 ± 0.01 |
| 21 to 22 | 0.88 ± 0.02 | 0.27 ± 0.04 | 0.93 ± 0.05 | 0.76 ± 0.04 | 0.85 ± 0.02 |
| 22 to 23 | 0.97 ± 0.02 | 0.02 ± 0.01 | 1.37 ± 0.06 | 0.96 ± 0.05 | 1.59 ± 0.03 |
| 23 to 24 | 0.46 ± 0.02 | 0.06 ± 0.02 | 2.14 ± 0.07 | 0.80 ± 0.04 | 1.57 ± 0.03 |

`measured_colors` therefore needs `at_limit`. Without it, every galaxy beyond the limit can get the red colors of
the deepest rows, which `one_gaussian` takes for noise. The two are separate settings so that a training pair can
tell their effects apart. Both are off by default.
