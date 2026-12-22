# Population model and calibration assumptions

Synthetic fields are generated from two point-process counts. For a field of
area (A), the numbers of stars and galaxies are

\[
N_\star\sim\operatorname{Poisson}(A\lambda_\star),\qquad
N_g\sim\operatorname{Poisson}(A\lambda_g).
\]

Positions are a homogeneous Poisson process: this is an explicit simulation
assumption, not a fitted claim about galaxy clustering.

## Stars

The stellar model uses Euclid data alone. Gaia DR3 counts are only overlaid
for comparison.

**Counts.** One straight differential-count law,

\[
\log_{10}(dN/dA/dm)=a_\star m+b_\star,
\]

over VIS 12--25. The Q1 query first requires `POINT_LIKE_PROB >= 0.9`; in each
0.1-mag VIS PSF-flux bin it reports both `SUM(POINT_LIKE_PROB)` as the expected
number of point sources without PHZ and `SUM(PHZ_STAR_PROB)` as the PHZ stellar
expectation. Both are divided by the released 63.1 deg² Q1 deep-field footprint
and the bin width. The raw number passing the point-source cut is retained
separately. The three deep fields are included; the separate
LDN 1641 commissioning field is excluded. Consecutive positive-count bins of
the PHZ-weighted counts are searched automatically for the widest interval
spanning at least 2.5 mag with \(R^2\geq0.99\); the slope and intercept of
that straight region are the law. Its analytical 12--25 integral sets the
generator surface density.

**Gaia comparison.** Native Gaia `G_AB` counts in three fixed 0.35-degree cones,
one at the center of each Q1 deep field (EDF-N, EDF-S, EDF-F), are binned at
0.5 mag and given their own straight-region fit. The fit records Gaia's slope
and its difference from the Q1 slope in standard errors; it never enters the
law. The diagnostic applies only the Gaia (E)DR3 Vega-to-AB zero-point offset
and does not transform Gaia G into VIS. The cones are retrieved synchronously
from the ARI Gaia DR3 TAP mirror; any TAP overflow fails closed instead of
caching a truncated sample.

**Colors.** A star of VIS magnitude \(m\) adopts the colors (VIS−Y, Y−J,
J−H) of one real Q1 point source in the 0.5-mag VIS-PSF bin holding \(m\),
drawn by its `PHZ_STAR_PROB`. The color sample is Euclid alone: point sources
(`POINT_LIKE_PROB >= 0.9`, up to 500 per 0.5-mag bin, no Gaia match required)
in the same three fixed fields, with 3-FWHM aperture fluxes at S/N ≥ 5 in all
four bands. Measurement noise is removed by one-component extreme
deconvolution (Bovy, Hogg & Roweis 2011) within the bin: the intrinsic
covariance is the observed covariance (robust 16–84 widths with the 4σ-clipped
correlation) minus the mean reported noise covariance, and a drawn row's true
colors are sampled from their Gaussian posterior. This is the galaxy color
forest's resampling with magnitude as the only condition, so the leaves
reduce to magnitude bins. Unlike the galaxy forest it deconvolves the three
colors jointly and in magnitudes: stars lie on a tight locus (Y−J and J−H
follow VIS−Y) that per-band deconvolution, or a Gaussian in flux-ratio space,
would widen. Bins with less than 25 star weight (the saturated bright end,
the faint end where Q1 stops classifying point sources) use their nearest
populated bin. A posterior-predictive gate re-noises every deconvolved row
with its own flux errors and requires the median and 16–84 width of each
color to match the raw catalog.

## Active Euclid-only galaxy model

The active galaxy model's brightness and size laws use exactly two Euclid
quantities:

\[
m=m_{\rm VIS,2FWHM},\qquad
r=\log_{10}(R_{e,\rm circ}/{\rm arcsec}),\qquad
R_{e,\rm circ}=R_{e,\rm major}\sqrt q.
\]

Q1 MER+PHZ aggregate counts set a continuous brightness density with a
three-segment bright bridge, the well-constrained main log-linear count law,
and a flat faint cap. The bridge ends at the fixed VIS joins
\(j_1=16.4\), \(j_2=19.0\), and \(j_3=20.9\). The main law then reaches an
empirical ceiling \(\rho_{\max}\), defined as the maximum observed Q1
VIS-2FWHM differential density. That density is held constant through VIS 29
rather than allowing the fitted count slope to keep rising beyond the MER
turnover. The plateau beyond the empirical 5\(\sigma\) range remains an
explicit, unsupported extrapolation. In log-density coordinates,

\[
\ell(m)=
\begin{cases}
a_1m+b_1, & 14\leq m<j_1,\\
a_2m+b_2, & j_1\leq m<j_2,\\
a_3m+b_3, & j_2\leq m<j_3,\\
a_m m+b_m, & j_3\leq m<m_{\rm flat},\\
\log_{10}(\rho_{\max}), & m\geq m_{\rm flat}.
\end{cases}
\]

The three bridge slopes \(a_1,a_2,a_3\) are fitted to the bright 0.1-mag
brackets with bin-integrated Poisson deviance, including zero-count bins. The
three joins are fixed, not fitted. Continuity with the main line determines
all bridge intercepts recursively,

\[
b_3=(a_m-a_3)j_3+b_m,\qquad
b_2=(a_3-a_2)j_2+b_3,\qquad
b_1=(a_2-a_1)j_1+b_2.
\]

Thus the bright bridge contributes only three fitted degrees of freedom: its
three slopes.

The radius calibration is also a bounded aggregate, not an object catalog.
It uses one straight conditional mean and one scatter at every magnitude,

\[
r\mid m\sim
\mathcal N\!\left(\mu_{23}+s(m-23),\,\sigma_r^2\right)
\quad\hbox{truncated to}\quad
\log_{10}(0.03)\leq r\leq\log_{10}(10).
\]

There is no bright-radius plateau, magnitude break, or separate broad
log-radius tail. Magnitude brackets with enough clean measurements enter the
fit through VIS 25.5, with each bracket capped in effective weight so the
millions of faint measurements do not erase the bright relation. The fitted
straight law itself applies across the complete VIS 14--29 generation range.

The science-clean radius selection requires `VIS_DET = 1`, positive VIS
Sérsic flux, `POINT_LIKE_FLAG IS NULL`, `SPURIOUS_FLAG = 0`,
`DET_QUALITY_FLAG < 4`,
`PHZ_GAL_PROB >= 0.5`, `SERSIC_VISNIR_FLAGS = 0`,
\(0.05<q<1\), \(0.302<n<5.45\), and
\(R_{e,\rm major}<2a_{\rm detection}\). The last cut uses the documented
0.1-arcsec VIS pixel scale for `SEMIMAJOR_AXIS`. No lower
\(R_e>0.16\) cut is imposed, so unresolved faint galaxies remain available.
Every grouped bin is weighted by `PHZ_GAL_PROB`.

Generation marginalizes the two-dimensional law over brightness and draws
circularized VIS Sérsic \(R_e\) first, then draws \(m\mid R_e\) from the same
joint law (and the empirical colors and SFR below) before choosing a donor.
It chooses a diversity-balanced TNG donor only from galaxies with at least one
natively large-enough orientation, then area-downsamples an eligible
orientation to that radius. It never enlarges a TNG stamp. The
normalized WebUI radius diagnostics keep two model marginals separate: one
weights the conditional radius law by the clean Q1 magnitude brackets, while
the other uses the complete generation law including its flat faint extension.
A circular Gaussian PSF at a MER photometric FWHM, drawn from the empirical Q1
FWHM distribution conditional on the sampled VIS 2FWHM magnitude, is used to
measure the resized stamp (its PSF-convolved VIS flux within a radius of one
FWHM), and one shared four-band factor matches the drawn 2FWHM flux. COSMOS,
detection-radius, and Kron-radius plots are diagnostic overlays only.

The image boundary is explicit throughout this path: `TNGView` identifies one
atlas orientation without loading its pixels, `TNGRenderer` owns the caches and
scientific transforms, and `RenderedTNG` pairs a clean electron `Image` with
typed render provenance. Native SKIRT data lives in a
`TNGSurfaceBrightnessImage` in MJy/sr at a physical pc/pixel scale until the
renderer converts it to the project-wide electron image at the Euclid angular
pixel scale.

For a donor with native VIS half-light radius \(R_{e,\rm native}\) pixels on
the 0.05-arcsec grid, the spatial downsampling factor is

\[
s_0=\frac{R_{e,\rm requested}}
          {0.05\,R_{e,\rm native}} \leq 1.
\]

The renderer applies this nominal shrink-only scale from the donor's
pre-measured native radius; it does not remeasure the final rendered half-light
radius. If a sampled radius exceeds the available donor support, generation
rejects and redraws that geometry within a bounded retry instead of
interpolating or clamping it. Finite render support can still clip a large
native footprint, and the source catalog
records `render_support_clipped` so bounded image support remains explicit.
The requested radius is a model parameter, not a post-render measurement.
Spatial downsampling does not set brightness. After downsampling, the
independent common four-band flux factor is
\(c=F_{\rm goal,2FWHM}/F_{\rm measured,2FWHM}\).

Two measured errors of these steps have a switch, off by default. The stored native radius is one native pixel
too small (`TNGSettings.halflight_radius`), and \(F_{\rm measured}\) assumes a Gaussian PSF in an aperture that
ends at the galaxy's stamp (`SkySimulatorConfig.vis_aperture`). The numbers are in
[the decisions](decisions/forward_model.md#brightness-of-a-galaxy).

## Empirical colors and SFR (v15)

No per-galaxy redshift is assigned. All remaining photometric and physical
properties — the three NISP/VIS 2FWHM flux ratios and the star-formation
rate — are resampled from real Q1 catalog rows through a conditional
random forest (quantile-forest construction: Meinshausen 2006; Ćevid et
al. 2022). Trees partition the \((m_{\rm VIS,2FWHM}, \log_{10}R_e)\) plane
into regions of homogeneous colors and SFR; a synthetic galaxy adopts the
measured fluxes and SFR of one catalog neighbor drawn from its matching
leaves across trees. Because a forest's leaves are adaptively chosen bins,
this samples the observed joint \(p(\hbox{colors},{\rm SFR}\mid m,R_e)\)
with no functional form; out-of-support queries land in the terminal
leaves (nearest populated data, never an invented trend). The redshift
dependence of colors enters implicitly through the empirical color
distributions at each magnitude.

MER NISP fluxes are forced photometry at the VIS position, so faint rows
carry unbiased but noisy measurements (negative fluxes are kept — cutting
them would truncation-bias the faint colors). Color-training rows do
require VIS 2FWHM S/N ≥ 5: the VIS flux sits in the ratio denominator, so
below its own noise the measured ratios blow up non-Gaussianly and carry no
color information; fainter generated magnitudes terminal-pool at the
deepest rows above the floor.

Two settings of `fit_conditional_color_sfr_payload` say how the colors are
treated: `noise_removal` and `faint_colors`. The console offers both beside the
fit (Synthetic › Galaxies › Prior) and starts from those of the active
calibration, so a refit keeps them. In `scripts/run_dr1_population_calibration.py`
they are `--color-noise-removal` and `--faint-colors`. Set `measured_colors` and
`at_limit` together: that is the recommended pair. It is off by default, because no
network has been trained on its galaxies. A payload with both defaults has version 2;
any other has version 3 and names them. [Why, with numbers](decisions/population.md).

**`noise_removal="one_gaussian"`** (the default) is analytic
one-component extreme deconvolution (Bovy, Hogg & Roweis 2011) within each
drawn neighborhood, on robust statistics (weighted-median location, 16–84
half-width observed spread, and a junk-tail-trimmed mean of the reported
noise variances — a few percent of MER rows report errors hundreds of times
the typical σ): the intrinsic variance is observed minus noise, and the
drawn row's true ratio is sampled from its Gaussian posterior. Bright rows
come back essentially raw; noise-dominated faint neighborhoods collapse
toward the local color relation. Colors far from the median are taken for
noise, so most of the faint red galaxies are lost.

**`noise_removal="measured_colors"`** assumes no shape for the true colors. They
are the measured colors of the neighborhood's own rows, with new weights: the
nonparametric maximum-likelihood estimate (Laird 1978), found at fit time by
expectation maximization in every leaf under each row's own noise (independent
NISP errors and the VIS error that the three ratios share). The fit stores one
factor per row, its mean over the trees. A draw picks a row \(i\) as above and
then its true color from the row's posterior, the measured color of row \(j\)
with probability \(p_j \propto w_j\,L_{ij}\), where \(w_j\) is the new weight and
\(L_{ij}\) the density of what row \(i\) measured if color \(j\) were true. Rows with a
zero or negative ratio are no candidates, but their measurements count. The
star formation is that of row \(i\); if PHZ gives none, that of a neighbor whose
color row \(i\)'s measurement allows.

**`faint_colors`** is about galaxies fainter than the magnitude where half of the
catalog reaches the S/N floor (VIS 25.5 in Q1), which are more than half of the
generated ones. `deepest_rows` (the default) draws their colors from the few rows
beyond it, which are redder than the galaxies there. `at_limit` gives them the
colors at that magnitude. The two settings are independent, so that their effects
can be told apart, but `measured_colors` needs `at_limit`: with `deepest_rows` it
keeps the red galaxies of the deepest rows too and makes too many of them.

Rendering anchors the VIS 2FWHM aperture flux with one shared scalar as
before, then multiplies the three NISP planes by scalars that realize the
drawn flux ratios exactly. The drawn SFR steers only the TNG donor choice:
a Gaussian kernel in log-SFR percentile rank (catalog rank against the
atlas rank, zero-SFR donors sharing one censored bottom rank), widened
until at least 64 donors contribute effectively. Strong-lens systems keep
their redshift-driven geometry and achromatic Tolman dimming, but their
deflector and source colors come from the same empirical model,
conditioned on quenched and star-forming rows respectively.

The forest is grown by scikit-learn at fit time only and exported as plain
arrays into the fingerprinted artifact; generation traverses it in NumPy.

## Current scope and validation status

Version 15 contains the continuous three-slope bright bridge/main/flat
brightness law, whose flat level is re-derived from the observed Q1 count
peak, the single straight, no-tail circularized-Sérsic-radius law, the
magnitude-conditioned MER aperture-FWHM distribution, and the color+SFR
forest above. It is the only supported population artifact contract; older
versions must be refitted before use. The fitting step reads no TNG image; TNG
is used only after activation as an SFR-rank-matched morphology donor. This deliberately modest
model aims for plausible source counts and sizes rather than an exact
catalog replica.

## What is fitted versus imposed

The main Q1 brightness coefficients, three bright-bridge slopes, Q1
differential-density peak, straight radius intercept and slope, radius
scatter, and the entire conditional color+SFR joint (resampled catalog
rows) are data-derived. The fixed VIS joins 16.4, 19.0, and 20.9, finite
14--29 magnitude range, policy of holding the count density flat at the
observed peak, radius bounds, homogeneous positions, Poisson scene counts,
the Gaussian measurement model behind the noise removal of the colors, and the
SFR-rank kernel for TNG donor assignment are imposed choices. No COSMOS or
TNG distribution is fitted.
