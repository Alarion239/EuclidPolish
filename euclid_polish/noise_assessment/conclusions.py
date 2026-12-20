"""What the assessment can and cannot conclude: fixed limitations and recommendations."""

from __future__ import annotations

from typing import Any

LIMITATIONS = (
    "Official MER RMS maps represent total uncertainty, including source photon noise; they are not "
    "background-only measurements.",
    "Tile-to-observation associations are available. Exact per-pixel LayersStorage, rejection decisions, "
    "and MER contributing exposure lists were not supplied by the queried public metadata.",
    "Conditional Monte Carlo medians use actual retrieved exposure times, photometric scales and bilinear"
    " weights. They are not a verified reproduction of the MER stack.",
    "Native RMS products do not specify pixel covariance or covariance with the supplied background "
    "model. Predictions assume diagonal native covariance; transformation-induced covariance is retained.",
    "VIS PSF snapshot coordinates are absent from the released grid header. Equal-width grid-cell mapping"
    " is inferred; VIS matching results remain provisional.",
    "The NIR supplied PSF is constant per detector. Finite PSF support, sampling, spatial variation, and "
    "background/registration residuals can affect differences; residuals are not clipped away.",
    "The 44-pointing survey uses one central 256-pixel patch per pointing, plus four saved examples; it "
    "does not rerun all 4,400 original VIS tiles.",
    "Uncertainty intervals group pointings sharing exposures. Patch blocks and overlapping data do not "
    "count as independent observations. Small group counts limit precision.",
    "Retrieved bytes have SHA256 checksums verified on cache reuse. Authoritative full-source checksums "
    "were unavailable; multipart S3 ETags are recorded but not interpreted as checksums.",
    "Bright-star MER RMS maps contain repeated, extremely large values while the INVALID bit is clear. "
    "These sentinel-like values are retained, not removed using an invented threshold. Their presence "
    "limits interpretation of the official median and especially the mean-square RMS.",
    "NIR background headers can retain earlier astrometry. Subtraction uses matching native DET_ID and "
    "pixel indices, as defined by the product documentation; the sky-WCS discrepancy is recorded.",
)

_RECOMMENDATIONS = (
    "Do not replace background noise with the median of a total-RMS map. Preserve the distinction between"
    " background scatter, source photon variance, and processing covariance.",
    "Retain source brightness, saturation/halo diagnostics, coverage, and aperture-sum variance in any "
    "future estimator; a single global MAD cannot establish these properties.",
    "Use the exposure-difference residuals and connected-pointing intervals to decide whether a variance "
    "model meets the predeclared 5% amplitude target. Keep unexplained residual structure visible.",
    "Obtain exact MER layer/rejection metadata and verified VIS PSF snapshot coordinates before using "
    "this diagnostic to certify a replacement generator against MER noise.",
    "Keep active calibrations and generation unchanged until a separate, reviewed generation-model change"
    " is supported by the measured covariance and source-noise evidence.",
)


def recommendations(mer: list[dict[str, Any]]) -> list[str]:
    """The recommendations; the bright-star patch leads them when it is measured."""
    stress = next(
        (r for r in mer if r["kind"] == "extreme" and r["band"] == "VIS" and r["status"] == "measured"), None
    )
    if stress is None:
        return list(_RECOMMENDATIONS)
    return [
        f"The saved bright-star VIS patch has legacy MAD {stress['legacy_mad']:.3f}, "
        f"versus median official total RMS {stress['official_rms_median']:.3f} "
        f"({stress['mad_to_total_rms_ratio']:.2f} times larger). The retained halo structure "
        "shows why the current masked statistic cannot alone establish a noise amplitude.",
        *_RECOMMENDATIONS,
    ]
