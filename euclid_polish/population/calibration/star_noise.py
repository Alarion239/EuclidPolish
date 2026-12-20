"""Noise of the Q1 photometry, lent to modeled star colors so that both can be compared."""

from __future__ import annotations

import numpy as np

from euclid_polish.io.tolerant import finite
from euclid_polish.population.calibration.star_sample import AB_ZEROPOINT_UJY_MAG, flux_measurement

#: Model colour draws borrow their measurement noise from a random star
#: among this many VIS-nearest Q1 colour stars (the noise donors).
_NOISE_DONOR_WINDOW = 16
#: Fewer donors than this leave the model colours intrinsic.
MIN_NOISE_DONORS = 5
#: The colour panels compare over this VIS quantile range of the donors.
COLOR_WINDOW_QUANTILES = (0.005, 0.995)
#: (model band, catalogue flux band, catalogue magnitude column).
_NOISE_BANDS = (
    ("VIS", "vis", "mag_vis"), ("Y_E", "y", "mag_y_e"),
    ("J_E", "j", "mag_j_e"), ("H_E", "h", "mag_h_e"),
)


def star_noise_donors(
    rows: list[dict[str, str]],
) -> tuple[np.ndarray, np.ndarray]:
    """VIS magnitudes and per-band flux errors [µJy] of the Q1 colour stars.

    The donors are the rows of the colour sample (``type`` star,
    POINT_LIKE_PROB ≥ 0.9, all four magnitudes) that also carry a positive
    aperture flux and error in every band. Each aperture error is scaled by
    the star's own aperture correction (total ÷ aperture flux), so it sits
    on the flux scale of the magnitudes the colours are made from. Sorted by
    VIS magnitude; shapes ``(n,)`` and ``(n, 4)``.
    """
    vis: list[float] = []
    sigma: list[list[float]] = []
    for row in rows:
        probability = finite(row.get("point_like_prob"))
        if row.get("type") != "star" or probability is None or probability < 0.9:
            continue
        magnitudes = [finite(row.get(column)) for _b, _f, column in _NOISE_BANDS]
        measurements = [flux_measurement(row, band) for _b, band, _c in _NOISE_BANDS]
        if any(value is None for value in magnitudes) or any(
            item is None or item[0] <= 0.0 for item in measurements
        ):
            continue
        sigma.append([
            measurement[1] * 10.0 ** (-0.4 * (magnitude - AB_ZEROPOINT_UJY_MAG))
            / measurement[0]
            for magnitude, measurement in zip(magnitudes, measurements, strict=True)
            if magnitude is not None and measurement is not None
        ])
        vis.append(float(magnitudes[0] or 0.0))
    order = np.argsort(np.asarray(vis, dtype=np.float64), kind="stable")
    return (
        np.asarray(vis, dtype=np.float64)[order],
        np.asarray(sigma, dtype=np.float64).reshape(-1, len(_NOISE_BANDS))[order],
    )


def noisy_magnitudes(
    magnitudes: dict[str, np.ndarray],
    donor_vis: np.ndarray,
    donor_sigma: np.ndarray,
    rng: np.random.Generator,
) -> dict[str, np.ndarray]:
    """Model magnitudes as the Q1 photometry would measure them.

    Each draw borrows the four flux errors of a random donor among the
    ``_NOISE_DONOR_WINDOW`` VIS-nearest Q1 stars and gets independent
    Gaussian flux noise in each band. The absolute error is kept
    (background-limited photometry), so a draw fainter than every donor
    takes the faintest donors' errors. A band whose noised flux is not
    positive has no magnitude (NaN), as a Q1 non-detection has none. The
    input arrays are not modified.
    """
    vis = np.asarray(magnitudes["VIS"], dtype=np.float64)
    donors = int(donor_vis.size)
    window = min(_NOISE_DONOR_WINDOW, donors)
    nearest = np.searchsorted(donor_vis, vis)
    low = np.clip(nearest - window // 2, 0, donors - window)
    chosen = low + rng.integers(0, window, size=vis.size)
    noised: dict[str, np.ndarray] = {}
    for index, (band, _flux_band, _column) in enumerate(_NOISE_BANDS):
        flux = 10.0 ** (-0.4 * (
            np.asarray(magnitudes[band], dtype=np.float64) - AB_ZEROPOINT_UJY_MAG
        ))
        flux = flux + donor_sigma[chosen, index] * rng.standard_normal(vis.size)
        positive = flux > 0.0
        noised[band] = np.where(
            positive,
            AB_ZEROPOINT_UJY_MAG - 2.5 * np.log10(np.where(positive, flux, 1.0)),
            np.nan,
        )
    return noised
