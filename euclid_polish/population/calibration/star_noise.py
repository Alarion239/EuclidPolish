"""Noise of the Q1 photometry, lent to modeled star colors so that both can be compared."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from euclid_polish.io.tolerant import finite
from euclid_polish.population.calibration.star_sample import (
    AB_ZEROPOINT_UJY_MAG,
    POINT_LIKE_MIN,
    Row,
    flux_measurement,
)

#: Magnitudes of some stars per band, one array element per star.
Magnitudes = dict[str, np.ndarray]

#: Band name and its magnitude column in the catalogs.
MAGNITUDE_COLUMNS = {"VIS": "mag_vis", "Y_E": "mag_y_e", "J_E": "mag_j_e", "H_E": "mag_h_e"}
#: Fewer donors than this leave the model colors intrinsic.
MIN_NOISE_DONORS = 5
#: The color panels compare over this VIS quantile range of the donors.
COLOR_WINDOW_QUANTILES = (0.005, 0.995)
#: Model color draws borrow their measurement noise from a random star
#: among this many VIS-nearest Q1 color stars (the noise donors).
_NOISE_DONOR_WINDOW = 16
_FLUX_BANDS = ("vis", "y", "j", "h")


def star_noise_donors(rows: Iterable[Row]) -> tuple[np.ndarray, np.ndarray]:
    """VIS magnitudes and per-band flux errors [µJy] of the Q1 color stars.

    The donors are the rows of the color sample (``type`` star,
    POINT_LIKE_PROB ≥ 0.9, all four magnitudes) that also carry a positive
    aperture flux and error in every band. Each aperture error is scaled by
    the star's own aperture correction (total ÷ aperture flux), so it sits
    on the flux scale of the magnitudes the colors are made from. Sorted by
    VIS magnitude; shapes ``(n,)`` and ``(n, 4)``.
    """
    vis: list[float] = []
    sigma: list[list[float]] = []
    for row in rows:
        if not is_point_star(row):
            continue
        magnitudes = [
            found for column in MAGNITUDE_COLUMNS.values() if (found := finite(row.get(column))) is not None
        ]
        measurements = [
            found for band in _FLUX_BANDS
            if (found := flux_measurement(row, band)) is not None and found[0] > 0.0
        ]
        if len(magnitudes) == len(measurements) == len(_FLUX_BANDS):
            vis.append(magnitudes[0])
            sigma.append([
                error * 10.0 ** (-0.4 * (magnitude - AB_ZEROPOINT_UJY_MAG)) / flux
                for magnitude, (flux, error) in zip(magnitudes, measurements, strict=True)
            ])
    order = np.argsort(np.asarray(vis, dtype=np.float64), kind="stable")
    return (
        np.asarray(vis, dtype=np.float64)[order],
        np.asarray(sigma, dtype=np.float64).reshape(-1, len(_FLUX_BANDS))[order],
    )


def is_point_star(row: Row) -> bool:
    """Whether a Q1 row is classified as a star and is clearly a point source."""
    probability = finite(row.get("point_like_prob"))
    return row.get("type") == "star" and probability is not None and probability >= POINT_LIKE_MIN


def noisy_magnitudes(
    magnitudes: Magnitudes, donor_vis: np.ndarray, donor_sigma: np.ndarray, rng: np.random.Generator,
) -> Magnitudes:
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
    noised: Magnitudes = {}
    for index, band in enumerate(MAGNITUDE_COLUMNS):
        flux = 10.0 ** (-0.4 * (np.asarray(magnitudes[band], dtype=np.float64) - AB_ZEROPOINT_UJY_MAG))
        flux = flux + donor_sigma[chosen, index] * rng.standard_normal(vis.size)
        positive = flux > 0.0
        noised[band] = np.where(
            positive,
            AB_ZEROPOINT_UJY_MAG - 2.5 * np.log10(np.where(positive, flux, 1.0)),
            np.nan,
        )
    return noised
