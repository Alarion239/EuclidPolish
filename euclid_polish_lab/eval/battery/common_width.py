"""Test 10 — networks with different training targets, compared at one resolution.

A network trained on a sharper target makes sharper images, so its score against its own target can not be
held against that of another. Here every output is first smoothed from the width of its own target
(``target_psf_fwhm_arcsec`` of its ``origin.json``) to a common one, in electrons, and compared with the scene
smoothed once to that width (:mod:`.matched_blur`). The truth is the ``hr_test`` record: the scene with its
stars, before any smoothing. Per network and band, with jackknife errors over the test fields:

* the PSNR at every knee, and its mean over the knees;
* the light of stars, of faint stars added to the fields (:mod:`.star_injection`) and of galaxies: the summed
  light of the output in circles around the true positions over that of the truth, by VIS magnitude;
* the width of the mean image of the stars, each centered on its true pixel. It holds the scatter of the
  positions too;
* the light where the truth has none: mean, scatter and the share of pixels above the noise level.

The test runs only when it is named (``--tests common_width``). The differences to the first network are
taken field by field, on the same stars.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from functools import cache
from typing import Any

import numpy as np
from scipy.optimize import least_squares

from euclid_polish.config import Config
from euclid_polish.forward.record_sets.files import sources_path
from euclid_polish.instrument import EUCLID
from euclid_polish.photometry import ab_mag_to_electrons, electrons_to_ab_mag
from euclid_polish.sky.generation.scene_stars import star_band_magnitudes_from_record
from euclid_polish.sky.generation.source_catalog import read_sources
from euclid_polish.training.run_setup import loss_floor_e
from euclid_polish.training.target_blur import TARGET_PSF_FWHM_ARCSEC
from euclid_polish_lab.eval.battery import growth, star_injection
from euclid_polish_lab.eval.battery.common import BANDS, SHORT, Battery, ModelInfo, field_key, field_truth
from euclid_polish_lab.eval.battery.jackknife import estimate, leave_one_out
from euclid_polish_lab.eval.battery.matched_blur import (
    missing_fwhm,
    narrowest_truth,
    to_common_width,
    trained_target_fwhm,
)
from euclid_polish_lab.eval.knee_psnr import KNEE_GRID_E, integrated_psnr, knee_psnr

NAME = "common_width"
PIXEL = EUCLID.hr_scale_arcsec

#: VIS magnitude ranges of each population.
MAG_RANGES: Mapping[str, tuple[tuple[float, float], ...]] = {
    "stars": ((14, 19), (19, 22), (22, 24), (24, 25.5)),
    "added_stars": ((25, 26), (26, 27), (27, 27.5), (27.5, 28), (28, 28.5), (28.5, 29)),
    "galaxies": ((17, 22), (22, 23), (23, 24), (24, 25), (25, 26), (26, 27), (27, 28)),
}
POINT_LIKE = ("stars", "added_stars")
#: Radius of the circle around a star, and of the smallest around a galaxy (arcsec).
STAR_RADIUS = 0.3
#: The light of a galaxy in the source catalog of the records, electrons, in band order.
FLUX_COLUMNS = ("flux_vis_e", "flux_y_e", "flux_j_e", "flux_h_e")
#: A galaxy's circle has this many of its half-light radii, up to the largest radius (arcsec).
GALAXY_RADII, LARGEST_RADIUS = 2.0, 3.0
#: A source counts if the truth has at most this many times its own VIS light in its circle.
MAX_BLEND = 1.3
#: Pixels at the border that no circle or stamp reaches: outputs are too faint there.
BORDER = 12
#: Half the side of the star stamps, HR pixels.
STAMP_HALF = 8
#: Empty sky: pixels where the truth of every band is below this share of the noise level.
EMPTY = 0.1
#: Columns of the statistics: the bands, and the mean of the three NISP bands.
COLUMNS = (*SHORT, "NISP")


# --------------------------------------------------------------------------- #
# one field
# --------------------------------------------------------------------------- #

def circle_sums(image: np.ndarray, x: float, y: float, radius_arcsec: float) -> np.ndarray:
    """The light per band of the pixels whose centers lie within a radius of the pixel nearest ``(x, y)``."""
    reach = int(radius_arcsec / PIXEL + 1e-9)
    offsets = np.arange(-reach, reach + 1)
    inside = np.hypot(offsets[:, None], offsets) * PIXEL <= radius_arcsec + 1e-9
    return _stamp(image, x, y, reach)[inside].sum(axis=0)


def _stamp(image: np.ndarray, x: float, y: float, reach: int) -> np.ndarray:
    ix, iy = int(round(x)), int(round(y))
    return image[iy - reach:iy + reach + 1, ix - reach:ix + reach + 1]


class _Population:
    """Sums over the sources of one kind in one field, by magnitude range."""

    def __init__(self, kind: str) -> None:
        self.ranges = MAG_RANGES[kind]
        n, bands, side = len(self.ranges), len(BANDS), 2 * STAMP_HALF + 1
        self.count = np.zeros(n)
        self.light = np.zeros((n, 2, bands))                    # output, truth
        self.stamps = np.zeros((n, 2, side, side, bands))       # each star divided by its light

    def bin_of(self, mag_vis: float) -> int | None:
        return next((i for i, (lo, hi) in enumerate(self.ranges) if lo <= mag_vis < hi), None)

    def add(self, output: np.ndarray, truth: np.ndarray, x: float, y: float, mag_vis: float,
            radius_arcsec: float, own_e: np.ndarray, *, point_like: bool) -> None:
        """Count a source with the light ``own_e`` per band, unless it is near the border or blended."""
        place = self.bin_of(mag_vis)
        reach = max(radius_arcsec / PIXEL, STAMP_HALF) + BORDER
        if place is None or not (reach <= x < truth.shape[1] - reach and reach <= y < truth.shape[0] - reach):
            return
        true_light = circle_sums(truth, x, y, radius_arcsec)
        if true_light[0] > MAX_BLEND * own_e[0]:
            return
        self.count[place] += 1
        self.light[place] += circle_sums(output, x, y, radius_arcsec), true_light
        if point_like:
            for k, image in enumerate((output, truth)):
                self.stamps[place, k] += _stamp(image, x, y, STAMP_HALF) / own_e

    def arrays(self, kind: str) -> dict[str, np.ndarray]:
        out = {f"{kind}_count": self.count, f"{kind}_light": self.light}
        return {**out, f"{kind}_stamps": self.stamps} if kind in POINT_LIKE else out


def measure_sources(output: np.ndarray, truth: np.ndarray, sources: Sequence[Mapping[str, Any]]
                    ) -> dict[str, np.ndarray]:
    """The sums over the recorded stars and galaxies of one field, both images at the common width."""
    stars, galaxies = _Population("stars"), _Population("galaxies")
    vis = Config.get_band(BANDS[0])
    for source in sources:
        if source["type"] == "star":
            magnitudes = star_band_magnitudes_from_record(dict(source))
            stars.add(output, truth, source["x_pix"], source["y_pix"], magnitudes[BANDS[0]], STAR_RADIUS,
                      _electrons(magnitudes), point_like=True)
        elif source["type"] == "galaxy" and not source.get("off_field"):
            own = np.array([source[name] for name in FLUX_COLUMNS])
            radius = float(np.clip(GALAXY_RADII * source["re_arcsec"], STAR_RADIUS, LARGEST_RADIUS))
            galaxies.add(output, truth, source["x_pix"], source["y_pix"],
                         float(electrons_to_ab_mag(own[0], vis)), radius, own, point_like=False)
    return {**stars.arrays("stars"), **galaxies.arrays("galaxies")}


def _electrons(magnitudes: Mapping[str, float]) -> np.ndarray:
    return np.array([ab_mag_to_electrons(mag, Config.get_band(name)) for name, mag in magnitudes.items()])


def measure_added(response: np.ndarray, stars: star_injection.AddedStars, common: float,
                  scatter: np.ndarray) -> dict[str, np.ndarray]:
    """The sums over the added stars of one field.

    ``response`` is what they change in the output, at the common width; ``scatter`` the noise of a
    point-source flux in the field, for their signal-to-noise ratio.
    """
    truth = to_common_width(stars.scene(response.shape), 0.0, common, PIXEL)
    added = _Population("added_stars")
    snr = np.zeros((len(added.ranges), len(BANDS)))
    for x, y, mag, flux in zip(stars.x, stars.y, stars.mag_vis, stars.flux_e, strict=True):
        before = added.count.copy()
        added.add(response, truth, x, y, mag, STAR_RADIUS, flux, point_like=True)
        snr += (added.count - before)[:, None] * flux / scatter
    return {**added.arrays("added_stars"), "added_stars_snr": snr}


@cache
def noise_level() -> np.ndarray:
    """The scatter of the sky per band, electrons per HR pixel."""
    return np.asarray(loss_floor_e(1.0, Config.DEFAULT_REBIN_FACTOR))


def measure_sky(output: np.ndarray, truth: np.ndarray, lr: np.ndarray) -> np.ndarray:
    """``(4, bands)``: the number of pixels of empty sky, and over them the sums of the light that the output
    has too much, of its square, and of the pixels above the noise level."""
    seen = ((lr != 0) & np.isfinite(lr)).all(axis=-1)
    scale = Config.DEFAULT_REBIN_FACTOR
    empty = (truth < EMPTY * noise_level()).all(axis=-1) & seen.repeat(scale, 0).repeat(scale, 1)
    false = (output - truth)[empty]
    return np.stack([np.full(len(BANDS), float(len(false))), false.sum(axis=0), (false ** 2).sum(axis=0),
                     (output[empty] > noise_level()).sum(axis=0)])


# --------------------------------------------------------------------------- #
# one network
# --------------------------------------------------------------------------- #

def check(bt: Battery, infos: Sequence[ModelInfo]) -> None:
    """Refuse a common width that a network or the records can not reach, before any network runs."""
    common = bt.common_fwhm
    for info in infos:
        try:
            missing_fwhm(trained_target_fwhm(info.member_dir)[0], common)
        except ValueError as exc:
            raise ValueError(f"{info.spec}: {exc}") from exc
    if common < TARGET_PSF_FWHM_ARCSEC and narrowest_truth(bt.records.folder) > common:
        raise ValueError(f"{bt.records.folder}: its stars at exact positions need a common width of at least "
                         f"{TARGET_PSF_FWHM_ARCSEC:g} arcsec, got {common:g}")


def stage_name(info: ModelInfo, common: float) -> str:
    """The results also depend on the width of the target that ``origin.json`` gives."""
    return f"{NAME}_{common:g}_from_{trained_target_fwhm(info.member_dir)[0]:g}"


def _kernels() -> list[np.ndarray] | None:
    paths = growth.epsf_paths()
    return None if paths is None else growth.syn_kernels(paths)


def run(bt: Battery, info: ModelInfo) -> dict:
    """The sums of every test field, for one network."""
    common = bt.common_fwhm
    trained, recorded = trained_target_fwhm(info.member_dir)
    missing = missing_fwhm(trained, common)

    def compute():
        sources = read_sources(sources_path(bt.records.folder, "test"))
        colors = star_injection.color_donors([s for field in sources.values() for s in field
                                              if s["type"] == "star"])
        kernels = _kernels()
        why = ("no training ePSFs in " + growth.EPSF_DIR if kernels is None else
               "the records have no stars to take the colors from" if not len(colors) else None)
        if why:
            bt.log(f"  {NAME} · {info.name}: no faint stars added, {why}")
        fields, rows = [], []
        for index, lr, target in bt.records.fields(bt.limits.fields):
            output = to_common_width(bt.cache.get(info, field_key(index), lr), trained, common, PIXEL)
            truth = np.asarray(field_truth(target, common), np.float64)
            row = {"curves": knee_psnr(output, truth), "sky": measure_sky(output, truth, lr),
                   **measure_sources(output, truth, sources.get(index, []))}
            if kernels is not None and not why:
                row |= _with_added_stars(bt, info, index, lr, output, colors, kernels, trained)
            fields.append(index)
            rows.append(row)
        if not rows:
            raise ValueError(f"{bt.records.folder} holds none of the test fields")
        payload = {"common_fwhm_arcsec": common, "trained_fwhm_arcsec": trained,
                   "trained_fwhm_recorded": recorded, "missing_fwhm_arcsec": missing,
                   "n_fields": len(fields), "added_stars_missing": why}
        return payload, {"fields": np.asarray(fields, np.int64),
                         **{name: np.stack([row[name] for row in rows]) for name in rows[0]}}

    return bt.stage(info, stage_name(info, common), compute)


def _with_added_stars(bt: Battery, info: ModelInfo, index: int, lr: np.ndarray, output: np.ndarray,
                      colors: np.ndarray, kernels: list[np.ndarray], trained: float) -> dict[str, np.ndarray]:
    stars = star_injection.draw_stars(index, lr, colors)
    with_stars = bt.cache.runner(info, star_injection.add_stars(index, lr, stars, kernels))
    response = to_common_width(with_stars, trained, bt.common_fwhm, PIXEL) - output
    return measure_added(response, stars, bt.common_fwhm, star_injection.flux_scatter(lr, kernels))


# --------------------------------------------------------------------------- #
# statistics
# --------------------------------------------------------------------------- #

def fitted_fwhm(stamp: np.ndarray) -> float:
    """FWHM (arcsec) of the round Gaussian that fits a stamp ``(S, S)`` best, with a free center and a
    constant background; NaN if there is no peak to fit."""
    side = len(stamp)
    middle, peak = side // 2, float(stamp.max())
    if not np.isfinite(stamp).all() or stamp[middle - 2:middle + 3, middle - 2:middle + 3].sum() <= 0:
        return float("nan")
    y, x = np.mgrid[:side, :side] - middle

    def difference(p: np.ndarray) -> np.ndarray:
        amplitude, x0, y0, sigma, base = p
        return (amplitude * np.exp(-((x - x0) ** 2 + (y - y0) ** 2) / (2 * sigma ** 2)) + base
                - stamp / peak).ravel()

    fit = least_squares(difference, [1.0, 0.0, 0.0, 1.0, 0.0],
                        bounds=([0, -3, -3, 0.2, -1], [np.inf, 3, 3, middle, 1]))
    sigma = float(fit.x[3])
    if not fit.success or sigma > 0.99 * middle:
        return float("nan")
    return 2.0 * np.sqrt(2.0 * np.log(2.0)) * sigma * PIXEL


def _columns(rows: np.ndarray) -> np.ndarray:
    """``(..., bands)`` with the mean of the NISP bands added, as :data:`COLUMNS`."""
    return np.concatenate([rows, rows[..., 1:].mean(axis=-1, keepdims=True)], axis=-1)


def _widths(stamps: np.ndarray, count: np.ndarray) -> np.ndarray:
    """Rows ``(F + 1, bands)`` of the FWHM of the summed stamps ``(F, S, S, bands)``."""
    sums = leave_one_out(stamps)
    out = np.empty((len(sums), stamps.shape[-1]))
    for b in range(stamps.shape[-1]):
        out[0, b] = fitted_fwhm(sums[0, ..., b])
        for f, n in enumerate(count):            # a field without such a star changes nothing
            out[f + 1, b] = fitted_fwhm(sums[f + 1, ..., b]) if n else out[0, b]
    return out


Rows = dict[tuple[str, str], np.ndarray]


def statistics(arrays: Mapping[str, np.ndarray]) -> tuple[Rows, dict[tuple[str, str], dict[str, Any]]]:
    """``{(section, row): (F + 1, columns)}`` as :mod:`.jackknife` takes them, and what belongs to a row
    without an error: the number of sources, the width of the truth, the signal-to-noise ratio."""
    rows: Rows = {}
    notes: dict[tuple[str, str], dict[str, Any]] = {}
    curves = arrays["curves"]
    n = leave_one_out(np.ones(len(curves)))
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = leave_one_out(curves) / n[:, None, None]
        for k, knee in enumerate(KNEE_GRID_E):
            rows["psnr_db", f"{knee:g}"] = _columns(mean[:, k])
        rows["psnr_db", "integrated"] = _columns(np.stack([integrated_psnr(curve) for curve in mean]))
        sky = leave_one_out(arrays["sky"])
        rows["empty_sky", "mean_e"] = _columns(sky[:, 1] / sky[:, 0])
        rows["empty_sky", "rms_e"] = _columns(np.sqrt(sky[:, 2] / sky[:, 0]))
        rows["empty_sky", "share_above_noise"] = _columns(sky[:, 3] / sky[:, 0])
        for kind, ranges in MAG_RANGES.items():
            if f"{kind}_count" not in arrays:
                continue
            count, light = arrays[f"{kind}_count"], leave_one_out(arrays[f"{kind}_light"])
            for i, (lo, hi) in enumerate(ranges):
                total = float(count[:, i].sum())
                if not total:
                    continue
                name = f"{lo:g}-{hi:g}"
                rows[f"{kind}_light", name] = _columns(light[:, i, 0] / light[:, i, 1])
                notes[f"{kind}_light", name] = {"n": int(total)}
                if kind not in POINT_LIKE:
                    continue
                stamps = arrays[f"{kind}_stamps"][:, i]
                rows[f"{kind}_width", name] = _columns(_widths(stamps[:, 0], count[:, i]))
                truth = [fitted_fwhm(stamps[:, 1].sum(axis=0)[..., b]) for b in range(len(BANDS))]
                notes[f"{kind}_width", name] = {"n": int(total), "truth": _columns(np.asarray(truth))}
                if kind == "added_stars":
                    notes[f"{kind}_light", name]["snr"] = _columns(
                        arrays["added_stars_snr"][:, i].sum(axis=0) / total)
    return rows, notes


def _estimates(rows: Rows, notes: Mapping[tuple[str, str], Mapping[str, Any]]) -> dict:
    """``{section: {row: {column: [value, error]}}}``, with the notes of a row beside its columns."""
    out: dict[str, dict] = {}
    for (section, name), values in rows.items():
        value, error = estimate(values)
        cells = {column: [float(value[c]), float(error[c])] for c, column in enumerate(COLUMNS)}
        out.setdefault(section, {})[name] = {**cells, **notes.get((section, name), {})}
    return out


def summary(bt: Battery, infos: Sequence[ModelInfo]) -> dict:
    """Every network's statistics, and their differences to the first one's on the same fields."""
    out: dict = {"common_fwhm_arcsec": bt.common_fwhm, "columns": list(COLUMNS), "models": {},
                 "vs_baseline": {}}
    base: tuple[np.ndarray, Rows] | None = None
    for i, info in enumerate(infos):
        stage = stage_name(info, bt.common_fwhm)
        stored = bt.store.read(info, stage)
        if stored is None:
            continue
        arrays = bt.store.arrays(info, stage)
        rows, notes = statistics(arrays)
        out["models"][info.spec] = {
            **{key: stored[key] for key in ("trained_fwhm_arcsec", "trained_fwhm_recorded",
                                            "missing_fwhm_arcsec", "n_fields", "added_stars_missing")},
            **_estimates(rows, notes)}
        if i == 0:
            base = arrays["fields"], rows
        elif base is not None and np.array_equal(base[0], arrays["fields"]):
            out["vs_baseline"][info.spec] = _estimates(
                {key: values - base[1][key] for key, values in rows.items() if key in base[1]}, {})
    return out
