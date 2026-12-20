"""A stand-in for the Euclid, IRSA and Gaia archives that answers with a made-up, repeatable sky.

The answers follow simple laws (straight number counts, one size relation, a few colors), so the real fits run
on them. Every query is recorded; nothing leaves the computer.
"""

from __future__ import annotations

import contextlib
import io
import math
import re
from collections.abc import Iterator
from typing import Any
from unittest import mock
from urllib.parse import parse_qs
from urllib.request import OpenerDirector

import numpy as np
from astropy.table import Table
from astroquery.esa.euclid import Euclid
from pyvo import dal as pyvo_dal

from euclid_polish.photometry import ab_mag_to_uJy, uJy_to_ab_mag

_NUMBER = r"([0-9.eE+-]+)"
_BANDS = ("vis", "y", "j", "h")
_POPULATION_ROWS_PER_CONE = 260
_COLOR_STARS_PER_BRACKET = 150
_GAIA_STARS_PER_FIELD = 900


def _wave(value: float, scale: float = 0.03) -> float:
    """A repeatable ripple around 1, so that no fit is perfect."""
    return 1.0 + scale * math.sin(37.0 * value) * math.cos(11.0 * value)


def _bounds(query: str, column: str) -> tuple[float, float]:
    """The magnitudes between which the query selects ``column``, bright one first."""
    faint = re.search(rf"mer\.{column} > {_NUMBER}", query)
    bright = re.search(rf"mer\.{column} <= {_NUMBER}", query)
    if faint is None or bright is None:
        raise AssertionError(f"no limits on {column} in {query}")
    return float(uJy_to_ab_mag(float(bright[1]))), float(uJy_to_ab_mag(float(faint[1])))


def _galaxy_count(magnitude: float) -> float:
    turnover = 1.0 / (1.0 + math.exp((magnitude - 25.2) / 0.25))
    return 10.0 ** (0.33 * (magnitude - 14.0) + 0.2) * turnover * _wave(magnitude)


def _star_count(magnitude: float) -> float:
    return 10.0 ** (0.11 * (magnitude - 12.0) + 2.4) * _wave(magnitude)


def _table(rows: list[dict[str, Any]]) -> Table:
    """Rows as a table; ``None`` becomes a masked value."""
    names = list(rows[0])
    columns = {}
    for name in names:
        values = [row[name] for row in rows]
        absent = [value is None for value in values]
        if any(absent):
            filler = next((value for value in values if value is not None), 0.0)
            columns[name] = np.ma.array([filler if value is None else value for value in values], mask=absent)
        else:
            columns[name] = values
    return Table(columns)


def _galaxy_count_row(query: str) -> list[dict[str, Any]]:
    aperture = re.search(r"mer\.(flux_vis_(\d)fwhm_aper) >", query)
    assert aperture is not None
    bright, faint = _bounds(query, aperture[1])
    count = round(_galaxy_count(0.5 * (bright + faint) + 0.1 * (int(aperture[2]) - 2)))
    expected = None if count == 0 else 0.93 * count
    return [{"selected_galaxies": count, "expected_galaxies": expected,
             "classification_variance": None if count == 0 else 0.05 * count}]


def _histogram_rows(query: str) -> list[dict[str, Any]]:
    """The grouped size or FWHM histogram of one magnitude range, 0.1 mag wide bins from VIS 14."""
    bright, faint = _bounds(query, "flux_vis_2fwhm_aper")
    is_radius = "radius_bin" in query
    kind, value = ("radius", "radii") if is_radius else ("fwhm", "fwhm")
    rows = []
    for index in range(round((bright - 14.0) / 0.1), round((faint - 14.0) / 0.1)):
        magnitude = 14.05 + 0.1 * index
        total = _galaxy_count(magnitude)
        if is_radius:
            width = (math.log10(10.0) - math.log10(0.03)) / 30
            centers = math.log10(0.03) + width * (np.arange(30) + 0.5)
            middle, sigma = 0.35 - 0.085 * (magnitude - 18.0), 0.24
        else:
            width = 2.5 / 100
            centers = 0.5 + width * (np.arange(100) + 0.5)
            middle, sigma = 1.1 + 0.01 * (magnitude - 20.0), 0.16
        weights = np.exp(-0.5 * ((centers - middle) / sigma) ** 2) * width / (sigma * math.sqrt(2 * math.pi))
        for bin_index in np.flatnonzero(total * weights >= 0.5):
            count = round(float(total * weights[bin_index]))
            rows.append({"magnitude_bin": float(index), f"{kind}_bin": float(bin_index),
                         f"selected_{value}": count, f"expected_{value}": 0.91 * count})
    return rows or [{"magnitude_bin": round((bright - 14.0) / 0.1), f"{kind}_bin": 3,
                     f"selected_{value}": 0, f"expected_{value}": None}]


def _star_count_row(query: str) -> list[dict[str, Any]]:
    bright, faint = _bounds(query, "flux_vis_psf")
    count = round(_star_count(0.5 * (bright + faint)))
    if "phz_star_prob" in query:
        return [{"classified_rows": count, "expected_stars": 0.8 * count,
                 "classification_variance": 0.1 * count}]
    return [{"selected_point_sources": count, "expected_point_sources": 0.97 * count,
             "point_source_variance": 0.02 * count}]


def _color_stars(query: str) -> list[dict[str, Any]]:
    bright, faint = _bounds(query, "flux_vis_psf")
    rng = np.random.default_rng(round(1000 * bright) + sum(map(ord, query[-90:-60])))
    rows = []
    for index in range(_COLOR_STARS_PER_BRACKET):
        magnitude = float(rng.uniform(bright, faint))
        hot = float(rng.random())
        colors = (0.0, 0.2 + 0.9 * hot, 0.25 + 1.0 * hot, 0.15 + 0.9 * hot)
        row: dict[str, Any] = {
            "object_id": 10_000 * round(100 * bright) + index,
            "point_like_prob": float(rng.uniform(0.9, 1.0)),
            "flux_vis_psf": float(ab_mag_to_uJy(magnitude)), "fluxerr_vis_psf": 0.02,
            "phz_star_prob": None if index == 0 else float(rng.uniform(0.5, 1.0)),
        }
        for band, color in zip(_BANDS, colors, strict=True):
            error = 0.02 if band == "vis" else 0.06
            row[f"flux_{band}_3fwhm_aper"] = float(
                ab_mag_to_uJy(magnitude + 0.03 - color + rng.normal(0.0, 0.05)) + rng.normal(0.0, error))
            row[f"fluxerr_{band}_3fwhm_aper"] = error
        rows.append(row)
    return rows


def _population_rows(query: str) -> list[dict[str, Any]]:
    """Galaxies and stars of one cone with every column of the MER + PHZ census."""
    cone = re.search(rf"CIRCLE\('ICRS', {_NUMBER}, {_NUMBER}, ", query)
    assert cone is not None
    ra, dec = float(cone[1]), float(cone[2])
    rng = np.random.default_rng(round(1000 * ra))
    grid = np.linspace(0.0, 6.0, 601)
    rows = []
    for index in range(_POPULATION_ROWS_PER_CONE):
        is_star = index % 9 == 0
        magnitude = float(15.0 + 10.2 * rng.random() ** 0.4)
        redshift, mass = float(rng.uniform(0.2, 2.5)), float(rng.uniform(8.0, 11.0))
        sfr = mass - float(rng.choice([9.0, 12.5]))
        row: dict[str, Any] = {
            "object_id": round(1e5 * ra) * 1000 + index,
            "right_ascension": ra + 0.01 * rng.standard_normal(), "declination": dec,
            "gaia_id": str(index) if is_star else "", "det_quality_flag": 0, "vis_det": 1,
            "flux_vis_psf": float(ab_mag_to_uJy(magnitude)), "fluxerr_vis_psf": 0.03,
            "point_like_prob": float(rng.uniform(0.9, 1.0) if is_star else rng.uniform(0.0, 0.3)),
            "point_like_flag": 1 if is_star else None, "extended_flag": 0 if is_star else 1,
            "flag_vis": 0, "spurious_flag": 0, "spurious_prob": 0.01, "deblended_flag": index % 2,
            "phz_star_prob": 0.9 if is_star else 0.02, "phz_gal_prob": 0.05 if is_star else 0.95,
            "phz_qso_prob": 0.01, "phz_classification": 4,
            "phz_pdf": None if index % 11 == 0 else str(
                list(np.exp(-0.5 * ((grid - redshift) / 0.2) ** 2).round(6))),
            "phz_phys_flags": 0, "phz_phys_quality_flag": 0,
            "phz_pp_median_stellarmass": mass, "phz_pp_median_sfr": None if index % 13 == 0 else sfr,
            "morph_sersic_vis_radius_arcsec": float(
                10 ** (0.35 - 0.085 * (magnitude - 18.0) + rng.normal(0, 0.2))),
            "morph_sersic_vis_axis_ratio": float(rng.uniform(0.2, 1.0)), "morph_sersic_visnir_flags": 0,
        }
        for band, color in zip(_BANDS, (0.0, 0.4, 0.6, 0.8), strict=True):
            error = 0.03 if band == "vis" else 0.09
            for multiple in (1, 2, 3, 4):
                flux = ab_mag_to_uJy(magnitude + 0.5 / multiple - color * (1.5 if sfr < mass - 10 else 1.0))
                row[f"flux_{band}_{multiple}fwhm_aper"] = float(flux + rng.normal(0.0, error))
                row[f"fluxerr_{band}_{multiple}fwhm_aper"] = error
        for name in _selected_names(query):
            if name.startswith("phz_pp_68_"):
                row.setdefault(name, f"[{redshift - 0.1}, {redshift + 0.1}]")
            else:
                row.setdefault(name, float(rng.uniform(0.1, 1.0)))
        rows.append(row)
    return rows


def _selected_names(query: str) -> list[str]:
    """Names of the columns that the query returns."""
    selected = re.search(r"SELECT TOP \d+(.*?)\sFROM\s", query, re.DOTALL)
    assert selected is not None
    return [re.split(r"\s+AS\s+|\.", item.strip())[-1] for item in selected[1].split(",") if item.strip()]


def _is_color_query(query: str) -> bool:
    return re.search(r"TOP 500\s", query) is not None


def _answer(query: str) -> Table:
    if "selected_galaxies" in query:
        return _table(_galaxy_count_row(query))
    if "GROUP BY" in query:
        return _table(_histogram_rows(query))
    if "COUNT(*)" in query:
        return _table(_star_count_row(query))
    rows = _color_stars(query) if _is_color_query(query) else _population_rows(query)
    names = _selected_names(query)
    return _table([{name: row[name] for name in names} for row in rows])


class _Job:
    def __init__(self, table: Table) -> None:
        self._table = table

    def get_results(self) -> Table:
        return self._table


class _GaiaResult(list[dict[str, Any]]):
    query_status = "OK"


class FakeArchives:
    """Records the queries and answers them.

    Parameters
    ----------
    esa_color_queries_fail : bool
        Refuse the stellar color queries of the ESA archive, so that the IRSA copy is asked.
    """

    def __init__(self, *, esa_color_queries_fail: bool = False) -> None:
        self.queries: list[str] = []
        self._esa_color_queries_fail = esa_color_queries_fail

    def launch_job_async(self, query: str, **_options: Any) -> _Job:
        self.queries.append(query)
        if self._esa_color_queries_fail and _is_color_query(query):
            raise RuntimeError("the archive is down")
        return _Job(_answer(query))

    def open_url(self, _opener: OpenerDirector, _url: str, data: bytes, timeout: float) -> io.BytesIO:
        query = parse_qs(data.decode())["QUERY"][0]
        self.queries.append(query)
        assert timeout > 0
        text = io.StringIO()
        _answer(query).write(text, format="ascii.csv")
        return io.BytesIO(text.getvalue().encode())

    def gaia_service(self, _url: str) -> FakeArchives:
        return self

    def run_sync(self, query: str, maxrec: int) -> _GaiaResult:
        self.queries.append(query)
        ranks = (np.arange(_GAIA_STARS_PER_FIELD) + 0.5) / _GAIA_STARS_PER_FIELD
        magnitudes = 12.0 + 8.5 * np.log10(1.0 + 9.0 * ranks)
        assert maxrec >= magnitudes.size
        names = ("phot_bp_mean_mag", "phot_rp_mean_mag", "phot_g_mean_flux", "phot_g_mean_flux_error",
                 "phot_bp_mean_flux", "phot_bp_mean_flux_error", "phot_rp_mean_flux",
                 "phot_rp_mean_flux_error", "bp_rp", "teff_gspphot", "ag_gspphot")
        offset = 10_000 * len(self.queries)
        return _GaiaResult(
            {"source_id": offset + index, "ra": 10.0, "dec": -20.0, "phot_g_mean_mag": float(magnitude),
             **dict.fromkeys(names, 1.5)}
            for index, magnitude in enumerate(magnitudes))

    @contextlib.contextmanager
    def installed(self) -> Iterator[FakeArchives]:
        """Answer in place of the archives until the block ends."""
        with (mock.patch.object(Euclid, "launch_job_async", self.launch_job_async),
              mock.patch.object(OpenerDirector, "open", lambda *args: self.open_url(*args)),
              mock.patch.object(pyvo_dal, "TAPService", self.gaia_service)):
            yield self
