"""The instrument names of ``Config`` and the defaults that follow them.

Every instrument name of ``Config`` must equal, in type and value, the Euclid fact it stands for, so that
moving the fact into ``euclid_polish.instrument`` changes no number. Signature defaults, module constants and
class fields that use these facts are pinned too.
"""

from __future__ import annotations

import dataclasses
import inspect
import math
from typing import Any

import pytest

from euclid_polish.config import Config
from euclid_polish.instrument import EUCLID
from euclid_polish_lab.catalog.client import EuclidCatalog
from euclid_polish_lab.catalog.downloader import DownloadConfig
from euclid_polish_lab.eval import jwst_resolution, jwst_tiles, knee_attribution, power_spectrum
from euclid_polish_lab.eval.battery import common as battery_common
from euclid_polish_lab.eval.battery import outskirt_network
from euclid_polish_lab.eval.knee_psnr import knee_psnr
from euclid_polish_lab.eval.real_metrics import band_metrics, tile_metrics
from euclid_polish_lab.eval.real_tiles import archive_manifest, tile_entry
from euclid_polish_lab.eval.stored_models import output_store, scoring
from euclid_polish_lab.population.distributions import curves
from euclid_polish_lab.population.fields import geometry
from euclid_polish_lab.web.helpers import model_table, sky_atlas, tile_download
from euclid_polish_lab.web.helpers.fits_inspect import bands as fits_bands
from euclid_polish_lab.web.helpers.knee_pixel_types import samples
from tests._homes import same

VIS = EUCLID["VIS"]
PSNR_PEAK_E = 10 ** (-0.4 * (17.0 - VIS.sim_zeropoint_e))

EXPECTED: dict[str, Any] = {
    "AB_ZP_UJY": 23.90,
    "VIS_PIXEL_SCALE_ARCSEC": EUCLID.lr_scale_arcsec,
    "EXPOSURE_TIME_S": VIS.exposure_time_s,
    "N_EXPOSURES": VIS.n_exposures,
    "T_TOTAL_S": VIS.t_total_s,
    "READ_NOISE_E": VIS.read_noise_e,
    "DARK_E_PER_S_PER_PIX": VIS.dark_e_per_s_per_pix,
    "SKY_MAG_AB_ARCSEC2": VIS.sky_mag_ab_arcsec2,
    "VIS_AB_ZP_E_PER_S": VIS.zeropoint_ab_e_per_s,
    "SIM_VIS_ZEROPOINT_E": VIS.sim_zeropoint_e,
    "SKY_E_PER_S_PER_ARCSEC2": VIS.sky_e_per_s_per_arcsec2,
    "BAND_VIS": EUCLID["VIS"],
    "BAND_Y_E": EUCLID["Y_E"],
    "BAND_J_E": EUCLID["J_E"],
    "BAND_H_E": EUCLID["H_E"],
    "BANDS": EUCLID.bands,
    "LR_INPUT_BAND_NAMES": EUCLID.band_names,
    "HR_TARGET_BAND_NAMES": EUCLID.band_names,
    "NUM_LR_CHANNELS": len(EUCLID.bands),
    "NUM_HR_CHANNELS": len(EUCLID.bands),
    "JWST_PARTNER_FILTER": {"VIS": "F090W", "Y_E": "F115W", "J_E": "F150W", "H_E": "F200W"},
    "COSMOS2025_BAND_TO_CATALOG_COLUMN": {
        "VIS": "hst-f814w", "Y_E": "uvista-y", "J_E": "uvista-j", "H_E": "uvista-h"},
    "NISP_RESAMPLE_KERNEL": "bilinear",
    "VIS_SATURATION_GAIN_E_PER_ADU": 3.48,
    "VIS_SATURATION_BLOOMING_ADU": 51_000.0,
    "STAR_SATURATION_WELL_E": {
        "VIS": VIS.n_exposures * 51_000.0 * 3.48, "Y_E": 7798.0, "J_E": 4571.0, "H_E": 9550.0},
    "DEFAULT_PIXEL_SCALE": EUCLID.hr_scale_arcsec,
    "DEFAULT_REBIN_FACTOR": EUCLID.rebin,
    "STRETCH_SCALE_E": VIS.asinh_stretch_scale_e,
    "PSNR_PEAK_MAG": 17.0,
    "PSNR_PEAK_E": PSNR_PEAK_E,
    "PSNR_PEAK_STRETCHED": math.asinh(PSNR_PEAK_E / VIS.asinh_stretch_scale_e),
}


def test_same_tells_types_apart():
    assert same((1, 2.0), (1, 2.0))
    assert not same(2, 2.0)
    assert not same((1, 2), [1, 2])
    assert not same({"a": 1}, {"a": 1.0})


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_config_instrument_name_is_the_euclid_value(name):
    assert same(getattr(Config, name), EXPECTED[name])


def _default(function: Any, parameter: str) -> Any:
    return inspect.signature(function).parameters[parameter].default


def test_signature_defaults_are_the_euclid_values():
    assert same(_default(knee_psnr, "peak_e"), PSNR_PEAK_E)
    assert same(_default(band_metrics, "lr_pixel_arcsec"), EUCLID.lr_scale_arcsec)
    assert same(_default(tile_metrics, "lr_pixel_arcsec"), EUCLID.lr_scale_arcsec)
    assert same(_default(tile_metrics, "band_names"), EUCLID.band_names)
    assert same(_default(EuclidCatalog.fetch, "bands"), EUCLID.band_names)


NAMES = ("VIS", "Y_E", "J_E", "H_E")


def _field_default(cls: Any, name: str) -> Any:
    return {field.name: field.default for field in dataclasses.fields(cls)}[name]


# Module constants and class fields built on the instrument facts, as literals of the old values.
MODULE_VALUES: dict[str, tuple[Any, Any]] = {
    "DownloadConfig.pixel_scale_arcsec": (_field_default(DownloadConfig, "pixel_scale_arcsec"), 0.1),
    "battery.common.BANDS": (battery_common.BANDS, NAMES),
    "outskirt_network.BANDS": (outskirt_network.BANDS, [EUCLID[name] for name in NAMES]),
    "jwst_resolution.JWST_FILTER": (
        jwst_resolution.JWST_FILTER, {"VIS": "F090W", "Y_E": "F115W", "J_E": "F150W", "H_E": "F200W"}),
    "jwst_resolution.SR_PIXEL_ARCSEC": (jwst_resolution.SR_PIXEL_ARCSEC, 0.05),
    "jwst_resolution._MJYSR_PIXEL_AB": (
        jwst_resolution._MJYSR_PIXEL_AB, 23.90 - 2.5 * math.log10(1e12 * (0.05 / 206264.806) ** 2)),
    "jwst_tiles.BANDS": (jwst_tiles.BANDS, NAMES),
    "knee_attribution.BRIGHTNESS_EDGES_E": (
        knee_attribution.BRIGHTNESS_EDGES_E,
        tuple(float(100.0 * math.sinh(edge)) for edge in (0.02, 0.1, 0.5, 2.0))),
    "power_spectrum.LR_NYQUIST_CYC_ARCSEC": (power_spectrum.LR_NYQUIST_CYC_ARCSEC, 5.0),
    "archive_manifest.BAND_NAMES": (archive_manifest.BAND_NAMES, NAMES),
    "tile_entry.BAND_NAMES": (tile_entry.BAND_NAMES, NAMES),
    "TileEntry.pixscale": (_field_default(tile_entry.TileEntry, "pixscale"), 0.1),
    "output_store.SR_FACTOR": (output_store.SR_FACTOR, 2),
    "scoring.BAND_NAMES": (scoring.BAND_NAMES, NAMES),
    "curves.RADIUS_MAX_ARCSEC": (curves.RADIUS_MAX_ARCSEC, 100.0 * 0.1),
    "geometry.PIXEL_SCALE_ARCSEC": (geometry.PIXEL_SCALE_ARCSEC, 0.1),
    "fits_inspect.bands.BAND_NAMES": (fits_bands.BAND_NAMES, NAMES),
    "knee_pixel_types.samples.BANDS": (samples.BANDS, NAMES),
    "knee_pixel_types.samples.SCALE": (samples.SCALE, 2),
    "sky_atlas.BAND_NAMES": (sky_atlas.BAND_NAMES, NAMES),
    "model_table.BAND_NAMES": (model_table.BAND_NAMES, NAMES),
    "tile_download.TILE_SIZE_ARCSEC": (tile_download.TILE_SIZE_ARCSEC, 256 * 0.1),
}


@pytest.mark.parametrize("name", sorted(MODULE_VALUES))
def test_module_constant_is_the_euclid_value(name):
    actual, expected = MODULE_VALUES[name]
    assert same(actual, expected)
