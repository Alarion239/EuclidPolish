"""The instrument names of ``Config`` and the defaults that follow them.

Every instrument name of ``Config`` must equal, in type and value, the Euclid fact it stands for, so that
moving the fact into ``euclid_polish.instrument`` changes no number. Signature defaults that use these facts
are pinned too.
"""

from __future__ import annotations

import inspect
import math
from typing import Any

import pytest

from euclid_polish.catalog.client import EuclidCatalog
from euclid_polish.config import Config
from euclid_polish.eval.knee_psnr import knee_psnr
from euclid_polish.eval.real_metrics import band_metrics, tile_metrics
from euclid_polish.instrument import EUCLID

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


def same(actual: Any, expected: Any) -> bool:
    """Equal in value and in type, also inside tuples, lists and dicts."""
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, (tuple, list)):
        return len(actual) == len(expected) and all(map(same, actual, expected))
    if isinstance(expected, dict):
        return (list(actual) == list(expected)
                and all(same(actual[key], value) for key, value in expected.items()))
    return actual == expected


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
