"""``euclid_polish.instrument`` and the ``Config`` names built on it."""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import math
import os
import pickle
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from euclid_polish import config
from euclid_polish.config import Config
from euclid_polish.instrument import EUCLID, Band, Instrument

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = Path(__file__).with_name("config_snapshot.json")
#: Defaults that were changed on purpose since the snapshot, as ``(then, now)``.
CHANGED_DEFAULTS = {"TRAIN_PSF_WARP_ALPHA_MAX": (20.0, 5.0), "TRAIN_SATURATION_MASK_PROB": (0.2, 0.5)}


def _band(name: str = "r", scale: float = 0.2) -> Band:
    return Band.simple(name, scale, psf_fwhm_arcsec=0.7, zeropoint_ab=28.0, exposure_time_s=300.0)


# ---------------------------------------------------------------------------
# Band
# ---------------------------------------------------------------------------

def test_simple_band_describes_a_noiseless_detector_under_a_dark_sky():
    band = Band.simple("r", 0.2, 0.7, 28.0, 300.0, n_exposures=4)
    assert band.t_total_s == 1200.0
    assert band.sim_zeropoint_e == pytest.approx(28.0 + 2.5 * math.log10(1200.0))
    assert band.sky_e_per_s_per_arcsec2 == 0.0
    assert band.read_noise_e == band.dark_e_per_s_per_pix == 0.0
    assert band.native_detector_scale_arcsec == band.pixel_scale_lr_arcsec == 0.2
    assert band.archive_instrument == ""


def test_band_keeps_the_field_order_of_positional_callers():
    """New fields may only be appended."""
    assert [f.name for f in dataclasses.fields(Band)] == [
        "name", "pixel_scale_lr_arcsec", "psf_fwhm_arcsec", "psf_fits_filename",
        "zeropoint_ab_e_per_s", "sky_mag_ab_arcsec2", "exposure_time_s", "n_exposures",
        "read_noise_e", "dark_e_per_s_per_pix", "asinh_stretch_scale_e", "archive_instrument",
        "archive_filter", "native_detector_scale_arcsec", "epsf_oversampling", "detector_pixel_um",
        "cr_rate_factor", "mer_rms_e",
    ]


# ---------------------------------------------------------------------------
# Instrument
# ---------------------------------------------------------------------------

def test_euclid():
    assert EUCLID.band_names == ("VIS", "Y_E", "J_E", "H_E")
    assert EUCLID.rebin == 2
    assert EUCLID.index("J_E") == 2
    assert EUCLID["J_E"] is EUCLID.bands[2]
    assert (EUCLID.lr_scale_arcsec, EUCLID.hr_scale_arcsec) == (0.10, Config.DEFAULT_PIXEL_SCALE)


def test_config_bands_are_the_euclid_bands():
    assert config.BandConfig is Band
    assert Config.BANDS is EUCLID.bands
    assert EUCLID.bands == (Config.BAND_VIS, Config.BAND_Y_E, Config.BAND_J_E, Config.BAND_H_E)
    assert EUCLID.band_names == Config.LR_INPUT_BAND_NAMES


def test_unknown_band_names_the_valid_ones():
    for lookup in (EUCLID.index, EUCLID.__getitem__):
        with pytest.raises(ValueError, match=r"unknown band 'vis'; Euclid has VIS, Y_E, J_E, H_E"):
            lookup("vis")


def test_bands_may_be_given_as_a_list():
    camera = Instrument("cam", [_band()], 0.2, 0.1)  # type: ignore[arg-type]
    assert camera.bands == (_band(),)
    assert hash(camera) == hash(Instrument("cam", (_band(),), 0.2, 0.1))


@pytest.mark.parametrize("lr, hr, rebin", [(0.2, 0.1, 2), (0.3, 0.1, 3), (0.2, 0.2, 1)])
def test_rebin_accepts_whole_ratios_despite_rounding(lr, hr, rebin):
    assert Instrument("cam", (_band(scale=lr),), lr, hr).rebin == rebin


@pytest.mark.parametrize("bands, lr, hr, message", [
    ((), 0.2, 0.1, "at least one band"),
    ((_band("r"), _band("r")), 0.2, 0.1, r"\['r'\] appear more than once"),
    ((_band(),), 0.0, 0.1, "lr_scale_arcsec must be positive"),
    ((_band(),), 0.2, -0.1, "hr_scale_arcsec must be positive"),
    ((_band(),), 0.2, math.nan, "hr_scale_arcsec must be positive"),
    ((_band(),), 0.2, 0.08, "whole multiple"),
    ((_band(),), 0.2, 0.4, "whole multiple"),
    ((_band("r"), _band("z", 0.3)), 0.2, 0.1, "band 'z' has pixel_scale_lr_arcsec=0.3"),
])
def test_inconsistent_instrument_is_refused(bands, lr, hr, message):
    with pytest.raises(ValueError, match=message):
        Instrument("cam", bands, lr, hr)


def test_replace_returns_a_validated_copy():
    vis_only = EUCLID.replace(name="VIS only", bands=(EUCLID["VIS"],))
    assert vis_only.band_names == ("VIS",)
    assert len(EUCLID.bands) == 4
    with pytest.raises(ValueError, match="whole multiple"):
        EUCLID.replace(hr_scale_arcsec=0.03)


def test_repr_is_short_and_pickle_round_trips():
    assert repr(EUCLID) == (
        "Instrument('Euclid', bands=('VIS', 'Y_E', 'J_E', 'H_E'), lr=0.1 arcsec, hr=0.05 arcsec)")
    assert pickle.loads(pickle.dumps(EUCLID)) == EUCLID


def test_instrument_does_not_import_config():
    """``config`` imports this module, so the reverse would be a cycle."""
    code = (
        "import importlib.util, sys\n"
        f"spec = importlib.util.spec_from_file_location('inst', {str(ROOT / 'euclid_polish/instrument.py')!r})\n"
        "module = importlib.util.module_from_spec(spec); sys.modules['inst'] = module\n"
        "spec.loader.exec_module(module)\n"
        "assert not any(name.startswith('euclid_polish') for name in sys.modules)\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True, cwd=os.path.dirname(sys.executable))


# ---------------------------------------------------------------------------
# Config snapshot
# ---------------------------------------------------------------------------

def _plain(value: Any) -> Any:
    """A JSON form of a ``Config`` value that keeps int, float and bool apart."""
    if isinstance(value, type):
        return {k: _plain(v) for k, v in vars(value).items()
                if not k.startswith("_") and not callable(v)}
    if dataclasses.is_dataclass(value):
        return {f.name: _plain(getattr(value, f.name)) for f in dataclasses.fields(value)}
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, (set, frozenset)):
        return sorted(_plain(v) for v in value)
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return repr(value)


def config_values(path: Path) -> dict[str, Any]:
    """Every public ``Config`` name of the ``config.py`` at ``path``, methods as ``"method"``."""
    spec = importlib.util.spec_from_file_location("_config_under_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        del sys.modules[spec.name]
    return {
        name: "method" if isinstance(value, (classmethod, staticmethod)) else _plain(value)
        for name, value in vars(module.Config).items() if not name.startswith("_")
    }


def test_config_names_and_values_are_unchanged(monkeypatch):
    """``Config.X`` is an interface of the scripts, the console and the cluster jobs.

    The snapshot lists every public name with its value in an empty environment. Changing a line of it
    is a change of that interface. New names do not need an entry.
    """
    for name in list(os.environ):
        if name.startswith(("EUCLID_", "FASRC_")):
            monkeypatch.delenv(name)
    expected = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    actual = json.loads(json.dumps(config_values(ROOT / "euclid_polish" / "config.py")))
    assert sorted(set(expected) - set(actual)) == []
    different = {k: (v, actual[k]) for k, v in expected.items()
                 if json.dumps(v, sort_keys=True) != json.dumps(actual[k], sort_keys=True)}
    assert different == CHANGED_DEFAULTS


def test_a_band_name_with_a_comma_is_refused():
    with pytest.raises(ValueError, match="must not contain a comma, got 'F115W,A'"):
        _band("F115W,A")
