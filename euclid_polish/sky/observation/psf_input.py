"""The PSF of an observation from what a caller gives: kernels, sets of kernels, or a PSF model."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import replace
from typing import Any

from euclid_polish.config import BandConfig
from euclid_polish.instrument import Instrument
from euclid_polish.psf import PSF
from euclid_polish.psf.model import ElasticWarp, EnsemblePSF, PSFModel, as_psf_model
from euclid_polish.psf.psf_library import make_gaussian_psf, psf_side_pixels_for_band
from euclid_polish.psf.psf_set import PSFSet
from euclid_polish.sky.observation.observation_config import ObservationSimulatorConfig
from euclid_polish.sky.observation.steady_psf import SteadyEnsemblePSF

log = logging.getLogger(__name__)


def default_psf_for_band(band: BandConfig, hr_pixel_scale: float) -> PSF:
    """A Gaussian of the band's nominal FWHM, on a stamp sized for it, as a stand-in for a measured PSF."""
    side = psf_side_pixels_for_band(band, hr_pixel_scale)
    return make_gaussian_psf(band.psf_fwhm_arcsec, hr_pixel_scale, size=side)


def _complete_sets(
    psf_sets_by_band: Mapping[str, PSFSet] | None,
    psfs_by_band: Mapping[str, PSF] | None,
    instrument: Instrument,
    gaussian_fallback: bool,
) -> dict[str, PSFSet]:
    """One set for every band, or an error that names what is wrong.

    Sets win over single PSFs, and the order of the result follows the two mappings: the draws come from
    the first of the largest sets.
    """
    sets = dict(psf_sets_by_band or {})
    for name, psf in (psfs_by_band or {}).items():
        sets.setdefault(name, PSFSet.from_psfs([psf]))
    names = instrument.band_names
    unknown = [name for name in sets if name not in names]
    if unknown:
        raise ValueError(f"unknown PSF bands {unknown}; {instrument.name} has {', '.join(names)}")
    missing = [name for name in names if name not in sets]
    if missing and not gaussian_fallback:
        raise ValueError(
            f"no PSF for {', '.join(missing)}. Give one for every band of {', '.join(names)}, or pass "
            "gaussian_fallback=True to use Gaussians of the nominal width")
    if missing:
        log.warning("no PSF for %s: using Gaussians of the nominal width", ", ".join(missing))
    for name in missing:
        sets[name] = PSFSet.from_psfs(
            [default_psf_for_band(instrument[name], instrument.hr_scale_arcsec)])
    return sets


def _config_of_model(
    config: ObservationSimulatorConfig, psf: PSFModel
) -> ObservationSimulatorConfig:
    """``config`` with the PSF fields that say what ``psf`` does, because a model brings its own draw."""
    if not isinstance(psf, EnsemblePSF):
        if not config.randomize_psf:
            raise ValueError(
                "randomize_psf=False needs the mean of a set of kernels, which "
                f"{type(psf).__name__} does not have")
        return replace(config, psf_unrotated_prob=1.0, psf_warp_prob=0.0,
                       psf_warp_center="free", psf_negative_pixels="clip")
    warp = psf.warp or ElasticWarp(prob=0.0, alpha_max=0.0)
    return replace(config, psf_unrotated_prob=psf.unrotated_prob, psf_warp_prob=warp.prob,
                   psf_warp_alpha_max=warp.alpha_max, psf_warp_sigma=warp.sigma,
                   psf_warp_center=psf.center if isinstance(psf, SteadyEnsemblePSF) else "free",
                   psf_negative_pixels="keep" if _any_signed(psf.sets) else "clip")


def _any_signed(sets: Mapping[str, PSFSet]) -> bool:
    return any(kernels.signed for kernels in sets.values())


def resolve_psf(
    config: ObservationSimulatorConfig,
    instrument: Instrument,
    *,
    psf: Any,
    psfs_by_band: Mapping[str, PSF] | None,
    psf_sets_by_band: Mapping[str, PSFSet] | None,
    gaussian_fallback: bool,
) -> tuple[PSFModel, ObservationSimulatorConfig]:
    """The PSF model that a simulator uses, and its settings.

    ``psf``, ``psfs_by_band``, ``psf_sets_by_band`` and ``gaussian_fallback`` are the arguments of
    :class:`~euclid_polish.sky.observation.observation_simulator.ObservationSimulator`.

    Returns
    -------
    PSFModel
        A PSF model that the caller gives is used as it is. Kernels become an
        :class:`~euclid_polish.psf.EnsemblePSF` with the roll and warp of ``config``.
    ObservationSimulatorConfig
        ``config``, or a copy whose ``psf_*`` fields say what the PSF model of the caller does. Signed kernels
        make ``psf_negative_pixels`` ``"keep"``, and with ``"keep"`` the kernels of every band become signed:
        one band alone cannot be clipped, because the settings hold one value for all.
    """
    if psf is None:
        sets: Mapping[str, PSFSet] = _complete_sets(
            psf_sets_by_band, psfs_by_band, instrument, gaussian_fallback)
    elif psfs_by_band is not None or psf_sets_by_band is not None:
        raise ValueError("give the PSF once: psf, or psfs_by_band and psf_sets_by_band")
    else:
        model = as_psf_model(psf, instrument)
        if isinstance(psf, PSFModel) or not isinstance(model, EnsemblePSF):
            return model, _config_of_model(config, model)
        sets = model.sets
    if config.psf_negative_pixels == "keep" or _any_signed(sets):
        sets = {name: kernels.as_signed() for name, kernels in sets.items()}
        config = replace(config, psf_negative_pixels="keep")
    warp = ElasticWarp(float(config.psf_warp_prob), float(config.psf_warp_alpha_max),
                       float(config.psf_warp_sigma))
    unrotated_prob = float(config.psf_unrotated_prob)
    if config.psf_warp_center == "free":
        return EnsemblePSF(sets, instrument=instrument, unrotated_prob=unrotated_prob, warp=warp), config
    return SteadyEnsemblePSF(
        sets, center=config.psf_warp_center, instrument=instrument, unrotated_prob=unrotated_prob,
        warp=warp), config
