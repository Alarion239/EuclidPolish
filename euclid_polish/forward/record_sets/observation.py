"""Which observation a record file shows, and how it differs from that of live training.

A run writes its complete observation into the description of its files
(:meth:`~euclid_polish.forward.record_sets.request.RecordRun.provenance`), which lies next to them and
travels with a copied set. :func:`read_recorded_observation` reads it back, and
:func:`observation_differences` compares it, setting by setting. Validation then shows whether a network is
good at the task it trains for, and not at a slightly different one.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass, fields
from typing import Any

from euclid_polish.forward.record_sets.description import file_descriptors, record_stamp, stamped_descriptors
from euclid_polish.io.holdout import SHARED
from euclid_polish.provenance.defaults import default_store
from euclid_polish.provenance.records import ConfigSnapshot
from euclid_polish.sky.observation.observation_config import ObservationSimulatorConfig

#: Settings that only make training images more varied. Record sets never have them.
TRAINING_ONLY = ("noise_texture_exposures", "noise_texture_white_max")

#: Settings that correct the observation. A file without a complete description of its observation is older.
OBSERVATION_CORRECTIONS = ("star_positions",)

#: What a setting means where it is not recorded: the behavior from before it existed. Written out, because
#: the default of the class can change while old files stay as they are.
ABSENT_SETTINGS: Mapping[str, Any] = {
    "add_noise": True, "add_artifacts": True, "add_saturation": True, "nisp_resample_kernel": "bilinear",
    "hr_pixel_scale": 0.05, "artifact_config": None, "noise_model": None, "draw_mer_noise_levels": True,
    "noise_texture_exposures": None, "noise_texture_white_max": 0.0, "randomize_psf": True,
    "psf_unrotated_prob": 1.0, "psf_warp_prob": 0.0, "psf_warp_alpha_max": 0.0, "psf_warp_sigma": 3.0,
    "saturation_mask_prob": 1.0, "saturation_mask_prob_bright": 0.9,
    "saturation_mask_ramp_well_ratios": [5.0, 20.0], "blank_pixels": None, "add_distant_star_wings": True,
    "distant_star_wing_probability": 0.2, "distant_star_wing_amplitude_sigma_min": 2.5,
    "distant_star_wing_amplitude_sigma_max": 8.0, "distant_star_wing_width_min_lr_pix": 0.8,
    "distant_star_wing_width_max_lr_pix": 2.0, "distant_star_wing_fade_length_min_lr_pix": 60.0,
    "distant_star_wing_fade_length_max_lr_pix": 220.0, "bright_star_far_field": False,
    "nisp_psf_taper": False, "bright_star_join_arcsec": [4.5, 6.5], "bright_star_min_peak_sigma": 0.02,
    "off_field_stars": False, "off_field_min_peak_sigma": 0.05, "bright_star_trails": False,
    "star_positions": "nearest_pixel", "add_noise_variation": True, "noise_global_scale_min": 0.99,
    "noise_global_scale_max": 1.01, "noise_region_probability": 0.1, "noise_region_fraction_min": 0.25,
    "noise_region_fraction_max": 0.5, "noise_region_step_min": 1.1, "noise_region_step_max": 1.45,
}

#: When a setting changes nothing, given all settings of the same observation.
_WITHOUT_EFFECT: Mapping[str, Callable[[Mapping[str, Any]], bool]] = {
    "nisp_resample_kernel": lambda _s: True,
    "psf_warp_alpha_max": lambda s: not s["psf_warp_prob"],
    "psf_warp_sigma": lambda s: not s["psf_warp_prob"] or not s["psf_warp_alpha_max"],
    **dict.fromkeys(("saturation_mask_prob", "saturation_mask_prob_bright",
                     "saturation_mask_ramp_well_ratios"),
                    lambda s: bool(s["blank_pixels"]) or not s["add_saturation"]),
}


@dataclass(frozen=True)
class RecordedObservation:
    """What a record file says about its observation.

    Parameters
    ----------
    settings : mapping
        Field of :class:`~euclid_polish.sky.observation.observation_simulator.ObservationSimulatorConfig` to
        its JSON value.
    test_sources : str
        Value of :mod:`euclid_polish.io.holdout`. Files that do not say are ``"shared"``: the split is
        younger than they are.
    complete : bool
        Whether the file itself says it. False: the settings come from the description of the run in the local
        provenance store, as for the sets made before 22 December 2026.
    """

    settings: Mapping[str, Any]
    test_sources: str
    complete: bool


def describe_observation(config: ObservationSimulatorConfig) -> dict[str, Any]:
    """Every setting of an observation as JSON values."""
    return json.loads(json.dumps(ConfigSnapshot.from_dataclass(config).fields))


def recorded_test_sources(path: str | os.PathLike[str]) -> str:
    """Which galaxies and PSF clusters a file could show, a value of :mod:`euclid_polish.io.holdout`.

    Raises
    ------
    MissingDescriptionError
        If the file has an id that nothing describes.
    """
    return file_descriptors(path).get("test_sources", SHARED)


def recorded_held_out_clusters(path: str | os.PathLike[str]) -> list[list[float]] | None:
    """``[RA, DEC]`` of the PSF clusters that a ``dirty`` or ``hr`` file keeps for the test; None if it does
    not say, see :mod:`euclid_polish.psf.cluster_positions`."""
    return file_descriptors(path).get("held_out_clusters")


def read_recorded_observation(path: str | os.PathLike[str]) -> RecordedObservation | None:
    """What a ``dirty`` or ``hr`` record file says about its observation; None if nothing is known.

    Raises
    ------
    MissingDescriptionError
        If the file has an id that nothing describes.
    """
    stamp = record_stamp(path)
    if stamp is None:
        return None
    descriptors = stamped_descriptors(path, stamp)
    test_sources = descriptors.get("test_sources", SHARED)
    if "observation" in descriptors:
        return RecordedObservation(descriptors["observation"], test_sources, complete=True)
    process = None if stamp.produced_by is None else default_store().get_or_none(stamp.produced_by)
    config = getattr(getattr(process, "config", None), "fields", None) or {}
    settings = config.get("observation", config)
    return RecordedObservation(settings, test_sources, complete=False) if "noise_model" in settings else None


def observation_differences(recorded: Mapping[str, Any], live: ObservationSimulatorConfig,
                            *, ignore: tuple[str, ...] = TRAINING_ONLY, names: tuple[str, ...] | None = None,
                            where: str = "in training") -> list[str]:
    """Return one line per setting in which records differ from the observation of live training.

    A setting that the records do not have did not exist when they were made, so they have its value of
    :data:`ABSENT_SETTINGS`.
    A setting that does nothing on both sides is no difference.

    Parameters
    ----------
    recorded : mapping
        :attr:`RecordedObservation.settings`.
    live : ObservationSimulatorConfig
    ignore : tuple of str
        Settings that are not compared.
    names : tuple of str, optional
        The only settings that are compared; all by default.
    where : str, optional
        Where ``live`` holds, for the text.
    """
    ours = describe_observation(live)
    theirs = {**ABSENT_SETTINGS, **recorded}
    lines = []
    for name in names or dict.fromkeys((*(item.name for item in fields(live)), *theirs)):
        idle = _WITHOUT_EFFECT.get(name, lambda _s: False)
        if name in ignore or theirs.get(name) == ours.get(name) or (idle(ours) and idle(theirs)):
            continue
        lines.append(f"{name}: {theirs.get(name)!r} in the records, {ours.get(name)!r} {where}")
    return lines


__all__ = ["ABSENT_SETTINGS", "OBSERVATION_CORRECTIONS", "TRAINING_ONLY", "RecordedObservation",
           "describe_observation", "observation_differences", "read_recorded_observation",
           "recorded_held_out_clusters", "recorded_test_sources"]
