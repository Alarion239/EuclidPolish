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
from glob import glob
from typing import Any

from euclid_polish.image.collection import ImageSet
from euclid_polish.io.holdout import SHARED
from euclid_polish.provenance.defaults import default_store
from euclid_polish.provenance.records import ConfigSnapshot, Stamp
from euclid_polish.sky.observation.observation_config import ObservationSimulatorConfig

#: Settings that only make training images more varied. Record sets never have them.
TRAINING_ONLY = ("noise_texture_exposures", "noise_texture_white_max")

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


def _stamp(path: str | os.PathLike[str]) -> Stamp | None:
    return next(iter(ImageSet.read(os.fspath(path), num_images=1))).prov_stamp()


def _descriptors(path: str | os.PathLike[str], stamp: Stamp) -> dict[str, Any]:
    """The description of a record file: the one next to it, or that of the local store."""
    folder = os.path.dirname(os.path.abspath(path))
    for sidecar in glob(os.path.join(folder, f"{stamp.id}.*.json")):
        with open(sidecar, encoding="utf-8") as stream:
            return json.load(stream).get("descriptors") or {}
    return getattr(default_store().get_or_none(stamp.id), "descriptors", None) or {}


def recorded_test_sources(path: str | os.PathLike[str]) -> str:
    """Which galaxies and PSF clusters a file could show, a value of :mod:`euclid_polish.io.holdout`."""
    stamp = _stamp(path)
    return SHARED if stamp is None else _descriptors(path, stamp).get("test_sources", SHARED)


def read_recorded_observation(path: str | os.PathLike[str]) -> RecordedObservation | None:
    """What a ``dirty`` or ``hr`` record file says about its observation; None if nothing is known."""
    stamp = _stamp(path)
    if stamp is None:
        return None
    descriptors = _descriptors(path, stamp)
    test_sources = descriptors.get("test_sources", SHARED)
    if "observation" in descriptors:
        return RecordedObservation(descriptors["observation"], test_sources, complete=True)
    process = None if stamp.produced_by is None else default_store().get_or_none(stamp.produced_by)
    config = getattr(getattr(process, "config", None), "fields", None) or {}
    settings = config.get("observation", config)
    return RecordedObservation(settings, test_sources, complete=False) if "noise_model" in settings else None


def observation_differences(recorded: Mapping[str, Any], live: ObservationSimulatorConfig,
                            *, ignore: tuple[str, ...] = TRAINING_ONLY) -> list[str]:
    """Return one line per setting in which records differ from the observation of live training.

    A setting that the records do not have did not exist when they were made, so they have its class default.
    A setting that does nothing on both sides is no difference.

    Parameters
    ----------
    recorded : mapping
        :attr:`RecordedObservation.settings`.
    live : ObservationSimulatorConfig
    ignore : tuple of str
        Settings that are not compared.
    """
    ours = describe_observation(live)
    theirs = describe_observation(ObservationSimulatorConfig()) | dict(recorded)
    lines = []
    for name in dict.fromkeys((*(item.name for item in fields(live)), *theirs)):
        idle = _WITHOUT_EFFECT.get(name, lambda _s: False)
        if name in ignore or theirs.get(name) == ours.get(name) or (idle(ours) and idle(theirs)):
            continue
        lines.append(f"{name}: {theirs.get(name)!r} in the records, {ours.get(name)!r} in training")
    return lines


__all__ = ["TRAINING_ONLY", "RecordedObservation", "describe_observation", "observation_differences",
           "read_recorded_observation", "recorded_test_sources"]
