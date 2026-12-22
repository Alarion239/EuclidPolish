"""The description of a record file: who wrote it, and how its scenes were made.

A run writes the description of a file next to it, under the id that every record of the file carries, so it
travels with a copied set. A set whose first records are of a stopped run that described nothing has a
description under another id; it is then found by the kind and the split that it names.
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields
from glob import escape, glob
from typing import Any

from euclid_polish.image.collection import ImageSet
from euclid_polish.io.checksums import json_sha256
from euclid_polish.provenance.defaults import default_store
from euclid_polish.provenance.records import Stamp
from euclid_polish.sky.generation.sky_config import SkySimulatorConfig

#: Fields of the scene settings that name files of one machine.
_FOLDERS = ("tng_galaxy_dir", "tng_properties_csv", "tng_radius_manifest_path")

#: What a scene setting means where it is not recorded: the behavior from before it existed. Written out,
#: because the default of a class can change while old files stay as they are.
ABSENT_SCENE_SETTINGS: Mapping[str, Any] = {
    "vis_aperture": "gaussian_in_stamp",
    "tng.halflight_radius": "from_first_ring",
    "infield_bright_stars": False,
    "infield_bright_mag_min": 9.0,
}
#: Settings that correct the scenes. A file without a description of its scenes is older than they are.
SCENE_CORRECTIONS = ("vis_aperture", "tng.halflight_radius")
#: Settings of the bright stars in the field of a record set. Live training has the same two.
INFIELD_SETTINGS = ("infield_bright_stars", "infield_bright_mag_min")
#: Settings of the other stars of a scene. Live training draws its own, by the star prior of its run.
STAR_SETTINGS = ("star_density_arcmin2", "star_prior")
#: Settings that two sets of scenes of the same sky can have different: the side of a field.
FREE_SCENE_SETTINGS = ("image_size",)

#: The console writes the star density into a command with six digits, which is no other density.
_DENSITY_RTOL = 1e-5


class MissingDescriptionError(ValueError):
    """The records of a file name the run that wrote them, but nothing says how that run made them."""


@dataclass(frozen=True)
class RecordedScenes:
    """How the scenes of a record file were made.

    Parameters
    ----------
    settings : mapping
        See :func:`describe_scenes`.
    complete : bool
        Whether the file says it. False: ``settings`` is empty, as for the files made before 22 December
        2026.
    """

    settings: Mapping[str, Any]
    complete: bool


def record_stamp(path: str | os.PathLike[str]) -> Stamp | None:
    """The stamp on the first record of a file; None without a stamp or without records."""
    first = next(iter(ImageSet.read(os.fspath(path), num_images=1)), None)
    return None if first is None else first.prov_stamp()


def find_sidecar(path: str | os.PathLike[str], file_id: object) -> dict[str, Any] | None:
    """The description that lies next to a record file, or None.

    Parameters
    ----------
    path : path
        ``<kind>_<split>.tfrecord``.
    file_id : ProvId or str
        The id on its records. Without a description of this id, the one of the same kind and split counts.

    Raises
    ------
    ValueError
        If several descriptions name this kind and split.
    """
    folder, name = os.path.split(os.path.abspath(path))
    for sidecar in glob(os.path.join(escape(folder), f"{file_id}.*.json")):
        return _read(sidecar)
    kind, _, split = os.path.splitext(name)[0].partition("_")
    found = [content for sidecar in sorted(glob(os.path.join(escape(folder), "*.skytfrecordartifact.json")))
             if (said := (content := _read(sidecar)).get("descriptors") or {}).get("kind") == kind
             and said.get("subset") == split]
    if len(found) > 1:
        raise ValueError(f"{path}: {len(found)} descriptions next to it name {kind} {split}, and its records "
                         "have the id of none; generate the split again")
    return found[0] if found else None


def _read(sidecar: str) -> dict[str, Any]:
    with open(sidecar, encoding="utf-8") as stream:
        return json.load(stream)


def file_descriptors(path: str | os.PathLike[str]) -> dict[str, Any]:
    """What a record file says about itself: from next to it, else from the local provenance store.

    A file without stamps says nothing (``{}``): its run had no provenance.

    Raises
    ------
    MissingDescriptionError
        If its records have a stamp and there is no description.
    """
    stamp = record_stamp(path)
    return {} if stamp is None else stamped_descriptors(path, stamp)


def stamped_descriptors(path: str | os.PathLike[str], stamp: Stamp) -> dict[str, Any]:
    """:func:`file_descriptors` of a file whose stamp is known."""
    sidecar = find_sidecar(path, stamp.id)
    if sidecar is not None:
        return sidecar.get("descriptors") or {}
    stored = default_store().get_or_none(stamp.id)
    if stored is None:
        raise MissingDescriptionError(
            f"{path}: its records carry the id {stamp.id}, but no description of it lies next to the file "
            "or in the provenance store, so nothing says how they were made; copy the "
            "*.skytfrecordartifact.json files of the set too, or generate the split again")
    return getattr(stored, "descriptors", None) or {}


def describe_scenes(config: SkySimulatorConfig, population: Mapping[str, Any] | None) -> dict[str, Any]:
    """Every setting of the scenes as JSON values, the same on every machine.

    The settings of the galaxy atlas are named ``tng.<field>``. The two large tables, the star prior and the
    galaxy population, are given by their checksums.
    """
    described = {item.name: getattr(config, item.name) for item in fields(config)
                 if item.init and item.name not in (*_FOLDERS, "tng", "star_prior_payload")}
    described |= {f"tng.{name}": value for name, value in asdict(config.tng).items()}
    for name, table in (("star_prior", config.star_prior_payload), ("population", population)):
        described[name] = None if table is None else json_sha256(table)
    return json.loads(json.dumps(described))


def read_recorded_scenes(path: str | os.PathLike[str]) -> RecordedScenes:
    """How the scenes of a record file were made. Every kind of file of a split says it.

    Raises
    ------
    MissingDescriptionError
        See :func:`file_descriptors`.
    """
    descriptors = file_descriptors(path)
    return RecordedScenes(descriptors.get("scenes") or {}, complete="scenes" in descriptors)


def scene_differences(recorded: Mapping[str, Any], ours: Mapping[str, Any],
                      names: tuple[str, ...] | None = None, *, ignore: tuple[str, ...] = (),
                      where: str = "in this run") -> list[str]:
    """One line per scene setting in which records differ from ``ours``.

    Parameters
    ----------
    recorded, ours : mapping
        Settings as :func:`describe_scenes` gives them. One that is absent has its value of
        :data:`ABSENT_SCENE_SETTINGS`, else it is reported as not recorded.
    names : tuple of str, optional
        The settings to compare; all by default.
    ignore : tuple of str, optional
        Settings that are not compared.
    where : str, optional
        Where ``ours`` holds, for the text.
    """
    theirs, ours = ({**ABSENT_SCENE_SETTINGS, **settings} for settings in (recorded, ours))
    return [f"{name}: {_text(theirs, name)} in the records, {_text(ours, name)} {where}"
            for name in names or tuple(dict.fromkeys((*ours, *theirs)))
            if name not in ignore and not _agree(name, theirs, ours)]


def _agree(name: str, theirs: Mapping[str, Any], ours: Mapping[str, Any]) -> bool:
    if name == "infield_bright_mag_min" and not (
            theirs["infield_bright_stars"] or ours["infield_bright_stars"]):
        return True
    if name == "star_density_arcmin2" and name in theirs and name in ours:
        return math.isclose(theirs[name], ours[name], rel_tol=_DENSITY_RTOL)
    return _text(theirs, name) == _text(ours, name)


def _text(settings: Mapping[str, Any], name: str) -> str:
    return repr(settings[name]) if name in settings else "not recorded"


__all__ = [
    "ABSENT_SCENE_SETTINGS", "FREE_SCENE_SETTINGS", "INFIELD_SETTINGS", "SCENE_CORRECTIONS", "STAR_SETTINGS",
    "MissingDescriptionError", "RecordedScenes", "describe_scenes", "file_descriptors", "find_sidecar",
    "read_recorded_scenes", "record_stamp", "scene_differences", "stamped_descriptors",
]
