"""JWST images of the Euclid sky: finding the observations that overlap Q1, and downloading one of them
together with the Euclid images of the same place (a pair).

Both are local jobs that talk to the public archives; the cluster is not used.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, ClassVar, Protocol

from euclid_polish_lab.catalog import jwst_discovery
from euclid_polish_lab.eval import tile_experiments
from euclid_polish_lab.eval.jwst_fields import locations, nexus_mosaics, nexus_pair, pair_download, pair_input
from euclid_polish_lab.eval.real_tiles import listing
from euclid_polish_lab.sky.observation import q1_mer_tiles
from euclid_polish_lab.sky.observation.q1_fields import angular_separation_deg
from euclid_polish_lab.web.errors import Refused
from euclid_polish_lab.web.helpers import nexus_jobs, sky_atlas
from euclid_polish_lab.web.jobs import REGISTRY

NEXUS_FILTERS = ("F200W", "F444W")


def start_discovery(fields: list[str], region: tuple[float, float, float] | None, *,
                    refresh: bool) -> dict[str, Any]:
    """Search the JWST archive (a job) over the named Q1 fields or a cone ``(ra, dec, radius)``; over all of
    Q1 without either. Returns the id of the job and the number of tiles it covers."""
    known = {str(tile.region).upper() for tile in q1_mer_tiles.load_tiles() if tile.region}
    if unknown := [name for name in fields if name.upper() not in known]:
        raise Refused(f"unknown Q1 field(s): {', '.join(unknown)} (use {', '.join(sorted(known))})")
    tiles = jwst_discovery.discovery_tiles(fields=fields, region=region)
    if not tiles:
        raise Refused("no Q1 MER tile lies in the requested discovery scope")

    def discover(cap) -> dict[str, Any]:
        found = jwst_discovery.discover_jwst_overlap(
            fields=fields, region=region, refresh=refresh, progress=cap.tick)
        sky_atlas.invalidate()
        return found

    scope = ", ".join(fields) or (f"cone {region}" if region else "all of Q1")
    job_id = REGISTRY.spawn(f"discover JWST × Euclid overlap ({scope})", discover, kind="jwst-discover")
    return {"job_id": job_id, "tile_count": len(tiles)}


class Pair(Protocol):
    """One JWST image to download with its Euclid images; ``mode`` says where it comes from."""

    mode: ClassVar[str]

    @property
    def pair_id(self) -> str: ...
    def download(self, progress: Callable[[int, int, str], None]) -> dict[str, Any]: ...


@dataclass(frozen=True)
class NexusPair:
    """A cutout of the NEXUS mosaics."""

    mode: ClassVar[str] = "nexus"
    ra: float
    dec: float
    filter_name: str
    size_arcsec: float

    @property
    def pair_id(self) -> str:
        return nexus_mosaics.nexus_pair_id(self.ra, self.dec, self.filter_name, self.size_arcsec)

    def download(self, progress: Callable[[int, int, str], None]) -> dict[str, Any]:
        return nexus_pair.download_nexus_pair(ra=self.ra, dec=self.dec, filter_name=self.filter_name,
                                              size_arcsec=self.size_arcsec, progress=progress)


@dataclass(frozen=True)
class ArchivePair:
    """One place of the discovered observations, with all its JWST filters."""

    mode: ClassVar[str] = "archive"
    place: dict[str, Any]
    size_arcsec: float

    @property
    def pair_id(self) -> str:
        return str(self.place.get("field_id"))

    def download(self, progress: Callable[[int, int, str], None]) -> dict[str, Any]:
        return pair_download.download_and_align_pair(self.place, size_arcsec=self.size_arcsec,
                                                     progress=progress)


def pair_of_observation(obs_id: str, size_arcsec: float) -> Pair:
    """The pair of a discovered JWST observation."""
    places, _ = locations.location_groups()
    for place in places:
        if any(str(product.get("jwst_observation_id")) == obs_id
               for product in place.get("jwst_products") or [place]):
            return ArchivePair(place, size_arcsec)
    raise Refused(f"JWST observation {obs_id!r} is not in the discovered overlap; "
                  "run POST /api/sky/jwst/discover first", 404, code="not_discovered")


def pair_at(ra: float, dec: float, filter_name: str, size_arcsec: float) -> Pair:
    """The pair at a point: from NEXUS where one of its tiles covers it, else the nearest discovered place."""
    if listing.entries_containing("nexus", ra, dec):
        return NexusPair(ra, dec, filter_name, size_arcsec)
    places, _ = locations.location_groups()
    near = []
    for place in places:
        place_ra, place_dec = locations.field_coordinates(place)
        if place_ra is not None and place_dec is not None:
            near.append((angular_separation_deg(ra, dec, place_ra, place_dec) * 3600.0, place))
    distance, nearest = min(near, key=lambda item: item[0], default=(float("inf"), {}))
    if distance > max(size_arcsec / 2.0, 15.0):
        raise Refused("no discovered JWST observation covers this point (NEXUS or the discovery cache); "
                      "run discovery first", 404, code="not_discovered")
    return ArchivePair(nearest, size_arcsec)


def start_pairing(pair: Pair, specs: list[str]) -> tuple[dict[str, Any], int]:
    """Download the pair, make the input of the models from it and run the models ``specs`` on it (a job).

    Returns the answer and its HTTP status: a NEXUS pair is refused while another job reads a mosaic.
    """
    def run(cap) -> dict[str, Any]:
        pair_id = str(pair.download(cap.tick).get("field_id") or pair.pair_id)
        pair_input.pair_lr_input(pair_id, progress=cap.tick)
        listing.invalidate("pair")
        sky_atlas.invalidate()
        result: dict[str, Any] = {"pair_id": pair_id, "ref": f"pair/{pair_id}"}
        if specs:
            record = tile_experiments.run_experiment(
                [("pair", pair_id)], specs, label=f"pair {pair_id}", job_id=cap.job.job_id,
                progress=cap.tick, check_cancelled=cap.check_cancelled)
            result["experiment"] = tile_experiments.job_result(record)
        return result

    answer = {"pair_id": pair.pair_id, "ref": f"pair/{pair.pair_id}", "mode": pair.mode}
    if pair.mode == "nexus":
        started, status = nexus_jobs.start(f"NEXUS × Euclid pair ({pair.pair_id})", run,
                                           key=f"pair:{pair.pair_id}")
        return {**started, **answer}, status
    job_id = REGISTRY.spawn(f"JWST × Euclid pair ({pair.pair_id})", run, kind="jwst-pair")
    return {"ok": True, "job_id": job_id, **answer}, 200
