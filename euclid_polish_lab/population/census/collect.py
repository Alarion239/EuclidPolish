"""Collect the census: query the cones, keep each source once and cache the rows."""

from __future__ import annotations

import csv
import math
import os
import random
import warnings
from collections.abc import Mapping, Sequence
from typing import Any

from euclid_polish.io.tolerant import finite, read_json
from euclid_polish_lab.io.atomic import temporary_sibling
from euclid_polish_lab.population.archive import Progress, Relogin, write_artifact
from euclid_polish_lab.population.census.columns import CENSUS_COLUMNS
from euclid_polish_lab.population.census.cones import DEFAULT_CONE_RADIUS_ARCMIN, select_star_cone_centers
from euclid_polish_lab.population.census.coverage import point_probability_coverage, redshift_coverage
from euclid_polish_lab.population.census.files import (
    CATALOG_VERSION,
    euclid_catalog_meta_path,
    euclid_catalog_path,
    euclid_phz_pdf_path,
)
from euclid_polish_lab.population.census.query import MAX_CATALOG_ROWS, query_cone
from euclid_polish_lab.population.census.redshift_pdf import write_phz_pdf_cache
from euclid_polish_lab.population.census.rows import CensusSource, census_source

_NOTES = {
    "selection_method": "random saved stars without replacement",
    "classification": (
        "POINT_LIKE_PROB is fractional stellar membership; galaxy weight "
        "is 1 − POINT_LIKE_PROB; invalid probabilities are excluded"
    ),
    "classification_note": (
        "Aggregated from random non-overlapping cones centred on locally "
        "saved Euclid stars; object_id duplicates are removed."
    ),
    "photometry": (
        "1, 2, 3, and 4 FWHM PSF-matched aperture fluxes/errors in VIS, "
        "Y, J, and H; legacy magnitudes and colours use 3 FWHM; VIS PSF, "
        "segmentation, detection-band Kron total, and four-band Sérsic "
        "fluxes are retained"
    ),
}


def query_euclid_population_multi(
    *, count: int = 6, radius_arcmin: float = DEFAULT_CONE_RADIUS_ARCMIN,
    selection_seed: int | None = None,
    centers: Sequence[Mapping[str, Any]] | None = None,
    progress: Progress | None = None,
    relogin: Relogin | None = None,
) -> dict[str, Any]:
    """Query cones around saved stars and cache every source once.

    Parameters
    ----------
    count : int
        Number of cones to choose when ``centers`` is absent.
    radius_arcmin : float
        Radius of each cone.
    selection_seed : int, optional
        Seed of the choice; a random one is drawn and recorded when absent.
    centers : sequence of mappings, optional
        Cones with ``ra`` and ``dec``, for a refresh on the same footprint.
    progress : callable, optional
        Told the number of finished cones, of all cones, and what runs now.
    relogin : callable, optional
        Signs in to the archive again after a refused query.

    Returns
    -------
    dict
        The metadata written next to the catalog. The previous cache stays as
        it is unless every cone answers. A cone with as many rows as one query
        returns at most is named in ``warnings``, and in a ``UserWarning``.
    """
    if centers is None:
        if selection_seed is None:
            selection_seed = random.SystemRandom().getrandbits(64)
        centers = select_star_cone_centers(count=count, radius_arcmin=radius_arcmin, seed=selection_seed)
    elif not centers:
        raise ValueError("same-footprint refresh has no saved centers")
    sources: dict[str, CensusSource] = {}
    cones, cut = [], []
    for index, center in enumerate(centers):
        if progress:
            progress(index, len(centers), f"Euclid cone {index + 1}/{len(centers)}")
        cone = {**center, "ra": float(center["ra"]), "dec": float(center["dec"])}
        answer = query_cone(cone["ra"], cone["dec"], radius_arcmin, limit=MAX_CATALOG_ROWS, relogin=relogin)
        if len(answer) >= MAX_CATALOG_ROWS:
            place = f"RA {cone['ra']:.4f}, Dec {cone['dec']:.4f}"
            cut.append(f"cone {index + 1} of {len(centers)} at {place} gave {len(answer)} rows, the most "
                       "that one query returns: the census can miss sources of this cone")
            warnings.warn(cut[-1], stacklevel=2)
        found = [source for source in map(census_source, answer) if source is not None]
        for source in found:
            source.row["cone_index"] = index
            sources.setdefault(source.row["object_id"], source)
        cones.append({**cone, "rows": len(found)})
    if not any(
        source.row["type"] != "star" and source.row["mag_vis"] is not None
        for source in sources.values()
    ):
        raise ValueError(
            "The Euclid cones contained no usable nonstellar sources. "
            "The previous population cache was preserved."
        )
    meta = {
        "cone_count": len(cones),
        "cones": cones,
        "selection_seed": int(selection_seed) if selection_seed is not None else None,
        "minimum_center_separation_arcmin": 2.0 * float(radius_arcmin),
        "radius_arcmin": float(radius_arcmin),
        "area_arcmin2": len(cones) * math.pi * float(radius_arcmin) ** 2,
        **_write_census(list(sources.values())),
        **({"warnings": cut} if cut else {}),
    }
    write_artifact(euclid_catalog_meta_path(), meta)
    if progress:
        progress(len(cones), len(cones), "Euclid cones cached")
    return meta


def refresh_cached_euclid_population_multi(
    *, progress: Progress | None = None, relogin: Relogin | None = None,
) -> dict[str, Any]:
    """Query the cones of the cached census again, at the same centers."""
    saved = read_json(euclid_catalog_meta_path())
    if not saved or not saved.get("cones"):
        raise ValueError("no saved multi-cone footprint is available")
    radius = finite(saved.get("radius_arcmin")) or 0.0
    if radius <= 0.0:
        raise ValueError("saved cone metadata has no valid radius")
    return query_euclid_population_multi(
        radius_arcmin=radius,
        selection_seed=saved.get("selection_seed"),
        centers=saved["cones"],
        progress=progress,
        relogin=relogin,
    )


def _write_census(sources: Sequence[CensusSource]) -> dict[str, Any]:
    """Cache the rows and their redshift PDFs; returns what the metadata says about them."""
    rows = [source.row for source in sources]
    with_pdf = [(source.row["object_id"], source.redshift_pdf)
                for source in sources if source.redshift_pdf is not None]
    catalog, pdf_file = euclid_catalog_path(), euclid_phz_pdf_path()
    with temporary_sibling(catalog) as temporary:
        with temporary.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=CENSUS_COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
        digest = write_phz_pdf_cache(
            pdf_file, [object_id for object_id, _pdf in with_pdf], [pdf for _object_id, pdf in with_pdf])
        os.replace(temporary, catalog)
    coverage = redshift_coverage(rows)
    return {
        **_NOTES,
        "catalog_version": CATALOG_VERSION,
        "rows": len(rows),
        "counts": {kind: sum(row["type"] == kind for row in rows) for kind in ("star", "galaxy", "unknown")},
        "probability_coverage": point_probability_coverage(rows),
        "phz_pdf_cache": str(pdf_file),
        "phz_pdf_sha256": digest,
        "phz_pdf_rows": len(with_pdf),
        "phz_coverage": coverage,
        "phz_quality": {
            "classification_gate": coverage["classification_fraction"] >= 0.90,
            "redshift_pdf_gate": coverage["valid_pdf_fraction"] >= 0.80,
            "all_retained_pdfs_normalized": True,
        },
    }
